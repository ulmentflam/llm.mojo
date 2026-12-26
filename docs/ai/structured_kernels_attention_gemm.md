# Structured kernels: attention GEMMs on `hal.gemm`

Swarm C, agent C2. Scope: the batched GEMMs behind `attention_fwd_gemm` /
`attention_bwd_gemm` (QK^T, P.V, dS.K, dO.V^T, dK/dV with transposed A), the
`llmm/hal/gemm.mojo` tile GEMM they route through, and the dead GEMM code that
fell out.

## What changed

- `llmm/hal/gemm.mojo` is now a real multi-stage tiled GEMM: masked `TileIO`
  async loads (cp.async on NVIDIA, element loads elsewhere) into a ring of
  `STAGES` SMEM stages, `Mma` per warp (always fp32 accumulate), staged fp32
  epilogue with 16-byte vector stores. `transpose_a`/`transpose_b` are
  compile-time; ragged M/N/K and unaligned batch strides fall back from cp.async
  to a zero-fill element loader at runtime (`_full_tile`: row lengths % 8, 16 B
  aligned base pointers). `gemm_mainloop` exposes the accumulator for flash
  attention (C1); `gemm_tile`, `gemm_kernel`, `gemm_batched`, `gemm` wrap it.
- `llmm/attention.mojo` (GEMM sections only): `_attn_gemm_batched_hal_cfg`
  (explicit tile config), `_attn_gemm_batched_hal_tuned` (per-shape winners),
  flags `HAL_ATTN_GEMM` / `LEGACY_METAL_GEMM`. Latent bug fixed:
  `_attn_gemm_batched_metal` silently ignored `transpose_a`; it now raises.
- Dead code deleted (zero callers, grep over llmm, tests, py, Makefile; C5's
  proofs in `handoffs/C5_DEADCODE.md`): `_attention_transpose_planes_gpu`,
  `_attention_transpose_rect_gpu`, `_launch_transpose_planes`,
  `_launch_rect_transpose`, `_attn_batched_gemm_gpu`, `_launch_batched_headout`,
  `_launch_batched_kvgrad`, `_attention_bmm_kvgrad`, `TRANSPOSE_TILE`, the
  `USE_LT_ATTN` flag and its cuBLASLt branch (~435 lines plus the branch).
- Tests: `tests/test_attention_gemm.mojo` (15) against a float64 host reference,
  padded strides, ragged T=37, K tails and aligned T=128, all transpose
  combinations, STAGES 1..3; every device buffer is NaN-filled with NaN guard
  bands, C is not pre-zeroed, and padding/guards must stay NaN.
  `tests/test_hal_gemm.mojo` (13) covers transpose_a, STAGES 2/3 and the tuned
  configs with the same NaN/sentinel harness (mutants that drop the A K-mask on
  the transpose_a cp.async and slow paths fail it). Bench:
  `bench_attn_gemm.mojo` (B=4, NH=12, T=1024, hd=64; interleaved rounds, A/A arm).

## Routing decision (binding rule: no regression on NVIDIA)

Rule: hal replaces cuBLAS on NVIDIA only if paired new/old median ratio <= 1.00
plus measured A/A noise on EVERY shape and dtype on GB10. Result: NOT met, so
NVIDIA stays on cuBLAS strided-batched; `-D LLMM_HAL_ATTN_GEMM=1` opts in.

Final sweep (`b_hal5`, GB10 with the resident tenant at 83-96% util, 11 rounds,
medians, ratio = hal ms / cuBLAS ms, A/A = cuBLAS vs cuBLAS):

| shape | dtype | cuBLAS ms | A/A | tuned hal ratio |
|---|---|---|---|---|
| QK^T (NT) | bf16 | 1.373 | 1.022 | 0.941 |
| P.V (NN) | bf16 | 1.111 | 0.876 | 0.963 (A/A noise larger than the gap) |
| dK/dV (TN) | bf16 | 1.274 | 1.016 | 0.977 |
| QK^T (NT) | fp32/TF32 | 1.873 | 0.996 | 0.998 |
| P.V (NN) | fp32/TF32 | 2.672 | 0.997 | 0.980 |
| dK/dV (TN) | fp32/TF32 | 2.113 | 1.004 | 0.978 |

Across the five sweep runs the same configs ranged 0.94-1.40 for the same shape
(e.g. bf16 P.V 0.995, 1.09, 1.20, 0.96 for the 64x64 config) because the tenant
shares the GPU, so a single table does not prove "not slower". B1's earlier
table had dK/dV at 1.05-1.09x. Treat hal as parity-within-noise, not a win;
decision 2 (prevent regression) keeps cuBLAS. sm_120 cannot be measured here.

Padding finding: 16 B row padding of the SMEM stage tiles removes bank
conflicts for NT (QK^T bf16 1.13 -> 0.95) but costs NN/TN 20-30%, so it is on
only for A row-major with B transposed.

Per kernel route:

| | NVIDIA | Metal | CPU | portable GPU |
|---|---|---|---|---|
| attention batched GEMMs | cuBLAS (hal opt-in; fp32 under `LLMM_NO_TF32` stays on cuBLAS) | legacy headout4/scoreout kernels (hal opt-in) | n/a (GEMM path off) | n/a: `USE_GEMM_ATTENTION = HAS_CUBLAS or HAS_METAL` is false, so the trainer runs the flash/naive kernels and never reaches `_attn_gemm_batched` |

Metal: hal.gemm emits AIR for all four transpose variants under
`--target-accelerator apple-m4-metal4` and Mac batch 2 ran it on an M4 Max: correct, but
slower than the old kernels (see "Mac batch 2"). The old Metal kernels
(`_attn_headout4_gpu`, `_attn_headout4_transA_gpu`, `_attn_batched_scoreout_gpu` and
launchers) therefore stay the route and hal.gemm stays opt-in. (`HAS_METAL` is true under `apple-mN-metal4` since hal-v1.1's vendor.mojo fix.)

## Debugging notes worth keeping

- A recursive test helper (`_mk` calling `_mk`) was lowered to a `b .`
  self-loop: 100% CPU hang, no FFI call. Found by objdump, not by suspecting TF32
  or contexts.
- cp.async needs 16 B aligned base pointers, not just aligned strides: batch
  strides with odd padding gave `CUDA_ERROR_MISALIGNED_ADDRESS` until `_full_tile`
  checked the pointers.
- The non-pipelined loop must still commit/wait the cp.async group.
- `Mma` has no bf16 accumulator; accumulate fp32 and cast in the epilogue.
- CPU `DeviceContext` + `linalg.matmul` hung in a test; the CPU test only checks
  the `transpose_a` rejection.

## Mac batch 2 (M4 Max, GPU family 9, Metal 4, commit 875fa7c)

**Bench fix (mac/run2, 6fa7414).** On default Metal, `bench_attn_gemm` arms 0/1 timed the
wrong thing: arm 0 called `_attn_gemm_batched`, which on Metal is the per-head linalg
fallback for PV rather than `_launch_headout4`, and it crashed on dK/dV (transpose_a
unsupported). Arms 0/1 now make the same calls production makes (scoreout / headout4 /
headout4_transA wrappers). On NVIDIA those reduce to the same `_attn_gemm_batched`, so the
GB10 numbers in this doc are unchanged. The Metal numbers below come from the fixed bench.

**Legacy transA error.** The legacy `_launch_headout4_transA` kernel (default Metal dK/dV)
has worst bf16 relative error 2.31e-2 against a 4e-2 bound; fp32 is exact. The Metal
transposed-A tests (gated in sc/r1 to run this route) pass.

**A/B**, 6 interleaved rounds, rotated order. Ratio = hal.gemm / current Metal route, so >1
means hal is slower:

| GEMM | bf16 | fp32 |
| --- | --- | --- |
| QK^T | 4.878 | 1.932 |
| PV | 2.048 | 1.294 |
| dK/dV | 2.049 | 1.274 |

A/A spread is about +-2%. With the best hal tile config (cfg4), run in-process, only fp32
dK/dV wins (0.966); everything else stays slower.

Decision (coordinator, no-regression rule): Metal keeps the legacy kernels, hal.gemm stays
opt-in (`-D LLMM_HAL_ATTN_GEMM=1`). No routing code changed.

## Open risks

- `-D LLMM_HAL_ATTN_GEMM=1` fp32 follows `LLMM_NO_TF32`: with the flag off
  hal.gemm's TF32 path would otherwise run (it has no strict-fp32 mode), so
  fp32 goes to cuBLAS COMPUTE_32F there (guarded by
  `test_notf32_default_route_is_strict_fp32`). cuBLAS itself may still pick a
  TF32 kernel for 16-aligned shapes under COMPUTE_32F on this handle.
- The portable-GPU row of the older table ("hal.gemm") described a route that
  cannot run: `_attn_gemm_batched` is only reached when USE_GEMM_ATTENTION.
- The train_gpt2 Metal cross-compile failure in `attention_bwd` (bare `Int` kernel
  args) was fixed by C1; it builds for `apple-m4-metal4` on the final tree.
- ldmatrix `.trans` in hal `Mma` would likely close the remaining dK/dV gap.

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.

Mac batch 2 section written with AI assistance (Claude Code, Sonnet 5.5 agent Z2), directed by Evan Owen; numbers are the Mac agent's batch 2 report (M4 Max, family 9, Metal 4, commit 875fa7c), not re-run on the dev box.
