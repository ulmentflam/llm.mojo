# Structured kernels, low-precision family (Swarm C, C4)

Scope: `llmm/lowp.mojo`, `nvfp4_quant.mojo`, `amax.mojo`, `hadamard.mojo`,
`gelu.mojo`, and in `llmm/matmul.mojo` only the dbias, transpose and epilogue
kernels. Design: [structured_kernels_hal_design.md](structured_kernels_hal_design.md)
section 1.3 and 4.2. The fp8 and nvfp4 GEMMs stay on cuBLASLt (design non-goal:
MAX linalg fp8 does not lower on sm_121; `TensorCore` has no e2m1 or
block-scaled shape).

## What moved onto `llmm/hal`

Only the 32x33 padded shared-memory transpose, four copies:

| Kernel | File | Target |
| --- | --- | --- |
| `_quantize_transpose_kernel_devscale` | lowp | NVIDIA (fp8) |
| `_quantize_dual_kernel_devscale` | lowp | NVIDIA (fp8) |
| `_rht_transpose_tiled_kernel` | matmul | NVIDIA (fp4 RHT) |
| `_gpu_transpose_add_into_kernel` | matmul | Metal wgrad fold only: its sole call is inside `comptime if HAS_METAL` (matmul.mojo), so NVIDIA never compiles or runs it |

Each allocated `row_major[32, 33]` by hand and indexed `tile.ptr[r*STRIDE+c]`.
They now call `hal.tile_io.TransposeTile.alloc/put/get`. Same SMEM layout, same
indexing, same loop nests: the generated code is the same algorithm, and the
outputs are bit-identical (below).

## What deliberately did not move, and why

- **amax / nvfp4 amax partial + aggregate.** They already use
  `block.max`. The aggregate kernel also fuses the NaN-infectious flag
  (amax) and the `amax / (448 * 6)` scale (nvfp4). `PartialsReduce` would turn
  that into finalize + a separate scale kernel: one more launch on a path that
  runs 48 times a step, to remove ~30 duplicated lines. Not a win, kept.
- **dbias.** `_dbias_fused_gpu` (NVIDIA, atomic last-block finalize with
  `threadfence`) has a documented incident history (scratch overrun,
  counter-residue). `PartialsReduce` is a two-launch form, which is what the
  Metal `_dbias_accum_gpu` + `_dbias_finalize_gpu` pair already is. Replacing
  either would change launch count or risk the NVIDIA kernel for no measured
  gain; both kept.
- **Quantize and post-scale kernels** (`_quantize_kernel_devscale`,
  `_nvfp4_post_scale_gpu`, `_nvfp4_quantize_gpu`, gelu): elementwise or
  register-block, GPU-only (fp8/fp4) or already portable (gelu). Nothing to
  share with the hal beyond the launch-grid helper, which they do not need
  (one thread per element, `ceildiv`).
- **hadamard `hadamard16_fwd_gpu` / `hadamard16_inv_gpu` / `_hadamard16_kernel`.**
  No production caller, but `tests/test_hadamard.mojo` uses them as the
  reference oracle for the fused RHT-transpose kernel (the fused kernel's
  contract is "bit-identical to transpose then hadamard16"). Deleting them would
  remove the only independent check, so they stay.

## Dead code deleted

Each proven by `grep -w` over `*.mojo`, `*.py`, `Makefile` (excluding `.pixi`,
`build`); the fp32, bf16, fp8 and fp4 trainers, the dump binaries and all 12
owned tests were rebuilt afterwards.

| Deleted | Proof |
| --- | --- |
| `matmul._matmul_bias_act_gpu` (64 lines) | zero references |
| `matmul._matmul_bias_bwd_gpu` and `matmul_bias_bwd_gpu` (96 lines) | only the wrapper called the kernel; the wrapper has no caller (one comment in layernorm.mojo mentions it; C3's file) |
| `lowp.precision_spec`, `lowp._INERT_SPEC` | no reference outside lowp itself and docs; call sites dispatch on `PRECISION` directly |

C5's request (requests/c4.md) listed the same set; `hadamard16_*` handled as above.

## Gates

Baseline = mojo-1.3 `ef71064` built in the same worktree (V6 later confirmed the same results against mojo-1.3 `ae8fa1f`, which differs only in mac scripts), run in the same
session on the shared GB10 (tenant present, `nvidia-smi` 96% util throughout, so
the A/A arm below matters).

**Correctness.** 12 test binaries (amax, hadamard, lowp_bwd, lowp_gemm,
lowp_gemm_fp4, matmul_bwd_fp4, matmul_fwd_fp4, matmul_fwd_lowp, nvfp4_quant,
dbias_regression, matmul_epilogues_cpu, rng_sr): rc=0 before and after.
`dump_grads_gpt2` bf16 and fp8 builds: all 148 tensors of each are
**byte-identical** between baseline and new (`cmp`), so the `verify-fp8-grads`
table (172 lines, verdict FAIL as on mojo-1.3 and main) is identical too.
74-step trainers, `-e gpt2_124M_bf16.bin`, val_loss:

| config | baseline | new |
| --- | --- | --- |
| fp8 | 3.5214157, 3.5360622, 3.5360622 | 3.5360622, 3.5289013, 3.5360622 |
| fp4 | 3.5234268 | 3.5234268 (bit-equal) |
| bf16 | 3.5056129 | 3.5049071 |

fp8 spread among three baseline runs (0.0146) is as large as baseline-vs-new,
i.e. run-to-run noise (delayed-scaling, atomics elsewhere in the step).

**Perf, decision 1.** Bench: `probe_c4/bench_c4.mojo` (frozen mojo-1.3 kernels
in `old_kernels.mojo` as arm A, `llmm` as arm B, A again as the A/A arm; 7
interleaved rounds of 600 launches per case, one process, one `gpu_slot` call).
Ratios are the median of per-round paired ratios; noise column is old2/old.

| case (bf16) | old us | new/old | A/A |
| --- | --- | --- | --- |
| fp8 quantize-transpose 4096x3072 | 454.6 | 1.015 | 0.999 |
| fp8 quantize-dual 4096x3072 | 584.2 | 1.004 | 0.971 |
| rht transpose 4096x3072 | 582.8 | 1.000 | 0.988 |
| fp8 quantize-transpose 4096x768 | 80.5 | 0.929 | 0.926 |

The `_gpu_transpose_add_into_kernel` rows (acc and no-acc, 3072x4096) of the
original table are dropped: NVIDIA never runs that kernel, so an NVIDIA timing
of it is not a perf result for any shipped route (its migration is covered by
the byte-identical Metal AIR instead).

All inside the A/A noise (A/A itself reached 0.926 to 1.113 on short kernels
while a tenant held the GPU, so a sub-3% regression cannot be excluded by timing
alone; the argument that none exists is that the access pattern and SMEM layout
are unchanged and the outputs are byte-identical). Raw logs:
`scratchpad/c4/logs/bench_AA.log`, `bench_AB1.log`, `bench_AB2.log`. Unchanged
control kernels (amax, nvfp4 amax) moved by 0.79 to 1.00 in the same runs.
Verdict: all four kernels stay on the hal version on every target; no
`comptime if` fallback was needed.

**Metal.** `--target-accelerator apple-m4-metal4` cross-compile of
`_gpu_transpose_add_into_kernel` (bf16 accumulate, fp32 overwrite) and
`_rht_transpose_tiled_kernel` passes. **Compile-verified only**: not run on a
Mac. The Mac-run request is in `requests/c6.md` (Metal wgrad path, expect
bit-identical; confirm `TransposeTile.alloc` stays threadgroup address space).
The fp8 and fp4 kernels have no Metal path (cuBLASLt).

## Open items

- sm_120 (RTX PRO 6000) is not measurable from this box: the transpose
  kernels are unchanged in algorithm, but no sm_120 A/B was run.
- verify-cpu, verify-gpu, verify-gpu-tf32 all pass on the final tree. Full
  `make test-mojo` was run by V6 on sc/c4 (42 files, 376 passed, 0 failed) and
  again on the integration tree by I1 (see commit).
- hal-v1 was not announced when this was written; the branch merged `sc/c0` at
  `aee8f1b` (everything is merged on mojo-1.3 now) (`tile_io.mojo` is identical to the earlier uncommitted copy the
  kernels were first built against).
- `layernorm.mojo` has a comment naming the deleted `matmul_bias_bwd_gpu`
  (C3's file, left).

## Edge-mask tests (V6 LOW-1, I1)

`tests/test_lowp_edge_masks.mojo` runs `_quantize_transpose_kernel_devscale`,
`_quantize_dual_kernel_devscale` and `_rht_transpose_tiled_kernel` at sizes that
are not multiples of 32 (37x53, 70x45, 33x31; RHT 48x40, 80x37, 16x33), one
block per launch (no inter-block write race: tiles run in a fixed order, and the
stray write of the last tile row corrupts an earlier tile's output), outputs
SENTINEL-filled with 4096-element guards on both sides, every element and
every guard compared exactly (fp8 bytes vs host `encode_e4m3`; RHT vs an exact
integer Sylvester oracle). Dropping the `gor < rows` half of the store masks
(lowp.mojo quantize-transpose and dual, matmul.mojo RHT) survived every earlier
test and now fails; results are in the commit message.

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.
