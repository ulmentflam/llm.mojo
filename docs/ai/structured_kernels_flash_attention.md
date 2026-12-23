# Flash attention on llmm/hal (Swarm C, C1)

2026-12-21. Owner: C1. Branch `sc/c1`. Files: `llmm/attention.mojo` (flash and
portable sections only), `tests/test_attention_flash.mojo` (new),
`bench_attn_flash.mojo` and `bench_attn_portable.mojo` (new A/B benches).

## Result in one paragraph

A new FlashAttention-2 forward and backward (head_dim 64) written on `hal.Mma`
and `hal.TileIO` is **1.4x faster end to end than the cuBLAS GEMM attention on
GB10** (bf16 and TF32 fp32; V9's paired step ratio 0.718 / 0.712, C1's own 1.5x was against a heavier tenant), and ~200x faster than the old scalar portable
kernels. The forward alone is NOT a win (the GEMM backward then has to recompute
QK^T because no P is stored), so the two ship together. The old TensorCore flash
forward and `USE_FLASH_FWD` are deleted. On Metal it runs and is correct but is
measured slower than the legacy route (see "Mac batch 2"), so it stays opt-in; sm_120 is unmeasured.

## Routing after this change

| Target | Forward | Backward | Why |
| --- | --- | --- | --- |
| NVIDIA GB10 (`sm_121*`) | hal flash (default) | hal flash (default) | measured, below |
| NVIDIA other (sm_120, ...) | cuBLAS GEMM attention | cuBLAS GEMM attention | cannot be measured from GB10 (decision 2); opt in with `-D LLMM_HAL_FLASH_FWD=1 -D LLMM_HAL_FLASH_BWD=1` |
| Metal | legacy scalar GEMM attention (or hal.gemm with `-D LLMM_HAL_ATTN_GEMM=1`) | same | hal flash passes on M4 Max but is slower end to end (Mac batch 2), so it stays opt-in with the two flags above |
| Portable GPU on NVIDIA/Apple hardware (`-D LLMM_FORCE_PORTABLE_GPU=1`) | hal flash (default) | hal flash (default) | the replaced kernels are scalar; `-D LLMM_LEGACY_PORTABLE_ATTN=1` keeps them |
| Any other GPU (AMD, ...) | legacy kernels | legacy kernels | `_FLASH_ARCH_OK` (NVIDIA or Apple accelerator) gates every `HAL_FLASH_*` flag, opt-ins included: Mma has no register accumulator there (the kernels read `acc.g`) and the kernels assume 32-wide warps; both are also comptime-asserted in `_flash_smem_bytes_ok` |
| CPU | unchanged (`attention_fwd_cpu`, vectorized row kernel) | unchanged | see "CPU" |

Escape hatches: `-D LLMM_GEMM_ATTENTION=1` restores the GEMM attention on GB10
(the A/B baseline below). Anything the flash kernels do not cover keeps its old
route at run time: head_dim != 64, fp32 with `-D LLMM_NO_TF32=1` (the strict
IEEE `verify-gpu` path), so `attention_fwd_gpu`, `attention_bwd_dq_gpu` and
`attention_bwd_dkv_gpu` stay as the fallback and are not dead.

## The kernels

One source for NVIDIA (mma.sync m16n8k16 bf16, m16n8k8 TF32) and Metal (8x8
simdgroup_matrix), through `hal.mma.Mma`, `hal.tile_io.TileIO` (cp.async on
NVIDIA, the element loader `_slow_load` elsewhere) and `shuffle_xor`.

**Forward** (`_attention_flash_fwd_hal`). A block owns BR query rows; each warp
owns 16 of them for the whole kernel. Per BC-wide KV tile:
`S = Q_w K^T` (Mma, transpose_b) -> scale/mask/online softmax **on the
accumulator registers** (row max by `shuffle_xor` across the 4 lanes that hold a
row; the row sum stays per-lane and is reduced once at the end) -> P written to a
per-warp shared tile -> `O += P V` (Mma). Causal tiles past the block's last row
are skipped, query tiles launch heaviest first. The kernel also writes `lse` and,
when asked, the per-head QK-clip maximum (`Atomic.max`, same semantics as
`_attention_softmax_causal_gpu`: post-scale logit clamped at 0).

**Backward** (`_attention_flash_bwd_dq_hal`, `_attention_flash_bwd_dkv_hal`).
FA2 formulas with P recomputed from the saved `lse`, D = rowsum(dO*O) computed
in the kernel. dQ: block owns query rows, streams KV tiles, accumulates dQ in
registers. dK/dV: block owns key rows and streams query tiles; S^T = K Q^T and
dP^T = V dO^T keep the key rows as accumulator rows, so P^T and dS^T are already
the A operands of `dV += P^T dO` and `dK += dS^T Q`. No atomics, no scratch
buffers, no cross-block reduction.

**The one fragile thing.** Softmax on registers needs the accumulator element ->
(row, column) map. `hal.mma` keeps `Acc` opaque and offers `acc_apply` (NVIDIA
and CPU only, no cross-lane ops). `_frag_slot/_frag_coff/_frag_lane/
_frag_row_reduce_*` in attention.mojo duplicate the map from `Mma.acc_apply`
(NVIDIA) and `Mma._store_apple` + `Mma._apple_rc` (Metal) and the lane groups
(NVIDIA: xor 1, 2; Apple: xor 1, 8, derived from `_apple_rc`). If hal.mma ever
changes its layout, `tests/test_attention_flash.mojo` fails. Request for hal-v2:
expose `Mma.acc_coord(idx, e, lane) -> (row, col)` and a row-reduce helper so
this shim can go.

**Tile configurations** (`_hal_flash_fwd_br/_bc`, `_hal_flash_bwd_br`). Shared
memory is static: 48 KB on NVIDIA, 32 KB on Metal; `_flash_smem_bytes_ok` asserts
it at compile time. Forward: bf16 BR=64, BC=64 (Metal BC=32); fp32 BR=32, BC=32.
Backward: tiles of 32; bf16 64 rows per block (Metal 32); fp32 32 (Metal 16).
Stage tiles are padded by 16 bytes per row except V (same finding as hal.gemm).

## Why this beats the 2026-06 "flash is a dead end" verdict

`ai_assisted_optimizations_and_benchmarks.md` measured the old kernel at 1.8-2x
slower than the GEMM forward and blamed one-thread-per-row serial softmax between
three barriers. The new kernel removes exactly that: the softmax runs on the
accumulator registers in all 32 lanes, the warp owns its rows so there is no
S -> shared -> softmax -> shared round trip, and causal tiles are skipped. In
isolation the forward is 5x faster than the GEMM forward (below). The
"materialisation is already small" argument also does not hold at B=4 T=1024: the
scores plane is 96 MB bf16 per layer (twice that with P), and the GEMM path
moves it through DRAM in every phase (QK^T write, softmax read, P write, P.V read).

## Tests

`tests/test_attention_flash.mojo`, 13 tests (11 + two backward tests fed the flash
forward's own O and lse, bf16 and fp32), run on GB10. Every device buffer is the
middle of a NaN-filled allocation with 16K-element guard bands, outputs start
all-NaN, and the harness asserts that the guards and all inputs are untouched and
that no result is NaN; this is what makes the tail-row zero-fill of
`_flash_load_tile` testable (without it, out-of-range rows were finite
neighbouring-head data times P = 0). The original 11:
fwd bf16 (ragged T=197 with 3 heads, T=37, T=128, alternate tile), fwd fp32
(T=197, T=37), bwd bf16 (T=197, T=37, alternate tile), bwd fp32 (T=197, T=37).
Reference is float64 on the host, built from the dtype-rounded inputs; checks O
and lse, the per-head max (two heads), and dQ, dK, dV (O and lse fed to the
backward come from the float64 forward rounded to the kernel dtype). T is never a
multiple of the tile except in one case, and T > BR, T > BC so the mask is
exercised off the diagonal. Tolerances: fp32 (TF32) 6e-3 and bf16 2.5e-2 of the
largest reference element.

Mutation check (the tests can fail). C1: with the causal mask removed from the
forward, the D term dropped from dS in dQ and the dK scale dropped, a build of
the same test file failed 11/11. V9 added single mutants: dK scale alone, D in
dK/dV alone, lse in log2 units, lse without log l, dK/dV causal mask: all fail;
removing the online-softmax rescale failed only 4/6 forward tests (the T=37 cases
fit one KV tile); removing the `_flash_load_tile` row mask (`valid_rows` -> `R`)
survived 11/11. After the guard bands (F1, mutants built from copies of the tree,
each run via gpu_slot): `valid_rows` -> `R` fails 12/13, forward causal mask
removed 8 fail, D dropped in dQ 7 fail, D dropped in dK/dV 7 fail, lse in log2
units 8 fail (both fwd-stats tests included), dK/dV causal mask removed 7 fail.

## Measurements (GB10, tenant resident: nvidia-smi showed a ~39 GB process at 95-96%)

The GPU was never idle. Absolute step times are inflated ~2.3x (llm.c-parity
quiet number is ~134 ms); every comparison below is paired and interleaved inside
one `gpu_slot` call, and A/A (old vs old) is reported next to it.

### End to end: trainer step time, B=4 T=1024, 14 steps, median of steps 5-14

Arms are separate binaries from the same tree: `gemm_*` = `-D
LLMM_GEMM_ATTENTION=1` (old route), `flash_*` = default (hal flash fwd + bwd),
`fwdonly_bf16` = `-D LLMM_GEMM_ATTENTION=1 -D LLMM_HAL_FLASH_FWD=1` (flash
forward, GEMM backward recomputing P).

bf16, 7 rounds, order gemm, gemm, flash, fwdonly per round (ms):

| round | gemm #1 | gemm #2 (A/A) | flash fwd+bwd | flash fwd only |
| --- | --- | --- | --- | --- |
| 1 | 298.8 | 327.5 | 176.1 | 286.3 |
| 2 | 323.0 | 327.5 | 240.0 | 260.8 |
| 3 | 281.5 | 328.2 | 158.8 | 292.7 |
| 4 | 327.6 | 326.6 | 240.2 | 282.0 |
| 5 | 329.9 | 325.9 | 220.4 | 321.3 |
| 6 | 341.1 | 335.4 | 241.5 | 282.9 |
| 7 | 330.5 | 319.8 | 211.3 | 322.9 |

Paired ratio to gemm #1, median [min, max]: A/A 0.997 [0.968, 1.166];
**flash fwd+bwd 0.668 [0.564, 0.743]**; flash fwd only 0.958 [0.807, 1.040].
Flash fwd+bwd is below 1.00 + A/A noise in every round. An earlier 5-round run
(binaries from before the head_max change) gave A/A 1.096, fwd+bwd 0.736
[0.603, 0.803], fwd only 1.082 [0.893, 1.113].

fp32 (TF32), 5 rounds, order gemm, gemm, flash:

| round | gemm #1 | gemm #2 (A/A) | flash fwd+bwd |
| --- | --- | --- | --- |
| 1 | 617.1 | 577.6 | 306.2 |
| 2 | 429.3 | 426.8 | 299.0 |
| 3 | 414.1 | 309.0 | 226.5 |
| 4 | 307.9 | 307.4 | 226.2 |
| 5 | 307.7 | 308.1 | 226.2 |

Paired ratio: A/A 0.994 [0.746, 1.001]; **flash 0.696 [0.496, 0.735]**.
Rounds 1-3 ran while the tenant was heavier (see the 617 ms outlier); rounds 4-5
are the steadiest and give 0.735.

Loss after 14 steps (same seed and data): bf16 gemm 3.796651, flash 3.797165,
fwd-only 3.799456; fp32 gemm 3.793256 / 3.793148, flash 3.793217.

Rule check (design 4.4 "C1 flash rule", decision 1):
- flash forward + GEMM backward vs GEMM forward: 0.958 median, inside the A/A
  spread, not a win -> forward-only stays off (the `fwdonly` arm exists only as
  an opt-in configuration for experiments; do not ship it alone).
- flash forward + flash backward: 0.668 (bf16), 0.696 (fp32), far below 1.00 +
  A/A -> on for GB10.

### Kernel in isolation: forward, bf16, BH=48 T=1024 hd=64 (`bench_attn_flash`, 11 rounds)

| arm | median ms | ratio to GEMM forward |
| --- | --- | --- |
| GEMM forward (`attention_fwd_gemm`, cuBLAS + softmax, no P store) | 3.995 | 1.000 |
| A/A (same again) | | 1.007 |
| hal flash BR=64 BC=64 | 0.775 | 0.194 |
| hal flash BR=64 BC=32 | 0.823 | 0.207 |
| hal flash BR=32 BC=64 | 0.777 | 0.194 |

~8 TFLOP/s effective on the causal half. BR=64/BC=64 ships. Not tuned further
(see Open items).

### Portable path (`-D LLMM_FORCE_PORTABLE_GPU=1`, `bench_attn_portable`, 5 pairs
old/hal/old/hal in one window, B=4 NH=12 T=1024 hd=64, ms per call)

| | old scalar kernels | hal flash |
| --- | --- | --- |
| bf16 forward | 167-185 | 0.33-0.81 |
| bf16 backward | 209-239 | 1.6-3.4 |
| fp32 forward | 86-97 | 0.53-1.43 |
| fp32 backward | 333-364 | 2.1-5.0 |

Raw rounds (old, hal, old, hal per round; bf16 fwd/bwd, fp32 fwd/bwd ms):
r1 old 170.8/209.3/96.9/343.0, 171.4/238.9/88.4/363.8; hal 0.76/3.32/0.59/2.29, 0.81/3.30/1.41/5.03.
r2 old 174.7/222.4/90.9/355.1, 184.9/225.9/86.6/346.5; hal 0.34/1.63/1.42/4.42, 0.76/3.36/1.40/4.44.
r3 old 169.0/229.6/93.7/338.3, 166.8/222.1/95.8/352.8; hal 0.38/2.26/0.97/3.29, 0.75/3.27/1.40/4.99.
r4 old 167.6/221.7/96.2/340.2, 178.3/231.3/85.7/354.9; hal 0.76/3.30/1.40/4.49, 0.81/3.28/0.53/2.13.
r5 old 185.2/231.6/92.6/336.9, 168.2/226.6/93.7/332.7; hal 0.77/3.30/1.43/4.49, 0.33/2.07/1.38/3.59.
The hal numbers swing 2x with the tenant; the ratio never gets near 1 (>=60x on
every row, so no A/A column was needed to call it).

## Gates (this tree, GB10, same window as a baseline run where stated)

- Binary mtimes were checked against the last source edit for every binary used
  (trainers, verify binaries, tests, benches); the A/B arms are the final code.
- `make test-mojo` equivalent (all 43 `tests/test_*.mojo` built and run on GB10,
  one file at a time): 0 failed; per-file counts equal C5's mojo-1.3 run for every
  file it covers; new files here: test_attention_flash 11 (13 after F1; final tree: 13), test_attention_gemm 13 (final tree: 15),
  test_hal_* (gemm 8, launch 5, mma 9, pipeline 4, reduce 11, tile_io 3, trace 2).
- `tests/test_attention_flash`: 13/13 (F1; 11/11 when C1 wrote this).
- verify-gpu-tf32 (fp32 default path, now flash): loss 5.2695193, steps 0.37800196
  (tol 0.02) pass; baseline built from the same tree with `-D LLMM_GEMM_ATTENTION=1`
  in the same window: 5.269666, 0.3783733.
- verify-gpu (`-D LLMM_NO_TF32=1`, still GEMM): 5.2700114, 0.37649578 pass (C5's
  mojo-1.3 run: 5.2700114, 0.37649518).
- verify-gpu-qknorm-scale (QK-norm, q_mul != 1, hence the `head_max`/q_mul paths):
  pass, loss 6.63881, steps 2.1792474 (ref 2.1817412, tol 0.01). CORRECTION (V9):
  this gate builds with `-D LLMM_NO_TF32=1`, so the fp32 attention takes the
  legacy GEMM route and it does NOT exercise flash. V9 ran the same QK-norm
  (attn_scale 0.5) case with TF32 by hand: step-0 loss and 16/16 grads pass for
  both routes; the 7-step trajectory fails for both (logit range 32), flash at
  5/7 steps (step 6 2.2968 vs reference 2.1817), GEMM at 2/7 (2.1500), each
  bit-reproducible. Flash's TF32 rounding of P and dS is further from torch in
  that regime. Not a Makefile gate.
- verify-cpu: loss 5.2700706, steps 0.37700075, pass; identical to C5's mojo-1.3 run
  (CPU attention untouched).
- Metal 4 (`--target-accelerator apple-m4-metal4`): `train_gpt2.mojo` with the
  defaults (legacy Metal route) and with `-D LLMM_HAL_FLASH_FWD=1 -D
  LLMM_HAL_FLASH_BWD=1`, and `tests/test_attention_flash.mojo`, all build. The
  fp32 tiles fit 32 KB (asserted at compile time). **Not run on a Mac.**

## Mac batch 2 (M4 Max, GPU family 9, Metal 4, commit 875fa7c)

`test_attention_flash` and the rest of `make test-mojo` pass on the Mac (46 files, 0 failed,
378 passed), so the Apple lane map and `simd_shuffle_xor` groups are correct. A/B against
the current default-Metal route (legacy scalar GEMM attention), 6 interleaved rounds in
rotated order; ratio = hal flash / current route, so >1 means hal is slower:

| Kernel | ratio | note |
| --- | --- | --- |
| fwd bf16 | 0.674 | hal faster |
| bwd bf16 | 1.823 | |
| fwd fp32 | 1.472 | |
| bwd fp32 | 4.544 | |

A/A spread is +-0.6%. The forward bf16 win does not carry: as on GB10 the forward alone
is not the product, and the backward is slower. Train step, B=4 T=1024 fp32:
flash/GEMM 2.086 [2.058, 2.097] against A/A 1.001 [0.992, 1.005], so flash makes the
step about 2.1x slower on the M4 Max. Loss trajectories match (max diff 5e-6 against an
A/A of 4e-6), so it is correct, just slow.

Decision (coordinator, no-regression rule): Metal keeps the legacy route; hal flash stays
opt-in with `-D LLMM_HAL_FLASH_FWD=1 -D LLMM_HAL_FLASH_BWD=1`. No routing code changed.
Untested: bf16 train step, family 10 (M5) hardware.

## Pre-existing Metal 4 build failure (fixed)

`train_gpt2.mojo` did not build for apple-m4-metal4: "Int and UInt do not conform
to DevicePassable" at the cached `enqueue_function` launches of the portable
forward and the dQ/dKV backward (`num_tiles`, `query_tiles`, `kv_tiles` were bare
`Int`). Cast to `Int64` to match the kernel signatures (the non-cached branches
already did). No other site in the flash/portable sections failed.

## Dead code deleted (proofs)

- `_attention_bwd_recompute_p_gpu`: C5's scan, and `grep -rn` over `*.mojo *.py
  *.sh Makefile` finds no reference outside its own definition; every config
  (default, bf16, fp8, fp4, ws16, Metal 4) builds without it.
- `_attention_flash_fwd_gpu`, `_flash_sh`, `USE_FLASH_FWD`: the only caller was the
  `comptime if USE_FLASH_FWD and dtype == bfloat16` block in `attention_fwd_gemm`
  (flag hard-coded False; no `-D` ever set it, grep over Makefile, scripts, tests).
  Replaced by the hal route; the build matrix (default, bf16, fp8, fp4, ws16,
  Metal 4) compiles. Only prose mentions remain in older docs/ai files.
- Not deleted: `attention_fwd_gpu`, `attention_bwd_dq_gpu`, `attention_bwd_dkv_gpu`
  and their helpers: still the fallback for head_dim != 64 and for fp32 without
  TF32 on every GPU target that takes the portable branch.

## CPU

Left alone on purpose. The CPU path is a vectorized one-row-at-a-time online
softmax; `Mma`'s CPU backend is a scalar 16x16 tile loop with a dense accumulator
and would be slower, which decision 1 forbids. The shared logic already lives in
`OnlineSoftmaxState`.

## R2 guard and request list

`_assert_ctx_matches_target[target](ctx)` is the first statement of
`attention_fwd` (both overloads) and `attention_bwd` (both overloads) with C2's
import line. One small edit in a C2 section: `attention_bwd_gemm` ignores the
stored P (`use_stored = False`) when `HAL_FLASH_FWD` is on for hd=64 (the forward
stores none). Request to the coordinator: Mac probe entry for
`test_attention_flash`. The `acts.att_probs` skip was done by F1 (next section).

## V9 verification and F1 follow-ups

Verifier V9 (sc/c1 @ bca9f88) reviewed the kernels and the routing and found the
math and barriers correct (verdict: merge with follow-ups; flash should be the
GB10 default). Its numbers, which supersede the C1 A/B above:

- Step time, 7 interleaved rounds in one gpu_slot call, order alternated, B=4
  T=1024, GPU tenant ~10 GB at 65-93%: flash/GEMM **0.718x bf16** [0.69, 0.75]
  (A/A GEMM 1.0015, A/A flash 1.0042) and **0.712x fp32** [0.68, 0.73] (A/A
  1.0038). C1's 0.668 / 0.696 were measured against a heavier tenant.
- 74-step val loss: bf16 flash 3.50413 (bit-identical in 3/3 runs, 14/14 at step
  20) vs GEMM 3.50519-3.50561; flash is deterministic. The shift is visible at
  step 1 (forward only): GEMM rounds the score plane to bf16 before softmax,
  flash keeps S/P statistics in fp32, so flash's step-1 loss (4.285117) is 2.1e-3
  from fp32's 4.2873 and GEMM's (4.279026) is 8.2e-3 away. fp32: flash
  3.50257-3.50286 vs GEMM 3.50225-3.50268 (both nondeterministic from step 2-4,
  outside attention): within noise.
- Routing probe per build config: default sm_121a flash fwd and bwd; `-D
  LLMM_GEMM_ATTENTION=1` and sm_120a GEMM; NO_TF32 fp32 GEMM; FORCE_PORTABLE flash.
  nsys of the default bf16 and fp32 trainers shows 3 flash kernels x 24 layers
  and no softmax / attention_bwd kernels.

F1 changes after V9:

- `data/.fineweb10B` and `data/.hellaswag` symlinks committed by mistake were removed.
- Test guard bands and forward-produced-lse backward tests (Tests section).
- Flash restricted to NVIDIA and Apple (`_FLASH_ARCH_OK`); the forward kernel now
  asserts its SMEM like the backward kernels; the "light tiles first" comment fixed
  (kv tile 0 is the heaviest and is dispatched first).
- `acts.att_probs` is no longer allocated on the flash route. One shared set of
  predicates in attention.mojo (`hal_flash_fwd_route`, `hal_flash_bwd_route`,
  `hal_flash_skips_att_probs`) is used by both dispatch sites, by
  `attention_bwd_gemm`'s `use_stored`, and by `allocate_activations`, so the
  allocation cannot drift from the dispatch (compile-time flags, dtype/TF32,
  runtime head_dim == 64, GPU target, forward AND backward on flash). Forward-only
  opt-in, `-D LLMM_GEMM_ATTENTION=1`, NO_TF32 fp32 and head_dim != 64 keep it.
  GB10, 74 steps, nvidia-smi per-pid peak: bf16 7907 -> 6755 MiB (-1152) with val
  3.5041301 identical; fp32 12369 -> 10065 MiB (-2304), val 3.5026329 vs
  3.5030575 / 3.503009 before (fp32 run-to-run noise). The kept-allocation builds
  still run (bf16 GEMM 8591 MiB val 3.5060065; fp32 GEMM 13529 MiB; NO_TF32 13531
  MiB; bf16 forward-only flash 10292 MiB val 3.5106418, the pre-existing
  forward-only route).

### Wanted hal-v2 accessors

attention.mojo still imports two privates because hal on mojo-1.3 has no public
equivalent: `hal.gemm._slow_load` (zero-filling element loader for the non-NVIDIA
path of `_flash_load_tile`) and `Mma._apple_rc` (the lane's (row, column) in the
Apple 8x8 accumulator, used by `_frag_lane`). Ask for public `TileIO.load_masked`
for non-cp.async targets and `Mma.acc_lane_rc()` (plus the row-sharing lane
group) in hal-v2; until then a layout change in either breaks flash silently on
Metal, which only the Mac probe can detect.

## Open items and risks

- fp8 (open item for the fp8 owner): with the flash route in an fp8 trainer the
  74-step val loss is 3.5195887 (flash) vs 3.5360622 (GEMM attention, equal to the
  mojo-1.3 base), both deterministic: -1.65e-2, about 8x the bf16 shift and in the
  favourable direction, but unexplained (val@60 is close, 3.53588 vs 3.53489; the
  gap opens in the last 14 steps). `verify-fp8-grads` (a pre-existing FAIL) changes
  its table under flash: cos min .7545 med .9871, relL2 med .1648 max .9667, 10
  below floor, 4 depth violations, vs GEMM's .7550 / .9784 / .2451 / .6611, 5 below
  floor, 4 violations (GEMM reproduces mojo-1.3's table exactly). fp8-static: 5
  below floor (relL2 med .1791 max 1.0048) vs 2 (med .1625 max .5119). fp4: 3.525595
  flash vs 3.5234268. Needs an owner to decide whether the fp8 calibration or
  quantization interacts with attention's fp32 statistics.
- QK-norm with a fixed attention scale and TF32 (see the correction in Gates).

- sm_120 (RTX PRO 6000) is unmeasured: flash is OFF there. `bench_attn_flash`
  and a trainer A/B on that box would decide. Expect a smaller win (more memory
  bandwidth); the kernels use only mma.sync and cp.async.
- Metal: ran in Mac batch 2 (correct, loss trajectories match) but slower, see that
  section. The Apple path depends on the `_apple_rc` lane map and on
  `simd_shuffle_xor` lane groups (xor 1 and 8); `test_attention_flash` passes on the
  Mac, so those hold. The Metal route stays on the legacy kernels for speed.
- head_dim 128 (MAX_HEAD_DIM) and other values fall back to the old kernels. The
  kernels are templated on HD; 128 needs a smem budget pass (K/V tiles of 32).
- Forward throughput is ~8 TFLOP/s. Untested levers: double-buffered K/V
  (cp.async stages, hal Pipeline), `ldmatrix`/swizzled fragment loads once hal-v2
  has them, BR=128. The end-to-end win does not depend on them.
- The old "stored P" optimisation (GEMM path, ~3.5% on Metal) is moot on the
  flash route; with it the GEMM route is what `-D LLMM_GEMM_ATTENTION=1` keeps.
- Benchmarks ran with a resident tenant at 95-96% utilisation: numbers are
  paired ratios, not absolute step times. Re-run on a quiet GPU before quoting
  absolute speedups.

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.

Mac batch 2 section written with AI assistance (Claude Code, Sonnet 5.5 agent Z2), directed by Evan Owen; numbers are the Mac agent's batch 2 report (M4 Max, family 9, Metal 4, commit 875fa7c), not re-run on the dev box.
