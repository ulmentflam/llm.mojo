# Row-wise, optimizer and norm kernels on `llmm/hal` (Swarm C, C3)

Scope: `layernorm`, `encoder`, `softmax`, `crossentropy`, `fused_classifier`,
`global_norm`, `adamw`, `muon` (kernels only). Decision 1 of Swarm C applies: a
hal kernel that is slower than what it replaces on GB10 would keep the old
kernel behind `comptime if`. None needed it (below).

## What moved onto hal

| Kernel | hal pieces now used | Left as is, and why |
|---|---|---|
| softmax fwd/bwd | `OnlineSoftmax` + `BlockReducer` (fwd phase 1+2), `BlockReducer` (bwd dot), `grid_rows`/`DeviceInfo` | CPU path (already SIMD `vectorize`, not the GPU recipe) |
| fused_classifier | same phase helper, `fast_exp` (replaces the local `_fast_exp2`/`_classifier_exp`, `HAS_CUBLAS` split; hal picks by compile target), chunked pass1 on `OnlineSoftmax[1]`, `grid_rows` | `_chunk_merge` (host-side merge of two finished tiles) |
| layernorm | `BlockReducer` at all 16 `block.sum` sites, `grid_rows` (OVERPROV 32; 3 for the fused bwd, `blocks_cap` from `DeviceInfo.num_sm`), `is_aligned` | LN dparams (see below) |
| global_norm | `BlockReducer` in the partial kernel, `PartialsReduce.finalize_kernel` (cols=1) as `global_norm_aggregate_gpu`, `grid_elems`, `is_aligned` | partial write is `+=` (accumulates across calls, reset flag zeroes), so it does not use `write_partial` |
| muon | `atomic_add_per_block[BlockReducer[BLOCK]]` | host Newton-Schulz orchestration untouched |
| adamw, crossentropy, encoder | `grid_elems`, `is_aligned` (no reductions in these) | |

Determinism: global_norm and the LN fused-backward partials stay deterministic
(fixed strides plus one block reduction). Muon's norm and the LN atomic dparam
path stay atomic, now visible at the call site as `atomic_add_per_block` /
explicit `Atomic`.

### Deviation from the design: LN fused-backward finalize

`_ln_bwd_fused_finalize_gpu` is not replaced by `PartialsReduce.finalize_kernel`:
it folds two scratch planes at once, ACCUMULATES into d_gamma/d_beta (grad
accumulation across micro-steps), and reads a channel-major `[col, blocks_cap]`
layout that is fully coalesced; hal's finalize overwrites and reads
`[n_blocks, cols]`. Using it would change both semantics and memory pattern.
It now uses `BlockReducer`; PTX is byte-identical to before.

## Dead code deleted (decision 4)

`_ln_fused_residual_warp_gpu`, `layernorm_dgamma_dbeta_gpu` and the kernel only
it wrapped, `_layernorm_dgamma_dbeta_gpu` (C5's list). Proof: grep of every
`.mojo/.py/.sh/Makefile` finds no reference except comments (one comment fixed);
the bench, every owned test and `make verify-*` builds compile without them.

## Performance (GB10, shared with a tenant at ~95% util: noisy)

Primary evidence is PTX: every kernel's PTX (`mojo build --emit asm
bench_rowwise.mojo`, old tree vs new, `.loc`/comments stripped) is identical
for LN fwd/fused-fwd/bwd/fused-bwd/finalize/dparam, encoder, adamw,
crossentropy and softmax bwd, so ptxas produces the same SASS and there is no
performance change by construction. Differing PTX: softmax fwd and
fused_classifier (phase 1 now runs through the shared `OnlineSoftmax`), and
two kernels whose SASS differs in address setup only: `muon_momentum_gpu`
(216 -> 224 / 224 -> 232 instructions: address arithmetic moved to the uniform
datapath, a few more NOPs; same loads, same FFMA/FMUL, same single atomic per
block) and `global_norm_aggregate` (same instruction count, index arithmetic
only, same summation order).

F2 (V5 verifier, fixed): hal `fast_exp` first emitted `ex2.approx.f32`, but
std `exp` on NVIDIA already lowers to `ex2.approx.ftz.f32`. The non-ftz form
costs a denormal fix-up (1 FSETP + 2 FMUL per exp, +72..112 SASS instructions
over the four phase-1 kernels) and measured softmax_fwd bf16 about 0.5 %
slower (pooled median 1.0050, 95 % CI [1.0002, 1.0125]). `fast_exp` now emits
`ex2.approx.ftz.f32` (llmm/hal/reduce.mojo); results differ only for
exp(x) < 2^-126, which never changes a row sum >= 1, and the trainer output is
bit-identical to the non-ftz version. See "F2 re-measurement" below.

Interleaved A/B before the ftz fix (old, new, old per round; `new/old` median
vs `A/A` = old2/old median; tenant at ~95 % util, noisy):

| case | old us | new us | new/old | A/A |
|---|---|---|---|---|
| softmax_fwd bf16 | 1659.6 | 1668.3 | 1.0094 | 1.0026 |
| softmax_fwd fp32 | 3276.7 | 3128.2 | 0.9958 | 0.9820 |
| softmax_bwd bf16 / fp32 | 2433.0 / 4951.3 | 2469.5 / 5016.6 | 1.0004 / 1.0018 | 1.0003 / 0.9901 |
| fused_classifier bf16 | 1145.3 | 1075.8 | 0.9920 | 0.9879 |
| fused_classifier fp32 | 2101.6 | 1952.7 | 1.0494 | 1.0506 |
| crossentropy fwd/bwd | ~13.1-13.4 | same | 0.99-1.03 | 0.98-1.01 (host-launch bound) |
| layernorm_fwd bf16 | 82.8 | 83.2 | 1.0040 | 1.0009 |
| layernorm_bwd bf16 | 126.2 | 127.0 | 1.0128 | 0.9880 |
| layernorm_fused_residual_bwd bf16 / fp32 | 381.2 / 903.6 | 375.6 / 886.9 | 0.984 / 0.983 | 0.993 / 1.001 |
| global_norm bf16 / fp32 | 2194 / 4459 | 2098 / 4357 | 1.002 / 0.981 | 1.022 / 1.007 |
| muon_momentum bf16 / fp32 | 4693 / 4822 | 4861 / 4867 | 1.033 / 1.033 | 0.966 / 1.093 |

(6 rounds; LN 8 rounds.) V5's longer runs (15 rounds): muon_momentum 1.0027
(bf16) / 1.0066 (fp32) vs A/A 1.0090 / 1.0050, global_norm 0.977 vs A/A 0.976:
not slower. These early muon numbers are inside their own A/A; the earlier
sentence that muon's PTX is "the same instruction sequence" was imprecise (see
above: address setup only).

### F2 re-measurement (after the ftz fix, merged mojo-1.3 as baseline)

SASS (ptxas -arch=sm_121a -O3, `bench_rowwise.mojo`): softmax_fwd fp32/bf16
584 / 616 instructions (mojo-1.3: 592 / 624), fused_classifier fp32/bf16
808 / 848; every `ex2` in the PTX is `ex2.approx.ftz.f32`, none non-ftz.
`test_hal_reduce` (including the GPU fast_exp test, which still differs from
host `exp`) passes; `fast_exp` is not used by the flash attention kernels.
bf16 trainer, 74 steps, same window: val 3.5029523 before and after the ftz
change, every step loss/val identical (flash attention is the default on GB10
on this base, so the absolute value differs from V5's pre-flash 3.502808).

Interleaved A/B, 22 rounds (old = mojo-1.3 kernels, new = this branch, bench
`bench_rowwise 4096 2048 vocab`; each round old, new, old2 inside ONE gpu_slot
call; per-run value = median of 5 blocks; paired ratios, median over rounds,
bootstrap 95 % CI). The GPU was shared with the stratum tenant (about 93 %
util) and other agents' jobs for the whole window, so the CIs are wide:

| case | old us | new us | new/old median [95 % CI] | A/A median [CI] |
|---|---|---|---|---|
| softmax_fwd bf16 | 6625.2 | 6653.6 | 0.9989 [0.9735, 1.0312] | 1.0096 [0.8694, 1.0750] |
| softmax_fwd fp32 | 13238.0 | 13132.8 | 0.9891 [0.9531, 1.0092] | 1.0020 [0.9902, 1.0169] |
| fused_classifier bf16 | 4637.2 | 4618.4 | 0.9721 [0.8259, 1.0222] | 0.9845 [0.8997, 1.0204] |
| fused_classifier fp32 | 9332.0 | 9389.2 | 1.0112 [0.9328, 1.0239] | 1.0165 [0.9963, 1.0408] |
| softmax_bwd bf16 (identical SASS) | 10957.2 | 10816.4 | 0.9844 [0.9495, 0.9981] | 1.0001 |

The old/new us columns were corrected by x4 after a timer-divisor bug (the bench divided by 200 launches while these kernels ran 50); the ratio columns and CIs are unchanged, since both arms used the same divisor.

Every new/old median is at or below its A/A median plus noise, so by decision
1 the hal route is not slower and no NVIDIA fallback to the old phase-1 kernel
was added. The medians cannot resolve a 0.5 % effect under this contention
(V5's 30-round softmax_fwd bf16 CI before the fix was [1.0002, 1.0125]); the
instruction-level evidence (8 fewer SASS instructions than mojo-1.3) is what
supports "not slower". Raw per-round data:
scratchpad f3/ab_raw.jsonl.

## Numerics

softmax and fused_classifier outputs are no longer bit-identical to mojo-1.3
on fp32 GPU (hash DIFF) and the bf16/fp8/fp4 trainer trajectories fork from
mojo-1.3 early. The cause is summation order, NOT approximate exp: std `exp`
was already `ex2.approx.ftz` on NVIDIA, and an X2 isolation build with std
`exp` inside `OnlineSoftmax` is bit-identical to this branch over all 74
trainer steps. `OnlineSoftmax` folds the ragged tail into stream 0 via
`update_scalar`, where mojo-1.3 kept a separate tail accumulator
(m_tail, s_tail) merged after the SIMD lanes, which changes the rounding order
of the row sum. An X1 build with the old phase 1 restored is bit-identical to
mojo-1.3 through step 42.

- Accuracy against fp64 is unchanged (V5, GPT-2 124M logits, 4096 rows at 8
  scales): softmax max abs 5.297e-07, max rel 1.470e-06, fused_classifier loss
  max abs 6.041e-05, for old and new alike. 512 real rows and 4096
  adversarial rows (tail max, all-equal, N(0,30), +1e4 offset, peaked,
  tail-only mass) are bit-identical old vs new; 1 of 4096 scaled rows differs
  on fp32 GPU (max 2 ULP).
- New trajectories are deterministic run to run but not bit-identical to
  mojo-1.3 (74 steps, val@74; "first diff" = first step whose loss differs):

  | config | mojo-1.3 | this branch | first diff |
  |---|---|---|---|
  | bf16 | 3.5068514, 3.5049071 (self-fork at 43) | 3.502808 x2 (bit-identical) | 10 |
  | fp8 | 3.5360622 x2 | 3.5204735 x2 | 8 |
  | fp4 | 3.5234268 | 3.5208604 | 7 |
  | fp32 | 3.5033252, 3.5021486 | 3.502703, 3.5029428 | 2 (fp32 is nondeterministic anyway) |

- Restoring a separate tail stream in `softmax_phase_1_and_2_gpu` (X1) would
  restore bit-reproducibility against mojo-1.3. It is not done: it is not
  free (OnlineSoftmax would need its own tail state), and the new numerics are
  as accurate and land lower in bf16/fp8/fp4.

The softmax_bwd/crossentropy fp32 hash DIFFs in the A/B are downstream of the
changed softmax probs (the bench feeds them on), not of changed kernels.

## Commit subjects

The subjects of f111648, c2c2e4b and fe02940 say "WIP: perf A/B pending".
They cannot be rewritten; the numbers in this document supersede them.

## Gates

`make verify-gpu`: loss step 10 0.37649485 (mojo-1.3, same window) vs 0.3764949
(this branch); `verify-gpu-tf32`: 0.3783417 vs 0.37828162; all pass. See the
final report for `verify-cpu` and the owned tests.

## Metal

Cross-compiled with `--target-accelerator apple-m4-metal4 --emit asm` for
`bench_rowwise.mojo` (all seven row-wise families) and `bench_norm_muon.mojo`
(global_norm, muon momentum): rc=0. COMPILE-VERIFIED ONLY. The Mac run of
`pc_reduce` (BlockReducer) passed on an M4 Max per the coordinator; no C3
kernel has run on Metal. `fast_exp` falls back to the accurate `exp` there.

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.
