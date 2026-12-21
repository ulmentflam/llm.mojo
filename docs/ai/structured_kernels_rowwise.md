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
performance change by construction. Only softmax fwd (-5 lines) and
fused_classifier (-5 lines) PTX differ (scheduling of the tail fold into the
shared `OnlineSoftmax`, and `ex2.approx` in phase 1 instead of the accurate
`exp`). Interleaved A/B (old, new, old per round; `new/old` median vs `A/A`
= old2/old median):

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

(6 rounds; LN 8 rounds.) The fp32 rows and muon have A/A scatter of 5-10 %
from the tenant, larger than any new/old gap. muon's PTX is the same
instruction sequence (block sum, lane 0 atomic add); the +3 % is inside its
own A/A (0.966..1.093) and is not a regression we can resolve here. Where a
new/old above 1.00 + A/A appears (softmax_fwd bf16 +0.7 % over A/A, LN bwd
bf16) the PTX is identical (LN bwd) or the kernel is bandwidth-bound with
fewer instructions (softmax fwd). No NVIDIA fallback was added.

Numerics: softmax and fused_classifier fp32 outputs are not bit-identical to
mojo-1.3 (hash DIFF) because phase 1 now uses hal's `fast_exp` on NVIDIA
(about 1 ULP), as the fused_classifier second pass already did. bf16 outputs
hash identically. The softmax_bwd/crossentropy fp32 hash DIFFs in the A/B are
downstream of the changed softmax probs (the bench feeds them on), not of
changed kernels (their PTX is identical).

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
