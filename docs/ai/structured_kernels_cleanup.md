# Swarm C cleanup: dead code, deprecation sweep, GPU trace hook, ctx/target guard (C5)

Scope: the parts of Swarm C that do not move a kernel onto `llmm/hal`. Design
reference: [`structured_kernels_hal_design.md`](structured_kernels_hal_design.md)
sections 1, 2.8, 4. Everything here is behaviour-preserving on every target.

## 1. Dead code

Method: `scratchpad/c5/deadscan2.py` tokenises every `.mojo/.py/.sh/Makefile` outside
`docs/`, `third_party/`, `.pixi` (comments stripped) and counts references to each
`def` in `llmm/*.mojo` outside its own def line, iterating so that references inside
an already-dead body do not count. Zero references means no build config can reach
the function (every config compiles the same source and even a `comptime if`
branch must name its callee), which is a stronger proof than reasoning per config.
Struct `execute` methods (registered MAX custom ops, called from Python by name) and
implicit trait methods (`write_to`) are excluded by hand.

Deleted by C5 (sc/c5 `ea4f404`):

| Removed | Proof |
| --- | --- |
| `ZeroContext.get_rank_sigs_any`, `ShardedParameter.load_to_gpu`, `.offload_to_cpu` (zero.mojo) | 0 references (only CHANGELOG/docs prose) |
| `TraceProfiler.from_env` (profiler.mojo) | 0 references; profile_gpt2 constructs `TraceProfiler(getenv(...))` |
| `rotary_pairs` (rotary.mojo) | 0 references |
| `layout_copy[..., streaming]` and its non-temporal load/store branch (head_layout.mojo), `MERGE_GPU_STREAMING`, `merge_gpu[..., streaming]` (merge.mojo) | the only setter was `MERGE_GPU_STREAMING = False`; comptime-dead in every config, no codegen change |

Kept on purpose: `rotary_qk_rows` (no production caller, but it is the reference the
fused-vs-composed tests compare to); the `LLMM_DEBUG_*` / `LLMM_FP8_*MUTEX` / `LLMM_Z3_*`
`is_defined` toggles (documented debug knobs, not dead).

Requested from owners (each with its proof in `handoffs/C5_DEADCODE.md`): C1 `_attention_bwd_recompute_p_gpu`;
C2 the dead batched-GEMM chain and transpose kernels in attention.mojo (~390 lines) and the
`USE_LT_ATTN = False` branch; C3 `_ln_fused_residual_warp_gpu`, `layernorm_dgamma_dbeta_gpu` +
its kernel (~250 lines); C4 `_matmul_bias_act_gpu`, `_matmul_bias_bwd_gpu` + wrapper, `precision_spec`.
See the owners' own `structured_kernels_*` docs for what they actually removed.

## 2. Deprecation sweep (files no C agent owns)

Driven by the compiler's warnings (`mojo build` of `train_gpt2.mojo` and all 43
`tests/test_*.mojo` + tools), not grep. No file in this tree uses bare positional
`p[i]` any more (design 1.6 was right: the sweep was small); the remaining deprecation
classes were `ImmutAnyOrigin`, `DeviceContext.get_attribute/name`, `.ptr` (`__getattr_param__`) and `AddressSpace.SHARED`.

| File | Warnings before -> after |
| --- | --- |
| train_gpt2.mojo | 23 -> 0 (21 `ImmutAnyOrigin`, `ctx.get_attribute`, `ctx.name()`) |
| llmm/zero.mojo | 8 -> 0 |
| bench_gemm.mojo | 7 -> 0 (`.ptr` -> `unsafe_ptr()`, `SHARED` -> `shared`) |
| bench_gemm_vocab_tiles.mojo, test_gpt2.mojo, dump_grads_gpt2.mojo, calibrate_fp8_scales.mojo, tests/_rng_sr_gpu_kernels.mojo | 2, 2, 1, 1, 1 -> 0 |

Left (not mine, filed to the coordinator): llmm/memory.mojo, tests/_gpu_test_common.mojo, matmul.mojo `StringSlice`/`OpaquePointer`.
The `AnyOrigin`-capture warnings in split/merge/head_layout kernels are lifetime warnings, not deprecations, and need typed origins
through `MutKernelPtr`; out of scope.

## 3. GPU per-kernel trace hook

`llmm/profiler.mojo` now has `GpuKernelTrace` (host owner of the per-block slots),
`gpu_trace_begin/end` (kernel side, thread 0 of each block) on top of `hal.trace`'s
`KernelTrace` / `trace_event`. Host side emits one Perfetto "X" event per block
(`pid=1`, `tid=block`) into the existing `TraceProfiler`. `globaltimer` and the host perf
counter are different clocks, so the GPU lane has its own origin: `TraceProfiler.complete(gpu_clock=True)`
rebases to the first GPU event (`gpu_t0_ns`), separate from the host `t0_ns`. (The first version passed raw
`globaltimer` values through the host origin, which underflowed UInt64 when host events were present; V4 M1,
fixed in I2 and covered by a mixed host+GPU check in the test.) The `process_name` metadata is emitted once.

Off by default (`-D LLMM_TRACE_GPU=1` turns it on). Proof that the ABI/PTX is unchanged when off
(sm_121, `probe_c5/trace_ptx.mojo`, `--target-accelerator sm_121 --emit asm`): the kernel
`k_traced[NullTrace, False]` and the same kernel without the argument produce PTX that is
byte-identical after name normalisation (3 `.param`s, 0 `globaltimer`); with the define,
`globaltimer` appears twice. `tests/test_gpu_kernel_trace.mojo` passes on GB10 in both modes
(off: result exact, 0 events; on: one event per block). NVIDIA only: on Metal `device_time_ns()` is 0 and
`emit` skips unstamped blocks.

## 4. R2 ctx/target compile guard extension

`_assert_ctx_matches_target[target](ctx)` now guards every public matmul entry point that has both
(`matmul_fwd_lowp/fp4`, `matmul_bias_bwd`, `matmul_bwd`, `matmul_lm_head_fwd/bwd_tile`, d_input/d_weight/bwd for lowp and fp4),
not only fwd/d_input/d_weight, plus (I2, V4 L2) the three direct vendor GEMMs `lowp_gemm_devscale`,
`lowp_gemm_fp4` and `bf16_control_gemm`. Compile-fail probe (`target="gpu"` + `DeviceContext[CPU_CTX_TARGET]`):
`bf16_control_gemm` now fails with the guard message and built silently before; for `lowp_gemm_devscale` / `lowp_gemm_fp4`
the same pairing is rejected before and after, but by the downstream `compile_function` constraint (the L1 masking), so the
guard there is defence in depth, not a new rejection. The original d_input/d_weight guard had demoted their docstrings to dead string literals;
the guard now sits below the docstring. Attention (Metal GEMM call sites) is requested from C1/C2.

### 4b. TestSuite exit status (V6 INFO-4, checked in I2)

V6 saw a failing TestSuite binary exit 0. It does not reproduce on this toolchain (Mojo 1.3.0): a one-test file whose
test fails (`TestSuite.discover_tests[__functions_in_module()]().run()` in `main() raises`) exits rc=1, directly, through a
pipe (PIPESTATUS), through `gpu_slot.sh` and through `scripts/test_log.py`. The stdlib `TestSuite.run()` raises an
`Error(report)` when `report.failures > 0`, and an uncaught raise from `main` is a non-zero exit. All 48 test files
use this form; the 6 with a cleanup step wrap it as `try: ...run() except e: cleanup; raise e^`, which keeps the
non-zero exit. So no change to `tests/_gpu_test_common.mojo` and nothing to rewrite. If an rc=0 is seen again, look for a
masking `| tee`/`|| true` in the calling script, or a main that catches the error (the only way `.run()` returns).
`make test-mojo` gates on the rc and on the parsed summary.

## 5. Gates

- `make lint` passes on every commit. All six `train_gpt2` configs (default, `LLMM_BF16`, fp8, fp4, `WORLD_SIZE=16`) build; all
  test/tool entrypoints build (the count grew with the hal merge; `make check` is the authority).
- `make verify-cpu`, `make verify-gpu`, `make verify-gpu-tf32`: pass. `make test-mojo`: 35 files, 336 passed, 1 skipped, 0 failed
  at C5's original run (equal to the mojo-1.3 baseline then). Stale after the hal merge (V4 L3): on I2's tree (sc/i2, mojo-1.3 @ 8b41684 plus I2) it is
  45 files, 405 passed, 1 skipped, 0 failed. On the final integration tree (Z1, sc/z1): 46 files, 416 passed, 1 skipped, 0 failed.
- Perf neutrality (bf16, B=4 T=1024, 14 steps, steps 4-14 medians, old = mojo-1.3 `g1-perf` binary, new = sc/c5, 5 interleaved
  pairs in one gpu_slot window, GPU shared with a ~39 GB stratum tenant at 96% util): old 320.8 326.6 300.0 325.0 324.9 ms,
  new 300.3 323.9 315.2 295.4 328.7 ms; paired new/old 0.936 0.992 1.050 0.909 1.012, median 0.992. A/A (old vs old,
  adjacent runs) swings 0.92-1.08, so the window is noisy to about +-5%; the bar (median <= 1.00 + A/A) holds. The final step-14 loss is identical
  (3.796651 both), and the two binaries are the same size, as expected for deletions of comptime-dead code.
- Metal: `--target-accelerator apple-m4-metal4` failed on the unmodified mojo-1.3 code (attention.mojo `enqueue_function`
  passed bare `Int`); C1 fixed it (Int64 casts) and `train_gpt2.mojo` cross-compiles again on the final integration tree (Z1,
  rc=0, 0 errors). Compile-verified only; never run on a Mac.

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.
