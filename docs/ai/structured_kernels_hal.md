# `llmm/hal/`: the shared kernel layer (Swarm C, C0)

**hal (hardware abstraction layer)** is `llmm/hal/`: kernel building blocks
(tile copies, warp MMA, pipelines, reductions, launch geometry, tracing) written
once in Mojo for NVIDIA, Apple Metal 4 and the CPU, so recipes such as flash
attention are written against them instead of per-vendor copies. Each module's
header in `llmm/hal/` explains why that abstraction exists.

What was built, how each backend implements it, what was measured, and the
Mojo 1.3 facts that changed the design. The plan is
[structured_kernels_hal_design.md](structured_kernels_hal_design.md); this file
records where the code departs from it and why. Toolchain: Mojo 1.3.0 / MAX
26.8, GB10 (sm_121) as the run target, `sm_120a` and `apple-m4-metal4` as
cross-compile targets.

## Verification status

| Target | Status |
| --- | --- |
| NVIDIA sm_121 (GB10) | Run-verified: `tests/test_hal_{mma,pipeline,reduce,tile_io,gemm,launch,trace}.mojo` all pass (final tree: mma 9, pipeline 4, reduce 11, tile_io 3, gemm 13, launch 5, trace 2). |
| NVIDIA sm_120a | Compile-verified (PTX emitted for every hal kernel). |
| Apple Metal 4 | Probes run once on an M4 Max (see "First Mac run"): release/acquire pipeline, reduce and tile I/O pass; the 16x16 MMA failed and was replaced by 8x8 (hal-v1.1); Mac batch 2 ran the hal tests and probes and all pass (see "Mac batch 2"). |
| CPU | Run-verified for Mma, gemm_tile, reduce, tile copy, launch. |

The Metal gate is `apple-m4-metal4`, not `metal:4`: `metal:N` is the Apple GPU
generation, and none of `metal:3..6` selects a Metal 4 deployment target, so
release/acquire atomics are rejected there (found by C6, confirmed here).

## Modules

| File | Provides |
| --- | --- |
| `target.mojo` | `Device` (`Nvidia` / `Apple` / `Cpu`) chosen by the compilation target, with `WARP`, `MAX_SMEM_BYTES`, `HAS_ASYNC_COPY`, `HAS_MBARRIER`, `HAS_RELEASE_ACQUIRE`. |
| `tile_io.mojo` | `TileIO.load/commit/wait_all/store` (wraps `layout.tile_io`), `TransposeTile` (32x33 padded SMEM tile), `cpu_copy_tile`. |
| `mma.mojo` | `Mma[in, out, NUM_M, NUM_N, transpose_b]`: `zero`, `mma`, `mma_bounded`, `store`, `store_bounded`, `store_apply[f]`, `acc_apply[f]` (NVIDIA/CPU). Warp tile `16*NUM_M x 16*NUM_N`. |
| `pipeline.mojo` | `MbarPipeline` (NVIDIA), `CounterPipeline` + `SmemCounterBackend` (portable, release/acquire), `make_mbar_pipeline`, `make_counter_pipeline`, `USE_MBAR`, `DEFAULT_STAGES`. |
| `reduce.mojo` | `Reducer` trait with `BlockReducer`, `WarpReducer`, `LaneGroupReducer`, `CpuReducer`; `OnlineSoftmax`; `PartialsReduce` (deterministic two-launch); `atomic_add_per_block`; `fast_exp`. |
| `launch.mojo` | `DeviceInfo`, `grid_rows`, `grid_elems`, `is_aligned`. |
| `trace.mojo` | `KernelTrace` (`NullTrace` zero-sized unless `-D LLMM_TRACE_GPU=1`), `trace_event`, `device_time_ns`. |
| `gemm.mojo` | Reference single-stage `gemm_tile`, `gemm_kernel`, `gemm`. Handed to C2 at hal-v1. |

## Departures from the design, and why

- **No `WarpMma` / `TileIO` traits.** Nothing is polymorphic over them; the
  backend is picked by `comptime if` on the target inside concrete structs.
- **Types cannot be aliased on a target condition.** `comptime X = A if
  is_nvidia_gpu() else B` stays unfolded in a generic body, and calling a method
  on it fails ("value has no attribute"). It only works for values (`Device.NAME`).
  So `Mma` is one struct whose bodies branch, with an opaque `MmaAcc` holding both
  the GPU register array (SIMD[out, 8] per 16x16 tile) and the CPU tile;
  and `Pipeline` is two aliases plus the idiom `comptime if USE_MBAR:`.
- **Host code cannot ask `is_nvidia_gpu()`.** It is False on the host. A first
  version of `gemm_threads` used it and launched a 1-thread block; every GPU
  gemm test failed. Host geometry uses `llmm.vendor` or fixed formulas.
- **`acc_apply` is not portable.** Modular does not expose the Apple fragment
  (row, col) map, so register-level access exists on NVIDIA and CPU only. The
  portable epilogue is `store_apply` (Metal: store, barrier, rewrite).
  Online-softmax recipes on Metal stage through SMEM.
- **NVIDIA `Mma` does not use `TensorCore`.** It issues `mma.sync` m16n8k16
  (bf16/fp16) or m16n8k8 (fp32 via TF32) through `max.gpu.compute.mma` with the
  fragment map written out, so the accumulator `(row, col)` map is owned, not
  inferred. Fragments are element reads (any layout, SMEM or DRAM): correct and
  slow. `ldmatrix`/swizzle is a body change behind the same signatures (hal-v2).
- **`launch_rows`, `for_target`, `KernelCache` dropped.** Forwarding `*args`
  into `enqueue_function` with a kernel function parameter is not expressible
  in 1.3; `is_cpu[target]` already is the host dispatch.
- **Metal ordering.** `Ordering.release/acquire` compile only with a Metal 4
  deployment target, so the counter pipeline uses them everywhere. Metal recipes
  still default to one stage and `barrier()` (no async copy to overlap, no
  forward-progress guarantee between simdgroups).

## First Mac run (M4 Max, macOS 27.2.1, Metal 4, GPU family 9)

| Probe | Result |
| --- | --- |
| pc_reduce | pass |
| pd_tileio | pass |
| pd_tileio_masked | pass |
| pb_pipe_own, release/acquire (`apple-mN-metal4`) | pass |
| pb_pipe_own, relaxed | **fail** (32/32 lanes): relaxed ordering is unsafe on Apple, so the hal keeps acquire/release on every target, no relaxed fallback |
| pa_mma_apple (MmaOpApple 16x16x16) | **fail**: `Failed to create compute pipeline state ... simdgroup_matrix<T,16,16x16> operations are supported by GPUFamily10 and later`. M4 is family 9; 16x16 needs M5+. A Linux cross-compile cannot see this. |

hal-v1.1 response: `Mma` on Apple uses `simdgroup_matrix` 8x8x8
(`max.gpu.compute.arch.mma_apple._mma_apple_8x8`, four per 16x16 tile step) on
every Apple target; no family switch, because 8x8 runs on family 7-10 and there
is no way to test the 16x16 form here. Fragments are element reads using the
simdgroup_matrix lane map (`row = (qid & 4) + (lane/2) % 4`, `col = (qid & 2)*2 +
(lane % 2)*2`, `qid = lane/4`); `pa_mma_apple` now checks that map on the device
and then runs `hal.Mma` full, bounded and bounded+transpose_b against a CPU
reference. Not yet run on a Mac. Perf note: element-read fragments are the
reference implementation; `apple_mma_load_8x8` is the faster load once the map
is confirmed.

Metal builds that use `CounterPipeline` must target `apple-mN-metal4` (plain
`metal:N` rejects release atomics). `llmm/vendor.mojo` now treats an arch string
starting with `apple-` as Apple, so `HAS_METAL` and the tests' GPU gates are true
under that target (before, they were silently false and the GPU tests compiled to
nothing). The Makefile now passes `--target-accelerator apple-mN-metal4` on macOS (I2; a no-op on Linux).

### Mac setup gotcha

Xcode 27.3 removed the Metal toolchain. Every probe build then fails with
"missing Metal Toolchain" until you run `xcodebuild -downloadComponent
MetalToolchain`. If a Mac run fails to build everything, check this first.

## Mac batch 2 (M4 Max, GPU family 9, Metal 4, commit 875fa7c)

- `mac_probes`: 14 pass, 0 fail, 1 xfail, 0 hung. `pa_mma_apple` now passes with the 8x8x8
  `simdgroup_matrix` Mma and zero error (full, bounded and bounded+transpose_b against the
  CPU reference), confirming the lane map. `pb_pipe_own_relaxed` is XFAIL as expected and
  `pb_pipe_own` acquire/release passes, so the release/acquire pipeline stands.
- `make test-mojo` on the Mac: 46 files run, 7 skipped, 0 failed; 378 passed, 1 skipped.
  Every skip is NVIDIA-only (the cuBLAS, fp8 and NVFP4 files, and test_zero's GPU
  collectives case). The hal tests (mma, tile_io, reduce, pipeline) are among the passes.
- `verify` cpu and gpu gates pass. Both first failed STALE DEBUG STATE: the Mac clone had an
  old fixture; regenerated from `train_gpt2.py` it was byte-identical to the September
  regen, so a local issue.
- `infer_gpt2 gpt2_124M.bin 16 1337` prints the same text on GPU and with
  `LLMM_INFER_TARGET=cpu`; no EOT runs, so the sampler fix holds.
- Perf note: correctness is settled but hal on Metal is not faster than the legacy routes
  (see the flash and attention-gemm docs), so no Metal kernel moved onto hal for speed.
  The element-read fragment loads (`apple_mma_load_8x8` is the faster form) are untried.
- Side note: `scripts/run_train_gpt2.sh` looks for libpython in the repo's `.pixi`, which
  detached pixi envs lack; the Mac agent set `MOJO_PYTHON_LIBRARY` by hand, script unchanged.

## Mojo 1.3 facts found on the way

- `Int` kernel args are not `DevicePassable` (use `Int64`). Kernels with no
  generic parameter are type-checked on the host when referenced from a
  host `comptime if`, and fail on `block_idx`; give test kernels a dummy
  parameter.
- `out` is a keyword (`out: Pointer` does not parse). `Atomic` is typed on the
  scalar: `Atomic[Float32]`. `SIMD[dt, w]` inference needs `w: SIMDLength` and an
  explicit `[1]` for scalars (`fast_exp[1](...)`). `Array` is not implicitly
  copyable (`.copy()`).
- `TileTensor[...]` with `mut=True`, `address_space=...`, dtype positional works
  as a parameter type. `copy_dram_to_sram_async` needs a generic-address-space
  source and a shared-address-space destination.
- A freed heap block reads garbage at its first 16 bytes: print or assert
  before `unsafe_free`.
- Per-test `[seconds]` in `TestSuite` output is garbage on this toolchain.

## Open items

- hal-v2: `ldmatrix` + swizzled fragment loads for `Mma`, fp8 16x8x32, any
  signature requests from C1-C6 (`requests/c0.md`).
- (Done by Mac batch 2: the hal test files and probes pass on the M4 Max; Metal
  routing stayed on the legacy kernels for speed, not correctness.)
- (Done by C3: `BlockReducer`, `OnlineSoftmax`, `PartialsReduce` and `fast_exp`
  now run in production kernels, see structured_kernels_rowwise.md.)

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.

Mac batch 2 section written with AI assistance (Claude Code, Sonnet 5.5 agent Z2), directed by Evan Owen; numbers are the Mac agent's batch 2 report (M4 Max, family 9, Metal 4, commit 875fa7c), not re-run on the dev box.
