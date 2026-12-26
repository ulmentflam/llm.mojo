> **Status: implemented. What was built and measured is in [`structured_kernels_hal.md`](structured_kernels_hal.md) and the per-family reports ([flash attention](structured_kernels_flash_attention.md), [attention GEMM](structured_kernels_attention_gemm.md), [row-wise](structured_kernels_rowwise.md), [low precision](structured_kernels_lowp.md), [cleanup](structured_kernels_cleanup.md)); this design is kept as written.**

# Structured kernels on `llmm/hal/`: design (Swarm C, C0)

Design for Swarm C of the Mojo 1.3 / MAX 26.8 upgrade
([mojo_1_3_migration_plan.md](mojo_1_3_migration_plan.md), section 2 and
"Swarm C"). It covers the kernel inventory, the `llmm/hal/` interfaces and how
each backend implements them, the probes run on the installed toolchain, the
work split for C1-C5, and the risks.

Status: **design only**. No source file was changed. Swarm A is still fixing
1.3 runtime issues on the same files, so this was written against `mojo-1.3`
at `b9659af`. Probe programs live in the session scratchpad (`probe_c0/`); the
code they establish is quoted here.

## 0. Summary

- **The plan's premise needs one correction.** Intra-block reductions are
  *not* hand-duplicated. All 20 live block-level reduction sites already call
  `max.gpu.primitives.block.sum` / `block.max`. What is duplicated is the code
  *around* the kernels:
  - cross-block reduction plumbing (5 distinct patterns)
  - the online-softmax merge (4 copies in attention, 2 more in softmax and
    fused_classifier)
  - DRAM-to-SMEM element loops (3 copies)
  - scalar SMEM GEMMs for Metal (4 near-copies)
  - the 32x33 transpose tile (4 copies)
  - the "grid = min(rows, 32·SMs)" launch heuristic (16 copies)
  - the aligned/unaligned dispatch
  - 105 `compile_function` call sites
- **Vendor forks sit mostly on the host, not in kernels.** There is no
  `is_nvidia_gpu()` / `is_apple_gpu()` anywhere in `llmm/`. Forking happens
  through:
  - `HAS_CUBLAS` / `HAS_METAL` at the library-routing level: cuBLASLt, versus
    `linalg.matmul` plus standalone epilogues, versus scalar Metal GEMMs
  - `is_cpu[target]` / `is_gpu[target]` at every op entry point
  - one PTX special case: `ex2.approx` in fused_classifier
  - zero.mojo's NVIDIA-only collectives
- **The probes support the plan, with two backend facts it did not have:**
  1. `TensorCore` (TileTensor-native) runs on GB10 and is bit-exact against
     the CPU reference. `ProducerConsumerPipeline` + `NvidiaMbarBackend` runs
     on GB10. A block-reduction recipe written once runs on both the GPU and
     the CPU backend. All of these also compile for `sm_120a`.
  2. **Metal cannot use `TensorCore` or `NvidiaMbarBackend`**: both hit
     compile-time constraint failures. **It can use** `linalg.arch.apple.mma.
     MmaOpApple`, which compiles to `air.simdgroup_matrix_16x16x16`, and
     `layout.tile_io.copy_dram_to_sram_async`, which falls back to synchronous
     copies there. **Our own `PipelineBackend` implementation** (shared-memory
     counters) plugs into `ProducerConsumerPipeline` and compiles for Metal.
     The AMD counter backend does not compile on NVIDIA.
- **The hal is therefore thin: mostly a layer over Modular's portable
  pieces.** `layout.tile_io` is already the TileIO layer for both GPU vendors.
  `hal.Mma` is a 16x16x16 warp-tile facade over `TensorCore` (NVIDIA, 2×
  m16n8k16) and `MmaOpApple` (Metal). `hal.Pipeline` is
  `ProducerConsumerPipeline` with our own Metal backend. We write the CPU
  backend and the reduction/launch helpers ourselves.
- **The biggest measurable win is Metal, not NVIDIA.** The four scalar-FMA
  Metal attention GEMMs become simdgroup-MMA GEMMs. On NVIDIA the bf16/fp32 hot
  GEMMs stay on cuBLASLt unless a hal GEMM is within 5% (C2). fp8/nvfp4 GEMMs
  stay on cuBLASLt (non-goal, section 5).

## 1. Inventory

Line numbers are in `b9659af` files. "Trait" is the hal interface the kernel
moves to.

### 1.1 Vendor and target forks, by kind

| Kind | Where | What the branches do |
| --- | --- | --- |
| `HAS_CUBLAS` (vendor.mojo:32) | matmul fwd/dinput/dweight/lm_head (35 fork lines), attention `USE_GEMM_ATTENTION` (1262), muon (827), fused_classifier `_fast_exp` (73) | cuBLASLt with fused epilogues (BIAS/GELU_AUX/DGELU), versus `linalg.matmul` plus standalone epilogue kernels. Muon has no non-cuBLAS GPU path (it raises). fused_classifier uses PTX `ex2.approx` versus `exp`. |
| `HAS_METAL` (vendor.mojo:46) | matmul fwd (1713-1719: no fences, standalone `bias_gelu_fwd` because linalg's `elementwise_lambda_fn` scrambles output on AIR), dweight (3293-3440: linalg rejects `transpose_a`, so explicit transpose kernels), attention `_attn_gemm_batched` 4461, kvgrad 4659, scoreout 4704, headout 4754, bwd dK/dV 5052 | Metal-only scalar SMEM GEMMs (`_attn_batched_gemm_gpu` 3596, `_attn_headout4_gpu` 3793, `_attn_headout4_transA_gpu` 3986, `_attn_batched_scoreout_gpu` 4153) and transpose plus add-into |
| `has_nvidia_gpu_accelerator()` | zero.mojo (8 sites) | NCCL-style collectives. Otherwise it raises. **Out of hal scope.** |
| `is_cpu[target]` / `is_gpu[target]` | every op entry point (about 40) | CPU worker path (`traced_parallelize` + `vectorize`) versus GPU launch |
| Metal-AIR workarounds (comments, not branches) | attention 857/1093-1110/2297, encoder 824-848, matmul 3142 | Index `tile.ptr` directly and never `address_space_cast[GENERIC]` a threadgroup pointer. No early `return` before `barrier()`. Stay under 32 KB SMEM. |
| Feature flags (not vendor) | `USE_FLASH_FWD=False` (attention 1394), `USE_LT_ATTN=False` (127), `USE_GELU_FUSION`, FP8_* mutex flags (matmul) | Dormant paths. Flash forward is TensorCore-based and validated, but about 2x slower than the GEMM forward at BR=BC=16. |

### 1.2 Attention family (attention, split, merge, rotary, qk_norm, qk_clip, head_layout, cublas_ext)

| Kernel (line) | Role | Today | Trait |
| --- | --- | --- | --- |
| `attention_fwd_gpu` 1194 (body 1052) | Portable flash forward, used only when not cuBLAS/Metal | Warp per row group. `warp.sum` QK dot. Inline online softmax with deferred max. Output accumulates in DRAM. Manual loader `_attention_copy_rows_dram_to_shared` 556. | TileIO, Reduce, Launch |
| `_attention_flash_fwd_gpu` 1412 (off) | TensorCore flash forward (bf16, hd=64) | Already TileTensor-native `TensorCore` `shape_16x8x16` (1446). Manual SMEM loads plus a manual Vᵀ transpose. One thread per row runs the softmax serially. | **Mma**, TileIO, Pipeline |
| `attention_bwd_dq_gpu` 2576 / `attention_bwd_dkv_gpu` 2981 | Portable FA2 backward | Hand-written 4-lane SMEM reduction tree (2591, 2932). Loader `_attention_copy_tile` 2289. | TileIO, Reduce |
| `_attention_softmax_causal_gpu` 1272 | GEMM-path softmax plus LSE (plus per-head max via `Atomic.max`) | Per-thread online max/sum, then `block.max`/`block.sum` | Reduce (OnlineSoftmax), Launch |
| `_attention_bwd_rowdot_gpu` 3277, `_attention_bwd_p_and_ds_gpu` 3305 | D = rowsum(dO∘O); P, dS | Elementwise. 4 variants of p_and_ds. | Launch |
| Metal GEMMs 3596/3793/3986/4153 | QKᵀ, P·V, dS·K, dSᵀQ, PᵀdO | Scalar FMA over padded SMEM tiles, 512-1024 threads | **Mma (MmaOpApple)**, TileIO |
| cuBLAS batched (4580, `cublas_ext.cublasGemmStridedBatchedEx`) | Same GEMMs on NVIDIA | FFI over libcublas, TF32 when fp32 | C2 replaces it if within 5% |
| `split_*` / `merge_*` / `rotary_qk_gpu` / `qk_rows_*` / `qk_clip_*` | Layout permutes, RoPE, qk-norm (`warp.sum`), MuonClip | Elementwise or warp-per-row | Launch, Reduce (warp) |

Duplicates: the online-softmax update (CPU 401, GPU warp 888-962, flash
1505-1530, softmax-causal 1313-1330); D_i rowdot (3 copies); the transpose
kernels 3461/3526 (both dead).

**Dead code:** `_attention_bwd_recompute_p_gpu` 3245; `_launch_batched_headout`
3695; `_launch_transpose_planes` 4294 and `_launch_rect_transpose` 4326, plus
their kernels.

**Latent bug:** `_attn_gemm_batched_metal` (4368) ignores `transpose_a`. It is
safe today only because the Metal dK/dV fork at 5052 never passes it. C2 must
not route a `transpose_a` call there.

### 1.3 GEMM family (matmul, cublas_ext, lowp, nvfp4_quant, amax, hadamard, gelu)

There is **no hand-written MMA GEMM** in the tree. Every NVIDIA GEMM is
cuBLASLt (`_matmul_cublaslt` 472, `_fp8` 753, `_fp4` 1042, sharing the
`_lt_*` helpers 306-469). Portable GPU and CPU paths use `linalg.matmul`.
Metal's wgrad avoids `transpose_a` with explicit transpose kernels.

| Kernel / path (line) | Today | Trait |
| --- | --- | --- |
| `matmul_fwd` 1550, `_d_input_bwd` 2799, `_d_weight_bwd` 3228, lm_head tiles 3664/3750 | Three-way fork: cuBLASLt with fused epilogue / linalg plus standalone epilogue (Metal, portable) / linalg with fused lambda (CPU) | Launch (routing); Mma only if C2's GEMM wins |
| fp8 `lowp_gemm_devscale` 895 → cuBLASLt per-tensor scaled, TN, bf16 out | `comptime assert HAS_CUBLAS`. Comment 729: MAX linalg fp8 fails to lower on sm_121. | stays cuBLASLt (non-goal) |
| nvfp4 `lowp_gemm_fp4` 1279 → cuBLASLt `VEC16_UE4M3` block-scaled, plus `_nvfp4_post_scale_gpu` 1223 | `comptime assert HAS_CUBLAS` | stays cuBLASLt; epilogue → Launch |
| `_dbias_fused_gpu` 2366 (NVIDIA), `_dbias_accum`+`_finalize` 2308/2342 (Metal), `matmul_bias_bwd_cpu` 2554, dead `_matmul_bias_bwd_gpu` 2160 | 4 dbias column-reduction forms (atomic last-block finalize / 2-pass / CPU / dead) | Reduce (cross-block) |
| `_gpu_transpose_add_into_kernel` 3142, `_rht_transpose_tiled_kernel` 3009, lowp `_quantize_transpose_kernel_devscale` 600, `_quantize_dual_kernel_devscale` 733 | Same 32x33 padded SMEM transpose, 4 times | TileIO (`TransposeTile`) |
| `_amax_partial/aggregate_gpu` amax 128/203; `_nvfp4_amax_partial/aggregate_gpu` nv 480/505 | Same partial→aggregate `block.max` pattern, twice | Reduce (cross-block) |
| `_nvfp4_quantize_gpu` 605, `_nvfp4_quantize_transpose_coalesced_gpu` 733, `_quantize_kernel_devscale` 522 | Register-block quantize; SMEM amax exchange | TileIO, Reduce |
| `gelu_fwd_gpu` 141, `_bias_gelu_kernel_vec` 246, `gelu_bwd_gpu` 477, `matmul_gelu_backward_scaling_gpu` 2778 | Elementwise. Bias+act in 4 copies; gelu-bwd scaling duplicated. | Launch |

**Dead code:** `_matmul_bias_act_gpu` 228; `_matmul_bias_bwd_gpu` /
`matmul_bias_bwd_gpu` 2160/2225; `_hadamard16_kernel` (tests only).

### 1.4 Rowwise, optimizer and norm family

| Kernel (line) | Shape | Reduction | Trait |
| --- | --- | --- | --- |
| layernorm `layernorm_fwd_gpu` 334, `_fused_residual_fwd` 950, `_bwd` 1517, `_bwd_fused` 1568 (+ finalize 1845), `_ln_dparam_accum` 1896 (+ finalize 1938), broadcast 2342 | gs-rows, BLOCK 256, OVERPROV 32 (3 for bwd_fused); aligned/unaligned instantiations | `block.sum` ×2 per row (16 sites). dparams: either atomics (1932) or a deterministic per-block partial plus finalize | Reduce, Launch, TileIO |
| encoder `encoder_fwd_gpu_kernel` 142, `wte_backward_gpu_kernel` 789, `wpe_backward_gpu_kernel` 953 | 2-D grid / bucket / T | wte: **hand-written cross-warp SMEM reduction with a serial loop in warp 0** (838-924) | Reduce, TileIO |
| softmax `softmax_fwd_gpu` 283 / `_bwd` 606 | gs-rows 256 | `softmax_phase_1_and_2_gpu` 171 (online max/sum, then `block.max`/`block.sum`) | Reduce (OnlineSoftmax) |
| fused_classifier `fused_classifier_gpu` 281, `chunked_ce_pass1/loss/pass2` 501/635/741 | gs-rows, BLOCK 1024, width 8 | Reuses softmax phase 1+2; `_chunk_merge` 427 is a host-side merge | Reduce, Launch |
| crossentropy fwd 86 / bwd 257 | thread per (b,t) | none | Launch |
| adamw `adamw_update_gpu` 320 | elementwise, width 4 | none | Launch |
| muon `muon_momentum_gpu` 213 (+ zero / normalize / apply) | (chunks, count) × 256 | `block.sum`, then one `Atomic.fetch_add` per block | Reduce (cross-block) |
| global_norm `global_norm_squared_gpu` 155 + `_aggregate` 177 | grid-stride 512 | deterministic 2-launch partials (written independently of the LN one) | Reduce (cross-block) |
| zero `_add_inplace_gpu` 400 | elementwise | none | Launch (zero.mojo is otherwise out of scope) |

**Dead code:** `_ln_fused_residual_warp_gpu` 828 (also over Metal's 32 KB
SMEM) and `layernorm_dgamma_dbeta_gpu` 2062.

**Distinct hand-written reduction patterns, to be absorbed by `hal.reduce`:**

1. Cross-warp reduction through SMEM with a serial loop in warp 0 (encoder 838-924).
2. Cross-block float atomics with no block reduction first (layernorm 1932).
3. `block.sum`, then one atomic per block (muon 259).
4. A deterministic two-launch partials+finalize, written twice (LN 1568/1845,
   global_norm 155/177) and once more as amax 128/203 and nvfp4 480/505.
5. Online-softmax merge (softmax 207-216, fused_classifier 530-540, attention
   ×4, host `_chunk_merge`).
6. The 4-lane SMEM tree in the FA2 backward (attention 2591, 2932).
7. The atomic-arrival "last block finalizes" (`_dbias_fused_gpu`).

### 1.5 Profiler

`llmm/profiler.mojo` times **CPU only**. `traced_parallelize` emits Perfetto
"X" events under `-D LLMM_TRACE`. GPU phase timing exists only in
`profile_gpt2.mojo`, as synchronize plus wall clock. There is no per-kernel
device tracing. `structured_kernels.trace_buf` (`TraceBuf` trait, `NullTrace`
zero-sized, `GmemTrace` via `globaltimer`) fills that gap with zero cost when
off.

### 1.6 Positional indexing

Bare positional `p[i]` is already nearly gone: about 4 in attention, 6 in
split and 1 in encoder. The tree uses `p[unsafe_offset=i]` (about 500 sites)
and `.unsafe_offset(i)` (about 400). C5's sweep is therefore small. It should
be driven by the compiler's deprecation warnings, not by grep (section 4, C5).

## 2. `llmm/hal/` interfaces

### 2.1 Principles

- **Kernels are recipes parametric over a backend type. The backend is chosen
  at compile time, in two places:**
  - On the device, by the *target being compiled for* (`is_nvidia_gpu()`,
    `is_apple_gpu()`, from `std.sys.info`), so one recipe instantiates
    correctly when it is cross-compiled.
  - On the host, by `is_cpu[target]` (CPU worker) versus GPU launch.

  `HAS_CUBLAS` / `HAS_METAL` stay host-only, for *library routing* (cuBLASLt
  or not). They never gate device code.
- **Wrap, don't fork, Modular's portable pieces.** Where `layout.tile_io`,
  `TensorCore`, `MmaOpApple` or `ProducerConsumerPipeline` already covers a
  backend, the hal type is a thin facade with the same TileTensor arguments.
- **Shareable versus per-backend:**
  - Shareable: the protocol (tile shapes, loop nests, online-softmax algebra,
    masking, pipeline stage bookkeeping), the epilogue math, and launch
    geometry formulas parametrised by `num_sm` and `max_smem`.
  - Per-backend: MMA fragment layout and instruction shape; async-copy
    mechanism (cp.async versus synchronous); barrier mechanism (mbarrier
    versus counters); exp intrinsic (`ex2.approx` versus `exp`);
    shared-memory limits; and, for the CPU, the whole execution shape (one
    worker = one "block" with `lanes()==1`).

### 2.2 Backend selection (`hal/target.mojo`)

```mojo
from std.sys.info import is_nvidia_gpu, is_apple_gpu, is_gpu

trait HalTarget(TrivialRegisterPassable):
    comptime WARP: Int            # 32 on NVIDIA and Apple, 1 on CPU
    comptime MAX_SMEM_BYTES: Int  # 99 KB sm_120/121 opt-in (48 KB default), 32 KB Metal, 0 CPU
    comptime HAS_ASYNC_COPY: Bool # cp.async (NVIDIA); False on Metal, CPU
    comptime HAS_MBARRIER: Bool

struct Nvidia(HalTarget): ...     # sm_120 / sm_121 (mma.sync; no wgmma, no tcgen05)
struct Apple(HalTarget): ...
struct Cpu(HalTarget): ...

comptime Device = Nvidia if is_nvidia_gpu() else (Apple if is_apple_gpu() else Cpu)
```

`Device` is evaluated per compilation target. A kernel body that reads
`hal.Device` therefore gets `Nvidia` in PTX and `Apple` in AIR from the same
source. The probes confirm this: one source file compiles to both
`sm_120a` PTX and `metal:4` AIR.

### 2.3 `hal/tile_io.mojo`: TileIO

```mojo
trait TileIO:
    # DRAM -> SMEM for one block, thread_layout distributes the tile. Masked rows zero-fill.
    @staticmethod
    def load[thread_layout: Layout, *, swizzle: Optional[Swizzle] = None](
        dst: TileTensor[address_space=AddressSpace.shared, ...],
        src: TileTensor[...], valid_rows: Int)
    @staticmethod
    def commit()          # cp.async.commit_group  | no-op
    @staticmethod
    def wait_all()        # cp.async.wait_all + barrier | barrier
    @staticmethod
    def store[thread_layout: Layout](dst: TileTensor[...], src: TileTensor[address_space=AddressSpace.shared, ...])

struct TransposeTile[dtype: DType, TILE: Int = 32]:   # the 32x33 padded tile, used 4x today
    def load_transposed(...); def store(...)
```

| Backend | `load` | `commit` / `wait_all` | Notes |
| --- | --- | --- | --- |
| NVIDIA | `layout.tile_io.copy_dram_to_sram_async[masked=True]` (cp.async.cg, 16 B vectors; without `masked` the tail is left stale, probe d) | `async_copy_commit_group` / `async_copy_wait_all` + `barrier()` | Probe (d): PTX has `cp.async.cg.shared.global`. |
| Metal | the **same call**. tile_io documents a synchronous fallback on Apple and the probe compiles for `metal:4` | no-op / `barrier()` | Never `address_space_cast[GENERIC]` a threadgroup pointer (gotcha); keep `.ptr` SHARED. |
| CPU | `TileTensor` copy with `vectorize` (no SMEM: the "shared" tile is a stack buffer) | no-op | Only used by CPU recipes that tile for cache; most CPU paths read DRAM directly. |

**Shared:** NVIDIA and Metal use one implementation, `layout.tile_io`. The
hal only adds `commit`/`wait_all` so recipes don't spell vendor calls, plus
`TransposeTile`.

### 2.4 `hal/mma.mojo`: Mma

The hal MMA atom is a **16x16x16 warp tile**. That is `MmaOpApple`'s native
shape, and two `m16n8k16` TensorCore ops on NVIDIA. Recipes are written in
16x16 tiles and never see the fragment layout.

```mojo
trait WarpMma:
    comptime in_type: DType
    comptime out_type: DType
    comptime NUM_M: Int            # warp tile = (16*NUM_M) x (16*NUM_N)
    comptime NUM_N: Int
    comptime Acc: AnyType          # opaque register accumulator
    def __init__(out self)
    def zero(self) -> Self.Acc
    # A: [16*NUM_M, K] (SMEM or DRAM), B: [K, 16*NUM_N], or [16*NUM_N, K] when transpose_b. K % 16 == 0.
    def mma(self, mut acc: Self.Acc, a: TileTensor[Self.in_type, ...], b: TileTensor[Self.in_type, ...])
    def store(self, acc: Self.Acc, d: TileTensor[Self.out_type, ...])
    def store_bounded(self, acc: Self.Acc, d: TileTensor[Self.out_type, ...], valid_rows: Int, valid_cols: Int)
    # element-wise access to the accumulator for fused epilogues / online softmax
    def acc_apply[f: def(row: Int, col: Int, v: Scalar[Self.out_type]) thin -> Scalar[Self.out_type]](self, mut acc: Self.Acc)

struct Mma[in_type, out_type, NUM_M, NUM_N, *, transpose_b: Bool = False](WarpMma)  # picks backend via hal.Device
```

| Backend | Implementation | Supported in-types (probed or from API) |
| --- | --- | --- |
| NVIDIA sm_120/121 | `layout.tensor_core.TensorCore[out, in, shape_16x8x16, transpose_b]`: `load_a`/`load_b`/`mma_op`/`store_d`. A 16x16 tile is 2 n-halves. **Probe (a): bit-exact on GB10. PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, same for `sm_120a`.** | bf16/fp16 (16x8x16), fp32 via tf32 (16x8x8), fp8 e4m3/e5m2 (16x8x32). **No e2m1/block-scaled shape.** |
| Metal | `linalg.arch.apple.mma.MmaOpApple[out, in, NUM_M, NUM_N, transpose_b=]`: `zero_accum`/`mma`/`mma[bounded=True]`/`store`/`store_bounded`. **Probe (a2): compiles to `air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8bf16`; not run (no Mac).** | fp32/fp16/bf16 16x16x16 |
| CPU | `Acc = InlineArray[SIMD[out, 16], 16*NUM_M*NUM_N/16]`, one worker owns the tile, `vectorize`d FMA | any |

`TensorCore` **does not compile for Metal**. Probe (a) built for `metal:4`
fails in `tensor_core.mojo:461`, "unsupported accumulator architecture". The
Metal backend is therefore a different Modular type, not a configuration of
TensorCore. Its accumulator is also register-owned with a different layout,
which is why `Acc` is opaque and epilogues go through `acc_apply`.

**Shared:** loop nests, K-tiling, masking, epilogue math. **Per-backend:**
fragment layout, instruction shape, the `acc_apply` element-to-(row, col)
map.

### 2.5 `hal/pipeline.mojo`: Pipeline

```mojo
from structured_kernels.pipeline import ProducerConsumerPipeline
from structured_kernels.pipeline_backend import PipelineBackend, NvidiaMbarBackend

struct SmemCounterBackend[producer_arrivals: Int32, consumer_arrivals: Int32](PipelineBackend):
    comptime BarrierStorage = Int32      # full[0..S), empty[0..S) in SMEM
    comptime Handle = Pointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.shared]
    # wait_full(stage, phase):  spin until full[stage]  >= (phase + 1) * producer_arrivals
    # wait_empty(stage, phase): spin until empty[stage] >= (phase - 1) * consumer_arrivals
    # arrive_*: atomic add (release on NVIDIA; relaxed + threadgroup fence on Metal)

comptime PipelineBackendFor[stages: Int, P: Int32, C: Int32] =
    NvidiaMbarBackend[stages] if is_nvidia_gpu() else SmemCounterBackend[P, C]
comptime Pipeline[stages: Int, P: Int32, C: Int32] =
    ProducerConsumerPipeline[stages, PipelineBackendFor[stages, P, C]]
# CPU: no pipeline. CPU recipes run the producer and consumer steps inline (stages=1).
```

The phase convention was **measured, not documented** (probe b3, `-D
TRACE=1`). `ProducerConsumerPipeline` hands the producer `phase = lap + 1`,
following the mbarrier parity convention in which a fresh slot's lap-0 wait
must pass, and hands the consumer `phase = lap`.

| Backend | Status |
| --- | --- |
| NVIDIA `NvidiaMbarBackend` | **Probe (b): runs on GB10, 256 iterations × 4 stages, warp-specialised producer/consumer, exact.** PTX: `mbarrier.init/arrive/try_wait.parity.shared::cta.b64`. Compiles for `sm_120a`. |
| `AmdCounterBackend` on NVIDIA | **Fails to compile**: LLVM cannot select `llvm.amdgcn.s.sleep`. It is AMD-only even with `spin_sleep=0`. Not usable as a portable fallback. |
| Our `SmemCounterBackend` | Conforms to the external `PipelineBackend` trait. **Compiles for sm_121, sm_120a and metal:4. Probe (b3) runs on GB10: PASS, exact.** |
| Metal ordering | `Atomic.fetch_add[ordering=release]` is **rejected for Apple GPU** unless the deployment target is Metal 4 ("use `monotonic` or raise the deployment target"). The Metal backend uses relaxed atomics plus a threadgroup memory fence. The fence API is an open item (section 5). |

**What a pipeline buys per backend.** On NVIDIA it overlaps cp.async loads
with `mma.sync` across warps (producer/consumer warp specialisation, or
multistage single-role). On Metal there is no async copy. The counter
pipeline only lets one simdgroup load while others compute, and simdgroups
have no forward-progress guarantee between them. Recipes therefore select
`stages=1` and the barrier-only protocol on Metal by default
(`Device.HAS_ASYNC_COPY == False`). The counter backend is kept for
experiments, not shipped as the default.

### 2.6 `hal/reduce.mojo`: Reduce

```mojo
trait Reducer(TrivialRegisterPassable):          # probe (c) shape
    @staticmethod def lane() -> Int              # thread in group | 0 on CPU
    @staticmethod def lanes() -> Int             # block size     | 1 on CPU
    @staticmethod def sum[dt: DType, w: Int](v: SIMD[dt, w]) -> Scalar[dt]   # over vector AND group, broadcast
    @staticmethod def max[dt: DType, w: Int](v: SIMD[dt, w]) -> Scalar[dt]

struct BlockReducer[block_size: Int](Reducer)    # gpu.primitives.block.sum/max (NVIDIA + Metal)
struct WarpReducer(Reducer)                      # gpu.primitives.warp.sum/max (qk_norm, attention)
struct LaneGroupReducer[n: Int](Reducer)         # warp.lane_group_sum, replaces the 4-lane SMEM tree
struct CpuReducer(Reducer)                       # SIMD.reduce_add, lanes() == 1

struct OnlineSoftmax[dt: DType]:                 # (m, s) state; replaces 6+ copies
    var m: Scalar[dt]; var s: Scalar[dt]
    def update[w: Int](mut self, x: SIMD[dt, w], scale: Scalar[dt])   # per-thread
    def merge(mut self, other: Self)                                    # rescale-add
    def reduce[R: Reducer](mut self)                                    # block.max, rescale, block.sum

# cross-block, deterministic (LN dparams, global_norm, amax, dbias, nvfp4 amax)
struct PartialsReduce[dt: DType, op: ReduceOp]:  # write per-block partial -> finalize launch
    @staticmethod def write_partial[R: Reducer](scratch, block, v)
    @staticmethod def finalize_kernel(...)       # one block per output column, BlockReducer
# cross-block, nondeterministic (muon norm, LN atomic dparams) – kept explicit at call sites
def atomic_add_per_block[R: Reducer](dst, v)    # R.sum then lane 0 Atomic.fetch_add
```

| Backend | Implementation |
| --- | --- |
| NVIDIA | `max.gpu.primitives.block` / `warp` (shuffle). `exp` for softmax: `ex2.approx` via `hal.fast_exp` (moves fused_classifier:37-52 here). |
| Metal | Same library calls (`simd_shuffle`). Probe (c) compiles for `metal:4`. `fast_exp` = `exp`. |
| CPU | `CpuReducer`: the recipe runs with `lanes()==1`, so the cross-lane step is the SIMD reduce. Per-worker partials plus a serial host sum (layernorm_bwd_cpu 1295, global_norm 56) become `PartialsReduce`'s CPU form. |

**Shared:** the whole rowwise recipe. Probe (c) runs one `row_stats_recipe`
on GPU blocks and CPU workers, with max error 9.5e-7 on both against an fp64
reference. **Per-backend:** only the `Reducer` struct.

**Determinism rule:** fp32 atomics (LN 1932, muon 261) change the bits from
run to run. `hal.reduce` offers them, but each call site keeps its current
choice. C3 must not silently switch a deterministic site to atomics or the
reverse.

### 2.7 `hal/launch.mojo`: Launch

```mojo
struct DeviceInfo:                    # cached once per DeviceContext
    var num_sm: Int; var max_smem: Int; var warp: Int
    @staticmethod def get(ctx: DeviceContext) raises -> Self

def grid_rows(info: DeviceInfo, rows: Int, overprov: Int = 32) -> Int   # replaces 16 copies
def grid_elems(n: Int, block: Int, width: Int) -> Int
def is_aligned[dt: DType, width: Int](*strides: Int) -> Bool            # host side of the aligned/unaligned split

struct KernelCache[func: ...]:                                          # replaces KVCache fwd/dq/dkv addr caching
    def get(mut self, ctx) raises -> DeviceFunction

def launch_rows[kernel_aligned, kernel_scalar, BLOCK](ctx, aligned: Bool, rows: Int, *args) raises
def for_target[target: StaticString, cpu_fn, gpu_fn](ctx, ...) raises  # is_cpu/is_gpu/else-raise, once
```

Per backend, `DeviceInfo` comes from `DeviceAttribute.MULTIPROCESSOR_COUNT`
on NVIDIA; on Metal the equivalent attribute or a table (M4 Max: 40 GPU
cores); on CPU, `parallelism_level()`. Kernel arguments must be fixed-width:
**`Int` is not `DevicePassable` in 1.3** (probe (c) failed with `Int` and
passed with `Int64`). `launch_*` takes `Int` and converts once.

`llmm/vendor.mojo` stays the host-routing module (`HAS_CUBLAS`, `HAS_METAL`,
`USE_TF32`, ctx targets). It is coordinator-owned. `launch.mojo` re-exports
it, and does not fold it in, so Swarm A's file ownership stays intact.

### 2.8 `hal/trace.mojo`: Trace (for C5)

```mojo
from structured_kernels.trace_buf import TraceBuf, NullTrace, GmemTrace
comptime KernelTrace = GmemTrace if is_defined["LLMM_TRACE_GPU"]() else NullTrace
```

Kernels take a `trace: KernelTrace` argument. `NullTrace` is zero-sized, so
the kernel ABI and PTX are unchanged when it is off (by Modular's docs; C5
verifies with a PTX diff). Host side, `profiler.mojo` reads back the buffer
and emits Perfetto events next to the CPU `traced_parallelize` events.
`GmemTrace` uses `globaltimer`, which is NVIDIA-only. On Metal
`KernelTrace` is always `NullTrace` until there is a Metal timer.

## 3. Probes (this toolchain: Mojo 1.3.0 / MAX 26.8, GB10 sm_121)

All probes are under `$SCRATCH/probe_c0/`. They are built with `build_slot.sh
pixi run -q mojo build` and run through `gpu_slot.sh`. Cross-target checks use
`mojo build --target-accelerator {sm_120a,metal:4} --emit asm`, which works on
this Linux host and emits PTX or AIR LLVM sidecars.

| Probe | What | sm_121 build | GB10 run | sm_120a build | metal:4 build |
| --- | --- | --- | --- | --- | --- |
| (a) `pa_mma.mojo` | `copy_dram_to_sram` (tile_io) → `TensorCore.load_a/load_b/mma_op/store_d`, bf16 16x8x16, fp32 accumulate, one warp, against a CPU reference | ok | **PASS, max_abs_err 0.0** (c[0,0]=-18.25) | ok (`mma.sync…m16n8k16…bf16`) | **fails**: `tensor_core.mojo:461` unsupported accumulator architecture |
| (a2) `pa_mma_apple.mojo` | `MmaOpApple` bf16 16x16x16 | – | – | – | ok: `air.simdgroup_matrix_16x16x16_multiply_accumulate` ×2. Needs a Mac run. |
| (b) `pb_pipe.mojo` | `ProducerConsumerPipeline[4]` + `NvidiaMbarBackend`, warp 0 produces / warp 1 consumes 256 slots | ok | **PASS**, all 32 lanes exact (lane0 1044480) | ok (`mbarrier.try_wait.parity`) | **fails** (mbarrier is NVIDIA-only) |
| (b2) `pb_pipe_counter.mojo` | same with `AmdCounterBackend` | **fails**: LLVM `Cannot select: llvm.amdgcn.s.sleep` | – | – | – |
| (b3) `pb_pipe_own.mojo` | same with our `SmemCounterBackend` (external `PipelineBackend` impl) | ok | **PASS**, 256 iterations × 4 stages, all lanes exact. The first build deadlocked with an empty threshold of `phase*C`; the traced phases showed the off-by-one | ok (`atom.release.sys.shared` / `ld.acquire`) | ok with relaxed ordering (`air.atomic.local.add`); **release ordering rejected** before Metal 4 |
| (c) `pc_reduce.mojo` | `Reducer` trait; one LayerNorm-stats recipe; `BlockReducer[256]` GPU and `CpuReducer` via `sync_parallelize`; 512×768 | ok | **PASS**: max err GPU 9.5e-7, CPU 9.5e-7 against fp64 | ok | ok |
| (d) `pd_tileio.mojo` | `copy_dram_to_sram_async(..., src_num_valid_rows=37)` of 64 → commit/wait → `copy_sram_to_dram`, 64x64 bf16 vectorised 1x8, 128 threads | ok | valid rows exact, but **tail NOT zero-filled** (1721 of 1728 tail elements are stale SMEM) | ok (`cp.async.cg.shared.global` ×4) | ok (synchronous fallback) |
| (d2) `pd_tileio_masked.mojo` | same with `masked=True` | ok | **PASS**: valid rows exact, tail all zero | ok | ok |

1.3 facts found by the probes (add them to the agents' idiom sheet):

- `Int` / `UInt` kernel arguments: "do not conform to DevicePassable; use a
  fixed-width type such as Int32 or Int64".
- `Atomic` is now typed on the scalar: `Atomic[Int32]`, not
  `Atomic[DType.int32]`. Its default `fetch_add` ordering lowers to
  `atom.acquire` on NVIDIA, which is not a release. Pass `ordering=` for
  producer/consumer protocols.
- `ctx.name()` is deprecated; use `ctx.device().get_name()`.
- `sync_parallelize` lives in `max.algorithm`, not `std.algorithm`.
- `copy_dram_to_sram_async(..., src_num_valid_rows=n)` only *skips* the
  invalid rows. Zero-fill needs `masked=True` (probes d/d2). `hal.TileIO.load`
  always passes `masked=True` when `valid_rows` is given, because the MMA
  recipes rely on zero tails.
- Cross-target emit (`--target-accelerator metal:4 --emit asm`) works on the
  Linux box. It is a cheap Metal *compile* gate for every C agent. It does
  not replace a Mac *run*.

## 4. Migration order, ownership, contracts, gates

### 4.1 Order

```
C0  phase 1: freeze hal signatures (stub files, correct-but-simple backends)  -> tag hal-v1
    phase 2: NVIDIA/Metal/CPU backends + tests/test_hal_*.mojo; reviews C1-C5 merges
C3  rowwise (starts at hal-v1; lowest risk, proves Reduce/Launch on real kernels)
C5  trace + dead code + p[i] (starts at hal-v1, file-disjoint from all)
C2  attention batched GEMMs (starts at hal-v1, needs Mma+TileIO+Pipeline real on NVIDIA -> waits for C0 phase 2 for perf, not for correctness)
C1  flash attention (after C2's GEMM tile loop exists: reuses it for QK^T / PV)
C4  lowp/nvfp4 quantize/transpose/epilogue (starts at hal-v1)
```

All five start at `hal-v1`, in parallel. Only *perf* work in C1/C2 waits for
C0 phase 2. C1 consumes C2's `hal.gemm` tile loop. Until that exists, C1 uses
the stub, which is correct but slow.

### 4.2 File ownership (disjoint)

| Agent | Owns |
| --- | --- |
| C0 | `llmm/hal/*` (target, tile_io, mma, pipeline, reduce, launch, trace, gemm stub); `tests/test_hal_{mma,pipeline,reduce,tile_io,launch}.mojo` |
| C1 | flash/portable sections of `llmm/attention.mojo`: `attention_fwd_gpu`, `_attention_flash_fwd_gpu`, `attention_bwd_dq/dkv_gpu` and their dispatch in `attention_fwd`/`attention_bwd`; `tests/test_attention_flash.mojo` (new) |
| C2 | GEMM sections of `llmm/attention.mojo` (3596-4442 Metal GEMMs, `_attn_gemm_batched*`, `_attention_bmm_*`, `attention_bwd_gemm`), `llmm/cublas_ext.mojo`, `llmm/hal/gemm.mojo` (handed over from C0 at hal-v1), `bench_attn_gemm.mojo` (new) |
| C3 | `layernorm`, `encoder`, `softmax`, `crossentropy`, `fused_classifier`, `global_norm`, `adamw`, `muon` (kernels only; host Muon NS orchestration untouched) |
| C4 | `lowp`, `nvfp4_quant`, `amax`, `hadamard`, `gelu`, and in `matmul.mojo` *only* the dbias/transpose/epilogue kernels (2160-3160, 1223) |
| C5 | `llmm/profiler.mojo` (coordinator grants it), `split`, `merge`, `rotary`, `qk_norm`, `qk_clip`, `head_layout`; dead-code removal in any file **by request to the owner**; the p[i] sweep in files no C agent owns (zero, checkpointing, ...) |

`attention.mojo` is split by section between C1 and C2. Each touches only its
listed functions. The coordinator merges C2 first, because C1 calls into
C2's code. The same applies to `matmul.mojo` (C4 kernels versus the GEMM
routing, which nobody changes).

### 4.3 Stub contracts (hal-v1)

C0 commits every `llmm/hal/*.mojo` with the **final signatures** of section 2
and a correct reference body, so C agents can build and test immediately:

- `Mma`: the NVIDIA (TensorCore) and Metal (MmaOpApple) bodies go in at
  hal-v1; probe (a)/(a2) code is most of it. CPU is a scalar loop.
- `TileIO`: tile_io calls. Already final.
- `Pipeline`: NVIDIA `NvidiaMbarBackend`. Metal/CPU `stages=1` barrier
  protocol.
- `Reduce`: `BlockReducer`/`WarpReducer`/`CpuReducer`/`OnlineSoftmax` are
  final. `PartialsReduce` is a two-launch reference.
- `Launch`: final.
- `hal/gemm.mojo`: `def gemm_tile[M: WarpMma, BM, BN, BK, STAGES](a, b, c,
  m, n, k, ...)`. The reference is a single-stage SMEM loop. C2 owns making
  it fast.

**Contract rule:** a C agent that needs a signature change files a request
with C0 (`$SCRATCH/requests/c<n>.md`). C0 batches changes into `hal-v2` and
announces it. Nobody edits `llmm/hal/` except C0.

### 4.4 Per-kernel gates

Gate G2 per kernel family, before merge. The coordinator reruns every
load-bearing number.

| Gate | How |
| --- | --- |
| Correctness, NVIDIA | Owned tests via `gpu_slot.sh`. `make verify-gpu`, `verify-gpu-tf32`, and the bf16/fp8/fp4 verify gates must give the same loss trajectory as G1 (about 1e-4). `make test-mojo` per-file set unchanged. |
| Correctness, CPU | `make verify-cpu`. Every hal CPU backend has a `tests/test_hal_*` case. |
| Correctness, Metal (compile) | Every changed kernel cross-compiles with `--target-accelerator metal:4` on the Linux box (cheap, per commit). |
| Correctness and perf, Metal (run) | Batched to a Mac session: `make test` on Metal plus the kernel benches. Results recorded in the family's docs/ai entry. |
| Perf, GB10 | Per kernel `profile-ncu` (or the family bench). **Interleaved A/B, same window**: old binary, new, old, new, ×5, after an `nvidia-smi` check for the resident tenant. Each kernel within **2%** of the G1 baseline. |
| Perf, sm_120 | Same protocol on the RTX PRO 6000 box, single GPU. Then the `WORLD_SIZE=4` ZeRO smoke. |
| C2 swap rule | The hal GEMM replaces `cublasGemmStridedBatchedEx` only if it is within **5%** of cuBLAS on GB10 **and** sm_120, for each of QKᵀ, P·V, dS·K and the dK/dV shapes, at the README configs (T=1024, hd=64; bf16 and fp32/TF32). Otherwise cuBLAS stays the NVIDIA routing and the hal GEMM ships for Metal only. |
| C1 flash rule | `USE_FLASH_FWD` turns on only if flash fwd plus the GEMM bwd beats the GEMM forward end to end at T=1024 (step time, interleaved). Otherwise it stays off and the portable path is simply cleaner. |
| SASS | For each hot kernel C3 touches (LN fwd/bwd, softmax, fused_classifier, adamw): SASS diff against G1. Changes must be explained. |
| Fallback | A kernel that regresses keeps its old implementation behind `comptime if` until fixed (plan section 4). |

## 5. Risks and non-goals

### Risks

- **The Metal backends are compile-verified only.** `MmaOpApple`, the
  counter pipeline and the tile_io sync fallback have not run on an M4 Max.
  The first Mac session must run probes (a2), (b3), (c) and (d) before C2's
  Metal GEMM is trusted. A failure there moves Metal back to the existing
  scalar kernels; nothing on NVIDIA depends on it.
- **Metal memory ordering.** Release/acquire atomics need a Metal 4
  deployment target. We have not found a threadgroup-fence intrinsic in the
  MAX API dumps (no `threadfence`/`mem_fence` symbol for Apple). The counter
  backend without a fence may pass tests and still be racy. Hence `stages=1`
  on Metal by default.
- **No forward-progress guarantee between simdgroups on Apple.** A spin wait
  in one simdgroup for another can hang. This is another reason not to
  default to warp specialisation on Metal.
- **Undocumented phase convention.** The `ProducerConsumerPipeline` phase
  passed to backends was found by tracing (producer lap+1, consumer lap). A
  MAX update could change it. `tests/test_hal_pipeline.mojo` pins it.
- **The 5% bar for C2.** At hd=64 the attention GEMMs are small-K and
  latency-bound, and cuBLAS has tuned kernels for them. Without TMA/wgmma on
  sm_120/121 (mma.sync plus cp.async only), matching cuBLAS within 5% is
  uncertain. The likely outcome is "hal GEMM for Metal, cuBLAS kept on
  NVIDIA", which is still a win.
- **Flash forward history.** It was 2x slower at BR=BC=16. BR=64 multi-warp
  plus a cp.async pipeline is the untested lever. C1 may conclude "stays
  off".
- **`TensorCore` accumulator layout.** The `acc_apply` row/col map for the
  NVIDIA backend must match `c_fragment_layout`. It is easy to get wrong in
  ways that only fail when masking is off-diagonal. The tests must use
  non-square, masked tiles.
- **Swarm A churn.** Swarm A is still editing the same files. Swarm C starts
  only after G1, from the merged tree. Line numbers in section 1 will drift.
- **Context budget.** `attention.mojo` (5.4k lines) is split between C1 and
  C2 by section. Each agent should read only its sections, under the
  256K/512K caps.

### Non-goals

- **No SM100 (tcgen05/TMEM/CLC/TMA-multicast) kernels and no wgmma.** None of
  our hardware has them. The AMD backends of `structured_kernels` are also
  out of scope; the design leaves room for them as one more `HalTarget`.
- **No hand-written fp8 or nvfp4 GEMM.** `TensorCore` has fp8 16x8x32 but no
  e2m1/block-scaled shape. cuBLASLt's block-scaled GEMM stays (comment 729:
  MAX linalg fp8 does not lower on sm_121). C4 moves the quantize, transpose
  and epilogue kernels onto the hal. A block-scaled `mma.sync.kind::mxf4nvf4`
  GEMM via inline PTX is a separate research item.
- **No change to the main bf16/fp32 GEMMs** (`matmul_fwd`/dinput/dweight).
  They stay cuBLASLt on NVIDIA and `linalg` elsewhere. Only the routing
  boilerplate moves to `hal.launch`.
- **zero.mojo collectives, Muon's host Newton-Schulz orchestration and MAX
  Python** are out of scope.
- **No numerics changes.** The same exp variants are used per target, and the
  reductions keep the same determinism. Any bit change must be explained in
  the commit and pass the verify gates.

## 6. Open questions for the user

1. **C2's 5% bar.** If the hal GEMM is at, say, 8-15% of cuBLAS on NVIDIA but
   removes the `cublas_ext` FFI shim, is that acceptable for the attention
   GEMMs, or does cuBLAS stay?
2. **Metal runs.** Is there a Mac session available early (after hal-v1), so
   the Metal backends are run-verified before C2 builds on them?
3. **Metal deployment target.** Should Metal builds target Metal 4, which
   makes release/acquire atomics legal, or should we stay on the current
   target and keep `stages=1` on Metal?
4. **Dead code.** Delete the listed dead kernels in Swarm C (C5, via owner
   requests), or keep them for a separate cleanup?

## AI use statement

Written with AI assistance (AI assistant, AI assistant architect agent C0, with
three AI assistant Explore subagents for the read-only kernel inventory), directed by
Evan Owen. The probe programs were written and run by the same agent on the
GB10 through the shared build/GPU slots. The cross-target results come from
`mojo build --target-accelerator` on the same host. The Modular API facts come
from `mojo doc` JSON dumps of the installed `layout`, `structured_kernels`,
`linalg`, `max` and `std` packages.
