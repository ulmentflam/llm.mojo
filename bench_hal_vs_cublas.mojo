"""GEMM micro-benchmark on NVIDIA: cuBLAS vs linalg vs a minimal hal-style tile
GEMM, on the GPT-2 124M attention and linear-layer shapes.

Question it answers: is a GEMM written on Modular's portable pieces (the
`llmm/hal` plan: layout cp.async tile copies + layout.tensor_core.TensorCore
mma.sync, fp32 accumulate) slower than the cuBLAS calls the trainer makes today,
and by how much? See docs/ai/structured_kernels_hal_design.md section 4.4
("Per-kernel gates") and the "5% bar" risk in section 5.

Arms, all timed in ONE process, interleaved per round with the arm order
rotated each round, after a warmup; each sample is back-to-back launches
lasting about SAMPLE_TARGET_US:

  cublas         exactly the trainer's call. Attention shapes:
                 llmm.attention._attn_gemm_batched (one
                 cublasGemmStridedBatchedEx over all B*NH heads,
                 COMPUTE_32F_FAST_TF32 for fp32). Linear shapes:
                 llmm.matmul._matmul_cublaslt as matmul_fwd calls it, epilogue
                 DEFAULT so only the GEMM is timed.
  cublas2        the same call again: the A/A arm (same-window noise).
  linalg         linalg.matmul with runtime-shaped tensors, once per head (what
                 the Metal / portable branch of _attn_gemm_batched does). On
                 sm_121 this is cuBLAS: linalg's own tensor-core GEMM needs
                 static N and K, so it takes its vendor-BLAS fallback.
  linalg_static  linalg.matmul on compile-time shapes (linear shapes only),
                 which reaches linalg's multistage_gemm (Ampere-style mma.sync).
  bmm            linalg.bmm.batched_matmul over all heads (naive kernel here).
  hal            hal_gemm_kernel below: block tile BMxBNxBK, WMxWN warp tiles,
                 STAGES-deep cp.async ring, TensorCore 16x8x16 bf16 / 16x8x8
                 tf32 mma.sync, fp32 accumulate, output tile staged through
                 shared memory for 16-byte stores. Optional (FRAG_API) the
                 TensorCore warp-tile fragment API with ldmatrix-swizzled
                 shared memory. No split-K, no tail masking (every shape here
                 is a multiple of the tile). The per-shape configs (HAL_*) come
                 from a short sweep (-D B1_SWEEP=1); it is a first cut, not a
                 tuned kernel. transpose_a has no ldmatrix path in TensorCore,
                 so dK/dV read A through a transposed shared-memory view.

linalg.matmul and batched_matmul have no transpose_a on 26.8 (constraint
"transpose_a not yet supported"), so the dK/dV shape has no linalg arms.

Shapes (B=4 T=1024 NH=12 hd=64, BH=48 heads; GEMM per head):
  qkT    C[T,T]  = Q[T,hd] . K[T,hd]^T   (also dP = dO . V^T)    NT
  pv     C[T,hd] = P[T,T]  . V[T,hd]     (also dQ = dS . K)      NN
  dkv    C[T,hd] = dS[T,T]^T . Q[T,hd]   (dK; dV = P^T . dO)     TN
  qkv    C[BT,2304] = X[BT,768] . W^T     linear fwd             NT
  fc     C[BT,3072] = X[BT,768] . W^T     linear fwd             NT
bf16 (bf16 in/out, fp32 accumulate) and fp32 (TF32 tensor cores).

Output: key=value lines. One `sample` line per (shape, dtype, round, arm) with
the mean us per GEMM, and one `check` line per non-cuBLAS arm with its max abs
error against the cuBLAS output. Summarise the samples externally
(median of the per-round paired ratio arm/cublas, and cublas2/cublas for A/A).

Build and run (NVIDIA only; check nvidia-smi for a heavy tenant first):
  pixi run mojo build -I . -Xlinker -lm -o build/bench_hal_vs_cublas \
      bench_hal_vs_cublas.mojo && build/bench_hal_vs_cublas
  -D B1_SWEEP=1  hal tile-config sweep (cublas, hal, cublas2 arms only)
  -D B1_QUICK=1  one short round per arm, for nsys kernel-name capture
"""

from std.math import isfinite, nan
from std.sys import size_of, is_defined
from std.time import global_perf_counter_ns
from layout import TileTensor
from layout.layout import row_major
from layout.tile_tensor import stack_allocation as tile_stack_allocation
from layout.tensor_core import TensorCore, shape_16x8x16, shape_16x8x8
from layout.tile_async_copy import copy_dram_to_sram_async_ldmatrix
from layout.swizzle import make_ldmatrix_swizzle
from linalg.matmul import matmul
from linalg.bmm import batched_matmul
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.memory import (
    AddressSpace,
    async_copy_commit_group,
    async_copy_wait_group,
)
from max.gpu import block_idx, thread_idx, barrier, WARP_SIZE

from llmm.memory import ImmutKernelPtr, MutKernelPtr
from bench_common import _mut, _imm
from llmm.attention import _attn_gemm_batched
from llmm.matmul import _matmul_cublaslt

comptime B = 4
comptime T = 1024
comptime NH = 12
comptime HD = 64
comptime BH = B * NH
comptime C_MODEL = 768
# -D B1_QUICK=1: one short round per arm, for nsys kernel-name capture.
comptime QUICK = is_defined["B1_QUICK"]()
comptime ROUNDS = 1 if QUICK else 11
comptime SWEEP_ROUNDS = 5
# Each sample runs back-to-back launches for about this long, so a sample
# spans many scheduler time slices when the GPU is shared.
comptime SAMPLE_TARGET_US = 1000.0 if QUICK else 25000.0
# hal configs for the main run, picked per shape family from the
# -D B1_SWEEP=1 sweeps: (BM, BN, BK bf16, BK fp32, WM, WN,
# STAGES, fragment API + ldmatrix swizzle). All use the staged epilogue.
comptime HAL_QK = (128, 64, 32, 16, 64, 32, 3, False)
comptime HAL_PV = (64, 64, 64, 32, 32, 32, 2, True)
comptime HAL_DKV = (64, 64, 32, 32, 32, 32, 3, False)
comptime HAL_LIN = (128, 64, 32, 16, 64, 32, 3, True)

# Shape kinds
comptime K_NT = 0  # C = A . B^T  (B stored [N,K])
comptime K_NN = 1  # C = A . B    (B stored [K,N])
comptime K_TN = 2  # C = A^T . B  (A stored [K,M], B stored [K,N])


# ===----------------------------------------------------------------------=== #
# hal-style tile GEMM
# ===----------------------------------------------------------------------=== #


def hal_gemm_kernel[
    dt: DType,
    TA: Bool,
    TB: Bool,
    BM: Int,
    BN: Int,
    BK: Int,
    WM: Int,
    WN: Int,
    STAGES: Int,
    STAGED_EPI: Bool,
    FRAG_API: Bool,
](
    a_ptr: ImmutKernelPtr[dt],
    b_ptr: ImmutKernelPtr[dt],
    c_ptr: MutKernelPtr[dt],
    m_: Int64,
    n_: Int64,
    k_: Int64,
    sa_: Int64,
    sb_: Int64,
    sc_: Int64,
):
    """Batched C[M,N] = op(A) . op(B), one BM x BN output tile per block,
    blockIdx.z = batch. Row-major operands; TA: A stored [K,M]; TB: B stored
    [N,K]. M, N multiples of BM, BN and K a multiple of BK (no masking)."""
    comptime NWN = BN // WN
    comptime NTHREADS = (BM // WM) * NWN * WARP_SIZE
    comptime MMA_K = 16 if dt == DType.bfloat16 else 8
    comptime MI = WM // 16
    comptime NI = WN // 8
    comptime CF = 4  # fp32 accumulator elements per lane for a 16x8 tile
    comptime VEC = 16 // size_of[dt]()  # 16-byte cp.async per thread
    var M = Int(m_)
    var N = Int(n_)
    var K = Int(k_)
    var sa = Int(sa_)
    var sb = Int(sb_)
    var sc = Int(sc_)

    var t = Int(thread_idx.x)
    var warp = t // WARP_SIZE
    var wm = warp // NWN
    var wn = warp % NWN
    var tile_m = Int(block_idx.y)
    var tile_n = Int(block_idx.x)
    var bh = Int(block_idx.z)

    var a_base = a_ptr.unsafe_offset(bh * sa)
    var b_base = b_ptr.unsafe_offset(bh * sb)

    # Two-stage rings. A is held as stored ([BM,BK] or [BK,BM] for TA), B as
    # stored ([BN,BK] for TB, [BK,BN] otherwise); TensorCore reads B either way
    # (transpose_b), A through a transposed view when TA.
    comptime A_ROWS = BK if TA else BM
    comptime A_COLS = BM if TA else BK
    comptime B_ROWS = BN if TB else BK
    comptime B_COLS = BK if TB else BN
    # One shared buffer: the A/B rings during the main loop, then (STAGED_EPI)
    # the output tile in dt, rows padded by 16 bytes against bank conflicts.
    comptime A_ELEMS = STAGES * A_ROWS * A_COLS
    comptime B_ELEMS = STAGES * B_ROWS * B_COLS
    comptime CS_LD = BN + VEC
    comptime C_ELEMS = BM * CS_LD if STAGED_EPI else 0
    comptime SM_ELEMS = max(A_ELEMS + B_ELEMS, C_ELEMS)
    var smem = tile_stack_allocation[dt, address_space=AddressSpace.shared](
        row_major[SM_ELEMS]()
    )
    var a_sm = TileTensor(
        smem.unsafe_ptr(), row_major[STAGES * A_ROWS, A_COLS]()
    )
    var b_sm = TileTensor(
        smem.unsafe_ptr().unsafe_offset(A_ELEMS),
        row_major[STAGES * B_ROWS, B_COLS](),
    )

    comptime MSHAPE = shape_16x8x16 if dt == DType.bfloat16 else shape_16x8x8
    var mma = TensorCore[DType.float32, dt, MSHAPE, transpose_b=TB]()
    comptime AF = 16 * MMA_K // WARP_SIZE  # A fragment elements per lane
    comptime BFR = 8 * MMA_K // WARP_SIZE  # B fragment elements per lane
    comptime if FRAG_API:
        comptime assert AF == 16 // size_of[dt]() and BFR == 8 // size_of[dt]()
    var a_reg = tile_stack_allocation[dt, address_space=AddressSpace.local](
        row_major[MI, AF]()
    )
    var b_reg = tile_stack_allocation[dt, address_space=AddressSpace.local](
        row_major[NI, BFR]()
    )
    var acc = tile_stack_allocation[
        DType.float32, address_space=AddressSpace.local
    ](row_major[MI * NI, CF]()).fill(0.0)

    var a_g = TileTensor(a_base, row_major(K if TA else M, M if TA else K))
    var b_g = TileTensor(b_base, row_major(N if TB else K, K if TB else N))

    # STAGES-deep cp.async ring: iteration `it` issues the load of k-tile `it`
    # and computes k-tile `it - (STAGES - 1)`. One commit group per iteration
    # (empty past the end) keeps wait_group's count exact.
    var nk = K // BK
    for it in range(nk + STAGES - 1):
        if it < nk:
            var st = it % STAGES
            comptime if TA:
                copy_dram_to_sram_async_ldmatrix[
                    thread_layout=row_major[
                        NTHREADS // (A_COLS // VEC), A_COLS // VEC
                    ](),
                    simd_size=VEC,
                    swizzle=FRAG_API and not TA,
                ](
                    a_sm.tile[A_ROWS, A_COLS](st, 0),
                    a_g.tile[A_ROWS, A_COLS](it, tile_m),
                )
            else:
                copy_dram_to_sram_async_ldmatrix[
                    thread_layout=row_major[
                        NTHREADS // (A_COLS // VEC), A_COLS // VEC
                    ](),
                    simd_size=VEC,
                    swizzle=FRAG_API and not TA,
                ](
                    a_sm.tile[A_ROWS, A_COLS](st, 0),
                    a_g.tile[A_ROWS, A_COLS](tile_m, it),
                )
            comptime if TB:
                copy_dram_to_sram_async_ldmatrix[
                    thread_layout=row_major[
                        NTHREADS // (B_COLS // VEC), B_COLS // VEC
                    ](),
                    simd_size=VEC,
                    swizzle=FRAG_API and (TB or dt != DType.float32),
                ](
                    b_sm.tile[B_ROWS, B_COLS](st, 0),
                    b_g.tile[B_ROWS, B_COLS](tile_n, it),
                )
            else:
                copy_dram_to_sram_async_ldmatrix[
                    thread_layout=row_major[
                        NTHREADS // (B_COLS // VEC), B_COLS // VEC
                    ](),
                    simd_size=VEC,
                    swizzle=FRAG_API and (TB or dt != DType.float32),
                ](
                    b_sm.tile[B_ROWS, B_COLS](st, 0),
                    b_g.tile[B_ROWS, B_COLS](it, tile_n),
                )
        async_copy_commit_group()
        if it >= STAGES - 1:
            async_copy_wait_group(Int32(STAGES - 1))
            barrier()
            var cs = (it - (STAGES - 1)) % STAGES
            var a_st = a_sm.tile[A_ROWS, A_COLS](cs, 0)
            var b_st = b_sm.tile[B_ROWS, B_COLS](cs, 0)
            comptime if FRAG_API:
                # TensorCore's warp-tile API: load every A and B fragment of
                # the warp tile once per k-step, then MI x NI mma.sync.
                comptime for kk in range(BK // MMA_K):
                    comptime assert not TA, "fragment path has no transposed A"
                    mma.load_a[swizzle=make_ldmatrix_swizzle[dt, BK]()](
                        a_st.tile[WM, BK](wm, 0), a_reg, kk
                    )
                    comptime if TB:
                        mma.load_b(b_st.tile[WN, BK](wn, 0), b_reg, kk, wn)
                    else:
                        mma.load_b(b_st.tile[BK, WN](0, wn), b_reg, kk, wn)
                    mma.mma(
                        a_reg.vectorize[1, AF](),
                        b_reg.vectorize[1, BFR](),
                        acc.vectorize[1, CF](),
                    )
            else:
                comptime if TA:
                    var a_t = a_st.transpose()
                    comptime for kk in range(BK // MMA_K):
                        comptime for mi in range(MI):
                            var af = mma.load_a(
                                a_t.tile[16, MMA_K](wm * MI + mi, kk)
                            )
                            comptime for ni in range(NI):
                                comptime idx = mi * NI + ni
                                comptime if TB:
                                    var bf = mma.load_b(
                                        b_st.tile[8, MMA_K](wn * NI + ni, kk)
                                    )
                                    var r = mma.mma_op(
                                        af, bf, acc.tile[1, CF](idx, 0)
                                    )
                                    comptime for e in range(CF):
                                        acc.unsafe_ptr()[
                                            unsafe_offset=idx * CF + e
                                        ] = r.unsafe_ptr()[unsafe_offset=e]
                                else:
                                    var bf = mma.load_b(
                                        b_st.tile[MMA_K, 8](kk, wn * NI + ni)
                                    )
                                    var r = mma.mma_op(
                                        af, bf, acc.tile[1, CF](idx, 0)
                                    )
                                    comptime for e in range(CF):
                                        acc.unsafe_ptr()[
                                            unsafe_offset=idx * CF + e
                                        ] = r.unsafe_ptr()[unsafe_offset=e]
                else:
                    comptime for kk in range(BK // MMA_K):
                        comptime for mi in range(MI):
                            var af = mma.load_a(
                                a_st.tile[16, MMA_K](wm * MI + mi, kk)
                            )
                            comptime for ni in range(NI):
                                comptime idx = mi * NI + ni
                                comptime if TB:
                                    var bf = mma.load_b(
                                        b_st.tile[8, MMA_K](wn * NI + ni, kk)
                                    )
                                    var r = mma.mma_op(
                                        af, bf, acc.tile[1, CF](idx, 0)
                                    )
                                    comptime for e in range(CF):
                                        acc.unsafe_ptr()[
                                            unsafe_offset=idx * CF + e
                                        ] = r.unsafe_ptr()[unsafe_offset=e]
                                else:
                                    var bf = mma.load_b(
                                        b_st.tile[MMA_K, 8](kk, wn * NI + ni)
                                    )
                                    var r = mma.mma_op(
                                        af, bf, acc.tile[1, CF](idx, 0)
                                    )
                                    comptime for e in range(CF):
                                        acc.unsafe_ptr()[
                                            unsafe_offset=idx * CF + e
                                        ] = r.unsafe_ptr()[unsafe_offset=e]
            barrier()

    # Epilogue. The m16n8 accumulator layout gives lane l rows l/4 and l/4+8,
    # columns 2*(l%4)+{0,1} (the PTX mma.sync C layout); the correctness check
    # against cuBLAS guards this mapping. Direct: 2-element stores to global.
    # Staged: cast to dt into shared memory, then 16-byte coalesced stores.
    var lane = t % WARP_SIZE
    var c_base = c_ptr.unsafe_offset(bh * sc)
    var lr = wm * WM + lane // 4
    var lc = wn * WN + (lane % 4) * 2
    comptime if STAGED_EPI:
        barrier()  # the rings are dead; reuse their shared memory
    comptime for mi in range(MI):
        comptime for ni in range(NI):
            comptime idx = (mi + ni * MI) if FRAG_API else (mi * NI + ni)
            var lo = SIMD[DType.float32, 2](
                acc.unsafe_ptr()[unsafe_offset=idx * CF],
                acc.unsafe_ptr()[unsafe_offset=idx * CF + 1],
            ).cast[dt]()
            var hi = SIMD[DType.float32, 2](
                acc.unsafe_ptr()[unsafe_offset=idx * CF + 2],
                acc.unsafe_ptr()[unsafe_offset=idx * CF + 3],
            ).cast[dt]()
            comptime if STAGED_EPI:
                var q = smem.unsafe_ptr().unsafe_offset(
                    (lr + mi * 16) * CS_LD + lc + ni * 8
                )
                q.unsafe_store[width=2](lo)
                q.unsafe_offset(8 * CS_LD).unsafe_store[width=2](hi)
            else:
                var p = c_base.unsafe_offset(
                    (tile_m * BM + lr + mi * 16) * N + tile_n * BN + lc + ni * 8
                )
                p.unsafe_store[width=2](lo)
                p.unsafe_offset(8 * N).unsafe_store[width=2](hi)
    comptime if STAGED_EPI:
        barrier()
        var gbase = c_base.unsafe_offset(tile_m * BM * N + tile_n * BN)
        var e = t * VEC
        while e < BM * BN:
            var r = e // BN
            var col = e % BN
            gbase.unsafe_offset(r * N + col).unsafe_store[width=VEC](
                smem.unsafe_ptr()
                .unsafe_offset(r * CS_LD + col)
                .unsafe_load[width=VEC]()
            )
            e += NTHREADS * VEC


# ===----------------------------------------------------------------------=== #
# Host side
# ===----------------------------------------------------------------------=== #


def _fill[
    dt: DType
](ctx: DeviceContext, buf: DeviceBuffer[dt], n: Int, seed: UInt64) raises:
    var h = ctx.enqueue_create_host_buffer[dt](n)
    ctx.synchronize()
    var s = seed
    for i in range(n):
        s ^= s << 13
        s ^= s >> 7
        s ^= s << 17
        var u = Float32(Int((s >> 40) & 0xFFFF)) / 65535.0 - 0.5
        h.unsafe_ptr()[unsafe_offset=i] = u.cast[dt]()
    buf.enqueue_copy_from(h)
    ctx.synchronize()


def _max_err[
    dt: DType
](
    ctx: DeviceContext,
    ref_buf: DeviceBuffer[dt],
    got: DeviceBuffer[dt],
    n: Int,
) raises -> Tuple[Float64, Float64]:
    """(max |got - ref|, max |ref|). If either buffer holds a NaN or inf, the
    error is returned as NaN so a broken arm cannot look like a perfect one:
    `max` would otherwise silently drop NaN and report an error of 0."""
    var hr = ctx.enqueue_create_host_buffer[dt](n)
    var hg = ctx.enqueue_create_host_buffer[dt](n)
    ref_buf.enqueue_copy_to(hr)
    got.enqueue_copy_to(hg)
    ctx.synchronize()
    var e = Float64(0)
    var m = Float64(0)
    var bad = False
    for i in range(n):
        var r = Float64(hr.unsafe_ptr()[unsafe_offset=i].cast[DType.float64]())
        var g = Float64(hg.unsafe_ptr()[unsafe_offset=i].cast[DType.float64]())
        if not (isfinite(r) and isfinite(g)):
            bad = True
            continue
        e = max(e, abs(g - r))
        m = max(m, abs(r))
    if bad:
        e = nan[DType.float64]()
    return (e, m)


comptime ARM_CUBLAS = 0
comptime ARM_CUBLAS2 = 1
comptime ARM_LINALG = 2
comptime ARM_BMM = 3
comptime ARM_HAL = 4
comptime ARM_LINALG_STATIC = 5


def _arm_name(arm: Int) -> String:
    if arm == ARM_CUBLAS:
        return "cublas"
    if arm == ARM_CUBLAS2:
        return "cublas2"
    if arm == ARM_LINALG:
        return "linalg"
    if arm == ARM_BMM:
        return "bmm"
    if arm == ARM_LINALG_STATIC:
        return "linalg_static"
    return "hal"


def _dt_name[dt: DType]() -> String:
    comptime if dt == DType.bfloat16:
        return "bf16"
    else:
        return "fp32"


def linalg_matmul_static[
    dt: DType, SM: Int, SN: Int, SK: Int
](
    c: MutKernelPtr[dt],
    a: ImmutKernelPtr[dt],
    b: ImmutKernelPtr[dt],
    ctx: DeviceContext,
) raises:
    """Run linalg.matmul[transpose_b=True] on compile-time-shaped tensors."""
    matmul[transpose_b=True](
        TileTensor(c, row_major[SM, SN]()),
        TileTensor(a, row_major[SM, SK]()),
        TileTensor(b, row_major[SN, SK]()),
        ctx=ctx,
    )


def bench_shape[
    dt: DType,
    kind: Int,
    linear: Bool,
    BM: Int,
    BN: Int,
    BK: Int,
    WM: Int,
    WN: Int,
    ST: Int,
    EPI: Bool = True,
    FRAG: Bool = False,
    SM: Int = 0,
    SN: Int = 0,
    SK: Int = 0,
](
    name: String,
    M: Int,
    N: Int,
    K: Int,
    nb: Int,
    ctx: DeviceContext,
    sweep: Bool,
) raises:
    comptime TA = kind == K_TN
    comptime TB = kind == K_NT
    var sa = M * K
    var sb = K * N
    var sc = M * N
    var a = ctx.enqueue_create_buffer[dt](nb * sa)
    var b = ctx.enqueue_create_buffer[dt](nb * sb)
    var c_ref = ctx.enqueue_create_buffer[dt](nb * sc)
    var c_lin = ctx.enqueue_create_buffer[dt](nb * sc)
    var c_bmm = ctx.enqueue_create_buffer[dt](nb * sc)
    var c_hal = ctx.enqueue_create_buffer[dt](nb * sc)
    var c_lst = ctx.enqueue_create_buffer[dt](nb * sc)
    _fill[dt](ctx, a, nb * sa, 0x9E3779B97F4A7C15 + UInt64(M * 7 + K))
    _fill[dt](ctx, b, nb * sb, 0xD1B54A32D192ED03 + UInt64(N * 13 + K))
    var ap = _imm[dt](a)
    var bp = _imm[dt](b)
    var cp_ref = _mut[dt](c_ref)
    var cp_lin = _mut[dt](c_lin)
    var cp_bmm = _mut[dt](c_bmm)
    var cp_hal = _mut[dt](c_hal)
    var cp_lst = _mut[dt](c_lst)

    var hal_k = ctx.compile_function[
        hal_gemm_kernel[dt, TA, TB, BM, BN, BK, WM, WN, ST, EPI, FRAG]
    ]()
    comptime HAL_THREADS = (BM // WM) * (BN // WN) * WARP_SIZE
    var cfg = (
        String(BM)
        + "x"
        + String(BN)
        + "x"
        + String(BK)
        + "_w"
        + String(WM)
        + "x"
        + String(WN)
        + "_s"
        + String(ST)
        + ("_epismem" if EPI else "_epidirect")
        + ("_frag" if FRAG else "")
    )

    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K) * Float64(nb)

    @__allow_legacy_any_origin_fields
    def run(
        arm: Int,
    ) raises {
        ctx,
        ap,
        bp,
        cp_ref,
        cp_lin,
        cp_bmm,
        cp_hal,
        cp_lst,
        hal_k,
        M,
        N,
        K,
        nb,
        sa,
        sb,
        sc,
    }:
        if arm == ARM_CUBLAS or arm == ARM_CUBLAS2:
            comptime if linear:
                # matmul_fwd's cuBLASLt call: out[rows,OC] = in . W^T as
                # col-major m=OC, n=rows, k=C, transA(weight). Epilogue DEFAULT.
                _matmul_cublaslt[dt, transA=True, transB=False](
                    cp_ref,
                    bp,
                    ap,
                    bp,
                    cp_ref,
                    N,
                    M,
                    K,
                    Int32(1),
                    False,
                    ctx,
                )
            else:
                _attn_gemm_batched[dt, dt, dt](
                    ap,
                    bp,
                    cp_ref,
                    M,
                    N,
                    K,
                    sa,
                    sb,
                    sc,
                    TB,
                    nb,
                    ctx,
                    transpose_a=TA,
                )
        elif arm == ARM_LINALG:
            # linalg.matmul: "transpose_a not yet supported" (constraint in
            # 26.8), which is why Metal has its own transposed-A kernel.
            comptime if TA:
                raise Error("linalg arm has no transpose_a")
            for h in range(nb):
                var cc = TileTensor(
                    Span[Scalar[dt], MutAnyOrigin](
                        unsafe_ptr=cp_lin.unsafe_offset(h * sc), length=sc
                    ),
                    row_major(M, N),
                )
                var aa = TileTensor(
                    Span[Scalar[dt], ImmAnyOrigin](
                        unsafe_ptr=ap.unsafe_offset(h * sa), length=sa
                    ),
                    row_major(K if TA else M, M if TA else K),
                )
                var bb = TileTensor(
                    Span[Scalar[dt], ImmAnyOrigin](
                        unsafe_ptr=bp.unsafe_offset(h * sb), length=sb
                    ),
                    row_major(N if TB else K, K if TB else N),
                )
                matmul[transpose_b=TB](cc, aa, bb, ctx=ctx)
        elif arm == ARM_LINALG_STATIC:
            # Same call with compile-time shapes: linalg's multistage
            # tensor-core GEMM requires static N and K (has_static_NK);
            # runtime shapes fall back to vendor BLAS on sm_121.
            comptime if SM > 0:
                linalg_matmul_static[dt, SM, SN, SK](cp_lst, ap, bp, ctx)
            else:
                raise Error("no static shape")
        elif arm == ARM_BMM:
            # linalg.bmm: "transpose_a not yet supported" (constraint in 26.8).
            comptime if TA:
                raise Error("bmm arm has no transpose_a")
            var cc = TileTensor(
                Span[Scalar[dt], MutAnyOrigin](
                    unsafe_ptr=cp_bmm, length=nb * sc
                ),
                row_major(nb, M, N),
            )
            var aa = TileTensor(
                Span[Scalar[dt], ImmAnyOrigin](unsafe_ptr=ap, length=nb * sa),
                row_major(nb, K if TA else M, M if TA else K),
            )
            var bb = TileTensor(
                Span[Scalar[dt], ImmAnyOrigin](unsafe_ptr=bp, length=nb * sb),
                row_major(nb, N if TB else K, K if TB else N),
            )
            batched_matmul[transpose_b=TB](cc, aa, bb, context=ctx)
        else:
            ctx.enqueue_function(
                hal_k,
                ap,
                bp,
                cp_hal,
                Int64(M),
                Int64(N),
                Int64(K),
                Int64(sa),
                Int64(sb),
                Int64(sc),
                grid_dim=(N // BN, M // BM, nb),
                block_dim=(HAL_THREADS,),
            )

    var arms = List[Int]()
    arms.append(ARM_CUBLAS)
    comptime if not TA:
        if not sweep:
            arms.append(ARM_LINALG)
    comptime if not linear and not TA:
        if not sweep:
            arms.append(ARM_BMM)
    comptime if SM > 0:
        if not sweep:
            arms.append(ARM_LINALG_STATIC)
    arms.append(ARM_HAL)
    arms.append(ARM_CUBLAS2)
    var narms = len(arms)
    var rounds = SWEEP_ROUNDS if sweep else ROUNDS

    # Warmup (also produces each arm's output for the correctness check).
    for arm in arms:
        for _ in range(3):
            run(arm)
    ctx.synchronize()
    for arm in arms:
        if arm == ARM_CUBLAS or arm == ARM_CUBLAS2:
            continue
        var got = c_lin if arm == ARM_LINALG else (
            c_bmm if arm
            == ARM_BMM else (c_lst if arm == ARM_LINALG_STATIC else c_hal)
        )
        var em = _max_err[dt](ctx, c_ref, got, nb * sc)
        print(
            "check shape=" + name,
            "dtype=" + _dt_name[dt](),
            "arm=" + _arm_name(arm),
            "hal_cfg=" + cfg,
            "max_abs_err=" + String(em[0]),
            "max_abs_ref=" + String(em[1]),
        )
        if not isfinite(em[0]):
            raise Error(
                "arm "
                + _arm_name(arm)
                + " produced NaN/inf (or ref did) for "
                + name
            )

    # Per-arm launch count so each sample lasts about SAMPLE_TARGET_US.
    var iters = List[Int]()
    for arm in arms:
        ctx.synchronize()
        var t0 = global_perf_counter_ns()
        for _ in range(3):
            run(arm)
        ctx.synchronize()
        var est = Float64(global_perf_counter_ns() - t0) / 3e3
        iters.append(max(5, min(2000, Int(SAMPLE_TARGET_US / max(est, 1.0)))))

    for r in range(rounds):
        for slot in range(narms):
            var ai = (slot + r) % narms
            var arm = arms[ai]
            var n_it = iters[ai]
            ctx.synchronize()
            var t0 = global_perf_counter_ns()
            for _ in range(n_it):
                run(arm)
            ctx.synchronize()
            var us = (
                Float64(global_perf_counter_ns() - t0) / 1e3 / Float64(n_it)
            )
            print(
                "sample shape=" + name,
                "dtype=" + _dt_name[dt](),
                "round=" + String(r),
                "arm=" + _arm_name(arm),
                "hal_cfg=" + cfg,
                "iters=" + String(n_it),
                "us=" + String(us),
                "tflops=" + String(flops / us / 1e6),
            )


def main() raises:
    var ctx = DeviceContext()
    print("device name=" + String(ctx.device().get_name()))
    comptime SWEEP = is_defined["B1_SWEEP"]()
    print(
        "config B=" + String(B),
        "T=" + String(T),
        "NH=" + String(NH),
        "hd=" + String(HD),
        "rounds=" + String(SWEEP_ROUNDS if SWEEP else ROUNDS),
        "sample_target_us=" + String(SAMPLE_TARGET_US),
        "sweep=" + String(SWEEP),
    )
    comptime BT = B * T
    comptime C3 = 3 * C_MODEL
    comptime C4 = 4 * C_MODEL
    comptime if SWEEP:
        # hal tile configs (BM, BN, BK, WM, WN, STAGES, staged epilogue,
        # fragment API).
        comptime for di in range(2):
            comptime dt = DType.bfloat16 if di == 0 else DType.float32
            comptime BKs = 32 if di == 0 else 16
            bench_shape[dt, K_NT, True, 128, 64, BKs, 64, 32, 3, True, False](
                "qkv", BT, C3, C_MODEL, 1, ctx, True
            )
            bench_shape[dt, K_NT, True, 128, 64, BKs, 64, 32, 3, True, True](
                "qkv", BT, C3, C_MODEL, 1, ctx, True
            )
            bench_shape[dt, K_NT, False, 128, 64, BKs, 64, 32, 3, True, True](
                "qkT", T, T, HD, BH, ctx, True
            )
            bench_shape[
                dt, K_NN, False, 64, 64, 64 // (di + 1), 32, 32, 2, True, True
            ]("pv", T, HD, T, BH, ctx, True)
            bench_shape[dt, K_NN, False, 128, 64, BKs, 64, 32, 3, True, True](
                "pv", T, HD, T, BH, ctx, True
            )
            bench_shape[
                dt, K_NT, True, 128, 128, BKs, 64, 32, 3, di == 0, True
            ]("qkv", BT, C3, C_MODEL, 1, ctx, True)
    else:
        comptime for di in range(2):
            comptime dt = DType.bfloat16 if di == 0 else DType.float32
            comptime Q = HAL_QK
            comptime P = HAL_PV
            comptime D = HAL_DKV
            comptime L = HAL_LIN
            comptime QBK = Q[2] if di == 0 else Q[3]
            comptime PBK = P[2] if di == 0 else P[3]
            comptime DBK = D[2] if di == 0 else D[3]
            comptime LBK = L[2] if di == 0 else L[3]
            bench_shape[
                dt, K_NT, False, Q[0], Q[1], QBK, Q[4], Q[5], Q[6], True, Q[7]
            ]("qkT", T, T, HD, BH, ctx, False)
            bench_shape[
                dt, K_NN, False, P[0], P[1], PBK, P[4], P[5], P[6], True, P[7]
            ]("pv", T, HD, T, BH, ctx, False)
            bench_shape[
                dt, K_TN, False, D[0], D[1], DBK, D[4], D[5], D[6], True, D[7]
            ]("dkv", T, HD, T, BH, ctx, False)
            bench_shape[
                dt,
                K_NT,
                True,
                L[0],
                L[1],
                LBK,
                L[4],
                L[5],
                L[6],
                True,
                L[7],
                BT,
                C3,
                C_MODEL,
            ]("qkv", BT, C3, C_MODEL, 1, ctx, False)
            bench_shape[
                dt,
                K_NT,
                True,
                L[0],
                L[1],
                LBK,
                L[4],
                L[5],
                L[6],
                True,
                L[7],
                BT,
                C4,
                C_MODEL,
            ]("fc", BT, C4, C_MODEL, 1, ctx, False)
