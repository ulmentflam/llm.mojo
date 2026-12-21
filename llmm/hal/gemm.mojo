# ===----------------------------------------------------------------------=== #
# hal.gemm: the shared structured-kernel GEMM tile. REFERENCE BODY (hal-v1).
#
# C[m, n] = sum_k A[m, k] * B[k, n]      (B is [n, k] when transpose_b)
#
# `gemm_tile` is one block's work: a BM x BN tile of C at (m0, n0), computed by
# (BM / (16*NUM_M)) * (BN / (16*NUM_N)) warps, each owning a warp tile
# (hal.mma.Mma). Single stage: every BK step loads the A and B tiles to SMEM
# (masked, zero-filled), barriers, and runs the warp MMAs. It is correct for
# any m, n, k (ragged tiles included) and deliberately NOT fast: C2 owns this
# file after hal-v1 (pipelining, ldmatrix, swizzle, cp.async, epilogues).
#
# CPU: one worker computes the whole block tile directly from the operands.
#
# `gemm_kernel` + `gemm` wrap it for tests and for callers that just want a
# GEMM on any target.
# ===----------------------------------------------------------------------=== #

from layout import TileTensor
from layout.layout import row_major
from layout.tile_tensor import stack_allocation as tile_stack_allocation
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys.info import is_apple_gpu, is_nvidia_gpu

from .mma import Mma


@always_inline
def gemm_threads[BM: Int, BN: Int, NUM_M: Int, NUM_N: Int]() -> Int:
    """Threads per GPU block for `gemm_tile`: one warp per warp tile. (Host code
    cannot ask `is_nvidia_gpu()`: it is False on the host. The CPU path runs
    `gemm_tile` with one worker per block tile.)"""
    return (BM // (16 * NUM_M)) * (BN // (16 * NUM_N)) * 32


@always_inline
def gemm_tile[
    in_type: DType,
    out_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    *,
    transpose_b: Bool = False,
    STAGES: Int = 1,
](
    a: TileTensor[in_type, ...],
    b: TileTensor[in_type, ...],
    c: TileTensor[mut=True, out_type, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    """Compute C[m0:m0+BM, n0:n0+BN] for a [m, k] x [k, n] (or [n, k]) GEMM.

    Every thread of the block must call this together (it barriers). `STAGES`
    is accepted for the final signature; the reference runs single-stage.
    """
    comptime assert BM % (16 * NUM_M) == 0 and BN % (16 * NUM_N) == 0
    comptime assert BK % 16 == 0
    comptime WM = 16 * NUM_M
    comptime WN = 16 * NUM_N
    comptime WARPS_N = BN // WN
    var mm = Mma[in_type, out_type, NUM_M, NUM_N, transpose_b=transpose_b]()

    comptime if is_nvidia_gpu() or is_apple_gpu():
        _gemm_gpu[
            in_type,
            out_type,
            NUM_M,
            NUM_N,
            BM,
            BN,
            BK,
            WM,
            WN,
            WARPS_N,
            transpose_b,
        ](mm, a, b, c, m0, n0, m, n, k)
    else:
        # CPU: one worker, no SMEM; MMA straight from the operands.
        for wm in range(BM // WM):
            for wn in range(BN // WN):
                var acc = mm.zero()
                var rows = min(WM, m - (m0 + wm * WM))
                var cols = min(WN, n - (n0 + wn * WN))
                if rows > 0 and cols > 0:
                    var k0 = 0
                    while k0 < k:
                        var av = a.tile[WM, BK]((m0 + wm * WM) // WM, k0 // BK)
                        comptime if transpose_b:
                            var bv = b.tile[WN, BK](
                                (n0 + wn * WN) // WN, k0 // BK
                            )
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                        else:
                            var bv = b.tile[BK, WN](
                                k0 // BK, (n0 + wn * WN) // WN
                            )
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                        k0 += BK
                    var cv = c.tile[WM, WN](
                        (m0 + wm * WM) // WM, (n0 + wn * WN) // WN
                    )
                    mm.store_bounded(acc, cv, rows, cols)


@always_inline
def _gemm_gpu[
    in_type: DType,
    out_type: DType,
    NUM_M: Int,
    NUM_N: Int,
    BM: Int,
    BN: Int,
    BK: Int,
    WM: Int,
    WN: Int,
    WARPS_N: Int,
    transpose_b: Bool,
](
    mm: Mma[in_type, out_type, NUM_M, NUM_N, transpose_b=transpose_b],
    a: TileTensor[in_type, ...],
    b: TileTensor[in_type, ...],
    c: TileTensor[mut=True, out_type, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    var a_s = tile_stack_allocation[in_type, address_space=AddressSpace.shared](
        row_major[BM, BK]()
    )
    var b_raw = stack_allocation[
        BK * BN, in_type, address_space=AddressSpace.shared
    ]()
    var tid = Int(thread_idx.x)
    var nthreads = (BM // WM) * WARPS_N * 32
    var warp = tid // 32
    var wm = warp // WARPS_N
    var wn = warp % WARPS_N
    var acc = mm.zero()
    var k0 = 0
    while k0 < k:
        # A tile [BM, BK]: rows >= m and cols >= k zero-filled
        var i = tid
        while i < BM * BK:
            var r = i // BK
            var cc = i % BK
            var v = rebind[a_s.ElementType](
                SIMD[a_s.dtype, a_s.element_size](0)
            )
            if m0 + r < m and k0 + cc < k:
                v = rebind[a_s.ElementType](a[m0 + r, k0 + cc])
            a_s[r, cc] = v
            i += nthreads
        # B tile
        comptime if transpose_b:
            var b_s = TileTensor(b_raw, row_major[BN, BK]())
            i = tid
            while i < BN * BK:
                var r = i // BK
                var cc = i % BK
                var v = rebind[b_s.ElementType](
                    SIMD[b_s.dtype, b_s.element_size](0)
                )
                if n0 + r < n and k0 + cc < k:
                    v = rebind[b_s.ElementType](b[n0 + r, k0 + cc])
                b_s[r, cc] = v
                i += nthreads
        else:
            var b_s = TileTensor(b_raw, row_major[BK, BN]())
            i = tid
            while i < BK * BN:
                var r = i // BN
                var cc = i % BN
                var v = rebind[b_s.ElementType](
                    SIMD[b_s.dtype, b_s.element_size](0)
                )
                if k0 + r < k and n0 + cc < n:
                    v = rebind[b_s.ElementType](b[k0 + r, n0 + cc])
                b_s[r, cc] = v
                i += nthreads
        barrier()
        var av = a_s.tile[WM, BK](wm, 0)
        comptime if transpose_b:
            var b_s = TileTensor(b_raw, row_major[BN, BK]())
            var bv = b_s.tile[WN, BK](wn, 0)
            mm.mma(acc, av, bv)
        else:
            var b_s = TileTensor(b_raw, row_major[BK, BN]())
            var bv = b_s.tile[BK, WN](0, wn)
            mm.mma(acc, av, bv)
        barrier()
        k0 += BK
    var rows = min(WM, m - (m0 + wm * WM))
    var cols = min(WN, n - (n0 + wn * WN))
    if rows > 0 and cols > 0:
        var cv = c.tile[WM, WN]((m0 + wm * WM) // WM, (n0 + wn * WN) // WN)
        mm.store_bounded(acc, cv, rows, cols)


def gemm_kernel[
    in_type: DType,
    out_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    transpose_b: Bool,
](
    a_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    b_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    c_ptr: Pointer[Scalar[out_type], MutAnyOrigin],
    m: Int64,
    n: Int64,
    k: Int64,
):
    """grid = (ceil(n/BN), ceil(m/BM)), block = gemm_threads. Row-major A [m,k],
    C [m,n]; B [k,n] or [n,k] when transpose_b."""
    var a = TileTensor(a_ptr, row_major(Int(m), Int(k)))
    var c = TileTensor(c_ptr, row_major(Int(m), Int(n)))
    comptime if transpose_b:
        var b = TileTensor(b_ptr, row_major(Int(n), Int(k)))
        gemm_tile[
            in_type, out_type, BM, BN, BK, NUM_M, NUM_N, transpose_b=True
        ](
            a,
            b,
            c,
            Int(block_idx.y) * BM,
            Int(block_idx.x) * BN,
            Int(m),
            Int(n),
            Int(k),
        )
    else:
        var b = TileTensor(b_ptr, row_major(Int(k), Int(n)))
        gemm_tile[
            in_type, out_type, BM, BN, BK, NUM_M, NUM_N, transpose_b=False
        ](
            a,
            b,
            c,
            Int(block_idx.y) * BM,
            Int(block_idx.x) * BN,
            Int(m),
            Int(n),
            Int(k),
        )


def gemm[
    in_type: DType,
    out_type: DType,
    *,
    transpose_b: Bool = False,
    BM: Int = 64,
    BN: Int = 64,
    BK: Int = 32,
    NUM_M: Int = 2,
    NUM_N: Int = 2,
](
    ctx: DeviceContext,
    a_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    b_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    c_ptr: Pointer[Scalar[out_type], MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Host launch of the reference GEMM on a GPU context."""
    var kern = ctx.compile_function[
        gemm_kernel[in_type, out_type, BM, BN, BK, NUM_M, NUM_N, transpose_b]
    ]()
    ctx.enqueue_function(
        kern,
        a_ptr,
        b_ptr,
        c_ptr,
        Int64(m),
        Int64(n),
        Int64(k),
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
        block_dim=gemm_threads[BM, BN, NUM_M, NUM_N](),
    )
