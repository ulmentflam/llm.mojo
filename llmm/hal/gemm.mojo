# ===----------------------------------------------------------------------=== #
# hal.gemm: the shared structured-kernel GEMM tile.
#
# C[m, n] = sum_k op_a(A)[m, k] * op_b(B)[k, n]   (row-major, any m, n, k)
#   A is stored [m, k], or [k, m] when `transpose_a`.
#   B is stored [k, n], or [n, k] when `transpose_b`.
#
# `gemm_tile` is one block's work: a BM x BN tile of C at (m0, n0), computed by
# (BM / (16*NUM_M)) * (BN / (16*NUM_N)) warps, each owning a warp tile
# (hal.mma.Mma). `gemm_mainloop` is the same loop with the accumulator left in
# registers (flash attention's QK^T / P.V call it and run their own epilogue).
#
# Backends
#   NVIDIA, STAGES >= 2 and a full-tile problem: a STAGES-deep cp.async ring
#       (16-byte masked loads, one commit group per stage) overlapped with the
#       warp MMAs, then the output tile staged through shared memory so the
#       stores to C are 16 bytes wide (QK^T writes 96 MB per call; a
#       2-element-store epilogue is 1.2-1.4x slower, measured on GB10).
#   NVIDIA ragged shapes, Metal (no async copy: one stage + barrier), and
#       STAGES == 1: element loads with zero fill; correct for every shape.
#   CPU: one worker computes the block tile straight from the operands.
#
# "Full tile" (`_full_tile`): the cp.async loader masks whole rows only, so the
# column extent of each operand tile must lie inside the operand, and row
# strides must keep 16-byte alignment. It is decided at run time, once per
# call, so one kernel serves ragged and aligned shapes.
#
# Why this abstraction. Flash attention's QK^T and P.V need a GEMM whose
# accumulator stays in registers for the softmax epilogue, which cuBLAS
# cannot give, and Metal had 4 near-copy scalar SMEM GEMMs. `gemm_tile` /
# `gemm_mainloop` are those GEMMs written once on `hal.mma`, `hal.tile_io`
# and `hal.pipeline`.
#
# - Why NVIDIA still calls cuBLAS for plain GEMMs: on GB10 the attention
#   GEMMs on hal.gemm measured 0.94-1.00x of cuBLAS (parity within noise), so
#   there is no win to take. fp8 and nvfp4 stay on cuBLASLt too: `TensorCore`
#   has no e2m1 block-scaled shape, and MAX linalg fp8 does not lower on
#   sm_121.
# - Why there is no wgmma / tcgen05 path: sm_120 and sm_121 have only
#   `mma.sync` plus cp.async, so the pipeline overlaps loads with MMAs and
#   nothing more.
# - Why Metal keeps its legacy routes by default: on an M4 Max hal.gemm
#   measured slower than the legacy kernels for every attention GEMM (about
#   1.27x to 4.9x) except fp32 dK/dV at the best tile config (0.966), so it
#   is correct but opt-in there (`-D LLMM_HAL_ATTN_GEMM=1`).
# - Why one run-time `_full_tile` test instead of two kernels: one kernel
#   serves ragged and aligned shapes, and only the aligned case uses the
#   cp.async ring.
# ===----------------------------------------------------------------------=== #

from layout import TileTensor
from layout.layout import col_major, row_major
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import (
    AddressSpace,
    async_copy_commit_group,
    async_copy_wait_group,
)
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import size_of
from std.sys.info import is_apple_gpu, is_nvidia_gpu
from std.utils.coord import Coord, Idx
from layout.layout import Layout

from .mma import Mma
from .tile_io import TileIO

comptime SmemPtr = Pointer[
    UInt8, MutUntrackedOrigin, address_space=AddressSpace.shared
]


@always_inline
def gemm_threads[BM: Int, BN: Int, NUM_M: Int, NUM_N: Int]() -> Int:
    """Threads per GPU block for `gemm_tile`: one warp per warp tile. (Host code
    cannot ask `is_nvidia_gpu()`: it is False on the host. The CPU path runs
    `gemm_tile` with one worker per block tile.)"""
    return (BM // (16 * NUM_M)) * (BN // (16 * NUM_N)) * 32


@always_inline
def _pad[in_type: DType]() -> Int:
    """Row padding (elements) of every stage tile: 16 bytes, which spreads the
    fragment reads of the 8 lane-groups over distinct banks."""
    return 16 // size_of[in_type]()


@always_inline
def _pad_a[in_type: DType, transpose_a: Bool, transpose_b: Bool]() -> Int:
    """A tile padding. Measured on GB10 (bench_attn_gemm.mojo, hal/cuBLAS): it
    helps the NT form (QK^T: bf16 1.13 -> 0.98) and hurts NN and TN (P.V
    0.995 -> 1.2-1.3), so it is on only for A non-transposed with B
    transposed."""
    return _pad[in_type]() if (transpose_b and not transpose_a) else 0


@always_inline
def _pad_b[in_type: DType, transpose_b: Bool]() -> Int:
    return _pad[in_type]() if transpose_b else 0


@always_inline
def _a_slot[in_type: DType, BM: Int, BK: Int]() -> Int:
    """Elements of one A stage (the larger of the [BM, BK] and [BK, BM] forms).
    """
    return max(BM * (BK + _pad[in_type]()), BK * (BM + _pad[in_type]()))


@always_inline
def _b_slot[in_type: DType, BN: Int, BK: Int]() -> Int:
    return max(BK * (BN + _pad[in_type]()), BN * (BK + _pad[in_type]()))


@always_inline
def gemm_ring_bytes[
    in_type: DType, BM: Int, BN: Int, BK: Int, STAGES: Int
]() -> Int:
    """Shared-memory bytes of the A/B stage ring (one stage off NVIDIA)."""
    # Only NVIDIA runs a ring deeper than one stage (no async copy elsewhere).
    comptime ring = STAGES if (is_nvidia_gpu() and STAGES >= 2) else 1
    return (
        ring
        * (_a_slot[in_type, BM, BK]() + _b_slot[in_type, BN, BK]())
        * size_of[in_type]()
    )


@always_inline
def gemm_smem_bytes[
    in_type: DType, BM: Int, BN: Int, BK: Int, STAGES: Int
]() -> Int:
    """Shared-memory bytes `gemm_tile` uses: the ring, reused by the staged
    output tile when that is larger. A caller that runs its own epilogue after
    `gemm_mainloop` budgets `gemm_ring_bytes` plus its own buffers."""
    return max(
        gemm_ring_bytes[in_type, BM, BN, BK, STAGES](),
        BM * BN * size_of[DType.float32](),
    )


@always_inline
def _full_tile[
    BM: Int,
    BN: Int,
    BK: Int,
    VEC: Int,
    transpose_a: Bool,
    transpose_b: Bool,
](
    a: TileTensor[...],
    b: TileTensor[...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
) -> Bool:
    var ok = (Int(a.dim[1]()) % VEC == 0) and (Int(b.dim[1]()) % VEC == 0)
    ok = (
        ok
        and (Int(a.unsafe_ptr()) % 16 == 0)
        and (Int(b.unsafe_ptr()) % 16 == 0)
    )
    comptime if transpose_a:
        ok = ok and (m0 + BM <= m)  # A tile [BK, BM]: columns are m
    else:
        ok = ok and (k % BK == 0)  # A tile [BM, BK]: columns are k
    comptime if transpose_b:
        ok = ok and (k % BK == 0)  # B tile [BN, BK]: columns are k
    else:
        ok = ok and (n0 + BN <= n)  # B tile [BK, BN]: columns are n
    return ok


@always_inline
def _slow_load[
    dt: DType, R: Int, C: Int
](
    dst: TileTensor[mut=True, dt, address_space=AddressSpace.shared, ...],
    src: TileTensor[dt, ...],
    r0: Int,
    c0: Int,
    rows: Int,
    cols: Int,
    tid: Int,
    nthreads: Int,
):
    """dst[r, c] = src[r0 + r, c0 + c] for r < rows and c < cols, else zero."""
    var i = tid
    while i < R * C:
        var r = i // C
        var cc = i % C
        var v = rebind[dst.ElementType](SIMD[dst.dtype, dst.element_size](0))
        if r < rows and cc < cols:
            v = rebind[dst.ElementType](src[r0 + r, c0 + cc])
        dst[r, cc] = v
        i += nthreads


@always_inline
def _issue[
    in_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NTHREADS: Int,
    RING: Int,
    transpose_a: Bool,
    transpose_b: Bool,
](
    base: Pointer[
        Scalar[in_type], MutUntrackedOrigin, address_space=AddressSpace.shared
    ],
    a: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    b: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    full: Bool,
    stage: Int,
    kb: Int,
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    """Load K block `kb` of A and B into ring slot `stage`."""
    comptime VEC = 16 // size_of[in_type]()
    comptime AR = BK if transpose_a else BM
    comptime AC = BM if transpose_a else BK
    comptime BR = BN if transpose_b else BK
    comptime BC = BK if transpose_b else BN
    var tid = Int(thread_idx.x)
    var k0 = kb * BK
    comptime PADA = _pad_a[in_type, transpose_a, transpose_b]()
    comptime PADB = _pad_b[in_type, transpose_b]()
    comptime ASLOT = _a_slot[in_type, BM, BK]()
    comptime BSLOT = _b_slot[in_type, BN, BK]()
    var a_s = TileTensor(
        base.unsafe_offset(stage * ASLOT),
        Layout(Coord(Idx[AR], Idx[AC]), Coord(Idx[AC + PADA], Idx[1])),
    )
    var b_s = TileTensor(
        base.unsafe_offset(RING * ASLOT + stage * BSLOT),
        Layout(Coord(Idx[BR], Idx[BC]), Coord(Idx[BC + PADB], Idx[1])),
    )
    comptime if is_nvidia_gpu():
        if full:
            comptime ATC = AC // VEC
            comptime BTC = BC // VEC
            comptime assert NTHREADS % ATC == 0 and AR % (NTHREADS // ATC) == 0
            comptime assert NTHREADS % BTC == 0 and BR % (NTHREADS // BTC) == 0
            comptime if transpose_a:
                var src = a.tile[AR, AC](kb, m0 // BM)
                TileIO.load[row_major[NTHREADS // ATC, ATC]()](
                    a_s.vectorize[1, VEC](),
                    src.vectorize[1, VEC](),
                    min(BK, k - k0),
                )
            else:
                var src = a.tile[AR, AC](m0 // BM, kb)
                TileIO.load[row_major[NTHREADS // ATC, ATC]()](
                    a_s.vectorize[1, VEC](),
                    src.vectorize[1, VEC](),
                    min(BM, m - m0),
                )
            comptime if transpose_b:
                var src = b.tile[BR, BC](n0 // BN, kb)
                TileIO.load[row_major[NTHREADS // BTC, BTC]()](
                    b_s.vectorize[1, VEC](),
                    src.vectorize[1, VEC](),
                    min(BN, n - n0),
                )
            else:
                var src = b.tile[BR, BC](kb, n0 // BN)
                TileIO.load[row_major[NTHREADS // BTC, BTC]()](
                    b_s.vectorize[1, VEC](),
                    src.vectorize[1, VEC](),
                    min(BK, k - k0),
                )
            return
    comptime if transpose_a:
        _slow_load[in_type, AR, AC](
            a_s, a, k0, m0, min(BK, k - k0), min(BM, m - m0), tid, NTHREADS
        )
    else:
        _slow_load[in_type, AR, AC](
            a_s, a, m0, k0, min(BM, m - m0), min(BK, k - k0), tid, NTHREADS
        )
    comptime if transpose_b:
        _slow_load[in_type, BR, BC](
            b_s, b, n0, k0, min(BN, n - n0), min(BK, k - k0), tid, NTHREADS
        )
    else:
        _slow_load[in_type, BR, BC](
            b_s, b, k0, n0, min(BK, k - k0), min(BN, n - n0), tid, NTHREADS
        )


@always_inline
def _warp_mma[
    in_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    RING: Int,
    transpose_a: Bool,
    transpose_b: Bool,
](
    mm: Mma[in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b],
    mut acc: Mma[
        in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b
    ].Acc,
    base: Pointer[
        Scalar[in_type], MutUntrackedOrigin, address_space=AddressSpace.shared
    ],
    stage: Int,
    wm: Int,
    wn: Int,
):
    comptime WM = 16 * NUM_M
    comptime WN = 16 * NUM_N
    comptime PADA = _pad_a[in_type, transpose_a, transpose_b]()
    comptime PADB = _pad_b[in_type, transpose_b]()
    comptime ASLOT = _a_slot[in_type, BM, BK]()
    comptime BSLOT = _b_slot[in_type, BN, BK]()
    var a_ptr = base.unsafe_offset(stage * ASLOT)
    var b_ptr = base.unsafe_offset(RING * ASLOT + stage * BSLOT)
    comptime if transpose_a:
        # stored [BK, BM] row-major == [BM, BK] with strides (1, BM)
        var a_s = TileTensor(
            a_ptr,
            Layout(Coord(Idx[BM], Idx[BK]), Coord(Idx[1], Idx[BM + PADA])),
        )
        var av = a_s.tile[WM, BK](wm, 0)
        comptime if transpose_b:
            var b_s = TileTensor(
                b_ptr,
                Layout(Coord(Idx[BN], Idx[BK]), Coord(Idx[BK + PADB], Idx[1])),
            )
            mm.mma(acc, av, b_s.tile[WN, BK](wn, 0))
        else:
            var b_s = TileTensor(
                b_ptr,
                Layout(Coord(Idx[BK], Idx[BN]), Coord(Idx[BN + PADB], Idx[1])),
            )
            mm.mma(acc, av, b_s.tile[BK, WN](0, wn))
    else:
        var a_s = TileTensor(
            a_ptr,
            Layout(Coord(Idx[BM], Idx[BK]), Coord(Idx[BK + PADA], Idx[1])),
        )
        var av = a_s.tile[WM, BK](wm, 0)
        comptime if transpose_b:
            var b_s = TileTensor(
                b_ptr,
                Layout(Coord(Idx[BN], Idx[BK]), Coord(Idx[BK + PADB], Idx[1])),
            )
            mm.mma(acc, av, b_s.tile[WN, BK](wn, 0))
        else:
            var b_s = TileTensor(
                b_ptr,
                Layout(Coord(Idx[BK], Idx[BN]), Coord(Idx[BN + PADB], Idx[1])),
            )
            mm.mma(acc, av, b_s.tile[BK, WN](0, wn))


@always_inline
def _mainloop_gpu[
    in_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    transpose_a: Bool,
    transpose_b: Bool,
    STAGES: Int,
](
    mm: Mma[in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b],
    mut acc: Mma[
        in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b
    ].Acc,
    smem: SmemPtr,
    a: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    b: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    comptime WM = 16 * NUM_M
    comptime WN = 16 * NUM_N
    comptime WARPS_N = BN // WN
    comptime NTHREADS = (BM // WM) * WARPS_N * 32
    comptime VEC = 16 // size_of[in_type]()
    comptime PIPE = is_nvidia_gpu() and STAGES >= 2
    comptime RING = STAGES if PIPE else 1
    var warp = Int(thread_idx.x) // 32
    var wm = warp // WARPS_N
    var wn = warp % WARPS_N
    var base = smem.unsafe_bitcast[Scalar[in_type]]()
    var nk = ceildiv(k, BK)
    var full = _full_tile[BM, BN, BK, VEC, transpose_a, transpose_b](
        a, b, m0, n0, m, n, k
    )
    comptime if PIPE:
        comptime for s in range(STAGES - 1):
            if s < nk:
                _issue[
                    in_type,
                    BM,
                    BN,
                    BK,
                    NTHREADS,
                    RING,
                    transpose_a,
                    transpose_b,
                ](base, a, b, full, s, s, m0, n0, m, n, k)
            async_copy_commit_group()
        for kb in range(nk):
            async_copy_wait_group(Int32(STAGES - 2))
            barrier()  # slot (kb-1) % STAGES is free; stage kb is visible
            var nx = kb + STAGES - 1
            if nx < nk:
                _issue[
                    in_type,
                    BM,
                    BN,
                    BK,
                    NTHREADS,
                    RING,
                    transpose_a,
                    transpose_b,
                ](base, a, b, full, nx % STAGES, nx, m0, n0, m, n, k)
            async_copy_commit_group()
            _warp_mma[
                in_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                RING,
                transpose_a,
                transpose_b,
            ](mm, acc, base, kb % STAGES, wm, wn)
        async_copy_wait_group(Int32(0))
        barrier()
    else:
        for kb in range(nk):
            _issue[
                in_type, BM, BN, BK, NTHREADS, RING, transpose_a, transpose_b
            ](base, a, b, full, 0, kb, m0, n0, m, n, k)
            comptime if is_nvidia_gpu():
                async_copy_commit_group()
                async_copy_wait_group(Int32(0))
            barrier()
            _warp_mma[
                in_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                RING,
                transpose_a,
                transpose_b,
            ](mm, acc, base, 0, wm, wn)
            barrier()


@always_inline
def _mainloop_cpu[
    in_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    transpose_a: Bool,
    transpose_b: Bool,
](
    mm: Mma[in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b],
    a: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    b: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    c: TileTensor[mut=True, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    """CPU: one worker, no SMEM; MMA straight from the operands (a transposed A
    is read through a column-major view of the same memory)."""
    comptime WM = 16 * NUM_M
    comptime WN = 16 * NUM_N
    for wm in range(BM // WM):
        for wn in range(BN // WN):
            var acc = mm.zero()
            var r0 = m0 + wm * WM
            var c0 = n0 + wn * WN
            var rows = min(WM, m - r0)
            var cols = min(WN, n - c0)
            if rows > 0 and cols > 0:
                var k0 = 0
                while k0 < k:
                    comptime if transpose_a:
                        var a_view = TileTensor(a.unsafe_ptr(), col_major(m, k))
                        var av = a_view.tile[WM, BK](r0 // WM, k0 // BK)
                        comptime if transpose_b:
                            var bv = b.tile[WN, BK](c0 // WN, k0 // BK)
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                        else:
                            var bv = b.tile[BK, WN](k0 // BK, c0 // WN)
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                    else:
                        var av = a.tile[WM, BK](r0 // WM, k0 // BK)
                        comptime if transpose_b:
                            var bv = b.tile[WN, BK](c0 // WN, k0 // BK)
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                        else:
                            var bv = b.tile[BK, WN](k0 // BK, c0 // WN)
                            mm.mma_bounded(acc, av, bv, rows, cols, k - k0)
                    k0 += BK
                for r in range(rows):
                    for cc in range(cols):
                        c[r0 + r, c0 + cc] = rebind[c.ElementType](
                            SIMD[c.dtype, 1](acc.c[r * WN + cc].cast[c.dtype]())
                        )


@always_inline
def gemm_mainloop[
    in_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    *,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    STAGES: Int = 1,
](
    mm: Mma[in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b],
    mut acc: Mma[
        in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b
    ].Acc,
    a: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    b: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    """acc += op_a(A)[m0:m0+BM, :] . op_b(B)[:, n0:n0+BN] for this warp's tile
    (warp (wm, wn) = (warp // WARPS_N, warp % WARPS_N), WARPS_N = BN / (16 *
    NUM_N)). GPU only: every thread of the block calls together (it barriers
    and owns `gemm_ring_bytes` of shared memory). The accumulator layout is
    `Mma`'s; run any epilogue through `mm`."""
    comptime assert BM % (16 * NUM_M) == 0 and BN % (16 * NUM_N) == 0
    comptime assert BK % 16 == 0
    comptime ring = gemm_ring_bytes[in_type, BM, BN, BK, STAGES]()
    var smem = stack_allocation[
        ring, UInt8, alignment=128, address_space=AddressSpace.shared
    ]()
    _mainloop_gpu[
        in_type,
        BM,
        BN,
        BK,
        NUM_M,
        NUM_N,
        transpose_a,
        transpose_b,
        STAGES,
    ](mm, acc, smem, a, b, m0, n0, m, n, k)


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
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    STAGES: Int = 1,
](
    a: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    b: TileTensor[in_type, address_space=AddressSpace.generic, ...],
    c: TileTensor[mut=True, out_type, ...],
    m0: Int,
    n0: Int,
    m: Int,
    n: Int,
    k: Int,
):
    """Compute C[m0:m0+BM, n0:n0+BN] of op_a(A) . op_b(B) (row-major operands:
    A [m,k] or [k,m], B [k,n] or [n,k], C [m,n]); accumulation is fp32, C is
    cast to `out_type` on store.

    Every thread of the block must call this together (it barriers). On GPU a
    full tile with STAGES >= 2 on NVIDIA runs the cp.async ring; the output is
    always staged through shared memory (fp32 [BM, BN]) so global stores are
    16 bytes wide where C allows, element-wise otherwise.
    """
    comptime assert BM % (16 * NUM_M) == 0 and BN % (16 * NUM_N) == 0
    comptime assert BK % 16 == 0
    comptime WM = 16 * NUM_M
    comptime WN = 16 * NUM_N
    var mm = Mma[
        in_type, DType.float32, NUM_M, NUM_N, transpose_b=transpose_b
    ]()

    comptime if is_nvidia_gpu() or is_apple_gpu():
        comptime WARPS_N = BN // WN
        comptime NTHREADS = (BM // WM) * WARPS_N * 32
        comptime SMEM = gemm_smem_bytes[in_type, BM, BN, BK, STAGES]()
        var smem = stack_allocation[
            SMEM, UInt8, alignment=128, address_space=AddressSpace.shared
        ]()
        var acc = mm.zero()
        _mainloop_gpu[
            in_type,
            BM,
            BN,
            BK,
            NUM_M,
            NUM_N,
            transpose_a,
            transpose_b,
            STAGES,
        ](mm, acc, smem, a, b, m0, n0, m, n, k)
        var tid = Int(thread_idx.x)
        var warp = tid // 32
        var wm = warp // WARPS_N
        var wn = warp % WARPS_N
        barrier()  # every warp is done reading the ring
        var c_s = TileTensor(
            smem.unsafe_bitcast[Float32](), row_major[BM, BN]()
        )
        mm.store_bounded(acc, c_s.tile[WM, WN](wm, wn), WM, WN)
        barrier()
        var rows_valid = min(BM, m - m0)
        var cols_valid = min(BN, n - n0)
        var ldc = Int(c.dim[1]())
        var cbase = c.unsafe_ptr().unsafe_offset(m0 * ldc + n0)
        var sbase = smem.unsafe_bitcast[Float32]()
        comptime VO = 16 // size_of[out_type]()
        if (
            cols_valid == BN
            and ldc % VO == 0
            and Int(cbase) % 16 == 0
            and BN % VO == 0
        ):
            var e = tid * VO
            while e < BM * BN:
                var r = e // BN
                if r < rows_valid:
                    cbase.unsafe_offset(r * ldc + e % BN).unsafe_store[
                        width=VO
                    ](
                        sbase.unsafe_offset(e)
                        .unsafe_load[width=VO]()
                        .cast[out_type]()
                    )
                e += NTHREADS * VO
        else:
            var e = tid
            while e < BM * BN:
                var r = e // BN
                var cc = e % BN
                if r < rows_valid and cc < cols_valid:
                    cbase[unsafe_offset=r * ldc + cc] = sbase[
                        unsafe_offset=e
                    ].cast[out_type]()
                e += NTHREADS
    else:
        _mainloop_cpu[
            in_type,
            BM,
            BN,
            BK,
            NUM_M,
            NUM_N,
            transpose_a,
            transpose_b,
        ](mm, a, b, c, m0, n0, m, n, k)


def gemm_kernel[
    in_type: DType,
    out_type: DType,
    BM: Int,
    BN: Int,
    BK: Int,
    NUM_M: Int,
    NUM_N: Int,
    transpose_a: Bool,
    transpose_b: Bool,
    STAGES: Int,
](
    a_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    b_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    c_ptr: Pointer[Scalar[out_type], MutAnyOrigin],
    m: Int64,
    n: Int64,
    k: Int64,
    a_stride: Int64,
    b_stride: Int64,
    c_stride: Int64,
):
    """grid = (ceil(n/BN), ceil(m/BM), batch), block = gemm_threads. Batch
    `block_idx.z` offsets the operands by the three element strides (0 for a
    plain GEMM). Row-major A [m,k] ([k,m] if transpose_a), C [m,n]; B [k,n]
    ([n,k] if transpose_b)."""
    var z = Int(block_idx.z)
    var mi = Int(m)
    var ni = Int(n)
    var ki = Int(k)
    var ap = a_ptr.unsafe_offset(z * Int(a_stride))
    var bp = b_ptr.unsafe_offset(z * Int(b_stride))
    var cp = c_ptr.unsafe_offset(z * Int(c_stride))
    var c = TileTensor(cp, row_major(mi, ni))
    comptime if transpose_a:
        var a = TileTensor(ap, row_major(ki, mi))
        comptime if transpose_b:
            var b = TileTensor(bp, row_major(ni, ki))
            gemm_tile[
                in_type,
                out_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                transpose_a=True,
                transpose_b=True,
                STAGES=STAGES,
            ](a, b, c, Int(block_idx.y) * BM, Int(block_idx.x) * BN, mi, ni, ki)
        else:
            var b = TileTensor(bp, row_major(ki, ni))
            gemm_tile[
                in_type,
                out_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                transpose_a=True,
                transpose_b=False,
                STAGES=STAGES,
            ](a, b, c, Int(block_idx.y) * BM, Int(block_idx.x) * BN, mi, ni, ki)
    else:
        var a = TileTensor(ap, row_major(mi, ki))
        comptime if transpose_b:
            var b = TileTensor(bp, row_major(ni, ki))
            gemm_tile[
                in_type,
                out_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                transpose_a=False,
                transpose_b=True,
                STAGES=STAGES,
            ](a, b, c, Int(block_idx.y) * BM, Int(block_idx.x) * BN, mi, ni, ki)
        else:
            var b = TileTensor(bp, row_major(ki, ni))
            gemm_tile[
                in_type,
                out_type,
                BM,
                BN,
                BK,
                NUM_M,
                NUM_N,
                transpose_a=False,
                transpose_b=False,
                STAGES=STAGES,
            ](a, b, c, Int(block_idx.y) * BM, Int(block_idx.x) * BN, mi, ni, ki)


def gemm_batched[
    in_type: DType,
    out_type: DType,
    *,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    BM: Int = 64,
    BN: Int = 64,
    BK: Int = 32,
    NUM_M: Int = 2,
    NUM_N: Int = 2,
    STAGES: Int = 1,
](
    ctx: DeviceContext,
    a_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    b_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    c_ptr: Pointer[Scalar[out_type], MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
    batch: Int,
    a_stride: Int,
    b_stride: Int,
    c_stride: Int,
) raises:
    """Host launch: `batch` independent GEMMs, operand b at element offset
    b * stride. Enqueued on `ctx`'s stream (no synchronize)."""
    var kern = ctx.compile_function[
        gemm_kernel[
            in_type,
            out_type,
            BM,
            BN,
            BK,
            NUM_M,
            NUM_N,
            transpose_a,
            transpose_b,
            STAGES,
        ]
    ]()
    ctx.enqueue_function(
        kern,
        a_ptr,
        b_ptr,
        c_ptr,
        Int64(m),
        Int64(n),
        Int64(k),
        Int64(a_stride),
        Int64(b_stride),
        Int64(c_stride),
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM), batch),
        block_dim=gemm_threads[BM, BN, NUM_M, NUM_N](),
    )


def gemm[
    in_type: DType,
    out_type: DType,
    *,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    BM: Int = 64,
    BN: Int = 64,
    BK: Int = 32,
    NUM_M: Int = 2,
    NUM_N: Int = 2,
    STAGES: Int = 1,
](
    ctx: DeviceContext,
    a_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    b_ptr: Pointer[Scalar[in_type], MutAnyOrigin],
    c_ptr: Pointer[Scalar[out_type], MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Host launch of one GEMM on a GPU context."""
    gemm_batched[
        in_type,
        out_type,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        BM=BM,
        BN=BN,
        BK=BK,
        NUM_M=NUM_M,
        NUM_N=NUM_N,
        STAGES=STAGES,
    ](ctx, a_ptr, b_ptr, c_ptr, m, n, k, 1, 0, 0, 0)
