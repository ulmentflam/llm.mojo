# ===----------------------------------------------------------------------=== #
# hal.mma: the warp-level matrix-multiply atom.
#
# Recipes are written in 16x16x16 warp tiles and never see a fragment layout.
#   NVIDIA sm_120/121: `mma.sync` m16n8k16 (bf16/fp16) or m16n8k8 (fp32 via
#       TF32), through max.gpu.compute.mma. Two n-halves make a 16x16 tile.
#       Fragment loads are element reads through the TileTensor (any layout,
#       SMEM or DRAM), so this is slow-but-correct; ldmatrix/swizzled loads
#       could replace them behind the same signatures.
#   Apple (Metal 4): simdgroup_matrix 8x8x8 (`_mma_apple_8x8`), four per 16x16
#       tile step. NOT the 16x16x16 MmaOpApple: that needs GPUFamily10 (M5+)
#       and fails pipeline creation on M4 (family 9). Fragments are element
#       reads with the simdgroup_matrix lane map (see `_apple_rc`);
#       tests/mac/pa_mma_apple.mojo checks that map on the device.
#       The accumulator keeps the SIMD[out, 8] per 16x16 tile shape: lanes
#       [2s, 2s+1] are the 8x8 sub-tile s = (s // 2, s % 2) (row block, col block).
#       Verified on an M4 Max (tests/mac/pa_mma_apple.mojo, zero error).
#   CPU: one worker owns the whole tile; scalar fp32-accumulating loops.
#
# `Acc` is opaque. Epilogues go through `store_apply`, which is portable. The
# register-level `acc_apply` exists on NVIDIA and CPU only: Modular does not
# expose the Apple fragment element -> (row, col) map, so on Metal a recipe
# that needs per-element register access (online softmax) stages through
# SMEM with `store`.
#
# Why this abstraction. MMA is where the backends differ most: fragment
# layout, instruction shape and accumulator ownership are all different, so
# before the hal the 4 Metal attention GEMMs were scalar-FMA near-copies and
# NVIDIA had no hand-written MMA GEMM at all (every NVIDIA GEMM went
# through cuBLAS or cuBLASLt).
#
# - Why a warp-level atom and an opaque `Acc`: the recipe (K loop, masking,
#   epilogue math) is identical across backends; only the register layout
#   differs. Hiding it behind `Acc` lets one flash-attention or GEMM body run
#   everywhere. The cost is that per-element register access (`acc_apply`)
#   cannot be portable on Metal, so online softmax stages through SMEM there.
# - Why `mma.sync` directly, not Modular's `TensorCore`: `TensorCore` does
#   not compile for Metal, and writing the fragment map out ourselves means
#   the accumulator (row, col) map is owned, not inferred.
# - Why 8x8 `simdgroup_matrix` on Apple, not the 16x16 `MmaOpApple`: the
#   16x16 form needs GPUFamily10 (M5+); on M4 (family 9) pipeline creation
#   fails at run time, which a Linux cross-compile cannot see. The 8x8 form
#   runs on families 7-10.
# - Why one struct whose bodies branch, not a `WarpMma` trait with one type
#   per backend: nothing is polymorphic over it, and a type alias chosen on
#   the target stays unfolded in a generic body.
# - Why element-read fragments: they work for any layout in SMEM or DRAM and
#   are correct on every backend; `ldmatrix` / swizzled loads can replace
#   them behind the same signatures.
# ===----------------------------------------------------------------------=== #

from layout import TileTensor
from layout.layout import row_major
from max.gpu import lane_id
from max.gpu.compute.arch.mma_apple import _mma_apple_8x8
from max.gpu.compute.mma import mma as _hw_mma
from std.collections import Array
from std.sys import inlined_assembly
from std.sys.info import is_apple_gpu, is_nvidia_gpu

from .target import Device


@always_inline
def _tf32_rna[dt: DType, w: Int](x: SIMD[dt, w]) -> SIMD[dt, w]:
    """Round each fp32 to the nearest TF32 value, ties away from zero
    (`cvt.rna.tf32.f32`, what cuBLAS's TF32 path does). Feeding fp32 bits
    straight to `mma ... .tf32` would truncate the low 13 mantissa bits."""
    comptime assert dt == DType.float32, "TF32 rounding is for fp32 inputs"
    var r = SIMD[dt, w](0)
    comptime for i in range(Int(w)):
        r[i] = rebind[Scalar[dt]](
            inlined_assembly[
                "cvt.rna.tf32.f32 $0, $1;",
                Float32,
                constraints="=f,f",
                has_side_effect=False,
            ](rebind[Float32](x[i]))
        )
    return r


struct MmaAcc[out_type: DType, n16: Int, ncpu: Int](Copyable):
    """Opaque accumulator. `g` is the GPU register state (the exact type
    MmaOpApple wants); `c` is the CPU dense tile (ncpu = 0 on GPU)."""

    var g: Array[SIMD[Self.out_type, 8], Self.n16]
    var c: Array[Scalar[Self.out_type], Self.ncpu]

    @always_inline
    def __init__(out self):
        self.g = Array[SIMD[Self.out_type, 8], Self.n16](
            fill=SIMD[Self.out_type, 8](0)
        )
        self.c = Array[Scalar[Self.out_type], Self.ncpu](
            fill=Scalar[Self.out_type](0)
        )


struct Mma[
    in_type: DType,
    out_type: DType,
    NUM_M: Int,
    NUM_N: Int,
    *,
    transpose_b: Bool = False,
]:
    """A (16*NUM_M) x (16*NUM_N) warp tile.

    `a`: [16*NUM_M, K] (SMEM or DRAM, any strides). `b`: [K, 16*NUM_N], or
    [16*NUM_N, K] when `transpose_b`. K % 16 == 0. All 32 lanes of the warp
    must call together on NVIDIA/Metal; on CPU one worker calls alone.
    """

    comptime TM = 16 * Self.NUM_M
    comptime TN = 16 * Self.NUM_N
    comptime N16 = Self.NUM_M * Self.NUM_N
    # NVIDIA K step per hardware instruction: 16 for half types, 8 for TF32.
    comptime KS = 8 if Self.in_type == DType.float32 else 16
    comptime CPU_LEN = 0 if (
        is_nvidia_gpu() or is_apple_gpu()
    ) else Self.TM * Self.TN
    comptime Acc = MmaAcc[Self.out_type, Self.NUM_M * Self.NUM_N, Self.CPU_LEN]

    @always_inline
    def __init__(out self):
        pass

    # --- accumulator -------------------------------------------------------

    @always_inline
    def zero(self) -> Self.Acc:
        return Self.Acc()

    # --- NVIDIA fragment helpers (element reads, any layout) ---------------

    @always_inline
    @staticmethod
    def _a(a: TileTensor[...], r: Int, c: Int) -> Scalar[Self.in_type]:
        return rebind[Scalar[Self.in_type]](a[r, c][0])

    @always_inline
    @staticmethod
    def _b(b: TileTensor[...], k: Int, n: Int) -> Scalar[Self.in_type]:
        comptime if Self.transpose_b:
            return rebind[Scalar[Self.in_type]](b[n, k][0])
        else:
            return rebind[Scalar[Self.in_type]](b[k, n][0])

    # --- the multiply-accumulate -------------------------------------------

    @always_inline
    def mma(
        self,
        mut acc: Self.Acc,
        a: TileTensor[Self.in_type, ...],
        b: TileTensor[Self.in_type, ...],
    ):
        """acc += a @ b over the whole K extent of `a` (K % 16 == 0)."""
        comptime if is_apple_gpu():
            self._mma_apple[False](acc, a, b)
        elif is_nvidia_gpu():
            self._mma_nvidia(acc, a, b)
        else:
            self.mma_bounded(acc, a, b, Self.TM, Self.TN, Int(a.dim[1]()))

    @always_inline
    def mma_bounded(
        self,
        mut acc: Self.Acc,
        a: TileTensor[Self.in_type, ...],
        b: TileTensor[Self.in_type, ...],
        valid_rows: Int,
        valid_cols: Int,
        valid_k: Int,
    ):
        """Like `mma`, but rows of `a` >= valid_rows, columns of `b` >=
        valid_cols and K >= valid_k contribute zero (no out-of-tile reads)."""
        comptime if is_apple_gpu():
            self._mma_apple[True](acc, a, b, valid_rows, valid_cols, valid_k)
        elif is_nvidia_gpu():
            self._mma_nvidia[True](acc, a, b, valid_rows, valid_cols, valid_k)
        else:
            for i in range(min(Self.TM, valid_rows)):
                for j in range(min(Self.TN, valid_cols)):
                    var s = Scalar[Self.out_type](0)
                    for k in range(min(Int(a.dim[1]()), valid_k)):
                        s += (
                            Self._a(a, i, k).cast[Self.out_type]()
                            * Self._b(b, k, j).cast[Self.out_type]()
                        )
                    acc.c[i * Self.TN + j] += s

    @always_inline
    def _mma_nvidia[
        bounded: Bool = False
    ](
        self,
        mut acc: Self.Acc,
        a: TileTensor[Self.in_type, ...],
        b: TileTensor[Self.in_type, ...],
        valid_rows: Int = 1 << 30,
        valid_cols: Int = 1 << 30,
        valid_k: Int = 1 << 30,
    ):
        comptime if is_nvidia_gpu():
            var lane = Int(lane_id())
            var g = lane // 4
            var t = lane % 4
            var K = Int(a.dim[1]())
            comptime zero = Scalar[Self.in_type](0)
            comptime for mi in range(Self.NUM_M):
                comptime for ni in range(Self.NUM_N):
                    comptime idx = mi * Self.NUM_N + ni
                    var cur = acc.g[idx]
                    var c0 = cur.slice[4, offset=0]()
                    var c1 = cur.slice[4, offset=4]()
                    var k0 = 0
                    while k0 < K:
                        comptime if Self.KS == 16:
                            var af = SIMD[Self.in_type, 8](0)
                            var b0 = SIMD[Self.in_type, 4](0)
                            var b1 = SIMD[Self.in_type, 4](0)
                            comptime for q in range(8):
                                comptime rr = (
                                    q // 2
                                ) % 2  # 0: row g, 1: row g+8
                                comptime kk = (q // 4) * 8 + (q % 2)
                                var row = mi * 16 + g + 8 * rr
                                var col = k0 + 2 * t + kk
                                comptime if bounded:
                                    if row < valid_rows and col < valid_k:
                                        af[q] = Self._a(a, row, col)
                                else:
                                    af[q] = Self._a(a, row, col)
                            comptime for q in range(4):
                                comptime kk = (q // 2) * 8 + (q % 2)
                                var kidx = k0 + 2 * t + kk
                                var n0 = ni * 16 + g
                                var n1 = ni * 16 + 8 + g
                                comptime if bounded:
                                    if n0 < valid_cols and kidx < valid_k:
                                        b0[q] = Self._b(b, kidx, n0)
                                    if n1 < valid_cols and kidx < valid_k:
                                        b1[q] = Self._b(b, kidx, n1)
                                else:
                                    b0[q] = Self._b(b, kidx, n0)
                                    b1[q] = Self._b(b, kidx, n1)
                            var d0 = c0
                            var d1 = c1
                            _hw_mma(d0, af, b0, c0)
                            _hw_mma(d1, af, b1, c1)
                            c0 = d0
                            c1 = d1
                        else:
                            # TF32 m16n8k8, run twice per 16-wide K step below
                            var af = SIMD[Self.in_type, 4](0)
                            var b0 = SIMD[Self.in_type, 2](0)
                            var b1 = SIMD[Self.in_type, 2](0)
                            comptime for q in range(4):
                                comptime rr = q % 2
                                comptime kk = (q // 2) * 4
                                var row = mi * 16 + g + 8 * rr
                                var col = k0 + t + kk
                                comptime if bounded:
                                    if row < valid_rows and col < valid_k:
                                        af[q] = Self._a(a, row, col)
                                else:
                                    af[q] = Self._a(a, row, col)
                            comptime for q in range(2):
                                var kidx = k0 + t + 4 * q
                                var n0 = ni * 16 + g
                                var n1 = ni * 16 + 8 + g
                                comptime if bounded:
                                    if n0 < valid_cols and kidx < valid_k:
                                        b0[q] = Self._b(b, kidx, n0)
                                    if n1 < valid_cols and kidx < valid_k:
                                        b1[q] = Self._b(b, kidx, n1)
                                else:
                                    b0[q] = Self._b(b, kidx, n0)
                                    b1[q] = Self._b(b, kidx, n1)
                            var d0 = c0
                            var d1 = c1
                            comptime if Self.in_type == DType.float32:
                                af = _tf32_rna[Self.in_type, 4](af)
                                b0 = _tf32_rna[Self.in_type, 2](b0)
                                b1 = _tf32_rna[Self.in_type, 2](b1)
                            _hw_mma(d0, af, b0, c0)
                            _hw_mma(d1, af, b1, c1)
                            c0 = d0
                            c1 = d1
                        k0 += Self.KS
                    acc.g[idx] = c0.join(c1)

    # --- Apple: simdgroup_matrix 8x8x8 ---------------------------------------

    @always_inline
    @staticmethod
    def _apple_rc() -> Tuple[Int, Int]:
        """(row, col) of this lane's element 0 inside an 8x8 simdgroup_matrix
        fragment; element 1 is (row, col + 1). The documented lane map of Apple
        GPU simdgroup_matrix (the same one MLX uses)."""
        var lane = Int(lane_id())
        var qid = lane // 4
        return ((qid & 4) + ((lane // 2) % 4), (qid & 2) * 2 + (lane % 2) * 2)

    @always_inline
    def _mma_apple[
        bounded: Bool
    ](
        self,
        mut acc: Self.Acc,
        a: TileTensor[Self.in_type, ...],
        b: TileTensor[Self.in_type, ...],
        valid_rows: Int = 1 << 30,
        valid_cols: Int = 1 << 30,
        valid_k: Int = 1 << 30,
    ):
        comptime if is_apple_gpu():
            var rc = Self._apple_rc()
            var fm = rc[0]
            var fcol = rc[1]
            var K = Int(a.dim[1]())
            comptime zero = Scalar[Self.in_type](0)
            comptime for mi in range(Self.NUM_M):
                comptime for ni in range(Self.NUM_N):
                    comptime idx = mi * Self.NUM_N + ni
                    var cur = acc.g[idx]
                    var k0 = 0
                    while k0 < K:
                        # A fragments: rows (mi*16 + 8i + fm), k = k0 + fcol + e
                        var fa0 = SIMD[Self.in_type, 2](0)
                        var fa1 = SIMD[Self.in_type, 2](0)
                        var fb0 = SIMD[Self.in_type, 2](0)
                        var fb1 = SIMD[Self.in_type, 2](0)
                        comptime for e in range(2):
                            var kk = k0 + fcol + e  # A col / B row (k)
                            var ra0 = mi * 16 + fm
                            var ra1 = ra0 + 8
                            var kb = k0 + fm  # B fragment: row = k, col = n
                            var nb0 = ni * 16 + fcol + e
                            var nb1 = nb0 + 8
                            comptime if bounded:
                                if ra0 < valid_rows and kk < valid_k:
                                    fa0[e] = Self._a(a, ra0, kk)
                                if ra1 < valid_rows and kk < valid_k:
                                    fa1[e] = Self._a(a, ra1, kk)
                                if nb0 < valid_cols and kb < valid_k:
                                    fb0[e] = Self._b(b, kb, nb0)
                                if nb1 < valid_cols and kb < valid_k:
                                    fb1[e] = Self._b(b, kb, nb1)
                            else:
                                fa0[e] = Self._a(a, ra0, kk)
                                fa1[e] = Self._a(a, ra1, kk)
                                fb0[e] = Self._b(b, kb, nb0)
                                fb1[e] = Self._b(b, kb, nb1)
                        # sub-tile s = (i, j): lanes [2s, 2s+1] of cur
                        var c00 = cur.slice[2, offset=0]()
                        var c01 = cur.slice[2, offset=2]()
                        var c10 = cur.slice[2, offset=4]()
                        var c11 = cur.slice[2, offset=6]()
                        var d00 = c00
                        var d01 = c01
                        var d10 = c10
                        var d11 = c11
                        _mma_apple_8x8(d00, fa0, fb0, c00)
                        _mma_apple_8x8(d01, fa0, fb1, c01)
                        _mma_apple_8x8(d10, fa1, fb0, c10)
                        _mma_apple_8x8(d11, fa1, fb1, c11)
                        cur = d00.join(d01).join(d10.join(d11))
                        k0 += 8
                    acc.g[idx] = cur

    @always_inline
    def _store_apple(
        self,
        acc: Self.Acc,
        d: TileTensor[mut=True, Self.out_type, ...],
        valid_rows: Int,
        valid_cols: Int,
    ):
        comptime if is_apple_gpu():
            var rc = Self._apple_rc()
            comptime for mi in range(Self.NUM_M):
                comptime for ni in range(Self.NUM_N):
                    comptime idx = mi * Self.NUM_N + ni
                    comptime for s in range(4):
                        comptime for e in range(2):
                            var r = mi * 16 + (s // 2) * 8 + rc[0]
                            var c = ni * 16 + (s % 2) * 8 + rc[1] + e
                            if r < valid_rows and c < valid_cols:
                                d[r, c] = rebind[d.ElementType](
                                    SIMD[Self.out_type, 1](
                                        acc.g[idx][2 * s + e]
                                    )
                                )

    # --- element access to the accumulator ---------------------------------

    @always_inline
    def acc_apply[
        f: def(row: Int, col: Int, v: Scalar[Self.out_type]) thin -> Scalar[
            Self.out_type
        ]
    ](self, mut acc: Self.Acc):
        """acc[r, c] = f(r, c, acc[r, c]) for the elements this lane owns.
        NVIDIA and CPU only (see module comment)."""
        comptime assert (
            not is_apple_gpu()
        ), "acc_apply is unavailable on Metal; stage through SMEM with store()"
        comptime if is_nvidia_gpu():
            var lane = Int(lane_id())
            comptime for mi in range(Self.NUM_M):
                comptime for ni in range(Self.NUM_N):
                    comptime idx = mi * Self.NUM_N + ni
                    comptime for e in range(8):
                        comptime h = e // 4
                        comptime j = e % 4
                        var r = mi * 16 + lane // 4 + (8 if j >= 2 else 0)
                        var c = ni * 16 + 8 * h + (lane % 4) * 2 + (j % 2)
                        acc.g[idx][e] = f(r, c, acc.g[idx][e])
        else:
            for r in range(Self.TM):
                for c in range(Self.TN):
                    acc.c[r * Self.TN + c] = f(r, c, acc.c[r * Self.TN + c])

    # --- stores ------------------------------------------------------------

    @always_inline
    def store(self, acc: Self.Acc, d: TileTensor[mut=True, Self.out_type, ...]):
        """d[0:TM, 0:TN] = acc (all in bounds)."""
        comptime if is_apple_gpu():
            self._store_apple(acc, d, Self.TM, Self.TN)
        else:
            self.store_bounded(acc, d, Self.TM, Self.TN)

    @always_inline
    def store_bounded(
        self,
        acc: Self.Acc,
        d: TileTensor[mut=True, Self.out_type, ...],
        valid_rows: Int,
        valid_cols: Int,
    ):
        comptime if is_apple_gpu():
            self._store_apple(acc, d, valid_rows, valid_cols)
        elif is_nvidia_gpu():
            var lane = Int(lane_id())
            comptime for mi in range(Self.NUM_M):
                comptime for ni in range(Self.NUM_N):
                    comptime idx = mi * Self.NUM_N + ni
                    comptime for e in range(8):
                        comptime h = e // 4
                        comptime j = e % 4
                        var r = mi * 16 + lane // 4 + (8 if j >= 2 else 0)
                        var c = ni * 16 + 8 * h + (lane % 4) * 2 + (j % 2)
                        if r < valid_rows and c < valid_cols:
                            d[r, c] = rebind[d.ElementType](
                                SIMD[Self.out_type, 1](acc.g[idx][e])
                            )
        else:
            for r in range(min(Self.TM, valid_rows)):
                for c in range(min(Self.TN, valid_cols)):
                    d[r, c] = rebind[d.ElementType](
                        SIMD[Self.out_type, 1](acc.c[r * Self.TN + c])
                    )

    @always_inline
    def store_apply[
        f: def(row: Int, col: Int, v: Scalar[Self.out_type]) thin -> Scalar[
            Self.out_type
        ]
    ](
        self,
        acc: Self.Acc,
        d: TileTensor[mut=True, Self.out_type, ...],
        valid_rows: Int,
        valid_cols: Int,
    ):
        """d[r, c] = f(r, c, acc[r, c]) within the bounds: the portable fused
        epilogue. On Metal it stores, then every lane rewrites a strided slice
        of d after a barrier, so all lanes of the block must call it together
        and `d` must be readable (SMEM or DRAM; a device-scope fence precedes each
        barrier so DRAM is safe too, see the comment below). NVIDIA/CPU apply f in registers.
        """
        comptime if is_apple_gpu():
            from max.gpu import barrier
            from std.atomic import fence, Ordering

            self.store_bounded(acc, d, valid_rows, valid_cols)
            # `barrier()` lowers to air.wg.barrier with the threadgroup-memory
            # flag only; when `d` lives in device memory the stores above would
            # not be ordered for the other lanes' reads below. A fence first (AIR
            # flags 3 = device|threadgroup memory) covers both address spaces.
            fence[Ordering.sequential]()
            barrier()
            var lane = Int(lane_id())
            var n = Self.TM * Self.TN
            var i = lane
            while i < n:
                var r = i // Self.TN
                var c = i % Self.TN
                if r < valid_rows and c < valid_cols:
                    d[r, c] = rebind[d.ElementType](
                        SIMD[Self.out_type, 1](
                            f(r, c, rebind[Scalar[Self.out_type]](d[r, c][0]))
                        )
                    )
                i += Device.WARP
            fence[Ordering.sequential]()
            barrier()
        else:
            var tmp = acc.copy()
            self.acc_apply[f](tmp)
            self.store_bounded(tmp, d, valid_rows, valid_cols)
