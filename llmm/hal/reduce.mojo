# ===----------------------------------------------------------------------=== #
# hal.reduce: reductions, written once per recipe.
#
# `Reducer` is the execution shape plus the cross-lane reduction of one
# "row group": a GPU block (BlockReducer), a warp (WarpReducer), a lane group
# (LaneGroupReducer) or a CPU worker (CpuReducer, lanes() == 1). A recipe
# written against `R: Reducer` runs on a GPU block and on a CPU worker
# unchanged (tests/mac/pc_reduce.mojo: max err 9.5e-7 on both against fp64).
#
# Every block/warp call synchronises its group: all lanes must call the same
# number of times (no early return before it).
#
# fp32 atomics change bits from run to run: `PartialsReduce` is deterministic
# (global_norm), `atomic_add_per_block` is not (Muon's per-matrix norms).
#
# Why this abstraction. Intra-block reductions were already shared (all 20
# block-level sites call `block.sum` / `block.max`). What was duplicated was
# the code around them: 5 distinct cross-block patterns, 6 copies of the
# online-softmax merge, and `exp` special-cased per vendor in one kernel.
#
# - Why a `Reducer` trait (the hal's one real polymorphic interface):
#   the recipe is the same for a GPU block, a warp, a lane group or a CPU
#   worker; only the cross-lane step differs. That is what lets one row-stats
#   recipe run on GPU and CPU with the same error against fp64.
# - Why `OnlineSoftmax` is its own type: the (max, sum) rescale-add is the
#   numerically delicate part of softmax, cross-entropy and flash attention,
#   so it is written once and tested once.
# - Why both a deterministic and an atomic cross-block reduction: partials
#   plus a finalize launch cost an extra launch but give the same bits every
#   run; atomics are one launch but reorder fp32 adds. Each call site keeps
#   the choice it made before, so the hal does not change numerics.
# - Why `fast_exp` is chosen by compilation target: `ex2.approx.ftz` is what
#   std `exp` lowers to on NVIDIA anyway; elsewhere the accurate `exp` is
#   used.
# ===----------------------------------------------------------------------=== #

from max.gpu import block_idx, thread_idx
from max.gpu.primitives import block, warp
from std.atomic import Atomic
from std.math import exp, log2
from std.sys import inlined_assembly
from std.sys.info import is_nvidia_gpu

comptime LOG2_E = 1.4426950408889634

comptime OP_SUM = 0
comptime OP_MAX = 1


# --- exp ---------------------------------------------------------------------


@always_inline
def fast_exp[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """exp(x). On an NVIDIA device build: hardware `ex2.approx.ftz.f32` (what
    std `exp` lowers to for f32 on NVIDIA; the non-ftz form costs a denormal
    fix-up of 3 SASS instructions per exp, results differ only for
    exp(x) < 2^-126). Anywhere
    else (Metal, CPU, host): the accurate `exp`. Same numerics as
    fused_classifier's HAS_CUBLAS split, chosen by compilation target."""
    comptime if is_nvidia_gpu():
        var r = SIMD[DType.float32, w](0)
        var y = x * Float32(LOG2_E)
        comptime for i in range(Int(w)):
            r[i] = inlined_assembly[
                "ex2.approx.ftz.f32 $0, $1;",
                Float32,
                constraints="=f,f",
                has_side_effect=False,
            ](y[i])
        return r
    else:
        return exp(x)


# --- Reducer -----------------------------------------------------------------


trait Reducer(TrivialRegisterPassable):
    @staticmethod
    def lane() -> Int:
        """Thread index within the group (0 on CPU)."""
        ...

    @staticmethod
    def lanes() -> Int:
        """Group size (1 on CPU)."""
        ...

    @staticmethod
    def sum[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        """Sum over the vector AND over every lane of the group, broadcast."""
        ...

    @staticmethod
    def max[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        """Max over the vector AND over every lane of the group, broadcast."""
        ...


struct BlockReducer[block_size: Int](Reducer):
    """gpu.primitives.block.sum/max (NVIDIA and Metal)."""

    @staticmethod
    @always_inline
    def lane() -> Int:
        return Int(thread_idx.x)

    @staticmethod
    @always_inline
    def lanes() -> Int:
        return Self.block_size

    @staticmethod
    @always_inline
    def sum[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return block.sum[block_size=Self.block_size](v.reduce_add())

    @staticmethod
    @always_inline
    def max[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return block.max[block_size=Self.block_size](v.reduce_max())


struct WarpReducer(Reducer):
    """gpu.primitives.warp.sum/max (shuffles). The group is the warp."""

    @staticmethod
    @always_inline
    def lane() -> Int:
        return Int(thread_idx.x) % 32

    @staticmethod
    @always_inline
    def lanes() -> Int:
        return 32

    @staticmethod
    @always_inline
    def sum[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return warp.sum(v.reduce_add())

    @staticmethod
    @always_inline
    def max[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return warp.max(v.reduce_max())


struct LaneGroupReducer[n: Int](Reducer):
    """`n` adjacent lanes (n = 2, 4, 8, 16): warp.lane_group_sum/max."""

    @staticmethod
    @always_inline
    def lane() -> Int:
        return Int(thread_idx.x) % Self.n

    @staticmethod
    @always_inline
    def lanes() -> Int:
        return Self.n

    @staticmethod
    @always_inline
    def sum[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return warp.lane_group_sum[num_lanes=Self.n](v.reduce_add())

    @staticmethod
    @always_inline
    def max[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return warp.lane_group_max[num_lanes=Self.n](v.reduce_max())


struct CpuReducer(Reducer):
    """One worker is the whole group: the cross-lane step is the SIMD reduce."""

    @staticmethod
    @always_inline
    def lane() -> Int:
        return 0

    @staticmethod
    @always_inline
    def lanes() -> Int:
        return 1

    @staticmethod
    @always_inline
    def sum[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return v.reduce_add()

    @staticmethod
    @always_inline
    def max[dt: DType, w: SIMDLength](v: SIMD[dt, w]) -> Scalar[dt]:
        return v.reduce_max()


# --- online softmax ----------------------------------------------------------


struct OnlineSoftmax[w: Int = 1](TrivialRegisterPassable):
    """Per-lane running (max, sum-of-exp) over fp32, `w` independent streams.

        var sm = OnlineSoftmax[4]()
        sm.update(x)                      # x: SIMD[f32, 4], any number of times
        var (m, s) = sm.reduce[R]()       # merge streams, then across lanes

    `reduce` returns the (m, s) of the whole group broadcast to every lane, the
    same quantity as softmax_phase_1_and_2_gpu. s = sum(exp(x - m)).

    Used by softmax and fused_classifier; attention's flash kernels keep their
    own OnlineSoftmaxState (llmm/attention.mojo), and fused_classifier's host
    `_chunk_merge` does the same (m, s) merge across vocab chunks.
    """

    var m: SIMD[DType.float32, Self.w]
    var s: SIMD[DType.float32, Self.w]

    @always_inline
    def __init__(out self):
        self.m = SIMD[DType.float32, Self.w](Scalar[DType.float32].min_finite)
        self.s = SIMD[DType.float32, Self.w](0)

    @always_inline
    def update(mut self, x: SIMD[DType.float32, Self.w]):
        var m_new = max(self.m, x)
        self.s = self.s * fast_exp(self.m - m_new) + fast_exp(x - m_new)
        self.m = m_new

    @always_inline
    def update_scalar(mut self, x: Scalar[DType.float32]):
        """Fold one scalar into stream 0 (ragged tails)."""
        var m_new = max(self.m[0], x)
        self.s[0] = (
            self.s[0]
            * fast_exp[1](SIMD[DType.float32, 1](self.m[0] - m_new))[0]
            + fast_exp[1](SIMD[DType.float32, 1](x - m_new))[0]
        )
        self.m[0] = m_new

    @always_inline
    def merge(mut self, other: Self):
        """Rescale-add another state, stream by stream."""
        var m_new = max(self.m, other.m)
        self.s = self.s * fast_exp(self.m - m_new) + other.s * fast_exp(
            other.m - m_new
        )
        self.m = m_new

    @always_inline
    def thread_state(
        self,
    ) -> Tuple[Scalar[DType.float32], Scalar[DType.float32]]:
        """Merge this lane's `w` streams into one (m, s)."""
        var m = self.m.reduce_max()
        var s = (
            self.s * fast_exp(self.m - SIMD[DType.float32, Self.w](m))
        ).reduce_add()
        return (m, s)

    @always_inline
    def reduce[
        R: Reducer
    ](self) -> Tuple[Scalar[DType.float32], Scalar[DType.float32]]:
        """(m, s) over every stream of every lane of R's group, to all lanes."""
        var t = self.thread_state()
        var m_row = R.max[DType.float32, 1](SIMD[DType.float32, 1](t[0]))
        var s_row = R.sum[DType.float32, 1](
            SIMD[DType.float32, 1](
                t[1] * fast_exp[1](SIMD[DType.float32, 1](t[0] - m_row))[0]
            )
        )
        return (m_row, s_row)


# --- cross-block reductions --------------------------------------------------


@always_inline
def atomic_add_per_block[
    R: Reducer, dt: DType
](dst: Pointer[Scalar[dt], MutAnyOrigin], v: Scalar[dt]):
    """R.sum(v), then lane 0 does one atomic add. NOT deterministic (fp add
    order varies run to run). All lanes of R's group must call it."""
    var total = R.sum[dt, 1](SIMD[dt, 1](v))
    if R.lane() == 0:
        _ = Atomic[Scalar[dt]].fetch_add(dst, total)


struct PartialsReduce[dt: DType, op: Int = OP_SUM]:
    """Deterministic two-launch cross-block reduction (LN dparams, global_norm,
    amax, nvfp4 amax, dbias).

    Launch 1 (the recipe's own kernel): block b calls
    `write_partial(scratch, b, cols, col, v)` once per output column.
    Launch 2: `finalize_kernel` with one block per output column folds the
    `n_blocks` partials of that column, in a fixed order, into `dst[col]`.
    `scratch` is [n_blocks, cols] row-major; `dst` is [cols].
    """

    @staticmethod
    @always_inline
    def identity() -> Scalar[Self.dt]:
        comptime if Self.op == OP_SUM:
            return Scalar[Self.dt](0)
        else:
            return Scalar[Self.dt].min_finite

    @staticmethod
    @always_inline
    def write_partial[
        R: Reducer
    ](
        scratch: Pointer[Scalar[Self.dt], MutAnyOrigin],
        block: Int,
        cols: Int,
        col: Int,
        v: Scalar[Self.dt],
    ):
        """Reduce `v` over R's group, then lane 0 stores scratch[block, col]."""
        var r: Scalar[Self.dt]
        comptime if Self.op == OP_SUM:
            r = R.sum[Self.dt, 1](SIMD[Self.dt, 1](v))
        else:
            r = R.max[Self.dt, 1](SIMD[Self.dt, 1](v))
        if R.lane() == 0:
            scratch[unsafe_offset=block * cols + col] = r

    @staticmethod
    def finalize_kernel[
        BLOCK: Int
    ](
        scratch: Pointer[Scalar[Self.dt], MutAnyOrigin],
        dst: Pointer[Scalar[Self.dt], MutAnyOrigin],
        n_blocks: Int64,
        cols: Int64,
    ):
        """grid = cols, block = BLOCK. Fixed per-thread strides, then one block
        reduction: deterministic for a given BLOCK."""
        var col = Int(block_idx.x)
        var acc = Self.identity()
        var b = Int(thread_idx.x)
        while b < Int(n_blocks):
            var x = scratch[unsafe_offset=b * Int(cols) + col]
            comptime if Self.op == OP_SUM:
                acc += x
            else:
                acc = max(acc, x)
            b += BLOCK
        var r: Scalar[Self.dt]
        comptime if Self.op == OP_SUM:
            r = block.sum[block_size=BLOCK](acc)
        else:
            r = block.max[block_size=BLOCK](acc)
        if thread_idx.x == 0:
            dst[unsafe_offset=col] = r

    @staticmethod
    def finalize_cpu(
        scratch: Pointer[Scalar[Self.dt], MutAnyOrigin],
        dst: Pointer[Scalar[Self.dt], MutAnyOrigin],
        n_blocks: Int,
        cols: Int,
    ):
        """The CPU form: a serial fold of the per-worker partials, in order."""
        for col in range(cols):
            var acc = Self.identity()
            for b in range(n_blocks):
                var x = scratch[unsafe_offset=b * cols + col]
                comptime if Self.op == OP_SUM:
                    acc += x
                else:
                    acc = max(acc, x)
            dst[unsafe_offset=col] = acc
