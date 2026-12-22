"""Unit tests for llmm/hal/reduce.mojo.

One recipe (`softmax_stats`: row max and sum-exp through OnlineSoftmax, plus a
row sum) is instantiated with BlockReducer, WarpReducer, LaneGroupReducer[4]
on the GPU and with CpuReducer on the host, and compared with an fp64
reference. PartialsReduce (sum and max, GPU kernel and CPU fold) and
atomic_add_per_block are checked too. Metal is compile-verified only.
"""

from llmm.hal.reduce import (
    BlockReducer,
    CpuReducer,
    LaneGroupReducer,
    OnlineSoftmax,
    OP_MAX,
    OP_SUM,
    PartialsReduce,
    Reducer,
    WarpReducer,
    atomic_add_per_block,
    fast_exp,
)
from llmm.memory import heap_alloc, as_mut_kernel
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import exp
from std.memory import Pointer
from std.testing import assert_true, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


comptime ROWS = 64
comptime C = 203  # 203 % W == 3: the vector loop stops 3 short, so the scalar tail
# loop and OnlineSoftmax.update_scalar run (rows are only 4-byte aligned)
comptime W = 4


def _val(i: Int) -> Float32:
    return (
        Float32((i * 2654435761) % 1000) * 0.004 - 2.0 + Float32(i // C) * 0.01
    )


@always_inline
def softmax_stats[
    R: Reducer
](
    x: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row: Int,
):
    """Writes dst[3*row + {0,1,2}] = (max, sum exp(x - max), sum x) of one row.
    """
    var xr = x.unsafe_offset(row * C)
    var sm = OnlineSoftmax[W]()
    var acc = SIMD[DType.float32, W](0)
    var i = R.lane() * W
    while i + W <= C:
        var v = xr.unsafe_offset(i).unsafe_load[width=W, alignment=4]()
        sm.update(v)
        acc += v
        i += R.lanes() * W
    # ragged tail: scalars (exactly one lane or worker per element)
    var j = (C // W) * W + R.lane()
    var tail = Float32(0)
    while j < C:
        var v = xr[unsafe_offset=j]
        sm.update_scalar(v)
        tail += v
        j += R.lanes()
    var ms = sm.reduce[R]()
    var tot = R.sum(acc) + R.sum[DType.float32, 1](SIMD[DType.float32, 1](tail))
    if R.lane() == 0:
        dst[unsafe_offset=3 * row] = ms[0]
        dst[unsafe_offset=3 * row + 1] = ms[1]
        dst[unsafe_offset=3 * row + 2] = tot


def stats_kernel[
    which: Int
](x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
    # which: 0 block(128) one row per block, 1 warp one row per warp, 2 lane group of 4
    comptime if which == 0:
        softmax_stats[BlockReducer[128]](x, dst, Int(block_idx.x))
    elif which == 1:
        softmax_stats[WarpReducer](
            x, dst, Int(block_idx.x) * 4 + Int(thread_idx.x) // 32
        )
    else:
        softmax_stats[LaneGroupReducer[4]](
            x, dst, Int(block_idx.x) * 32 + Int(thread_idx.x) // 4
        )


def _check_stats(
    got: Pointer[Float32, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    tol: Float64,
) raises:
    for r in range(ROWS):
        var m = Float64(-1e30)
        var tot = Float64(0)
        for c in range(C):
            var v = Float64(x[unsafe_offset=r * C + c])
            m = max(m, v)
            tot += v
        var s = Float64(0)
        for c in range(C):
            s += exp(Float64(x[unsafe_offset=r * C + c]) - m)
        assert_true(
            abs(Float64(got[unsafe_offset=3 * r]) - m) < 1e-6,
            String("max row ", r),
        )
        assert_true(
            abs(Float64(got[unsafe_offset=3 * r + 1]) - s) / s < tol,
            String("sumexp row ", r),
        )
        assert_true(
            abs(Float64(got[unsafe_offset=3 * r + 2]) - tot)
            < 1e-3 * (1 + abs(tot)),
            String("sum row ", r),
        )


def _fill_x(x: Pointer[Float32, MutAnyOrigin]):
    for i in range(ROWS * C):
        x[unsafe_offset=i] = _val(i)


def _gpu_stats[which: Int, grid: Int, block: Int](tol: Float64) raises:
    var x = heap_alloc[Float32](ROWS * C)
    var got = heap_alloc[Float32](3 * ROWS)
    var xp = as_mut_kernel(x)
    var gp = as_mut_kernel(got)
    _fill_x(xp)
    var ctx = shared_gpu_ctx()
    var x_d = ctx.enqueue_create_buffer[DType.float32](ROWS * C)
    var o_d = ctx.enqueue_create_buffer[DType.float32](3 * ROWS)
    var x_h = ctx.enqueue_create_host_buffer[DType.float32](ROWS * C)
    var o_h = ctx.enqueue_create_host_buffer[DType.float32](3 * ROWS)
    ctx.synchronize()
    for i in range(ROWS * C):
        x_h[i] = xp[unsafe_offset=i]
    ctx.enqueue_copy(x_d, x_h)
    var k = ctx.compile_function[stats_kernel[which]]()
    ctx.enqueue_function(
        k, x_d.unsafe_ptr(), o_d.unsafe_ptr(), grid_dim=grid, block_dim=block
    )
    ctx.enqueue_copy(o_h, o_d)
    ctx.synchronize()
    for i in range(3 * ROWS):
        gp[unsafe_offset=i] = o_h[i]
    _check_stats(gp, xp, tol)
    x.unsafe_free()
    got.unsafe_free()


def test_gpu_block_reducer() raises:
    comptime if has_gpu():
        _gpu_stats[0, ROWS, 128](2e-6)


def test_gpu_warp_reducer() raises:
    comptime if has_gpu():
        _gpu_stats[1, ROWS // 4, 128](2e-6)


def test_gpu_lane_group_reducer() raises:
    comptime if has_gpu():
        _gpu_stats[2, ROWS // 32, 128](2e-6)


def test_cpu_reducer() raises:
    var x = heap_alloc[Float32](ROWS * C)
    var got = heap_alloc[Float32](3 * ROWS)
    var xp = as_mut_kernel(x)
    var gp = as_mut_kernel(got)
    _fill_x(xp)
    for r in range(ROWS):
        softmax_stats[CpuReducer](xp, gp, r)
    _check_stats(gp, xp, 2e-6)
    x.unsafe_free()
    got.unsafe_free()


def test_online_softmax_merge_matches_one_pass() raises:
    # merge(a, b) == a single pass over a ++ b
    var xs = SIMD[DType.float32, 4](1.0, 5.0, -3.0, 2.0)
    var ys = SIMD[DType.float32, 4](7.0, -1.0, 0.5, 4.0)
    var one = OnlineSoftmax[4]()
    one.update(xs)
    one.update(ys)
    var a = OnlineSoftmax[4]()
    a.update(xs)
    var b = OnlineSoftmax[4]()
    b.update(ys)
    a.merge(b)
    var t1 = one.thread_state()
    var t2 = a.thread_state()
    assert_true(abs(t1[0] - t2[0]) < 1e-6)
    assert_true(abs(t1[1] - t2[1]) / t1[1] < 1e-6)
    var m = Float64(7.0)
    var s = Float64(0)
    for v in [1.0, 5.0, -3.0, 2.0, 7.0, -1.0, 0.5, 4.0]:
        s += exp(v - m)
    assert_true(abs(Float64(t1[1]) - s) / s < 1e-6)


def test_fast_exp_accuracy() raises:
    var worst = Float64(0)
    for i in range(-200, 100):
        var x = Float32(i) * 0.1
        var e = fast_exp[1](SIMD[DType.float32, 1](x))[0]
        var r = exp(Float64(x))
        var rel = abs(Float64(e) - r) / r
        # max() ignores NaN; map it to a huge error so the bound rejects it
        worst = max(worst, rel if rel == rel else Float64(1e30))
    assert_true(worst < 2e-6, String("worst rel err ", worst))


def _fast_exp_kernel[
    w: Int
](x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(thread_idx.x) * w
    var v = x.unsafe_offset(i).unsafe_load[width=w, alignment=4]()
    y.unsafe_offset(i).unsafe_store[alignment=4](fast_exp[w](v))


comptime FE_N = 512


def _gpu_fast_exp[w: Int]() raises -> Tuple[Float64, Int]:
    """Runs fast_exp on the device over x in [-20, 5]; returns (worst relative
    error vs fp64 exp, number of lanes whose result differs from the host fp32
    `exp`, i.e. proof that the ex2.approx path (not the polynomial) ran)."""
    var ctx = shared_gpu_ctx()
    var x_d = ctx.enqueue_create_buffer[DType.float32](FE_N)
    var y_d = ctx.enqueue_create_buffer[DType.float32](FE_N)
    var x_h = ctx.enqueue_create_host_buffer[DType.float32](FE_N)
    var y_h = ctx.enqueue_create_host_buffer[DType.float32](FE_N)
    ctx.synchronize()
    for i in range(FE_N):
        x_h[i] = -20.0 + 25.0 * Float32(i) / Float32(FE_N)
    ctx.enqueue_copy(x_d, x_h)
    var k = ctx.compile_function[_fast_exp_kernel[w]]()
    ctx.enqueue_function(
        k,
        x_d.unsafe_ptr(),
        y_d.unsafe_ptr(),
        grid_dim=1,
        block_dim=FE_N // w,
    )
    ctx.enqueue_copy(y_h, y_d)
    ctx.synchronize()
    var worst = Float64(0)
    var differs = 0
    for i in range(FE_N):
        var r = exp(Float64(x_h[i]))
        var rel = abs(Float64(y_h[i]) - r) / r
        # max() ignores NaN; map it to a huge error so the bound rejects it
        worst = max(worst, rel if rel == rel else Float64(1e30))
        if y_h[i] != exp(x_h[i]):
            differs += 1
    return (worst, differs)


def test_gpu_fast_exp_accuracy() raises:
    """fast_exp on the device: the `ex2.approx` path on NVIDIA, the exact exp
    elsewhere. The host test above cannot tell the two apart."""
    comptime if has_gpu():
        var r1 = _gpu_fast_exp[1]()
        var r4 = _gpu_fast_exp[4]()
        assert_true(r1[0] < 5e-6, String("w=1 worst rel err ", r1[0]))
        assert_true(r4[0] < 5e-6, String("w=4 worst rel err ", r4[0]))
        comptime if has_nvidia_gpu_accelerator():
            assert_true(
                r1[1] > 0 and r4[1] > 0,
                String(
                    "ex2.approx path did not run: results identical to exp ",
                    r1[1],
                    " ",
                    r4[1],
                ),
            )


# --- cross-block ---------------------------------------------------------------

comptime NB = 37  # partial blocks
comptime NCOL = 5


def partial_kernel[
    op: Int
](scratch: Pointer[Float32, MutAnyOrigin], src: Pointer[Float32, MutAnyOrigin]):
    # block b writes scratch[b, col] = reduce over 64 threads of src[b, col, t]
    var b = Int(block_idx.x)
    for col in range(NCOL):
        var v = src[unsafe_offset=(b * NCOL + col) * 64 + Int(thread_idx.x)]
        PartialsReduce[DType.float32, op].write_partial[BlockReducer[64]](
            scratch, b, NCOL, col, v
        )


def finalize_k[
    op: Int
](scratch: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
    PartialsReduce[DType.float32, op].finalize_kernel[64](
        scratch, dst, Int64(NB), Int64(NCOL)
    )


def atomic_kernel[
    dt: DType
](
    dst: Pointer[Scalar[dt], MutAnyOrigin],
    src: Pointer[Scalar[dt], MutAnyOrigin],
):
    atomic_add_per_block[BlockReducer[64]](
        dst, src[unsafe_offset=Int(block_idx.x) * 64 + Int(thread_idx.x)]
    )


def _expected(
    src: Pointer[Float32, MutAnyOrigin], op: Int, col: Int
) -> Float64:
    var acc = Float64(0) if op == OP_SUM else Float64(-1e30)
    for b in range(NB):
        var pb = Float64(0) if op == OP_SUM else Float64(-1e30)
        for t in range(64):
            var v = Float64(src[unsafe_offset=(b * NCOL + col) * 64 + t])
            pb = pb + v if op == OP_SUM else max(pb, v)
        acc = acc + pb if op == OP_SUM else max(acc, pb)
    return acc


def _partials_gpu[op: Int]() raises:
    var n = NB * NCOL * 64
    var src = heap_alloc[Float32](n)
    var sp = as_mut_kernel(src)
    for i in range(n):
        sp[unsafe_offset=i] = Float32((i * 37) % 101) * 0.03125 - 1.5
    var ctx = shared_gpu_ctx()
    var s_d = ctx.enqueue_create_buffer[DType.float32](n)
    var sc_d = ctx.enqueue_create_buffer[DType.float32](NB * NCOL)
    var o_d = ctx.enqueue_create_buffer[DType.float32](NCOL)
    var s_h = ctx.enqueue_create_host_buffer[DType.float32](n)
    var o_h = ctx.enqueue_create_host_buffer[DType.float32](NCOL)
    ctx.synchronize()
    for i in range(n):
        s_h[i] = sp[unsafe_offset=i]
    ctx.enqueue_copy(s_d, s_h)
    var k1 = ctx.compile_function[partial_kernel[op]]()
    var k2 = ctx.compile_function[finalize_k[op]]()
    ctx.enqueue_function(
        k1, sc_d.unsafe_ptr(), s_d.unsafe_ptr(), grid_dim=NB, block_dim=64
    )
    ctx.enqueue_function(
        k2, sc_d.unsafe_ptr(), o_d.unsafe_ptr(), grid_dim=NCOL, block_dim=64
    )
    ctx.enqueue_copy(o_h, o_d)
    ctx.synchronize()
    for col in range(NCOL):
        var want = _expected(sp, op, col)
        assert_true(
            abs(Float64(o_h[col]) - want) < 1e-3,
            String("col ", col, " got ", o_h[col], " want ", want),
        )
    # determinism: a second run must be bit-identical
    var o2_h = ctx.enqueue_create_host_buffer[DType.float32](NCOL)
    ctx.enqueue_function(
        k1, sc_d.unsafe_ptr(), s_d.unsafe_ptr(), grid_dim=NB, block_dim=64
    )
    ctx.enqueue_function(
        k2, sc_d.unsafe_ptr(), o_d.unsafe_ptr(), grid_dim=NCOL, block_dim=64
    )
    ctx.enqueue_copy(o2_h, o_d)
    ctx.synchronize()
    for col in range(NCOL):
        assert_true(
            o_h[col] == o2_h[col], "partials reduce must be deterministic"
        )
    src.unsafe_free()


def test_gpu_partials_sum() raises:
    comptime if has_gpu():
        _partials_gpu[OP_SUM]()


def test_gpu_partials_max() raises:
    comptime if has_gpu():
        _partials_gpu[OP_MAX]()


def test_gpu_atomic_add_per_block() raises:
    comptime if has_gpu():
        var n = NB * 64
        var ctx = shared_gpu_ctx()
        var s_d = ctx.enqueue_create_buffer[DType.float32](n)
        var o_d = ctx.enqueue_create_buffer[DType.float32](1)
        var s_h = ctx.enqueue_create_host_buffer[DType.float32](n)
        var o_h = ctx.enqueue_create_host_buffer[DType.float32](1)
        ctx.synchronize()
        var want = Float64(0)
        for i in range(n):
            s_h[i] = Float32(i % 7) * 0.25
            want += Float64(s_h[i])
        o_h[0] = 0.0
        ctx.enqueue_copy(s_d, s_h)
        ctx.enqueue_copy(o_d, o_h)
        var k = ctx.compile_function[atomic_kernel[DType.float32]]()
        ctx.enqueue_function(
            k, o_d.unsafe_ptr(), s_d.unsafe_ptr(), grid_dim=NB, block_dim=64
        )
        ctx.enqueue_copy(o_h, o_d)
        ctx.synchronize()
        assert_true(
            abs(Float64(o_h[0]) - want) < 1e-2,
            String("got ", o_h[0], " want ", want),
        )


def test_cpu_partials_finalize() raises:
    var sc = heap_alloc[Float32](NB * NCOL)
    var dst = heap_alloc[Float32](NCOL)
    var sp = as_mut_kernel(sc)
    var dp = as_mut_kernel(dst)
    for i in range(NB * NCOL):
        sp[unsafe_offset=i] = Float32(i % 11) - 4.0
    PartialsReduce[DType.float32, OP_SUM].finalize_cpu(sp, dp, NB, NCOL)
    for col in range(NCOL):
        var want = Float64(0)
        for b in range(NB):
            want += Float64(sp[unsafe_offset=b * NCOL + col])
        assert_true(abs(Float64(dp[unsafe_offset=col]) - want) < 1e-4)
    PartialsReduce[DType.float32, OP_MAX].finalize_cpu(sp, dp, NB, NCOL)
    for col in range(NCOL):
        var want = Float64(-1e30)
        for b in range(NB):
            want = max(want, Float64(sp[unsafe_offset=b * NCOL + col]))
        assert_true(Float64(dp[unsafe_offset=col]) == want)
    sc.unsafe_free()
    dst.unsafe_free()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
