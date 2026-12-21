"""Unit tests for llmm/hal/gemm.mojo (reference GEMM tile).

Ragged shapes (m, n, k not multiples of the tile), bf16 and TF32, plain and
transpose_b, on the GPU and on the CPU backend. Inputs are small multiples of
1/8, so every product and partial sum is exact and the comparison is bit-level
up to fp32 summation order. Metal is compile-verified only.
"""

from layout import TileTensor
from layout.layout import row_major
from llmm.hal.gemm import gemm, gemm_tile
from llmm.memory import heap_alloc, as_mut_kernel
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from std.testing import assert_true, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


def _fill[dt: DType](p: Pointer[Scalar[dt], MutAnyOrigin], n: Int, salt: Int):
    for i in range(n):
        p[unsafe_offset=i] = Scalar[dt](
            Float32(((i * 7 + salt * 3) % 17) - 8) * 0.125
        )


def _ref[
    dt: DType, tb: Bool
](
    a: Pointer[Scalar[dt], MutAnyOrigin],
    b: Pointer[Scalar[dt], MutAnyOrigin],
    c: Pointer[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    for i in range(m):
        for j in range(n):
            var s = Float32(0)
            for kk in range(k):
                var bv: Float32
                comptime if tb:
                    bv = b[unsafe_offset=j * k + kk].cast[DType.float32]()
                else:
                    bv = b[unsafe_offset=kk * n + j].cast[DType.float32]()
                s += a[unsafe_offset=i * k + kk].cast[DType.float32]() * bv
            c[unsafe_offset=i * n + j] = s


def _run[dt: DType, tb: Bool, gpu: Bool](m: Int, n: Int, k: Int) raises:
    var a = heap_alloc[Scalar[dt]](m * k)
    var b = heap_alloc[Scalar[dt]](k * n)
    var got = heap_alloc[Float32](m * n)
    var want = heap_alloc[Float32](m * n)
    var ap = as_mut_kernel(a)
    var bp = as_mut_kernel(b)
    var gp = as_mut_kernel(got)
    var wp = as_mut_kernel(want)
    _fill[dt](ap, m * k, 1)
    _fill[dt](bp, k * n, 2)
    _ref[dt, tb](ap, bp, wp, m, n, k)
    comptime if gpu:
        var ctx = shared_gpu_ctx()
        var a_d = ctx.enqueue_create_buffer[dt](m * k)
        var b_d = ctx.enqueue_create_buffer[dt](k * n)
        var c_d = ctx.enqueue_create_buffer[DType.float32](m * n)
        var a_h = ctx.enqueue_create_host_buffer[dt](m * k)
        var b_h = ctx.enqueue_create_host_buffer[dt](k * n)
        var c_h = ctx.enqueue_create_host_buffer[DType.float32](m * n)
        ctx.synchronize()
        for i in range(m * k):
            a_h[i] = ap[unsafe_offset=i]
        for i in range(k * n):
            b_h[i] = bp[unsafe_offset=i]
        ctx.enqueue_copy(a_d, a_h)
        ctx.enqueue_copy(b_d, b_h)
        gemm[dt, DType.float32, transpose_b=tb](
            ctx, a_d.unsafe_ptr(), b_d.unsafe_ptr(), c_d.unsafe_ptr(), m, n, k
        )
        ctx.enqueue_copy(c_h, c_d)
        ctx.synchronize()
        for i in range(m * n):
            gp[unsafe_offset=i] = c_h[i]
    else:
        var at = TileTensor(ap, row_major(m, k))
        var ct = TileTensor(gp, row_major(m, n))
        comptime if tb:
            var bt = TileTensor(bp, row_major(n, k))
            for bi in range((m + 63) // 64):
                for bj in range((n + 63) // 64):
                    gemm_tile[
                        dt, DType.float32, 64, 64, 32, 2, 2, transpose_b=True
                    ](at, bt, ct, bi * 64, bj * 64, m, n, k)
        else:
            var bt = TileTensor(bp, row_major(k, n))
            for bi in range((m + 63) // 64):
                for bj in range((n + 63) // 64):
                    gemm_tile[
                        dt, DType.float32, 64, 64, 32, 2, 2, transpose_b=False
                    ](at, bt, ct, bi * 64, bj * 64, m, n, k)
    var bad = 0
    var worst = Float32(0)
    for i in range(m * n):
        var e = abs(got[unsafe_offset=i] - want[unsafe_offset=i])
        worst = max(worst, e)
        if e > 1e-3:
            bad += 1
    a.unsafe_free()
    b.unsafe_free()
    got.unsafe_free()
    want.unsafe_free()
    assert_true(
        bad == 0,
        String(
            "m=", m, " n=", n, " k=", k, " mismatches ", bad, " worst ", worst
        ),
    )


def test_cpu_bf16_ragged() raises:
    _run[DType.bfloat16, False, False](77, 100, 50)


def test_cpu_fp32_transpose_b_ragged() raises:
    _run[DType.float32, True, False](70, 65, 33)


def test_gpu_bf16_aligned() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, False, True](128, 128, 128)


def test_gpu_bf16_ragged() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, False, True](77, 100, 50)


def test_gpu_bf16_transpose_b_ragged() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, True, True](130, 70, 96)


def test_gpu_fp32_tf32_ragged() raises:
    comptime if has_gpu():
        _run[DType.float32, False, True](77, 100, 50)


def test_gpu_fp32_tf32_transpose_b() raises:
    comptime if has_gpu():
        _run[DType.float32, True, True](64, 64, 64)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
