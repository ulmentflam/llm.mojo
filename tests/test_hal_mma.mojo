"""Unit tests for llmm/hal/mma.mojo (warp-tile MMA atom).

NVIDIA: bf16 and TF32 (fp32) on a non-square 2x3 warp tile (32x48), full and
bounded (masked rows/cols/K), transpose_b, store_apply with a position-dependent
epilogue (so a wrong acc (row, col) map fails). CPU: the same checks on the
host backend. Metal is compile-verified only (see docs/ai/structured_kernels_hal.md).
GPU tests share the one process-wide DeviceContext (tests/_gpu_test_common.mojo).
"""

from layout import TileTensor
from layout.layout import row_major
from llmm.hal.mma import Mma
from llmm.memory import heap_alloc, as_mut_kernel
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from max.gpu.host import DeviceContext
from std.memory import Pointer
from std.testing import assert_true, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


comptime TM = 32
comptime TN = 48
comptime TK = 32
comptime VR = 21  # valid rows
comptime VC = 37  # valid cols
comptime VK = 24  # valid k


@always_inline
def _epi(row: Int, col: Int, v: Float32) -> Float32:
    return v * 2.0 + Float32(row * 100 + col)


def _fill[dt: DType](p: Pointer[Scalar[dt], MutAnyOrigin], n: Int, salt: Int):
    for i in range(n):
        # small multiples of 1/8: exact in bf16 and tf32, sums exact in fp32
        p[unsafe_offset=i] = Scalar[dt](
            Float32(((i * 7 + salt * 3) % 17) - 8) * 0.125
        )


def mma_kernel[
    dt: DType, bounded: Bool, tb: Bool, epi: Bool
](
    a_ptr: Pointer[Scalar[dt], MutAnyOrigin],
    b_ptr: Pointer[Scalar[dt], MutAnyOrigin],
    c_ptr: Pointer[Float32, MutAnyOrigin],
):
    var a = TileTensor(a_ptr, row_major[TM, TK]())
    var c = TileTensor(c_ptr, row_major[TM, TN]())
    var m = Mma[dt, DType.float32, 2, 3, transpose_b=tb]()
    var acc = m.zero()
    comptime if tb:
        var b = TileTensor(b_ptr, row_major[TN, TK]())
        comptime if bounded:
            m.mma_bounded(acc, a, b, VR, VC, VK)
        else:
            m.mma(acc, a, b)
    else:
        var b = TileTensor(b_ptr, row_major[TK, TN]())
        comptime if bounded:
            m.mma_bounded(acc, a, b, VR, VC, VK)
        else:
            m.mma(acc, a, b)
    comptime if epi:
        m.store_apply[_epi](acc, c, VR, VC)
    else:
        comptime if bounded:
            m.store_bounded(acc, c, VR, VC)
        else:
            m.store(acc, c)


def _reference[
    dt: DType, bounded: Bool, tb: Bool, epi: Bool
](
    a: Pointer[Scalar[dt], MutAnyOrigin],
    b: Pointer[Scalar[dt], MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
):
    var vr = VR if bounded else TM
    var vc = VC if bounded else TN
    var vk = VK if bounded else TK
    for i in range(TM):
        for j in range(TN):
            var s = Float32(0)
            for k in range(vk):
                var av = a[unsafe_offset=i * TK + k].cast[DType.float32]()
                var bv: Float32
                comptime if tb:
                    bv = b[unsafe_offset=j * TK + k].cast[DType.float32]()
                else:
                    bv = b[unsafe_offset=k * TN + j].cast[DType.float32]()
                if i < vr and j < vc:
                    s += av * bv
            if epi:
                dst[unsafe_offset=i * TN + j] = _epi(i, j, s) if (
                    i < VR and j < VC
                ) else Float32(-1)
            else:
                dst[unsafe_offset=i * TN + j] = s if (
                    i < vr and j < vc
                ) else Float32(-1)


def _run[dt: DType, bounded: Bool, tb: Bool, epi: Bool, gpu: Bool]() raises:
    var a = heap_alloc[Scalar[dt]](TM * TK)
    var b = heap_alloc[Scalar[dt]](TK * TN)
    var got = heap_alloc[Float32](TM * TN)
    var want = heap_alloc[Float32](TM * TN)
    var ap = as_mut_kernel(a)
    var bp = as_mut_kernel(b)
    var gp = as_mut_kernel(got)
    var wp = as_mut_kernel(want)
    _fill[dt](ap, TM * TK, 1)
    _fill[dt](bp, TK * TN, 2)
    for i in range(TM * TN):
        got[
            unsafe_offset=i
        ] = -1.0  # untouched elements must stay -1 (bounded stores)
    _reference[dt, bounded, tb, epi](ap, bp, wp)
    comptime if gpu:
        var ctx = shared_gpu_ctx()
        var a_d = ctx.enqueue_create_buffer[dt](TM * TK)
        var b_d = ctx.enqueue_create_buffer[dt](TK * TN)
        var c_d = ctx.enqueue_create_buffer[DType.float32](TM * TN)
        var a_h = ctx.enqueue_create_host_buffer[dt](TM * TK)
        var b_h = ctx.enqueue_create_host_buffer[dt](TK * TN)
        var c_h = ctx.enqueue_create_host_buffer[DType.float32](TM * TN)
        ctx.synchronize()
        for i in range(TM * TK):
            a_h[i] = a[unsafe_offset=i]
        for i in range(TK * TN):
            b_h[i] = b[unsafe_offset=i]
        for i in range(TM * TN):
            c_h[i] = -1.0
        ctx.enqueue_copy(a_d, a_h)
        ctx.enqueue_copy(b_d, b_h)
        ctx.enqueue_copy(c_d, c_h)
        var k = ctx.compile_function[mma_kernel[dt, bounded, tb, epi]]()
        ctx.enqueue_function(
            k,
            a_d.unsafe_ptr(),
            b_d.unsafe_ptr(),
            c_d.unsafe_ptr(),
            grid_dim=1,
            block_dim=32,
        )
        ctx.enqueue_copy(c_h, c_d)
        ctx.synchronize()
        for i in range(TM * TN):
            got[unsafe_offset=i] = c_h[i]
    else:
        mma_kernel[dt, bounded, tb, epi](ap, bp, gp)
    var bad = 0
    var worst = Float32(0)
    for i in range(TM * TN):
        var e = abs(got[unsafe_offset=i] - want[unsafe_offset=i])
        # NaN compares False against everything, so test the negation (a NaN
        # output must count as a mismatch, not pass)
        if not (e <= 1e-4):
            bad += 1
        else:
            worst = max(worst, e)
    a.unsafe_free()
    b.unsafe_free()
    got.unsafe_free()
    want.unsafe_free()
    assert_true(bad == 0, String("mismatches: ", bad, " worst ", worst))


def test_cpu_bf16_full() raises:
    _run[DType.bfloat16, False, False, False, False]()


def test_cpu_bf16_bounded_tb_epi() raises:
    _run[DType.bfloat16, True, True, True, False]()


def test_cpu_fp32_bounded() raises:
    _run[DType.float32, True, False, False, False]()


def test_gpu_bf16_full() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, False, False, False, True]()


def test_gpu_bf16_transpose_b() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, False, True, False, True]()


def test_gpu_bf16_bounded() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, True, False, False, True]()


def test_gpu_bf16_bounded_transpose_b_epilogue() raises:
    comptime if has_gpu():
        _run[DType.bfloat16, True, True, True, True]()


def test_gpu_fp32_tf32_full() raises:
    comptime if has_gpu():
        _run[DType.float32, False, False, False, True]()


def test_gpu_fp32_tf32_bounded_transpose_b() raises:
    comptime if has_gpu():
        _run[DType.float32, True, True, False, True]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
