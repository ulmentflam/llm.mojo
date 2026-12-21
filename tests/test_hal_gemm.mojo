"""Unit tests for llmm/hal/gemm.mojo (reference GEMM tile).

Ragged shapes (m, n, k not multiples of the tile), bf16 and TF32, plain,
transpose_b and transpose_a (the dK/dV "TN" form), multi-stage cp.async rings
and the tuned attention configs, on the GPU and on the CPU backend. Inputs are small multiples of
1/8, so every product and partial sum is exact and the comparison is bit-level
up to fp32 summation order. Metal is compile-verified only.
"""

from layout import TileTensor
from layout.layout import row_major
from llmm.hal.gemm import gemm, gemm_tile
from llmm.memory import heap_alloc, as_mut_kernel
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from std.math import nan
from std.memory import bitcast
from std.testing import assert_true, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


def _fill[dt: DType](p: Pointer[Scalar[dt], MutAnyOrigin], n: Int, salt: Int):
    for i in range(n):
        p[unsafe_offset=i] = Scalar[dt](
            Float32(((i * 7 + salt * 3) % 17) - 8) * 0.125
        )


def _fill_rand[
    dt: DType
](p: Pointer[Scalar[dt], MutAnyOrigin], n: Int, salt: Int):
    """Arbitrary values in [-1, 1]: not exact in TF32 (24-bit mantissa)."""
    var x = UInt32(2463534242) + UInt32(salt) * 7919
    for i in range(n):
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        p[unsafe_offset=i] = Scalar[dt](
            Float32(Int(x & 0xFFFFFF)) / 8388608.0 - 1.0
        )


def _tf32_rna(x: Float32) -> Float32:
    """cvt.rna.tf32.f32 on the host: round to nearest, ties away from zero."""
    var bits = bitcast[DType.uint32](x)
    return bitcast[DType.float32]((bits + 0x1000) & 0xFFFFE000)


def _ref[
    dt: DType, ta: Bool, tb: Bool, tf32: Bool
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
                var av: Float32
                comptime if ta:
                    av = a[unsafe_offset=kk * m + i].cast[DType.float32]()
                else:
                    av = a[unsafe_offset=i * k + kk].cast[DType.float32]()
                comptime if tf32:
                    av = _tf32_rna(av)
                    bv = _tf32_rna(bv)
                s += av * bv
            c[unsafe_offset=i * n + j] = s


# Guard bands around every buffer. The kernel is handed a pointer PAD elements
# into the allocation. Operand guards are NaN: a read past the valid K/M/N
# region of the LAST row/column (where a row-major read runs off the buffer
# instead of into the next row) turns the product into NaN even though the other
# operand is zero-masked. C is pre-filled with SENTINEL everywhere and checked
# in the guards and in the interior (an element never written stays SENTINEL).
# PAD covers the largest overrun: 128 rows of the widest operand + one K tile.
comptime SENTINEL = Float32(-7777.0)


def _pad(m: Int, n: Int, k: Int) -> Int:
    return 128 * max(max(max(m, n), k), 64) + 4096


def _run[
    dt: DType,
    tb: Bool,
    gpu: Bool,
    rand: Bool = False,
    ta: Bool = False,
    BM: Int = 64,
    BN: Int = 64,
    BK: Int = 32,
    NUM_M: Int = 2,
    NUM_N: Int = 2,
    STAGES: Int = 1,
](m: Int, n: Int, k: Int) raises:
    var pad = _pad(m, n, k)
    var a = heap_alloc[Scalar[dt]](m * k + 2 * pad)
    var b = heap_alloc[Scalar[dt]](k * n + 2 * pad)
    var got = heap_alloc[Float32](m * n + 2 * pad)
    var want = heap_alloc[Float32](m * n)
    var anan = nan[dt]()
    for i in range(m * k + 2 * pad):
        a[unsafe_offset=i] = anan
    for i in range(k * n + 2 * pad):
        b[unsafe_offset=i] = anan
    for i in range(m * n + 2 * pad):
        got[unsafe_offset=i] = SENTINEL
    var ap = as_mut_kernel(a.unsafe_offset(pad))
    var bp = as_mut_kernel(b.unsafe_offset(pad))
    var gp = as_mut_kernel(got.unsafe_offset(pad))
    var wp = as_mut_kernel(want)
    comptime if rand:
        _fill_rand[dt](ap, m * k, 1)
        _fill_rand[dt](bp, k * n, 2)
    else:
        _fill[dt](ap, m * k, 1)
        _fill[dt](bp, k * n, 2)
    # NVIDIA rounds fp32 inputs to TF32 (cvt.rna) before the MMA; Apple's 8x8
    # simdgroup MMA multiplies fp32 in full fp32, so there the reference is exact.
    comptime if has_nvidia_gpu_accelerator():
        _ref[dt, ta, tb, rand](ap, bp, wp, m, n, k)
    else:
        _ref[dt, ta, tb, False](ap, bp, wp, m, n, k)
    comptime if gpu:
        var ctx = shared_gpu_ctx()
        var na = m * k + 2 * pad
        var nb = k * n + 2 * pad
        var nc = m * n + 2 * pad
        var a_d = ctx.enqueue_create_buffer[dt](na)
        var b_d = ctx.enqueue_create_buffer[dt](nb)
        var c_d = ctx.enqueue_create_buffer[DType.float32](nc)
        var a_h = ctx.enqueue_create_host_buffer[dt](na)
        var b_h = ctx.enqueue_create_host_buffer[dt](nb)
        var c_h = ctx.enqueue_create_host_buffer[DType.float32](nc)
        ctx.synchronize()
        for i in range(na):
            a_h[i] = a[unsafe_offset=i]
        for i in range(nb):
            b_h[i] = b[unsafe_offset=i]
        for i in range(nc):
            c_h[i] = SENTINEL
        ctx.enqueue_copy(a_d, a_h)
        ctx.enqueue_copy(b_d, b_h)
        ctx.enqueue_copy(c_d, c_h)  # c_d initialised to the sentinel
        gemm[
            dt,
            DType.float32,
            transpose_a=ta,
            transpose_b=tb,
            BM=BM,
            BN=BN,
            BK=BK,
            NUM_M=NUM_M,
            NUM_N=NUM_N,
            STAGES=STAGES,
        ](
            ctx,
            a_d.unsafe_ptr().unsafe_offset(pad),
            b_d.unsafe_ptr().unsafe_offset(pad),
            c_d.unsafe_ptr().unsafe_offset(pad),
            m,
            n,
            k,
        )
        ctx.enqueue_copy(c_h, c_d)
        ctx.synchronize()
        for i in range(nc):
            got[unsafe_offset=i] = c_h[i]
    else:
        var ct = TileTensor(gp, row_major(m, n))
        comptime if ta:
            var at = TileTensor(ap, row_major(k, m))
            comptime if tb:
                var bt = TileTensor(bp, row_major(n, k))
                for bi in range((m + 63) // 64):
                    for bj in range((n + 63) // 64):
                        gemm_tile[
                            dt,
                            DType.float32,
                            64,
                            64,
                            32,
                            2,
                            2,
                            transpose_a=True,
                            transpose_b=True,
                        ](at, bt, ct, bi * 64, bj * 64, m, n, k)
            else:
                var bt = TileTensor(bp, row_major(k, n))
                for bi in range((m + 63) // 64):
                    for bj in range((n + 63) // 64):
                        gemm_tile[
                            dt,
                            DType.float32,
                            64,
                            64,
                            32,
                            2,
                            2,
                            transpose_a=True,
                            transpose_b=False,
                        ](at, bt, ct, bi * 64, bj * 64, m, n, k)
        else:
            var at = TileTensor(ap, row_major(m, k))
            comptime if tb:
                var bt = TileTensor(bp, row_major(n, k))
                for bi in range((m + 63) // 64):
                    for bj in range((n + 63) // 64):
                        gemm_tile[
                            dt,
                            DType.float32,
                            64,
                            64,
                            32,
                            2,
                            2,
                            transpose_b=True,
                        ](at, bt, ct, bi * 64, bj * 64, m, n, k)
            else:
                var bt = TileTensor(bp, row_major(k, n))
                for bi in range((m + 63) // 64):
                    for bj in range((n + 63) // 64):
                        gemm_tile[
                            dt,
                            DType.float32,
                            64,
                            64,
                            32,
                            2,
                            2,
                            transpose_b=False,
                        ](at, bt, ct, bi * 64, bj * 64, m, n, k)
    var bad = 0
    var worst = Float32(0)
    var tol = Float32(1e-3)
    if rand:
        # TF32-rounded reference on NVIDIA; exact fp32 (summation order only)
        # elsewhere
        tol = Float32(5e-4) if has_nvidia_gpu_accelerator() else Float32(1e-4)
    for i in range(m * n):
        var e = abs(gp[unsafe_offset=i] - want[unsafe_offset=i])
        # NaN or an untouched sentinel both fail (NaN compares False, so test
        # the negation)
        if not (e <= tol):
            bad += 1
        else:
            worst = max(worst, e)
    var guard_bad = 0
    for i in range(pad):
        if got[unsafe_offset=i] != SENTINEL:
            guard_bad += 1
        if got[unsafe_offset=pad + m * n + i] != SENTINEL:
            guard_bad += 1
    a.unsafe_free()
    b.unsafe_free()
    got.unsafe_free()
    want.unsafe_free()
    assert_true(
        bad == 0 and guard_bad == 0,
        String(
            "m=",
            m,
            " n=",
            n,
            " k=",
            k,
            " mismatches ",
            bad,
            " (worst ok ",
            worst,
            ") C guard elements overwritten ",
            guard_bad,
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
        _run[DType.bfloat16, True, True](130, 70, 90)  # k % 32 != 0: B K-mask


def test_gpu_fp32_tf32_ragged() raises:
    comptime if has_gpu():
        _run[DType.float32, False, True](77, 100, 50)


def test_gpu_fp32_tf32_rounds_to_nearest() raises:
    """Inputs that are NOT exact in TF32: truncating the low 13 bits (the
    pre-fix behaviour) misses the round-to-nearest reference by ~1e-3. On
    Apple the MMA is full fp32, so the same inputs are checked against the exact
    fp32 reference (tight tolerance)."""
    comptime if has_gpu():
        _run[DType.float32, False, True, True](64, 64, 64)
        _run[DType.float32, True, True, True](37, 50, 67)


def test_gpu_fp32_tf32_transpose_b() raises:
    comptime if has_gpu():
        _run[DType.float32, True, True](64, 64, 64)


def test_cpu_transpose_a_ragged() raises:
    _run[DType.bfloat16, False, False, False, True](70, 65, 100)
    _run[DType.float32, True, False, False, True](37, 50, 67)


def test_gpu_bf16_transpose_a_ragged_k() raises:
    # TN (dK/dV): m is a tile multiple, so the cp.async fast path runs with a
    # ragged K; its row mask min(BK, k - k0) is the only thing keeping the last
    # K tile (rows past the end of A, NaN guard) out of the sum.
    comptime if has_gpu():
        _run[DType.bfloat16, False, True, False, True](128, 64, 100)
        _run[DType.float32, False, True, False, True](128, 64, 100)


def test_gpu_transpose_a_ragged_m() raises:
    # ragged m and k: the slow (element-load) path
    comptime if has_gpu():
        _run[DType.bfloat16, False, True, False, True](77, 100, 50)
        _run[DType.float32, False, True, False, True](37, 64, 37)
        _run[DType.bfloat16, True, True, False, True](70, 65, 90)


def test_gpu_multistage_ring() raises:
    # STAGES >= 2: the cp.async ring (NVIDIA full tiles) and its tails
    comptime if has_gpu():
        _run[DType.bfloat16, False, True, False, False, 64, 64, 32, 2, 2, 2](
            128, 128, 100
        )
        _run[DType.bfloat16, True, True, False, False, 64, 64, 32, 2, 2, 3](
            128, 128, 100
        )
        _run[DType.float32, False, True, False, False, 64, 64, 16, 2, 2, 3](
            128, 128, 100
        )
        _run[DType.bfloat16, False, True, False, True, 64, 64, 32, 2, 2, 2](
            128, 64, 100
        )
        _run[DType.bfloat16, False, True, False, False, 64, 64, 32, 2, 2, 3](
            77, 100, 50
        )


def test_gpu_tuned_attention_configs() raises:
    # The two per-shape configs _attn_gemm_batched_hal_tuned selects, at ragged
    # and aligned sizes: NT 128x64 (4x2 warps, 3 stages) and NN/TN 64x64
    # (2x2 warps, 2 stages, BK 2x).
    comptime if has_gpu():
        _run[DType.bfloat16, True, True, False, False, 128, 64, 32, 4, 2, 3](
            130, 70, 100
        )
        _run[DType.bfloat16, True, True, False, False, 128, 64, 32, 4, 2, 3](
            128, 128, 64
        )
        _run[DType.float32, True, True, False, False, 128, 64, 16, 4, 2, 3](
            130, 70, 100
        )
        _run[DType.bfloat16, False, True, False, False, 64, 64, 64, 2, 2, 2](
            128, 64, 100
        )
        _run[DType.bfloat16, False, True, False, True, 64, 64, 64, 2, 2, 2](
            128, 64, 100
        )
        _run[DType.float32, False, True, False, True, 64, 64, 32, 2, 2, 2](
            128, 64, 100
        )
        _run[DType.float32, False, True, False, False, 64, 64, 32, 2, 2, 2](
            77, 64, 100
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
