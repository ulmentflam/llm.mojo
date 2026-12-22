# ===----------------------------------------------------------------------=== #
# Edge-mask tests for the three 32x32-tile transpose kernels at sizes that are
# NOT multiples of 32 (V6 LOW-1): `_quantize_transpose_kernel_devscale`,
# `_quantize_dual_kernel_devscale` (llmm/lowp.mojo) and
# `_rht_transpose_tiled_kernel` (llmm/matmul.mojo).
#
# Their store masks are `goc < cols and gor < rows`. Dropping the `gor < rows`
# half is invisible to a launch with many blocks and a result-only compare: the
# stray writes land in other blocks' output rows, and which write wins depends
# on block order. So each case here
#   * launches ONE block (the kernels loop over tiles, so grid=(1,) is valid):
#     tiles run in a fixed order, the stray write of a late tile (last tile row)
#     lands on an earlier tile's already-written output and corrupts it, and no
#     other block exists to race with;
#   * allocates every output as SENTINEL-filled with GUARD bytes/elements on
#     both sides: the stray write of the last output row runs past the buffer
#     end into the guard;
#   * compares every output element exactly (fp8 bytes against the host
#     encode_e4m3; the RHT against an exact integer oracle) and every guard
#     against the sentinel.
# Inputs of the RHT test are small integers so all sums are exact in bf16.
# GPU-only (NVIDIA), like the other lowp tests.
# ===----------------------------------------------------------------------=== #

from max.gpu.host import DeviceContext
from std.random import random_float64, seed
from std.testing import TestSuite, assert_true

from llmm.hadamard import hadamard_sign
from llmm.lowp import (
    RoundMode,
    encode_e4m3,
    _quantize_transpose_kernel_devscale,
    _quantize_dual_kernel_devscale,
    _QT_BLOCK,
)
from llmm.matmul import _rht_transpose_tiled_kernel
from llmm.memory import MutKernelPtr, ImmutKernelPtr
from llmm.vendor import has_nvidia_gpu_accelerator

from _gpu_test_common import HAS_TEST_GPU, shared_gpu_ctx

comptime GUARD = 4096
comptime SENT8 = UInt8(0xFF)  # not an e4m3fn byte the encoder emits (NaN)
comptime IN_DT = DType.bfloat16
comptime SCALE = Float32(10.0)


def _fill_in(host: Pointer[Scalar[IN_DT], MutAnyOrigin], n: Int, ints: Bool):
    seed(7 + n)
    for i in range(n):
        var v: Float32
        if ints:
            v = Float32(Int(random_float64() * 17.0) - 8)
        else:
            v = Float32((random_float64() * 2.0 - 1.0) * 3.0)
        host[unsafe_offset=i] = v.cast[IN_DT]()


def _check_guards(
    h: Pointer[UInt8, MutAnyOrigin], n: Int, label: String
) raises:
    var bad = 0
    for i in range(GUARD):
        if h[unsafe_offset=i] != SENT8:
            bad += 1
        if h[unsafe_offset=GUARD + n + i] != SENT8:
            bad += 1
    assert_true(bad == 0, label + ": wrote outside the output (guard bytes)")


def _run_qt(rows: Int, cols: Int, dual: Bool) raises:
    var ctx = shared_gpu_ctx()
    var n = rows * cols
    var host_in = ctx.enqueue_create_host_buffer[IN_DT](n)
    _fill_in(host_in.unsafe_ptr().as_unsafe_any_origin(), n, False)
    var dev_in = ctx.enqueue_create_buffer[IN_DT](n)
    dev_in.enqueue_copy_from(host_in)
    var host_sc = ctx.enqueue_create_host_buffer[DType.float32](1)
    host_sc.unsafe_ptr()[unsafe_offset=0] = SCALE
    var dev_sc = ctx.enqueue_create_buffer[DType.float32](1)
    dev_sc.enqueue_copy_from(host_sc)

    # transposed output (and, for dual, a natural-layout output), each guarded
    var h_t = ctx.enqueue_create_host_buffer[DType.uint8](n + 2 * GUARD)
    var h_n = ctx.enqueue_create_host_buffer[DType.uint8](n + 2 * GUARD)
    for i in range(n + 2 * GUARD):
        h_t.unsafe_ptr()[unsafe_offset=i] = SENT8
        h_n.unsafe_ptr()[unsafe_offset=i] = SENT8
    var d_t = ctx.enqueue_create_buffer[DType.uint8](n + 2 * GUARD)
    var d_n = ctx.enqueue_create_buffer[DType.uint8](n + 2 * GUARD)
    d_t.enqueue_copy_from(h_t)
    d_n.enqueue_copy_from(h_n)
    ctx.synchronize()

    var pt = d_t.unsafe_ptr().unsafe_offset(GUARD).as_unsafe_any_origin()
    var pn = d_n.unsafe_ptr().unsafe_offset(GUARD).as_unsafe_any_origin()
    var pin = dev_in.unsafe_ptr().as_imm().as_unsafe_any_origin()
    var psc = dev_sc.unsafe_ptr().as_imm().as_unsafe_any_origin()
    if dual:
        var k = ctx.compile_function[
            _quantize_dual_kernel_devscale[
                IN_DT, DType.float8_e4m3fn, RoundMode.RNE
            ]
        ]()
        ctx.enqueue_function(
            k,
            pn,
            pt,
            pin,
            psc,
            Int64(rows),
            Int64(cols),
            grid_dim=(1,),
            block_dim=(_QT_BLOCK,),
        )
    else:
        var k = ctx.compile_function[
            _quantize_transpose_kernel_devscale[
                IN_DT, DType.float8_e4m3fn, RoundMode.RNE
            ]
        ]()
        ctx.enqueue_function(
            k,
            pt,
            pin,
            psc,
            Int64(rows),
            Int64(cols),
            grid_dim=(1,),
            block_dim=(_QT_BLOCK,),
        )
    ctx.synchronize()
    d_t.enqueue_copy_to(h_t)
    d_n.enqueue_copy_to(h_n)
    ctx.synchronize()

    var tp = h_t.unsafe_ptr().as_unsafe_any_origin()
    var np = h_n.unsafe_ptr().as_unsafe_any_origin()
    var bad_t = 0
    var bad_n = 0
    for r in range(rows):
        for c in range(cols):
            var want = encode_e4m3(
                host_in.unsafe_ptr()[unsafe_offset=r * cols + c].cast[
                    DType.float32
                ]()
                * SCALE
            )
            if tp[unsafe_offset=GUARD + c * rows + r] != want:
                bad_t += 1
            if dual and np[unsafe_offset=GUARD + r * cols + c] != want:
                bad_n += 1
    _check_guards(tp, n, "transposed output")
    if dual:
        _check_guards(np, n, "natural output")
    else:
        # the natural buffer is untouched by the transpose-only kernel
        for i in range(n + 2 * GUARD):
            assert_true(np[unsafe_offset=i] == SENT8, "unrelated buffer hit")
    assert_true(
        bad_t == 0,
        "transposed fp8 output mismatches at " + String(bad_t) + " elements",
    )
    assert_true(
        bad_n == 0,
        "natural fp8 output mismatches at " + String(bad_n) + " elements",
    )


def test_quantize_transpose_edge_masks() raises:
    comptime if has_nvidia_gpu_accelerator():
        _run_qt(37, 53, False)
        _run_qt(70, 45, False)
        _run_qt(33, 31, False)


def test_quantize_dual_edge_masks() raises:
    comptime if has_nvidia_gpu_accelerator():
        _run_qt(37, 53, True)
        _run_qt(70, 45, True)
        _run_qt(33, 31, True)


def _run_rht(rows: Int, cols: Int) raises:
    var ctx = shared_gpu_ctx()
    var n = rows * cols
    var host_in = ctx.enqueue_create_host_buffer[IN_DT](n)
    _fill_in(host_in.unsafe_ptr().as_unsafe_any_origin(), n, True)
    var dev_in = ctx.enqueue_create_buffer[IN_DT](n)
    dev_in.enqueue_copy_from(host_in)
    # sentinel: a value no RHT output can take (sums of 16 integers <= 8 in
    # magnitude never reach 1000)
    comptime SENT = Float32(1000.0)
    var h_o = ctx.enqueue_create_host_buffer[IN_DT](n + 2 * GUARD)
    for i in range(n + 2 * GUARD):
        h_o.unsafe_ptr()[unsafe_offset=i] = SENT.cast[IN_DT]()
    var d_o = ctx.enqueue_create_buffer[IN_DT](n + 2 * GUARD)
    d_o.enqueue_copy_from(h_o)
    ctx.synchronize()
    var k = ctx.compile_function[_rht_transpose_tiled_kernel[IN_DT, 256]]()
    ctx.enqueue_function(
        k,
        d_o.unsafe_ptr().unsafe_offset(GUARD).as_unsafe_any_origin(),
        dev_in.unsafe_ptr().as_imm().as_unsafe_any_origin(),
        Int64(rows),
        Int64(cols),
        grid_dim=(1,),
        block_dim=(256,),
    )
    ctx.synchronize()
    d_o.enqueue_copy_to(h_o)
    ctx.synchronize()
    var o = h_o.unsafe_ptr()
    var bad = 0
    # out[c, 16b + j] = sum_i (-1)^popcount(i & j) * s[i] * in[16b + i, c]
    for c in range(cols):
        for b in range(rows // 16):
            for j in range(16):
                var want = Float32(0)
                for i in range(16):
                    var sgn = Float32(1)
                    if _popc(i & j) % 2 == 1:
                        sgn = -1
                    var x = host_in.unsafe_ptr()[
                        unsafe_offset=(16 * b + i) * cols + c
                    ].cast[DType.float32]()
                    want += sgn * hadamard_sign(i) * x
                var got = o[unsafe_offset=GUARD + c * rows + 16 * b + j].cast[
                    DType.float32
                ]()
                if got != want:
                    bad += 1
    var gbad = 0
    for i in range(GUARD):
        if o[unsafe_offset=i].cast[DType.float32]() != SENT:
            gbad += 1
        if o[unsafe_offset=GUARD + n + i].cast[DType.float32]() != SENT:
            gbad += 1
    assert_true(gbad == 0, "RHT transpose wrote outside the output (guards)")
    assert_true(
        bad == 0, "RHT transpose mismatches at " + String(bad) + " elements"
    )


def _popc(x: Int) -> Int:
    var n = 0
    var v = x
    while v != 0:
        n += v & 1
        v >>= 1
    return n


def test_rht_transpose_edge_masks() raises:
    # rows must be a multiple of 16 (the kernel's contract) but is not a
    # multiple of 32, so the last tile row is half empty
    comptime if has_nvidia_gpu_accelerator():
        _run_rht(48, 40)
        _run_rht(80, 37)
        _run_rht(16, 33)


def main() raises:
    # Every test launches a GPU kernel: comptime-gate discovery so a host with
    # no NVIDIA/Apple accelerator builds, and reports the file as skipped.
    comptime if HAS_TEST_GPU:
        TestSuite.discover_tests[__functions_in_module()]().run()
    else:
        print(
            "SKIP tests/test_lowp_edge_masks.mojo: needs an NVIDIA or Apple GPU"
        )
