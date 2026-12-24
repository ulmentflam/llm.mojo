# ===----------------------------------------------------------------------=== #
# Numerical check of the value-argument linalg.matmul epilogues in
# llmm/matmul.mojo on the CPU target (Mojo 1.3 / MAX 26.8 passes the epilogue
# as `matmul[...](c, a, b, epilogue_fn, ctx=ctx)`): the bias epilogue, the
# GELU pre-activation + activation epilogue (matmul_fwd, use_gelu=True) and the
# gelu-backward d_input epilogue (matmul_d_input_bwd, use_gelu=True). Each is
# compared against an independent float64 reference computed here, not against
# another path of the same code. The default (gelu) build only: the reference
# is the tanh-approximation GELU.
# ===----------------------------------------------------------------------=== #

from std.math import tanh
from std.testing import assert_true, TestSuite

from max.gpu.host import DeviceContext

from llmm.gelu import MLP_RELU2
from llmm.matmul import matmul_fwd, matmul_d_input_bwd
from llmm.memory import (
    MutMemPtr,
    as_mut_kernel,
    as_immut_kernel_from_mut,
    heap_alloc,
)
from llmm.vendor import CPU_CTX_TARGET

comptime DT = DType.float32
comptime TARGET = "cpu"
comptime ROWS = 6
comptime C = 5
comptime OC = 19  # not a multiple of any SIMD width


def _fill(p: MutMemPtr[DT], n: Int, seed: Int):
    for i in range(n):
        var x = Float32((i * 37 + seed * 17) % 23) - 11.0
        p[unsafe_offset=i] = x * 0.11


def _alloc(n: Int) -> MutMemPtr[DT]:
    var p = heap_alloc[Scalar[DT]](n)
    var q = rebind[MutMemPtr[DT]](p.as_unsafe_any_origin())
    for i in range(n):
        q[unsafe_offset=i] = 0.0
    return q


# tanh-approximation GELU: 0.5 x (1 + tanh(K (x + A x^3))), K = sqrt(2/pi)
comptime GELU_K = 0.7978845608028654
comptime GELU_A = 0.044715


def _gelu(x: Float64) -> Float64:
    return 0.5 * x * (1.0 + tanh(GELU_K * (x + GELU_A * x * x * x)))


def _gelu_grad(x: Float64) -> Float64:
    var t = tanh(GELU_K * (x + GELU_A * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_K * (
        1.0 + 3.0 * GELU_A * x * x
    )


def _close(got: Float32, want: Float64) -> Bool:
    return abs(Float64(got) - want) <= 2e-5 * (1.0 + abs(want))


def _run_fwd[use_gelu: Bool, has_bias: Bool]() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var inp = _alloc(ROWS * C)
    var w = _alloc(OC * C)
    var bias = _alloc(OC)
    var out = _alloc(ROWS * OC)
    var pre = _alloc(ROWS * OC)
    _fill(inp, ROWS * C, 1)
    _fill(w, OC * C, 2)
    _fill(bias, OC, 3)
    matmul_fwd[DT, TARGET, use_gelu=use_gelu, has_bias=has_bias](
        as_mut_kernel[DT](out),
        as_mut_kernel[DT](pre),
        as_immut_kernel_from_mut[DT](inp),
        as_immut_kernel_from_mut[DT](w),
        as_immut_kernel_from_mut[DT](bias),
        Int64(ROWS),
        Int64(1),
        Int64(C),
        Int64(OC),
        ctx,
    )
    ctx.synchronize()
    var nonzero = 0
    for r in range(ROWS):
        for o in range(OC):
            var acc = Float64(0)
            for k in range(C):
                acc += Float64(inp[unsafe_offset=r * C + k]) * Float64(
                    w[unsafe_offset=o * C + k]
                )
            comptime if has_bias:
                acc += Float64(bias[unsafe_offset=o])
            var i = r * OC + o
            comptime if use_gelu:
                assert_true(_close(pre[unsafe_offset=i], acc), "pre_gelu off")
                assert_true(_close(out[unsafe_offset=i], _gelu(acc)), "act off")
            else:
                assert_true(_close(out[unsafe_offset=i], acc), "out off")
            if abs(acc) > 1e-3:
                nonzero += 1
    assert_true(nonzero > ROWS * OC // 2, "reference trivially zero")


def test_fwd_bias_epilogue() raises:
    _run_fwd[False, True]()


def test_fwd_bias_gelu_epilogue() raises:
    comptime if not MLP_RELU2:
        _run_fwd[True, True]()


def test_fwd_gelu_no_bias_epilogue() raises:
    comptime if not MLP_RELU2:
        _run_fwd[True, False]()


def _run_d_input[use_gelu: Bool]() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var d_out = _alloc(ROWS * OC)
    var w = _alloc(OC * C)
    var pre = _alloc(ROWS * C)
    var d_in = _alloc(ROWS * C)
    _fill(d_out, ROWS * OC, 4)
    _fill(w, OC * C, 5)
    _fill(pre, ROWS * C, 6)
    matmul_d_input_bwd[DT, TARGET, use_gelu](
        as_mut_kernel[DT](d_in),
        as_immut_kernel_from_mut[DT](d_out),
        as_immut_kernel_from_mut[DT](w),
        as_immut_kernel_from_mut[DT](pre),
        Int64(ROWS),
        Int64(1),
        Int64(C),
        Int64(OC),
        ctx,
    )
    ctx.synchronize()
    var nonzero = 0
    for r in range(ROWS):
        for k in range(C):
            var acc = Float64(0)
            for o in range(OC):
                acc += Float64(d_out[unsafe_offset=r * OC + o]) * Float64(
                    w[unsafe_offset=o * C + k]
                )
            var i = r * C + k
            comptime if use_gelu:
                acc *= _gelu_grad(Float64(pre[unsafe_offset=i]))
            assert_true(_close(d_in[unsafe_offset=i], acc), "d_input off")
            if abs(acc) > 1e-3:
                nonzero += 1
    assert_true(nonzero > ROWS * C // 2, "reference trivially zero")


def test_d_input_plain() raises:
    _run_d_input[False]()


def test_d_input_gelu_epilogue() raises:
    comptime if not MLP_RELU2:
        _run_d_input[True]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
