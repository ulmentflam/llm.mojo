"""Interleaved A/B micro-benchmark of the attention batched GEMMs.

Shapes (README config: B=4, NH=12 -> BH=48, T=1024, hd=64):
  QK^T   C[T,T]  = Q[T,hd] . K[T,hd]^T     (tb)     = _attention_bmm_scoreout, dO.V^T
  P.V    C[T,hd] = P[T,T]  . V[T,hd]                = _attention_bmm_headout (fwd A.V, dS.K)
  dK/dV  C[T,hd] = dS[T,T]^T . Q[T,hd]      (ta)    = attention_bwd_gemm dK / dV
each in bf16 and fp32 (TF32 tensor cores on NVIDIA).

ARMS (all in ONE process so a shared tenant's load cancels in the ratios):
  0  the production route `_attn_gemm_batched` (cuBLAS strided-batched on NVIDIA)
  1  the same call again          -> A/A noise floor (arm 0 vs arm 1)
  2  hal.gemm batched route       -> only when built with -D BENCH_HAL=1

Each round runs arm0, arm1 (and arm2) back to back, ITERS launches each, timed
by wall clock around a synchronize. The paired ratio is arm_k / arm_0 per round;
we report median and min/max over ROUNDS, plus A/A. Decision 1 of Swarm C: hal is
"not slower" iff median(arm2/arm0) <= 1 + |median(arm1/arm0) - 1| (the A/A noise
measured in the same window) on EVERY shape and dtype.

Run (shared GPU, check nvidia-smi for a heavy tenant first):
  make bench-attn-gemm   # or: mojo build -I . bench_attn_gemm.mojo && ./bench_attn_gemm
"""

from std.sys import is_defined
from std.time import global_perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import _attn_gemm_batched
from llmm.memory import MutKernelPtr, ImmutKernelPtr

comptime BH = 48
comptime T = 1024
comptime HD = 64
comptime ITERS = 20
comptime ROUNDS = 11
comptime USE_HAL = is_defined["BENCH_HAL"]()


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _attn_gemm_batched_hal[
    dt: DType
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    M: Int,
    N: Int,
    K: Int,
    ta: Bool,
    tb: Bool,
    a_stride: Int,
    b_stride: Int,
    c_stride: Int,
) raises:
    raise Error("hal arm not wired yet (waits for hal-v1)")


def _run_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    M: Int,
    N: Int,
    K: Int,
    ta: Bool,
    tb: Bool,
    a_stride: Int,
    b_stride: Int,
    c_stride: Int,
) raises:
    comptime if arm == 2:
        comptime if USE_HAL:
            _attn_gemm_batched_hal[dt](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
    else:
        _attn_gemm_batched[dt, dt, dt](
            _ik(a),
            _ik(b),
            _mk(c),
            M,
            N,
            K,
            a_stride,
            b_stride,
            c_stride,
            tb,
            BH,
            ctx,
            ta,
        )


def _time_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    M: Int,
    N: Int,
    K: Int,
    ta: Bool,
    tb: Bool,
    a_stride: Int,
    b_stride: Int,
    c_stride: Int,
) raises -> Float64:
    ctx.synchronize()
    var t0 = global_perf_counter_ns()
    for _ in range(ITERS):
        _run_arm[dt, arm](
            ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
        )
    ctx.synchronize()
    return Float64(global_perf_counter_ns() - t0) / 1e6 / Float64(ITERS)


def _median(mut v: List[Float64]) -> Float64:
    sort(v)
    return v[len(v) // 2]


def _bench_shape[
    dt: DType
](
    ctx: DeviceContext,
    name: String,
    M: Int,
    N: Int,
    K: Int,
    ta: Bool,
    tb: Bool,
) raises:
    var a_stride = M * K
    var b_stride = K * N
    var c_stride = M * N
    var a = ctx.enqueue_create_buffer[dt](BH * a_stride)
    var b = ctx.enqueue_create_buffer[dt](BH * b_stride)
    var c = ctx.enqueue_create_buffer[dt](BH * c_stride)
    ctx.enqueue_memset(a, Scalar[dt](0.5))
    ctx.enqueue_memset(b, Scalar[dt](0.25))
    ctx.enqueue_memset(c, Scalar[dt](0))
    var t0s = List[Float64]()
    var t1s = List[Float64]()
    var t2s = List[Float64]()
    var r1 = List[Float64]()
    var r2 = List[Float64]()
    # warmup
    _ = _time_arm[dt, 0](
        ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
    )
    comptime if USE_HAL:
        _ = _time_arm[dt, 2](
            ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
        )
    for _ in range(ROUNDS):
        var t0 = _time_arm[dt, 0](
            ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
        )
        var t1 = _time_arm[dt, 1](
            ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
        )
        t0s.append(t0)
        t1s.append(t1)
        r1.append(t1 / t0)
        comptime if USE_HAL:
            var t2 = _time_arm[dt, 2](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
            t2s.append(t2)
            r2.append(t2 / t0)
    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K) * Float64(BH)
    var m0 = _median(t0s)
    var line = String(
        "gemm shape=",
        name,
        " dtype=",
        dt,
        " base_ms=",
        m0,
        " base_tflops=",
        flops / (m0 * 1e-3) / 1e12,
        " aa_ratio=",
        _median(r1),
    )
    comptime if USE_HAL:
        var m2 = _median(t2s)
        line += String(
            " hal_ms=",
            m2,
            " hal_tflops=",
            flops / (m2 * 1e-3) / 1e12,
            " hal_ratio=",
            _median(r2),
        )
    print(line)


def _bench_dtype[dt: DType](ctx: DeviceContext) raises:
    _bench_shape[dt](ctx, "QKT", T, T, HD, False, True)
    _bench_shape[dt](ctx, "PV", T, HD, T, False, False)
    _bench_shape[dt](ctx, "dKdV_transA", T, HD, T, True, False)


def main() raises:
    var ctx = DeviceContext()
    _bench_dtype[DType.bfloat16](ctx)
    _bench_dtype[DType.float32](ctx)
