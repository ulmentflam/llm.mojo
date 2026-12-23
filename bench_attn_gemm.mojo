"""Interleaved A/B micro-benchmark of the attention batched GEMMs.

Shapes (README config: B=4, NH=12 -> BH=48, T=1024, hd=64):
  QK^T   C[T,T]  = Q[T,hd] . K[T,hd]^T     (tb)     = _attention_bmm_scoreout, dO.V^T
  P.V    C[T,hd] = P[T,T]  . V[T,hd]                = _attention_bmm_headout (fwd A.V, dS.K)
  dK/dV  C[T,hd] = dS[T,T]^T . Q[T,hd]      (ta)    = attention_bwd_gemm dK / dV
each in bf16 and fp32 (TF32 tensor cores on NVIDIA).

ARMS (all in ONE process so a shared tenant's load cancels in the ratios):
  0  the production route: the call training makes for the shape (cuBLAS strided-batched
     on NVIDIA; on default Metal the legacy scoreout / headout4 / headout4_transA kernels)
  1  the same call again          -> A/A noise floor (arm 0 vs arm 1)
  2.. hal.gemm batched route, one arm per tile config in NCFG (-D BENCH_HAL=1)

Each round runs arm0, arm1 and the hal arms back to back, ITERS launches each, timed
by wall clock around a synchronize. The paired ratio is arm_k / arm_0 per round;
we report median [min,max] over ROUNDS, plus A/A. The arm order alternates
every round (0,1,hal... on even rounds, hal...,1,0 on odd ones). Decision 1 of Swarm C: hal is
"not slower" iff median(arm2/arm0) <= 1 + |median(arm1/arm0) - 1| (the A/A noise
measured in the same window) on EVERY shape and dtype.

Run (shared GPU, check nvidia-smi for a heavy tenant first):
  mojo build -I . -D BENCH_HAL=1 bench_attn_gemm.mojo && ./bench_attn_gemm   # no Make target
"""

from std.sys import is_defined
from std.time import global_perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import (
    LEGACY_METAL_GEMM,
    _attention_bmm_headout,
    _attention_bmm_scoreout,
    _attn_gemm_batched,
    _attn_gemm_batched_hal_cfg,
    _launch_headout4_transA,
)
from llmm.memory import MutKernelPtr, ImmutKernelPtr

comptime BH = 48
comptime T = 1024
comptime HD = 64
comptime ITERS = 20
comptime ROUNDS = 11
comptime USE_HAL = is_defined["BENCH_HAL"]()
comptime NCFG = 5  # hal tile configs, see _run_arm


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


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
    comptime bk = 32 if dt != DType.float32 else 16
    comptime if arm >= 2:
        comptime if USE_HAL:
            # (BM, BN, BK, NUM_M, NUM_N, stages); warp tile = 16*NUM_M x 16*NUM_N
            comptime if arm == 2:
                _attn_gemm_batched_hal_cfg[dt, 128, 64, bk, 4, 2, 3](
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
            elif arm == 3:
                _attn_gemm_batched_hal_cfg[dt, 64, 64, bk, 2, 2, 3](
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
            elif arm == 4:
                _attn_gemm_batched_hal_cfg[dt, 64, 64, 2 * bk, 2, 2, 2](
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
            elif arm == 5:
                _attn_gemm_batched_hal_cfg[dt, 64, 64, bk, 2, 2, 4](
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
            else:
                _attn_gemm_batched_hal_cfg[dt, 128, 64, bk, 2, 2, 3](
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
    else:
        # Arms 0/1 make the exact call training makes for each shape. On NVIDIA that
        # is _attn_gemm_batched (cuBLAS) for all three. On default-flags Metal the
        # production wrappers bypass it: PV runs _launch_headout4, dK/dV the fused
        # _launch_headout4_transA (_attn_gemm_batched raises on transpose_a there), and
        # QK^T the batched scoreout kernel up to T=SCOREOUT_MAX_T. Calling
        # _attn_gemm_batched directly timed the per-head linalg fallback for PV and
        # crashed on dK/dV, so arm 0 was never the Metal route.
        if ta:
            comptime if LEGACY_METAL_GEMM:
                # Dense [BH,T,T]^T . [BH,T,HD] only (the bench's strides are dense).
                _launch_headout4_transA[dt](
                    _ik(a), _ik(b), _mk(c), BH, M, N, ctx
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
        elif tb:
            # QK^T: C[T,T] = Q[T,hd] . K[T,hd]^T  (M = N = T, K = hd)
            _attention_bmm_scoreout[dt, dt, "gpu"](
                _ik(a), _ik(b), _mk(c), BH, M, K, ctx
            )
        else:
            # P.V: C[T,hd] = P[T,T] . V[T,hd]  (M = K = T, N = hd)
            _attention_bmm_headout[dt, "gpu"](
                _ik(a), _ik(b), _mk(c), BH, M, N, ctx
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


def _min(v: List[Float64]) -> Float64:
    var m = v[0]
    for x in v:
        m = min(m, x)
    return m


def _max(v: List[Float64]) -> Float64:
    var m = v[0]
    for x in v:
        m = max(m, x)
    return m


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
    var r1 = List[Float64]()
    var rh = List[List[Float64]]()
    var th = List[List[Float64]]()
    for _ in range(NCFG):
        rh.append(List[Float64]())
        th.append(List[Float64]())
    _ = _time_arm[dt, 0](
        ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
    )
    comptime if USE_HAL:
        comptime for k in range(NCFG):
            _ = _time_arm[dt, 2 + k](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
    var t1s = List[Float64]()
    var tt = List[Float64](length=NCFG, fill=0)
    for rnd in range(ROUNDS):
        var t0 = Float64(0)
        var t1 = Float64(0)
        # Alternate the arm order every round (0,1,hal... / hal...,1,0) so a
        # drifting tenant load or clock cannot favour one arm.
        if rnd % 2 == 0:
            t0 = _time_arm[dt, 0](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
            t1 = _time_arm[dt, 1](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
            comptime if USE_HAL:
                comptime for k in range(NCFG):
                    tt[k] = _time_arm[dt, 2 + k](
                        ctx,
                        a,
                        b,
                        c,
                        M,
                        N,
                        K,
                        ta,
                        tb,
                        a_stride,
                        b_stride,
                        c_stride,
                    )
        else:
            comptime if USE_HAL:
                comptime for kk in range(NCFG):
                    comptime k = NCFG - 1 - kk
                    tt[k] = _time_arm[dt, 2 + k](
                        ctx,
                        a,
                        b,
                        c,
                        M,
                        N,
                        K,
                        ta,
                        tb,
                        a_stride,
                        b_stride,
                        c_stride,
                    )
            t1 = _time_arm[dt, 1](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
            t0 = _time_arm[dt, 0](
                ctx, a, b, c, M, N, K, ta, tb, a_stride, b_stride, c_stride
            )
        t0s.append(t0)
        t1s.append(t1)
        r1.append(t1 / t0)
        comptime if USE_HAL:
            for k in range(NCFG):
                th[k].append(tt[k])
                rh[k].append(tt[k] / t0)
    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K) * Float64(BH)
    var m0 = _median(t0s)
    print(
        "gemm shape=",
        name,
        " dtype=",
        dt,
        " base_ms=",
        m0,
        " [",
        _min(t0s),
        ",",
        _max(t0s),
        "] base_tflops=",
        flops / (m0 * 1e-3) / 1e12,
        " aa_ratio=",
        _median(r1),
        " [",
        _min(r1),
        ",",
        _max(r1),
        "]",
        sep="",
    )
    comptime if USE_HAL:
        for k in range(NCFG):
            print(
                "  cfg=",
                k,
                " hal_ms=",
                _median(th[k]),
                " [",
                _min(th[k]),
                ",",
                _max(th[k]),
                "] hal_ratio=",
                _median(rh[k]),
                " [",
                _min(rh[k]),
                ",",
                _max(rh[k]),
                "]",
                sep="",
            )


def _bench_dtype[dt: DType](ctx: DeviceContext) raises:
    _bench_shape[dt](ctx, "QKT", T, T, HD, False, True)
    _bench_shape[dt](ctx, "PV", T, HD, T, False, False)
    _bench_shape[dt](ctx, "dKdV_transA", T, HD, T, True, False)


def main() raises:
    var ctx = DeviceContext()
    _bench_dtype[DType.bfloat16](ctx)
    _bench_dtype[DType.float32](ctx)
