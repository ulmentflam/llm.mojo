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
every round (0,1,hal... on even rounds, hal...,1,0 on odd ones). hal is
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

from bench_common import _mut, _imm, median, min_of, max_of

comptime BH = 48
comptime T = 1024
comptime HD = 64
comptime ITERS = 20
comptime ROUNDS = 11
comptime USE_HAL = is_defined["BENCH_HAL"]()
comptime NCFG = 5  # hal tile configs, see _run_arm


@fieldwise_init
struct _Problem(ImplicitlyCopyable):
    """One batched GEMM, C[M,N] = op(A) . op(B), over BH heads of dense
    row-major matrices (ta / tb: A / B are stored transposed)."""

    var M: Int
    var N: Int
    var K: Int
    var ta: Bool
    var tb: Bool

    def a_stride(self) -> Int:
        return self.M * self.K

    def b_stride(self) -> Int:
        return self.K * self.N

    def c_stride(self) -> Int:
        return self.M * self.N


def _hal_cfg[
    dt: DType, BM: Int, BN: Int, BK: Int, NUM_M: Int, NUM_N: Int, stages: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    p: _Problem,
) raises:
    """The hal.gemm batched route with one tile config; the warp tile is
    16*NUM_M x 16*NUM_N."""
    _attn_gemm_batched_hal_cfg[dt, BM, BN, BK, NUM_M, NUM_N, stages](
        _imm(a),
        _imm(b),
        _mut(c),
        p.M,
        p.N,
        p.K,
        p.a_stride(),
        p.b_stride(),
        p.c_stride(),
        p.tb,
        BH,
        ctx,
        p.ta,
    )


def _run_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    p: _Problem,
) raises:
    comptime bk = 32 if dt != DType.float32 else 16
    comptime if arm >= 2:
        comptime if USE_HAL:
            # Tile configs, indexed by arm - 2 (NCFG of them):
            # (BM, BN, BK, NUM_M, NUM_N, stages)
            comptime if arm == 2:
                _hal_cfg[dt, 128, 64, bk, 4, 2, 3](ctx, a, b, c, p)
            elif arm == 3:
                _hal_cfg[dt, 64, 64, bk, 2, 2, 3](ctx, a, b, c, p)
            elif arm == 4:
                _hal_cfg[dt, 64, 64, 2 * bk, 2, 2, 2](ctx, a, b, c, p)
            elif arm == 5:
                _hal_cfg[dt, 64, 64, bk, 2, 2, 4](ctx, a, b, c, p)
            else:
                _hal_cfg[dt, 128, 64, bk, 2, 2, 3](ctx, a, b, c, p)
    else:
        # Arms 0/1 make the exact call training makes for each shape. On NVIDIA that
        # is _attn_gemm_batched (cuBLAS) for all three. On default-flags Metal the
        # production wrappers bypass it: PV runs _launch_headout4, dK/dV the fused
        # _launch_headout4_transA (_attn_gemm_batched raises on transpose_a there), and
        # QK^T the batched scoreout kernel up to T=SCOREOUT_MAX_T. Calling
        # _attn_gemm_batched directly would time the per-head linalg fallback for
        # PV and crash on dK/dV, so it is not the Metal route.
        if p.ta:
            comptime if LEGACY_METAL_GEMM:
                # Dense [BH,T,T]^T . [BH,T,HD] only (the bench's strides are dense).
                _launch_headout4_transA[dt](
                    _imm(a), _imm(b), _mut(c), BH, p.M, p.N, ctx
                )
            else:
                _attn_gemm_batched[dt, dt, dt](
                    _imm(a),
                    _imm(b),
                    _mut(c),
                    p.M,
                    p.N,
                    p.K,
                    p.a_stride(),
                    p.b_stride(),
                    p.c_stride(),
                    p.tb,
                    BH,
                    ctx,
                    p.ta,
                )
        elif p.tb:
            # QK^T: C[T,T] = Q[T,hd] . K[T,hd]^T  (M = N = T, K = hd)
            _attention_bmm_scoreout[dt, dt, "gpu"](
                _imm(a), _imm(b), _mut(c), BH, p.M, p.K, ctx
            )
        else:
            # P.V: C[T,hd] = P[T,T] . V[T,hd]  (M = K = T, N = hd)
            _attention_bmm_headout[dt, "gpu"](
                _imm(a), _imm(b), _mut(c), BH, p.M, p.N, ctx
            )


def _time_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[dt],
    b: DeviceBuffer[dt],
    c: DeviceBuffer[dt],
    p: _Problem,
) raises -> Float64:
    """Mean milliseconds per launch over ITERS back-to-back launches."""
    ctx.synchronize()
    var t0 = global_perf_counter_ns()
    for _ in range(ITERS):
        _run_arm[dt, arm](ctx, a, b, c, p)
    ctx.synchronize()
    return Float64(global_perf_counter_ns() - t0) / 1e6 / Float64(ITERS)


def _spread(mut v: List[Float64]) -> String:
    """`median [min,max]` of the per-round values."""
    return String(median(v), " [", min_of(v), ",", max_of(v), "]")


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
    var p = _Problem(M, N, K, ta, tb)
    var a = ctx.enqueue_create_buffer[dt](BH * p.a_stride())
    var b = ctx.enqueue_create_buffer[dt](BH * p.b_stride())
    var c = ctx.enqueue_create_buffer[dt](BH * p.c_stride())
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
    # Warm-up: one launch of every arm.
    _ = _time_arm[dt, 0](ctx, a, b, c, p)
    comptime if USE_HAL:
        comptime for k in range(NCFG):
            _ = _time_arm[dt, 2 + k](ctx, a, b, c, p)
    var tt = List[Float64](length=NCFG, fill=0)
    for rnd in range(ROUNDS):
        var t0 = Float64(0)
        var t1 = Float64(0)
        # Alternate the arm order every round (0,1,hal... / hal...,1,0) so a
        # drifting tenant load or clock cannot favour one arm.
        if rnd % 2 == 0:
            t0 = _time_arm[dt, 0](ctx, a, b, c, p)
            t1 = _time_arm[dt, 1](ctx, a, b, c, p)
            comptime if USE_HAL:
                comptime for k in range(NCFG):
                    tt[k] = _time_arm[dt, 2 + k](ctx, a, b, c, p)
        else:
            comptime if USE_HAL:
                comptime for kk in range(NCFG):
                    comptime k = NCFG - 1 - kk
                    tt[k] = _time_arm[dt, 2 + k](ctx, a, b, c, p)
            t1 = _time_arm[dt, 1](ctx, a, b, c, p)
            t0 = _time_arm[dt, 0](ctx, a, b, c, p)
        t0s.append(t0)
        r1.append(t1 / t0)
        comptime if USE_HAL:
            for k in range(NCFG):
                th[k].append(tt[k])
                rh[k].append(tt[k] / t0)
    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K) * Float64(BH)
    var m0 = median(t0s)
    print(
        "gemm shape=",
        name,
        " dtype=",
        dt,
        " base_ms=",
        m0,
        " [",
        min_of(t0s),
        ",",
        max_of(t0s),
        "] base_tflops=",
        flops / (m0 * 1e-3) / 1e12,
        " aa_ratio=",
        _spread(r1),
        sep="",
    )
    comptime if USE_HAL:
        for k in range(NCFG):
            print(
                "  cfg=",
                k,
                " hal_ms=",
                _spread(th[k]),
                " hal_ratio=",
                _spread(rh[k]),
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
