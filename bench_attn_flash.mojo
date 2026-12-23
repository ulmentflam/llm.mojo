"""Interleaved A/B micro-benchmark of the attention forward (README config:
B=4, NH=12 -> BH=48, T=1024, hd=64, bf16 and fp32).

ARMS (one process, one window, so a shared tenant's load cancels in the ratios):
  0  production GEMM forward `attention_fwd_gemm` (cuBLAS QK^T, softmax, cuBLAS P.V)
  1  the same call again -> A/A noise floor
  2.. hal flash forward `_launch_flash_fwd_hal`, one arm per (BR, BC) in `_run_arm`

Each round times ITERS launches per arm between synchronize()s. The paired ratio
is arm_k / arm_0 per round (median, min, max over ROUNDS); an arm is
"not slower" iff median(arm_k/arm_0) <= 1 + |median(arm_1/arm_0) - 1|.

Build and run (NVIDIA only; check nvidia-smi for a heavy tenant first):
  pixi run mojo build -D LLMM_GEMM_ATTENTION=1 -I . -Xlinker -lm \
      -o build/bench_attn_flash bench_attn_flash.mojo && build/bench_attn_flash

-D LLMM_GEMM_ATTENTION=1 is required: on GB10 `attention_fwd_gemm` returns early
through the hal flash kernel by default, so without the flag arms 0/1 would time
flash instead of the cuBLAS baseline (a comptime assert rejects that build).
Arms 2+ launch the hal flash kernel directly, so the flag does not affect them.
"""

from std.math import sqrt
from std.time import global_perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import (
    HAL_FLASH_FWD,
    attention_fwd_gemm,
    _launch_flash_fwd_hal,
    KVCache,
    KVCachePtr,
)
from llmm.memory import MutKernelPtr, ImmutKernelPtr

comptime BH = 48
comptime T = 1024
comptime HD = 64
comptime ITERS = 10
comptime ROUNDS = 11
comptime NARM = 5


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _run_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    q: DeviceBuffer[dt],
    k: DeviceBuffer[dt],
    v: DeviceBuffer[dt],
    o: DeviceBuffer[dt],
    lse: DeviceBuffer[DType.float32],
    mut cache: KVCache,
    mut cache_f: KVCache,
) raises:
    var scale = Float32(1.0) / sqrt(Float32(HD))
    comptime if arm < 2:
        comptime assert not HAL_FLASH_FWD, (
            "arms 0/1 must time the cuBLAS GEMM forward, but this build routes"
            " attention_fwd_gemm to hal flash: build with -D"
            " LLMM_GEMM_ATTENTION=1"
        )
        attention_fwd_gemm[dt, "gpu"](
            _mk(o),
            _ik(q),
            _ik(k),
            _ik(v),
            _mk(lse),
            Int64(BH // 12),
            Int64(12),
            Int64(T),
            Int64(HD),
            ctx,
            cache=Optional[KVCachePtr](rebind[KVCachePtr](Pointer(to=cache))),
        )
    elif arm == 2:
        _launch_flash_fwd_hal[dt, 64, 64, HD](
            _mk(o), _ik(q), _ik(k), _ik(v), _mk(lse), BH, T, scale, ctx
        )
    elif arm == 3:
        _launch_flash_fwd_hal[dt, 64, 32, HD](
            _mk(o), _ik(q), _ik(k), _ik(v), _mk(lse), BH, T, scale, ctx
        )
    else:
        _launch_flash_fwd_hal[dt, 32, 64, HD](
            _mk(o), _ik(q), _ik(k), _ik(v), _mk(lse), BH, T, scale, ctx
        )


def _time_arm[
    dt: DType, arm: Int
](
    ctx: DeviceContext,
    q: DeviceBuffer[dt],
    k: DeviceBuffer[dt],
    v: DeviceBuffer[dt],
    o: DeviceBuffer[dt],
    lse: DeviceBuffer[DType.float32],
    mut cache: KVCache,
    mut cache_f: KVCache,
) raises -> Float64:
    ctx.synchronize()
    var t0 = global_perf_counter_ns()
    for _ in range(ITERS):
        _run_arm[dt, arm](ctx, q, k, v, o, lse, cache, cache_f)
    ctx.synchronize()
    return Float64(global_perf_counter_ns() - t0) / 1e6 / Float64(ITERS)


def _median(mut v: List[Float64]) -> Float64:
    sort(v)
    return v[len(v) // 2]


def _bench[dt: DType](ctx: DeviceContext) raises:
    var n = BH * T * HD
    var hq = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        hq[i] = (Float32((i * 37 + 3) % 29 - 14) * 0.09375).cast[dt]()
    var q = ctx.enqueue_create_buffer[dt](n)
    var k = ctx.enqueue_create_buffer[dt](n)
    var v = ctx.enqueue_create_buffer[dt](n)
    var o = ctx.enqueue_create_buffer[dt](n)
    var lse = ctx.enqueue_create_buffer[DType.float32](BH * T)
    ctx.enqueue_copy(q, hq.unsafe_ptr())
    ctx.enqueue_copy(k, hq.unsafe_ptr())
    ctx.enqueue_copy(v, hq.unsafe_ptr())
    ctx.synchronize()
    var cache = KVCache()
    var cache_f = KVCache()
    var ratios = List[List[Float64]]()
    for _ in range(NARM):
        ratios.append(List[Float64]())
    var t0s = List[Float64]()
    var tf = List[List[Float64]]()
    for _ in range(NARM):
        tf.append(List[Float64]())
    _ = _time_arm[dt, 0](ctx, q, k, v, o, lse, cache, cache_f)
    _ = _time_arm[dt, 2](ctx, q, k, v, o, lse, cache, cache_f)
    _ = _time_arm[dt, 3](ctx, q, k, v, o, lse, cache, cache_f)
    _ = _time_arm[dt, 4](ctx, q, k, v, o, lse, cache, cache_f)
    for _ in range(ROUNDS):
        var t0 = _time_arm[dt, 0](ctx, q, k, v, o, lse, cache, cache_f)
        var t1 = _time_arm[dt, 1](ctx, q, k, v, o, lse, cache, cache_f)
        var t2 = _time_arm[dt, 2](ctx, q, k, v, o, lse, cache, cache_f)
        var t3 = _time_arm[dt, 3](ctx, q, k, v, o, lse, cache, cache_f)
        var t4 = _time_arm[dt, 4](ctx, q, k, v, o, lse, cache, cache_f)
        t0s.append(t0)
        ratios[1].append(t1 / t0)
        ratios[2].append(t2 / t0)
        ratios[3].append(t3 / t0)
        ratios[4].append(t4 / t0)
        tf[2].append(t2)
        tf[3].append(t3)
        tf[4].append(t4)
        print(
            "round dtype=",
            dt,
            " gemm_ms=",
            t0,
            " aa=",
            t1 / t0,
            " f64x64=",
            t2 / t0,
            " f64x32=",
            t3 / t0,
            " f32x64=",
            t4 / t0,
        )
    print(
        "bench dtype=",
        dt,
        " gemm_ms=",
        _median(t0s),
        " aa=",
        _median(ratios[1]),
        " flash64x64_ms=",
        _median(tf[2]),
        " ratio=",
        _median(ratios[2]),
        " flash64x32_ms=",
        _median(tf[3]),
        " ratio=",
        _median(ratios[3]),
        " flash32x64_ms=",
        _median(tf[4]),
        " ratio=",
        _median(ratios[4]),
    )


def main() raises:
    var ctx = DeviceContext()
    _bench[DType.bfloat16](ctx)
