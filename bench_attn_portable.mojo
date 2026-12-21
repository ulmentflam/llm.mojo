"""Portable-path attention (B=4, NH=12, T=1024, hd=64): fwd and bwd, per dtype.

Build twice and interleave (see docs/ai/structured_kernels_flash_attention.md):
  mojo build -D LLMM_FORCE_PORTABLE_GPU=1 -I . bench_attn_portable.mojo           # hal flash
  mojo build -D LLMM_FORCE_PORTABLE_GPU=1 -D LLMM_LEGACY_PORTABLE_ATTN=1 ...      # old scalar kernels
Prints `portable dtype= fwd_ms= bwd_ms=` (median of ROUNDS rounds of ITERS launches).
"""

from std.time import global_perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import attention_fwd, attention_bwd, KVCache, KVCachePtr
from llmm.memory import MutKernelPtr, ImmutKernelPtr

comptime B = 4
comptime NH = 12
comptime T = 1024
comptime HD = 64
comptime ITERS = 5
comptime ROUNDS = 7


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _median(mut v: List[Float64]) -> Float64:
    sort(v)
    return v[len(v) // 2]


def _bench[dt: DType](ctx: DeviceContext) raises:
    var n = B * NH * T * HD
    var hq = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        hq[i] = (Float32((i * 37 + 3) % 29 - 14) * 0.09375).cast[dt]()
    var q = ctx.enqueue_create_buffer[dt](n)
    var k = ctx.enqueue_create_buffer[dt](n)
    var v = ctx.enqueue_create_buffer[dt](n)
    var o = ctx.enqueue_create_buffer[dt](n)
    var dout = ctx.enqueue_create_buffer[dt](n)
    var dq = ctx.enqueue_create_buffer[dt](n)
    var dk = ctx.enqueue_create_buffer[dt](n)
    var dv = ctx.enqueue_create_buffer[dt](n)
    var lse = ctx.enqueue_create_buffer[DType.float32](B * NH * T)
    ctx.enqueue_copy(q, hq.unsafe_ptr())
    ctx.enqueue_copy(k, hq.unsafe_ptr())
    ctx.enqueue_copy(v, hq.unsafe_ptr())
    ctx.enqueue_copy(dout, hq.unsafe_ptr())
    ctx.synchronize()
    var cache = KVCache()
    var cp = Optional[KVCachePtr](rebind[KVCachePtr](Pointer(to=cache)))
    var fwd = List[Float64]()
    var bwd = List[Float64]()
    for r in range(ROUNDS + 1):
        ctx.synchronize()
        var t0 = global_perf_counter_ns()
        for _ in range(ITERS):
            attention_fwd[dt, "gpu"](
                _mk(o),
                _ik(q),
                _ik(k),
                _ik(v),
                _mk(lse),
                Int64(B),
                Int64(NH),
                Int64(T),
                Int64(HD),
                ctx,
                cache=cp,
            )
        ctx.synchronize()
        var t1 = global_perf_counter_ns()
        for _ in range(ITERS):
            attention_bwd[dt, "gpu"](
                _mk(dq),
                _mk(dk),
                _mk(dv),
                _ik(dout),
                _ik(q),
                _ik(k),
                _ik(v),
                _ik(o),
                _ik(lse),
                Int64(B),
                Int64(NH),
                Int64(T),
                Int64(HD),
                ctx,
                cache=cp,
            )
        ctx.synchronize()
        var t2 = global_perf_counter_ns()
        if r > 0:
            fwd.append(Float64(t1 - t0) / 1e6 / Float64(ITERS))
            bwd.append(Float64(t2 - t1) / 1e6 / Float64(ITERS))
    print(
        "portable dtype=",
        dt,
        " fwd_ms=",
        _median(fwd),
        " bwd_ms=",
        _median(bwd),
    )


def main() raises:
    var ctx = DeviceContext()
    _bench[DType.bfloat16](ctx)
    _bench[DType.float32](ctx)
