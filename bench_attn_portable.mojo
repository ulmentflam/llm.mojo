"""Portable-path attention (B=4, NH=12, T=1024, hd=64): fwd and bwd, per dtype.

Build twice and interleave (see docs/ai/structured_kernels_flash_attention.md):
  mojo build -D LLMM_FORCE_PORTABLE_GPU=1 -I . bench_attn_portable.mojo           # hal flash
  mojo build -D LLMM_FORCE_PORTABLE_GPU=1 -D LLMM_LEGACY_PORTABLE_ATTN=1 ...      # old scalar kernels
Prints `portable dtype= fwd_ms= bwd_ms=` (median of ROUNDS rounds of ITERS launches).
"""

from std.time import global_perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import attention_fwd, attention_bwd, KVCache, KVCachePtr

from bench_common import _mut, _imm, median, pattern_buffer

comptime B = 4
comptime NH = 12
comptime T = 1024
comptime HD = 64
comptime ITERS = 5
comptime ROUNDS = 7


def _bench[dt: DType](ctx: DeviceContext) raises:
    var n = B * NH * T * HD
    var q = pattern_buffer[dt](ctx, n)
    var k = pattern_buffer[dt](ctx, n)
    var v = pattern_buffer[dt](ctx, n)
    var dout = pattern_buffer[dt](ctx, n)
    var o = ctx.enqueue_create_buffer[dt](n)
    var dq = ctx.enqueue_create_buffer[dt](n)
    var dk = ctx.enqueue_create_buffer[dt](n)
    var dv = ctx.enqueue_create_buffer[dt](n)
    var lse = ctx.enqueue_create_buffer[DType.float32](B * NH * T)
    var cache = KVCache()
    var cp = Optional[KVCachePtr](rebind[KVCachePtr](Pointer(to=cache)))
    var fwd = List[Float64]()
    var bwd = List[Float64]()
    for r in range(ROUNDS + 1):
        ctx.synchronize()
        var t0 = global_perf_counter_ns()
        for _ in range(ITERS):
            attention_fwd[dt, "gpu"](
                _mut(o),
                _imm(q),
                _imm(k),
                _imm(v),
                _mut(lse),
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
                _mut(dq),
                _mut(dk),
                _mut(dv),
                _imm(dout),
                _imm(q),
                _imm(k),
                _imm(v),
                _imm(o),
                _imm(lse),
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
        median(fwd),
        " bwd_ms=",
        median(bwd),
    )


def main() raises:
    var ctx = DeviceContext()
    _bench[DType.bfloat16](ctx)
    _bench[DType.float32](ctx)
