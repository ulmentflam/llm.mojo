"""Rowwise / optimizer kernel bench + golden-output harness.

Calls the HOST entry points of layernorm, encoder, softmax, crossentropy,
fused_classifier, adamw (the code path the trainer takes), so the same file
benchmarks the pre-hal kernels and the hal ports. One process prints, per case,
a golden hash of the outputs from the first call on fresh data (bitwise
comparison old vs new) and 5 timed blocks (us/launch, back to back enqueue,
one sync per block).

  ./bench_rowwise [ROWS_SMALL] [ROWS_VOCAB] [all|ln|enc|vocab|adamw]

Output lines: `case name=<n> dt=<d> us=<a,b,c,d,e> hash=<h> sum=<s>`.
Deterministic kernels must give identical `hash` across builds; atomic ones
(layernorm dparams when atomic) are listed with `det=0`.
"""

from std.sys import argv, get_defined_int
from std.time import perf_counter_ns
from std.math import ceildiv
from max.gpu.host import DeviceContext, DeviceBuffer
from bench_common import _mut, _imm
from llmm.layernorm import (
    layernorm_fwd,
    layernorm_fused_residual_fwd,
    layernorm_bwd,
    layernorm_fused_residual_bwd,
)
from llmm.encoder import encoder_fwd, encoder_bwd, build_wte_buckets
from llmm.softmax import softmax_fwd, softmax_bwd
from llmm.crossentropy import crossentropy_ohe_fwd, crossentropy_ohe_bwd
from llmm.fused_classifier import fused_classifier
from llmm.adamw import adamw_update, AdamWConfig

comptime TGT = "gpu"
comptime REPS = get_defined_int["BENCH_REPS", 200]()
# Launch count for the slower softmax / classifier kernels, so a run stays short.
comptime SLOW_REPS = max(REPS // 4, 1)
comptime BLOCKS = get_defined_int["BENCH_BLOCKS", 5]()
comptime WARM = get_defined_int["BENCH_WARM", 20]()


def rnd[
    dt: DType
](
    ctx: DeviceContext, n: Int, scale: Float32, off: Float32 = 0.0
) raises -> DeviceBuffer[dt]:
    var h = ctx.enqueue_create_host_buffer[dt](n)
    ctx.synchronize()
    var p = h.unsafe_ptr()
    var st = UInt64(12345) + UInt64(n)
    for i in range(n):
        st = st * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u = (
            Float32(Int((st >> 40) & UInt64(0xFFFFFF))) / Float32(8388608.0)
            - 1.0
        )
        p[unsafe_offset=i] = (u * scale + off).cast[dt]()
    var d = ctx.enqueue_create_buffer[dt](n)
    d.enqueue_copy_from(h)
    ctx.synchronize()
    return d^


def zeros[dt: DType](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[dt]:
    var d = ctx.enqueue_create_buffer[dt](n)
    ctx.enqueue_memset(d, Scalar[dt](0))
    ctx.synchronize()
    return d^


def toks(
    ctx: DeviceContext, n: Int, vmax: Int
) raises -> DeviceBuffer[DType.int32]:
    var h = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var p = h.unsafe_ptr()
    var st = UInt64(777)
    for i in range(n):
        st = st * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        p[unsafe_offset=i] = Int32(Int((st >> 33) % UInt64(vmax)))
    var d = ctx.enqueue_create_buffer[DType.int32](n)
    d.enqueue_copy_from(h)
    ctx.synchronize()
    return d^


def hash_buf[
    dt: DType
](ctx: DeviceContext, b: DeviceBuffer[dt], n: Int) raises -> String:
    ctx.synchronize()
    var h = ctx.enqueue_create_host_buffer[dt](n)
    h.enqueue_copy_from(b)
    ctx.synchronize()
    var p = h.unsafe_ptr()
    var acc = UInt64(1469598103934665603)
    var s = Float64(0)
    for i in range(n):
        var f = p[unsafe_offset=i].cast[DType.float32]()
        s += Float64(f)
        var w = UInt64(f.to_bits[DType.uint32]())
        acc = (acc ^ w) * UInt64(1099511628211)
    return String(acc) + " sum=" + String(s)


struct Timer(Movable):
    var t0: Int
    var res: String

    def __init__(out self):
        self.t0 = 0
        self.res = String("")

    def start(mut self, ctx: DeviceContext) raises:
        ctx.synchronize()
        self.t0 = Int(perf_counter_ns())

    def stop(mut self, ctx: DeviceContext, launches: Int) raises:
        ctx.synchronize()
        var dt = Int(perf_counter_ns()) - self.t0
        if self.res.byte_length() > 0:
            self.res += ","
        var ts = String(Float64(dt) / Float64(launches) / 1000.0)
        self.res += String(ts[byte = : min(7, ts.byte_length())])


def report(name: String, dt: String, t: Timer, h: String, det: Int = 1):
    print(
        "case name="
        + name
        + " dt="
        + dt
        + " det="
        + String(det)
        + " us="
        + t.res
        + " hash="
        + h
    )


def bench_ln[dt: DType](ctx: DeviceContext, rows: Int, C: Int) raises:
    var B = 4
    var T = rows // 4
    var x = rnd[dt](ctx, rows * C, 1.0)
    var g = rnd[dt](ctx, C, 0.5, 1.0)
    var b = rnd[dt](ctx, C, 0.1)
    var o = zeros[dt](ctx, rows * C)
    var mean = zeros[DType.float32](ctx, rows)
    var rstd = zeros[DType.float32](ctx, rows)
    var eps = Scalar[DType.float32](1e-5)
    var name = String(dt)
    var tm = Timer()
    layernorm_fwd[dt, TGT](
        _mut(o),
        _imm(x),
        _imm(g),
        _imm(b),
        eps,
        _mut(mean),
        _mut(rstd),
        Int64(B),
        Int64(T),
        Int64(C),
        ctx,
    )
    var h = hash_buf(ctx, o, rows * C) + "|" + hash_buf(ctx, rstd, rows)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            layernorm_fwd[dt, TGT](
                _mut(o),
                _imm(x),
                _imm(g),
                _imm(b),
                eps,
                _mut(mean),
                _mut(rstd),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm.start(ctx)
        for _ in range(REPS):
            layernorm_fwd[dt, TGT](
                _mut(o),
                _imm(x),
                _imm(g),
                _imm(b),
                eps,
                _mut(mean),
                _mut(rstd),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm.stop(ctx, REPS)
    report("layernorm_fwd", name, tm, h)
    var x2 = rnd[dt](ctx, rows * C, 1.0)
    var res = zeros[dt](ctx, rows * C)
    var tm2 = Timer()
    layernorm_fused_residual_fwd[dt, TGT](
        _mut(res),
        _mut(o),
        _imm(x),
        _imm(x2),
        _imm(g),
        _imm(b),
        eps,
        _mut(mean),
        _mut(rstd),
        Int64(B),
        Int64(T),
        Int64(C),
        ctx,
    )
    var h2 = hash_buf(ctx, res, rows * C) + "|" + hash_buf(ctx, o, rows * C)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            layernorm_fused_residual_fwd[dt, TGT](
                _mut(res),
                _mut(o),
                _imm(x),
                _imm(x2),
                _imm(g),
                _imm(b),
                eps,
                _mut(mean),
                _mut(rstd),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm2.start(ctx)
        for _ in range(REPS):
            layernorm_fused_residual_fwd[dt, TGT](
                _mut(res),
                _mut(o),
                _imm(x),
                _imm(x2),
                _imm(g),
                _imm(b),
                eps,
                _mut(mean),
                _mut(rstd),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm2.stop(ctx, REPS)
    report("layernorm_fused_residual_fwd", name, tm2, h2)
    var dout = rnd[dt](ctx, rows * C, 1.0)
    var dinp = zeros[dt](ctx, rows * C)
    var dg = zeros[dt](ctx, C)
    var db = zeros[dt](ctx, C)
    var tm3 = Timer()
    layernorm_bwd[dt, TGT](
        _mut(dout),
        _imm(x),
        _imm(g),
        _imm(mean),
        _imm(rstd),
        _mut(dinp),
        _mut(dg),
        _mut(db),
        Int64(B),
        Int64(T),
        Int64(C),
        ctx,
    )
    var h3 = (
        hash_buf(ctx, dinp, rows * C)
        + "|"
        + hash_buf(ctx, dg, C)
        + "|"
        + hash_buf(ctx, db, C)
    )
    for _ in range(BLOCKS):
        for _ in range(WARM):
            layernorm_bwd[dt, TGT](
                _mut(dout),
                _imm(x),
                _imm(g),
                _imm(mean),
                _imm(rstd),
                _mut(dinp),
                _mut(dg),
                _mut(db),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm3.start(ctx)
        for _ in range(REPS):
            layernorm_bwd[dt, TGT](
                _mut(dout),
                _imm(x),
                _imm(g),
                _imm(mean),
                _imm(rstd),
                _mut(dinp),
                _mut(dg),
                _mut(db),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm3.stop(ctx, REPS)
    report("layernorm_bwd", name, tm3, h3)
    # fused residual bwd (HAS_RESID_IN = True, the production call)
    var d1 = zeros[dt](ctx, rows * C)
    var d2 = zeros[dt](ctx, rows * C)
    var dres = zeros[dt](ctx, rows * C)
    var rin = rnd[dt](ctx, rows * C, 1.0)
    var dg2 = zeros[dt](ctx, C)
    var db2 = zeros[dt](ctx, C)
    var tm4 = Timer()
    layernorm_fused_residual_bwd[dt, TGT, dt, True](
        _mut(d1),
        _mut(d2),
        _mut(dout),
        _imm(res),
        _imm(g),
        _imm(mean),
        _imm(rstd),
        _mut(dg2),
        _mut(db2),
        _mut(dres),
        _imm(rin),
        Int64(B),
        Int64(T),
        Int64(C),
        ctx,
    )
    var h4 = (
        hash_buf(ctx, d1, rows * C)
        + "|"
        + hash_buf(ctx, d2, rows * C)
        + "|"
        + hash_buf(ctx, dg2, C)
        + "|"
        + hash_buf(ctx, db2, C)
    )
    for _ in range(BLOCKS):
        for _ in range(WARM):
            layernorm_fused_residual_bwd[dt, TGT, dt, True](
                _mut(d1),
                _mut(d2),
                _mut(dout),
                _imm(res),
                _imm(g),
                _imm(mean),
                _imm(rstd),
                _mut(dg2),
                _mut(db2),
                _mut(dres),
                _imm(rin),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm4.start(ctx)
        for _ in range(REPS):
            layernorm_fused_residual_bwd[dt, TGT, dt, True](
                _mut(d1),
                _mut(d2),
                _mut(dout),
                _imm(res),
                _imm(g),
                _imm(mean),
                _imm(rstd),
                _mut(dg2),
                _mut(db2),
                _mut(dres),
                _imm(rin),
                Int64(B),
                Int64(T),
                Int64(C),
                ctx,
            )
        tm4.stop(ctx, REPS)
    report("layernorm_fused_residual_bwd", name, tm4, h4)


def bench_encoder[
    dt: DType
](ctx: DeviceContext, rows: Int, C: Int, V: Int) raises:
    var B = 4
    var T = rows // 4
    var name = String(dt)
    var tk = toks(ctx, rows, V)
    var wte = rnd[dt](ctx, V * C, 0.5)
    var wpe = rnd[dt](ctx, T * C, 0.5)
    var o = zeros[dt](ctx, rows * C)
    var tm = Timer()
    encoder_fwd[dt, TGT](_mut(o), _imm(tk), _imm(wte), _imm(wpe), B, T, C, ctx)
    var h = hash_buf(ctx, o, rows * C)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            encoder_fwd[dt, TGT](
                _mut(o), _imm(tk), _imm(wte), _imm(wpe), B, T, C, ctx
            )
        tm.start(ctx)
        for _ in range(REPS):
            encoder_fwd[dt, TGT](
                _mut(o), _imm(tk), _imm(wte), _imm(wpe), B, T, C, ctx
            )
        tm.stop(ctx, REPS)
    report("encoder_fwd", name, tm, h)
    # bwd: host-built buckets (the production path)
    var htk = ctx.enqueue_create_host_buffer[DType.int32](rows)
    htk.enqueue_copy_from(tk)
    ctx.synchronize()
    var cap = rows * ceildiv(C, 128) + 8
    var binfo = ctx.enqueue_create_host_buffer[DType.int32](cap * 4)
    var widx = ctx.enqueue_create_host_buffer[DType.int32](rows)
    var rowmap = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    var nb = build_wte_buckets(
        htk.unsafe_ptr().as_imm().as_unsafe_any_origin(),
        binfo.unsafe_ptr().as_unsafe_any_origin(),
        widx.unsafe_ptr().as_unsafe_any_origin(),
        B,
        T,
        V,
        C,
        cap,
        rowmap.unsafe_ptr().as_imm().as_unsafe_any_origin(),
        False,
    )
    var dbinfo = ctx.enqueue_create_buffer[DType.int32](cap * 4)
    dbinfo.enqueue_copy_from(binfo)
    var dwidx = ctx.enqueue_create_buffer[DType.int32](rows)
    dwidx.enqueue_copy_from(widx)
    var dout = rnd[dt](ctx, rows * C, 1.0)
    var dwte = zeros[dt](ctx, V * C)
    var dwpe = zeros[dt](ctx, T * C)
    ctx.synchronize()
    var tm2 = Timer()
    encoder_bwd[dt, TGT](
        _mut(dwte),
        _mut(dwpe),
        _imm(dbinfo),
        _imm(dwidx),
        _imm(dout),
        nb,
        B,
        T,
        C,
        ctx,
    )
    var h2 = hash_buf(ctx, dwte, V * C) + "|" + hash_buf(ctx, dwpe, T * C)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            encoder_bwd[dt, TGT](
                _mut(dwte),
                _mut(dwpe),
                _imm(dbinfo),
                _imm(dwidx),
                _imm(dout),
                nb,
                B,
                T,
                C,
                ctx,
            )
        tm2.start(ctx)
        for _ in range(REPS):
            encoder_bwd[dt, TGT](
                _mut(dwte),
                _mut(dwpe),
                _imm(dbinfo),
                _imm(dwidx),
                _imm(dout),
                nb,
                B,
                T,
                C,
                ctx,
            )
        tm2.stop(ctx, REPS)
    report("encoder_bwd", name, tm2, h2)


def bench_vocab[
    dt: DType
](ctx: DeviceContext, rows: Int, V: Int, Vp: Int) raises:
    var B = 2
    var T = rows // 2
    var name = String(dt)
    var tk = toks(ctx, rows, V)
    var logits0 = rnd[dt](ctx, rows * Vp, 4.0)
    var probs = zeros[dt](ctx, rows * Vp)
    var tm = Timer()
    softmax_fwd[dt, TGT](
        _mut(probs), _imm(logits0), Int64(B), Int64(T), Int64(V), Int64(Vp), ctx
    )
    var h = hash_buf(ctx, probs, rows * Vp)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            softmax_fwd[dt, TGT](
                _mut(probs),
                _imm(logits0),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm.start(ctx)
        for _ in range(SLOW_REPS):
            softmax_fwd[dt, TGT](
                _mut(probs),
                _imm(logits0),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm.stop(ctx, SLOW_REPS)
    report("softmax_fwd", name, tm, h)
    var dprobs = rnd[dt](ctx, rows * Vp, 1.0)
    var dlog = zeros[dt](ctx, rows * Vp)
    var tm2 = Timer()
    softmax_bwd[dt, TGT](
        _mut(dlog),
        _imm(dprobs),
        _imm(probs),
        Int64(B),
        Int64(T),
        Int64(V),
        Int64(Vp),
        ctx,
    )
    var h2 = hash_buf(ctx, dlog, rows * Vp)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            softmax_bwd[dt, TGT](
                _mut(dlog),
                _imm(dprobs),
                _imm(probs),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm2.start(ctx)
        for _ in range(SLOW_REPS):
            softmax_bwd[dt, TGT](
                _mut(dlog),
                _imm(dprobs),
                _imm(probs),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm2.stop(ctx, SLOW_REPS)
    report("softmax_bwd", name, tm2, h2)
    # crossentropy over the softmax probs (probs [rows, Vp])
    var losses = zeros[DType.float32](ctx, rows)
    var dloss = rnd[DType.float32](ctx, rows, 0.5, 0.5)
    var tm3 = Timer()
    crossentropy_ohe_fwd[dt, TGT](
        _mut(losses), _imm(probs), _imm(tk), Int64(B), Int64(T), Int64(Vp), ctx
    )
    var h3 = hash_buf(ctx, losses, rows)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            crossentropy_ohe_fwd[dt, TGT](
                _mut(losses),
                _imm(probs),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(Vp),
                ctx,
            )
        tm3.start(ctx)
        for _ in range(REPS):
            crossentropy_ohe_fwd[dt, TGT](
                _mut(losses),
                _imm(probs),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(Vp),
                ctx,
            )
        tm3.stop(ctx, REPS)
    report("crossentropy_fwd", name, tm3, h3)
    var dp = zeros[dt](ctx, rows * Vp)
    var tm4 = Timer()
    crossentropy_ohe_bwd[dt, TGT](
        _imm(dloss),
        _mut(dp),
        _imm(probs),
        _imm(tk),
        Int64(B),
        Int64(T),
        Int64(Vp),
        ctx,
    )
    var h4 = hash_buf(ctx, dp, rows * Vp)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            crossentropy_ohe_bwd[dt, TGT](
                _imm(dloss),
                _mut(dp),
                _imm(probs),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(Vp),
                ctx,
            )
        tm4.start(ctx)
        for _ in range(REPS):
            crossentropy_ohe_bwd[dt, TGT](
                _imm(dloss),
                _mut(dp),
                _imm(probs),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(Vp),
                ctx,
            )
        tm4.stop(ctx, REPS)
    report("crossentropy_bwd", name, tm4, h4)
    # fused classifier (in place over logits; first call hashed on fresh data,
    # timing re-runs it over its own output, which stays finite)
    var lg = rnd[dt](ctx, rows * Vp, 4.0)
    var tm5 = Timer()
    fused_classifier[dt, TGT, True](
        _mut(lg),
        _mut(losses),
        _imm(dloss),
        _imm(tk),
        Int64(B),
        Int64(T),
        Int64(V),
        Int64(Vp),
        ctx,
    )
    var h5 = hash_buf(ctx, lg, rows * Vp) + "|" + hash_buf(ctx, losses, rows)
    for _ in range(BLOCKS):
        for _ in range(WARM):
            fused_classifier[dt, TGT, True](
                _mut(lg),
                _mut(losses),
                _imm(dloss),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm5.start(ctx)
        for _ in range(SLOW_REPS):
            fused_classifier[dt, TGT, True](
                _mut(lg),
                _mut(losses),
                _imm(dloss),
                _imm(tk),
                Int64(B),
                Int64(T),
                Int64(V),
                Int64(Vp),
                ctx,
            )
        tm5.stop(ctx, SLOW_REPS)
    report("fused_classifier", name, tm5, h5)


def bench_adamw[dt: DType](ctx: DeviceContext, n: Int) raises:
    var name = String(dt)
    var p = rnd[dt](ctx, n, 0.1)
    var g = rnd[dt](ctx, n, 0.01)
    var mst = rnd[DType.float32](ctx, n, 0.1)
    var m = zeros[DType.float32](ctx, n)
    var v = zeros[DType.float32](ctx, n)
    var cfg = AdamWConfig(1e-3, 0.9, 0.999, 1e-8, 0.1, 1.0)
    var tm = Timer()
    adamw_update[dt, TGT](
        n,
        _mut(p),
        _imm(g),
        _mut(mst),
        True,
        _mut(m),
        _mut(v),
        UInt32(1),
        cfg,
        ctx,
    )
    var h = (
        hash_buf(ctx, p, n)
        + "|"
        + hash_buf(ctx, m, n)
        + "|"
        + hash_buf(ctx, v, n)
        + "|"
        + hash_buf(ctx, mst, n)
    )
    for _ in range(BLOCKS):
        for _ in range(WARM):
            adamw_update[dt, TGT](
                n,
                _mut(p),
                _imm(g),
                _mut(mst),
                True,
                _mut(m),
                _mut(v),
                UInt32(2),
                cfg,
                ctx,
            )
        tm.start(ctx)
        for _ in range(REPS):
            adamw_update[dt, TGT](
                n,
                _mut(p),
                _imm(g),
                _mut(mst),
                True,
                _mut(m),
                _mut(v),
                UInt32(2),
                cfg,
                ctx,
            )
        tm.stop(ctx, REPS)
    report("adamw", name, tm, h)


def main() raises:
    var rows = 4096
    var rows_v = 2048
    var args = argv()
    if len(args) > 1:
        rows = Int(args[1])
    if len(args) > 2:
        rows_v = Int(args[2])
    var ctx = DeviceContext()
    print(
        "bench_rowwise rows=" + String(rows) + " rows_vocab=" + String(rows_v)
    )
    var grp = String("all")
    if len(args) > 3:
        grp = String(args[3])
    var all = grp == "all"
    if all or grp == "ln":
        bench_ln[DType.bfloat16](ctx, rows, 768)
        bench_ln[DType.float32](ctx, rows, 768)
    if all or grp == "enc":
        bench_encoder[DType.bfloat16](ctx, rows, 768, 50257)
        bench_encoder[DType.float32](ctx, rows, 768, 50257)
    if all or grp == "vocab":
        bench_vocab[DType.bfloat16](ctx, rows_v, 50257, 50304)
        bench_vocab[DType.float32](ctx, rows_v, 50257, 50304)
    if all or grp == "adamw":
        bench_adamw[DType.bfloat16](ctx, 124_000_000)
        bench_adamw[DType.float32](ctx, 124_000_000)
    print("bench_rowwise done")
