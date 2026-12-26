"""Bench for the GPU kernels that have no host entry point the trainer-free
harness can call: global_norm (squared partials + aggregate, deterministic) and
muon_momentum_gpu (block reduction + one fp32 atomic per block, NOT
deterministic). Same case-line format as bench_rowwise.mojo so ab.py works on
it.

  ./bench_norm_muon
"""

from std.math import ceildiv
from max.gpu.host import DeviceContext, DeviceBuffer, DeviceAttribute
from bench_common import _mut, _imm
from bench_rowwise import (
    rnd,
    zeros,
    hash_buf,
    Timer,
    report,
    REPS,
    BLOCKS,
    WARM,
)
from llmm.global_norm import global_norm_squared_gpu, global_norm_aggregate_gpu
from llmm.muon import muon_momentum_gpu, muon_zero_gpu


def gn_once[
    dt: DType, BS: Int, width: Int
](
    ctx: DeviceContext,
    outb: DeviceBuffer[DType.float32],
    data: DeviceBuffer[dt],
    n: Int,
    grid_x: Int,
) raises:
    var k1 = ctx.compile_function[
        global_norm_squared_gpu[dt, BS, width, aligned=True]
    ]()
    var k2 = ctx.compile_function[global_norm_aggregate_gpu[BS]]()
    ctx.enqueue_memset(outb, Float32(0))
    ctx.enqueue_function(
        k1,
        _mut(outb),
        _imm(data),
        Int64(n),
        Int64(n),
        grid_dim=(grid_x, 1),
        block_dim=(BS,),
    )
    ctx.enqueue_function(
        k2, _mut(outb), Int64(grid_x), grid_dim=(1,), block_dim=(BS,)
    )


def bench_gn[dt: DType, width: Int](ctx: DeviceContext, n: Int) raises:
    comptime BS = 512
    var data = rnd[dt](ctx, n, 1.0)
    var sm = Int(
        ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
    )
    var grid_x = (sm * 2048) // BS
    var outb = zeros[DType.float32](ctx, grid_x + 1)
    gn_once[dt, BS, width](ctx, outb, data, n, grid_x)
    var h = hash_buf(ctx, outb, 1)
    var tm = Timer()
    for _ in range(BLOCKS):
        for _ in range(WARM):
            gn_once[dt, BS, width](ctx, outb, data, n, grid_x)
        tm.start(ctx)
        for _ in range(REPS):
            gn_once[dt, BS, width](ctx, outb, data, n, grid_x)
        tm.stop(ctx, REPS)
    report("global_norm", String(dt), tm, h)


def mu_once[
    dt: DType, W: Int, BLK: Int
](
    ctx: DeviceContext,
    g: DeviceBuffer[dt],
    m: DeviceBuffer[DType.float32],
    x: DeviceBuffer[DType.bfloat16],
    norms: DeviceBuffer[DType.float32],
    count: Int,
    n: Int,
) raises:
    var k = ctx.compile_function[muon_momentum_gpu[dt, W]]()
    ctx.enqueue_memset(norms, Float32(0))
    ctx.enqueue_function(
        k,
        _imm(g),
        _mut(m),
        _mut(x),
        _mut(norms),
        Int64(n),
        Int64(n),
        Float32(1.0),
        Float32(0.95),
        UInt8(1),
        grid_dim=(ceildiv(n, BLK * W), count),
        block_dim=(BLK,),
    )


def bench_muon[dt: DType](ctx: DeviceContext, count: Int, n: Int) raises:
    comptime W = 8
    comptime BLK = 256
    var g = rnd[dt](ctx, count * n, 1.0)
    var m = zeros[DType.float32](ctx, count * n)
    var x = zeros[DType.bfloat16](ctx, count * n)
    var norms = zeros[DType.float32](ctx, count)
    mu_once[dt, W, BLK](ctx, g, m, x, norms, count, n)
    var h = hash_buf(ctx, x, count * n)
    var tm = Timer()
    for _ in range(BLOCKS):
        for _ in range(WARM):
            mu_once[dt, W, BLK](ctx, g, m, x, norms, count, n)
        tm.start(ctx)
        for _ in range(REPS):
            mu_once[dt, W, BLK](ctx, g, m, x, norms, count, n)
        tm.stop(ctx, REPS)
    # norms are fp32-atomic sums: order varies, so the hash covers x only.
    report("muon_momentum", String(dt), tm, h, det=0)


def main() raises:
    var ctx = DeviceContext()
    print("bench_norm_muon")
    bench_gn[DType.bfloat16, 8](ctx, 124_000_000)
    bench_gn[DType.float32, 4](ctx, 124_000_000)
    bench_muon[DType.bfloat16](ctx, 12, 768 * 3072)
    bench_muon[DType.float32](ctx, 12, 768 * 3072)
    print("bench_norm_muon done")
