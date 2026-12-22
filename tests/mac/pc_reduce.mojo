# Mac probe pc_reduce (from C0 probe c): one rowwise recipe (row mean + rstd, LayerNorm statistics), written once
# against a Reducer trait, instantiated with a GPU backend (block.sum over BLOCK threads)
# and a CPU backend (one worker = the whole row, cross-lane reduce is the SIMD reduce).
from max.gpu.host import DeviceContext
from max.gpu import thread_idx, block_idx, grid_dim
from max.gpu.primitives import block
from std.memory import Pointer
from max.algorithm import sync_parallelize
from std.math import sqrt

comptime BLOCK = 256
comptime W = 4


trait Reducer(TrivialRegisterPassable):
    """Execution-shape + cross-lane reduction for one row-group (GPU block, CPU worker).
    """

    @staticmethod
    def lane() -> Int:
        ...

    @staticmethod
    def lanes() -> Int:
        ...

    @staticmethod
    def sum(v: SIMD[DType.float32, W]) -> Float32:
        """Sum over the vector AND over every lane of the group, broadcast to all lanes.
        """
        ...


struct GpuBlockReducer[block_size: Int](Reducer):
    @staticmethod
    def lane() -> Int:
        return Int(thread_idx.x)

    @staticmethod
    def lanes() -> Int:
        return Self.block_size

    @staticmethod
    def sum(v: SIMD[DType.float32, W]) -> Float32:
        return block.sum[block_size=Self.block_size](v.reduce_add())


struct CpuLaneReducer(Reducer):
    @staticmethod
    def lane() -> Int:
        return 0

    @staticmethod
    def lanes() -> Int:
        return 1

    @staticmethod
    def sum(v: SIMD[DType.float32, W]) -> Float32:
        return v.reduce_add()


@always_inline
def row_stats_recipe[
    R: Reducer
](
    x: Pointer[Float32, MutAnyOrigin],
    stats: Pointer[Float32, MutAnyOrigin],
    row: Int,
    C: Int,
):
    var xr = x.unsafe_offset(row * C)
    var acc = SIMD[DType.float32, W](0)
    var i = R.lane() * W
    while i < C:
        acc += xr.unsafe_offset(i).unsafe_load[width=W]()
        i += R.lanes() * W
    var mean = R.sum(acc) / Float32(C)
    var acc2 = SIMD[DType.float32, W](0)
    i = R.lane() * W
    while i < C:
        var d = xr.unsafe_offset(i).unsafe_load[width=W]() - mean
        acc2 += d * d
        i += R.lanes() * W
    var rstd = 1.0 / sqrt(R.sum(acc2) / Float32(C) + 1e-5)
    if R.lane() == 0:
        stats[unsafe_offset=2 * row] = mean
        stats[unsafe_offset=2 * row + 1] = rstd


def row_stats_gpu(
    x: Pointer[Float32, MutAnyOrigin],
    stats: Pointer[Float32, MutAnyOrigin],
    rows: Int64,
    C: Int64,
):
    for row in range(Int(block_idx.x), Int(rows), Int(grid_dim.x)):
        row_stats_recipe[GpuBlockReducer[BLOCK]](x, stats, row, Int(C))


def main() raises:
    comptime ROWS = 512
    comptime C = 768
    var ctx = DeviceContext()
    var x_h = ctx.enqueue_create_host_buffer[DType.float32](ROWS * C)
    var s_h = ctx.enqueue_create_host_buffer[DType.float32](2 * ROWS)
    var s_cpu = ctx.enqueue_create_host_buffer[DType.float32](2 * ROWS)
    ctx.synchronize()
    for i in range(ROWS * C):
        x_h[i] = (
            Float32((i * 2654435761) % 1000) * 0.001 + Float32(i // C) * 0.01
        )
    var x_d = ctx.enqueue_create_buffer[DType.float32](ROWS * C)
    var s_d = ctx.enqueue_create_buffer[DType.float32](2 * ROWS)
    ctx.enqueue_copy(x_d, x_h)
    var k = ctx.compile_function[row_stats_gpu]()
    ctx.enqueue_function(
        k,
        x_d.unsafe_ptr(),
        s_d.unsafe_ptr(),
        Int64(ROWS),
        Int64(C),
        grid_dim=128,
        block_dim=BLOCK,
    )
    ctx.enqueue_copy(s_h, s_d)
    ctx.synchronize()
    # CPU backend: same recipe, one worker per row
    var xp = x_h.unsafe_ptr()
    var sp = s_cpu.unsafe_ptr()

    def _worker(r: Int) {imm}:
        row_stats_recipe[CpuLaneReducer](
            rebind[Pointer[Float32, MutAnyOrigin]](xp),
            rebind[Pointer[Float32, MutAnyOrigin]](sp),
            r,
            C,
        )

    sync_parallelize(_worker, ROWS)
    var max_gpu = Float32(0)
    var max_cpu = Float32(0)
    for r in range(ROWS):
        var m = Float64(0)
        for c in range(C):
            m += Float64(x_h[r * C + c])
        m /= Float64(C)
        var v = Float64(0)
        for c in range(C):
            v += (Float64(x_h[r * C + c]) - m) ** 2
        var rstd = 1.0 / (v / Float64(C) + 1e-5) ** 0.5
        max_gpu = max(
            max_gpu,
            abs(Float32(m) - s_h[2 * r]),
            abs(Float32(rstd) - s_h[2 * r + 1]) / Float32(rstd),
        )
        max_cpu = max(
            max_cpu,
            abs(Float32(m) - s_cpu[2 * r]),
            abs(Float32(rstd) - s_cpu[2 * r + 1]) / Float32(rstd),
        )
    # max() ignores NaN, so scan the raw stats for NaN separately
    var nan_seen = False
    for i in range(2 * ROWS):
        if s_h[i] != s_h[i] or s_cpu[i] != s_cpu[i]:
            nan_seen = True
    var ok = max_gpu < 1e-4 and max_cpu < 1e-4 and not nan_seen
    print(
        "probe=pc_reduce status="
        + ("pass" if ok else "fail")
        + " detail=max_err_gpu="
        + String(max_gpu)
        + " max_err_cpu="
        + String(max_cpu)
    )
