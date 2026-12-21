"""Unit tests for llmm/hal/tile_io.mojo.

TileIO.load (masked: the tail rows must be ZERO, the probe-d trap), commit /
wait_all, TileIO.store with a row bound, and TransposeTile (the 32x33 padded
tile) on a 37x45 matrix. CPU form: cpu_copy_tile. Metal is compile-verified
only (the layout.tile_io synchronous fallback has not run on a Mac).
"""

from layout import TileTensor
from layout.layout import row_major
from layout.tile_tensor import stack_allocation as tile_stack_allocation
from llmm.hal.tile_io import TileIO, TransposeTile, cpu_copy_tile
from llmm.memory import heap_alloc, as_mut_kernel
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.memory import AddressSpace
from std.testing import assert_equal, assert_true, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


comptime R = 64
comptime C = 64
comptime VALID = 37  # rows loaded; the rest must read back as zero
comptime STORE_VALID = 50  # rows stored; the rest of dst must stay untouched


def tile_kernel[
    dt: DType
](
    src_ptr: Pointer[Scalar[dt], MutAnyOrigin],
    dst_ptr: Pointer[Scalar[dt], MutAnyOrigin],
):
    var src = TileTensor(src_ptr, row_major[R, C]())
    var dst = TileTensor(dst_ptr, row_major[R, C]())
    var sm = tile_stack_allocation[dt, address_space=AddressSpace.shared](
        row_major[R, C]()
    )
    # 128 threads, 8 elements (16 B for bf16) per thread per row chunk
    TileIO.load[row_major[16, 8]()](
        sm.vectorize[1, 8](), src.vectorize[1, 8](), VALID
    )
    TileIO.commit()
    TileIO.wait_all()
    TileIO.store[row_major[16, 8]()](
        dst.vectorize[1, 8](), sm.vectorize[1, 8](), STORE_VALID
    )


# transpose a [ROWS_T, COLS_T] matrix tile by tile through TransposeTile
comptime ROWS_T = 37
comptime COLS_T = 45


def transpose_kernel[
    dt: DType
](
    src: Pointer[Scalar[dt], MutAnyOrigin],
    dst: Pointer[Scalar[dt], MutAnyOrigin],
):
    var t = TransposeTile[dt].alloc()
    var tx = Int(thread_idx.x) % 32
    var ty = Int(thread_idx.x) // 32
    var r0 = Int(block_idx.y) * 32
    var c0 = Int(block_idx.x) * 32
    for dy in range(0, 32, 8):
        var r = r0 + ty + dy
        var c = c0 + tx
        if r < ROWS_T and c < COLS_T:
            t.put(ty + dy, tx, src[unsafe_offset=r * COLS_T + c])
    barrier()
    for dy in range(0, 32, 8):
        var r = c0 + ty + dy  # output row = source column
        var c = r0 + tx
        if r < COLS_T and c < ROWS_T:
            dst[unsafe_offset=r * ROWS_T + c] = t.get(tx, ty + dy)


def _val(i: Int) -> Float32:
    return Float32((i % 251) - 125)


def test_cpu_copy_tile_zero_fills() raises:
    var s = heap_alloc[Float32](R * C)
    var d = heap_alloc[Float32](R * C)
    var sp = as_mut_kernel(s)
    var dp = as_mut_kernel(d)
    for i in range(R * C):
        sp[unsafe_offset=i] = _val(i)
        dp[unsafe_offset=i] = 7.0
    cpu_copy_tile(
        TileTensor(dp, row_major[R, C]()),
        TileTensor(sp, row_major[R, C]()),
        VALID,
    )
    for r in range(R):
        for c in range(C):
            var want = _val(r * C + c) if r < VALID else Float32(0)
            assert_equal(d[unsafe_offset=r * C + c], want)
    s.unsafe_free()
    d.unsafe_free()


def test_gpu_masked_load_zero_tail_and_bounded_store() raises:
    comptime if has_gpu():
        var ctx = shared_gpu_ctx()
        var s_d = ctx.enqueue_create_buffer[DType.bfloat16](R * C)
        var d_d = ctx.enqueue_create_buffer[DType.bfloat16](R * C)
        var h = ctx.enqueue_create_host_buffer[DType.bfloat16](R * C)
        var o = ctx.enqueue_create_host_buffer[DType.bfloat16](R * C)
        ctx.synchronize()
        for i in range(R * C):
            h[i] = BFloat16(_val(i))
        ctx.enqueue_copy(s_d, h)
        d_d.enqueue_fill(BFloat16(7.0))
        var k = ctx.compile_function[tile_kernel[DType.bfloat16]]()
        ctx.enqueue_function(
            k, s_d.unsafe_ptr(), d_d.unsafe_ptr(), grid_dim=1, block_dim=128
        )
        ctx.enqueue_copy(o, d_d)
        ctx.synchronize()
        var bad = 0
        for r in range(R):
            for c in range(C):
                var want: BFloat16
                if r < VALID:
                    want = h[r * C + c]
                elif r < STORE_VALID:
                    want = BFloat16(
                        0.0
                    )  # stale SMEM here means masked=True was lost
                else:
                    want = BFloat16(7.0)  # store bound: untouched
                if o[r * C + c] != want:
                    bad += 1
        assert_equal(bad, 0)


def test_gpu_transpose_tile() raises:
    comptime if has_gpu():
        var ctx = shared_gpu_ctx()
        var n = ROWS_T * COLS_T
        var s_d = ctx.enqueue_create_buffer[DType.float32](n)
        var d_d = ctx.enqueue_create_buffer[DType.float32](n)
        var h = ctx.enqueue_create_host_buffer[DType.float32](n)
        var o = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.synchronize()
        for i in range(n):
            h[i] = Float32(i)
        ctx.enqueue_copy(s_d, h)
        var k = ctx.compile_function[transpose_kernel[DType.float32]]()
        ctx.enqueue_function(
            k,
            s_d.unsafe_ptr(),
            d_d.unsafe_ptr(),
            grid_dim=(2, 2),
            block_dim=256,
        )
        ctx.enqueue_copy(o, d_d)
        ctx.synchronize()
        var bad = 0
        for r in range(ROWS_T):
            for c in range(COLS_T):
                if o[c * ROWS_T + r] != h[r * COLS_T + c]:
                    bad += 1
        assert_equal(bad, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
