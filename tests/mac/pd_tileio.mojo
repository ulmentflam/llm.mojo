# Mac probe pd_tileio / pd_tileio_masked: layout.tile_io.copy_dram_to_sram_async (cp.async on
# NVIDIA, documented sync fallback on Apple) with a row bound, then copy_sram_to_dram back.
# 64x64 bf16 tile, 128 threads, last tile has only VALID rows.
#   default        masked=False: only the valid rows are contractual; the tail is reported
#                  as informational (NVIDIA leaves stale SMEM there).
#   -D MASKED=1    masked=True (what hal always passes): the tail must read back as zero on
#                  every backend (sync fallback on Metal); this is the pass criterion.
from layout import TileTensor
from layout.layout import row_major
from layout.tile_tensor import stack_allocation as tile_stack_allocation
from layout.tile_io import copy_dram_to_sram_async, copy_sram_to_dram
from max.gpu.host import DeviceContext
from max.gpu.memory import (
    AddressSpace,
    async_copy_commit_group,
    async_copy_wait_all,
)
from max.gpu import thread_idx, barrier
from std.memory import Pointer
from std.sys import is_defined

comptime R = 64
comptime C = 64
comptime VALID = 37
comptime MASKED = is_defined["MASKED"]()


def tile_kernel(
    src_ptr: Pointer[BFloat16, MutAnyOrigin],
    dst_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    var src = TileTensor(src_ptr, row_major[R, C]())
    var dst = TileTensor(dst_ptr, row_major[R, C]())
    var sm = tile_stack_allocation[
        DType.bfloat16, address_space=AddressSpace.shared
    ](row_major[R, C]())
    # 128 threads, 8 bf16 (16 B) per thread per row-chunk
    copy_dram_to_sram_async[thread_layout=row_major[16, 8](), masked=MASKED](
        sm.vectorize[1, 8](), src.vectorize[1, 8](), VALID
    )
    async_copy_commit_group()
    async_copy_wait_all()
    barrier()
    copy_sram_to_dram[thread_layout=row_major[16, 8]()](
        dst.vectorize[1, 8](), sm.vectorize[1, 8]()
    )


def main() raises:
    var ctx = DeviceContext()
    var h = ctx.enqueue_create_host_buffer[DType.bfloat16](R * C)
    var o = ctx.enqueue_create_host_buffer[DType.bfloat16](R * C)
    ctx.synchronize()
    for i in range(R * C):
        h[i] = BFloat16(Float32(i % 251) - 125.0)
    var s_d = ctx.enqueue_create_buffer[DType.bfloat16](R * C)
    var d_d = ctx.enqueue_create_buffer[DType.bfloat16](R * C)
    ctx.enqueue_copy(s_d, h)
    d_d.enqueue_fill(BFloat16(7.0))
    var k = ctx.compile_function[tile_kernel]()
    ctx.enqueue_function(
        k, s_d.unsafe_ptr(), d_d.unsafe_ptr(), grid_dim=1, block_dim=128
    )
    ctx.enqueue_copy(o, d_d)
    ctx.synchronize()
    var bad_valid = 0
    var tail_vals = 0
    for r in range(R):
        for c in range(C):
            if r < VALID:
                if o[r * C + c] != h[r * C + c]:
                    bad_valid += 1
            elif o[r * C + c] != BFloat16(0.0):
                tail_vals += 1
    var ok = bad_valid == 0 and (tail_vals == 0 or not MASKED)
    print(
        "probe=pd_tileio"
        + ("_masked" if MASKED else "")
        + " status="
        + ("pass" if ok else "fail")
        + " detail=bad_valid="
        + String(bad_valid)
        + " nonzero_tail="
        + String(tail_vals)
        + ("" if MASKED else " (informational)")
    )
