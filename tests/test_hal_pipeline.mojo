"""Unit tests for llmm/hal/pipeline.mojo.

Warp 0 produces 32-int slots into a ring of NUM_STAGES, warp 1 consumes; the
checksum per lane must be exact. Covers the NVIDIA mbarrier pipeline, the
portable SmemCounterBackend pipeline on NVIDIA (the Metal backend, same code),
and the make_pipeline helper. Also pins the measured phase convention
(producer lap + 1, consumer lap) by running more laps than stages: the first
build of the counter backend deadlocked on exactly this off-by-one.
Metal is compile-verified only.
"""

from llmm.hal.pipeline import (
    CounterPipeline,
    MbarPipeline,
    make_counter_pipeline,
    make_mbar_pipeline,
)
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from max.gpu import barrier, thread_idx, WARP_SIZE
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from std.memory import Pointer, stack_allocation
from std.testing import assert_equal, TestSuite

from _gpu_test_common import shared_gpu_ctx


def has_gpu() -> Bool:
    return has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()


comptime ITERS = 256


def mbar_kernel[stages: Int](out_ptr: Pointer[Int32, MutAnyOrigin]):
    var ring = stack_allocation[
        stages * WARP_SIZE, DType.int32, address_space=AddressSpace.shared
    ]()
    var pipe = make_mbar_pipeline[stages](Int32(WARP_SIZE), Int32(WARP_SIZE))
    var t = Int(thread_idx.x)
    var lane = t % WARP_SIZE
    if t < WARP_SIZE:
        for it in range(ITERS):
            var stage = pipe.acquire_producer()
            var s = Int(stage.index())
            ring[unsafe_offset=s * WARP_SIZE + lane] = Int32(
                it * WARP_SIZE + lane
            )
            pipe.backend.arrive_full(stage.index())
            stage^.release()
    else:
        var acc = Int32(0)
        for _ in range(ITERS):
            var stage = pipe.acquire_consumer()
            var s = Int(stage.index())
            acc += ring[unsafe_offset=s * WARP_SIZE + lane]
            stage^.release()
        out_ptr[unsafe_offset=lane] = acc


def counter_kernel[stages: Int](out_ptr: Pointer[Int32, MutAnyOrigin]):
    # the portable backend explicitly (this is the Metal path), even on NVIDIA
    var ring = stack_allocation[
        stages * WARP_SIZE, DType.int32, address_space=AddressSpace.shared
    ]()
    var pipe = make_counter_pipeline[
        stages, Int32(WARP_SIZE), Int32(WARP_SIZE)
    ]()
    var t = Int(thread_idx.x)
    var lane = t % WARP_SIZE
    if t < WARP_SIZE:
        for it in range(ITERS):
            var stage = pipe.acquire_producer()
            var s = Int(stage.index())
            ring[unsafe_offset=s * WARP_SIZE + lane] = Int32(
                it * WARP_SIZE + lane
            )
            pipe.backend.arrive_full(stage.index())
            stage^.release()
    else:
        var acc = Int32(0)
        for _ in range(ITERS):
            var stage = pipe.acquire_consumer()
            var s = Int(stage.index())
            acc += ring[unsafe_offset=s * WARP_SIZE + lane]
            stage^.release()
        out_ptr[unsafe_offset=lane] = acc


def _check[which: Int, stages: Int]() raises:
    var ctx = shared_gpu_ctx()
    var o_d = ctx.enqueue_create_buffer[DType.int32](WARP_SIZE)
    var o_h = ctx.enqueue_create_host_buffer[DType.int32](WARP_SIZE)
    ctx.synchronize()
    comptime if which == 0:
        var k = ctx.compile_function[mbar_kernel[stages]]()
        ctx.enqueue_function(
            k, o_d.unsafe_ptr(), grid_dim=1, block_dim=2 * WARP_SIZE
        )
    else:
        var k = ctx.compile_function[counter_kernel[stages]]()
        ctx.enqueue_function(
            k, o_d.unsafe_ptr(), grid_dim=1, block_dim=2 * WARP_SIZE
        )
    ctx.enqueue_copy(o_h, o_d)
    ctx.synchronize()
    var bad = 0
    for lane in range(WARP_SIZE):
        var want = Int32(0)
        for it in range(ITERS):
            want += Int32(it * WARP_SIZE + lane)
        if o_h[lane] != want:
            bad += 1
    assert_equal(bad, 0)


def test_mbar_pipeline_4_stages() raises:
    comptime if has_nvidia_gpu_accelerator():
        _check[0, 4]()


def test_mbar_pipeline_2_stages() raises:
    comptime if has_nvidia_gpu_accelerator():
        _check[0, 2]()


def test_counter_pipeline_4_stages() raises:
    comptime if has_gpu():
        _check[1, 4]()


def test_counter_pipeline_1_stage() raises:
    comptime if has_gpu():
        _check[1, 1]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
