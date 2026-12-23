# ===----------------------------------------------------------------------=== #
# Per-kernel GPU trace hook (llmm/profiler.mojo): a kernel that takes
# `trace: KernelTrace` and brackets its body with gpu_trace_begin/end.
#   * default build (no -D LLMM_TRACE_GPU): KernelTrace is NullTrace, nothing is
#     allocated, emit() returns 0, and the kernel result is unchanged.
#   * -D LLMM_TRACE_GPU=1 (run by hand: GmemTrace/globaltimer): one event per
#     block: emit() returns the block count and the profiler holds one
#     process-name event plus one X event per block.
# ===----------------------------------------------------------------------=== #

from std.tempfile import mkdtemp
from std.time import global_perf_counter_ns
from std.testing import assert_equal, assert_true, TestSuite

from max.gpu.host import DeviceContext

from llmm.memory import MutKernelPtr
from llmm.vendor import has_apple_gpu_accelerator, has_nvidia_gpu_accelerator
from llmm.profiler import GPU_TRACE_ON, GpuKernelTrace, TraceProfiler
from tests._gpu_test_common import shared_gpu_ctx
from tests._gpu_trace_kernels import _kernel, _kernel_2d

comptime N = 4096
comptime BLOCK = 128


def test_traced_kernel_result_and_events() raises:
    var ctx = shared_gpu_ctx()
    var nblk = N // BLOCK
    var buf = ctx.enqueue_create_buffer[DType.float32](N)
    ctx.enqueue_memset(buf, Float32(-1.0))
    var tr = GpuKernelTrace(ctx, nblk)
    var kern = ctx.compile_function[_kernel]()
    ctx.enqueue_function(
        kern,
        rebind[MutKernelPtr[DType.float32]](buf.unsafe_ptr()),
        Int32(N),
        tr.kernel_arg(),
        grid_dim=(nblk,),
        block_dim=(BLOCK,),
    )
    var host = ctx.enqueue_create_host_buffer[DType.float32](N)
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    for i in range(N):
        assert_equal(host[i], Float32(i) * 2.0 + 1.0)
    # A non-empty path enables the profiler; the test never calls close(), and the
    # path is a fresh mkdtemp dir, not a fixed /tmp file.
    var prof = TraceProfiler(mkdtemp(prefix="llmm_gpu_trace_") + "/trace.json")
    # A host event first, so the profiler already has a host t0. GPU globaltimer
    # stamps must NOT share it: they rebase to their own origin (the earliest block
    # start), because the two clocks are unrelated and a shared origin wraps
    # UInt64.
    var h0 = global_perf_counter_ns()
    prof.complete("host_step", "cpu", h0, h0 + 1000)
    var ev = tr.emit(ctx, prof, "affine")
    comptime if GPU_TRACE_ON:
        assert_equal(ev, nblk)
        assert_equal(prof.n_events, nblk + 2)
        # Every ts must be a small, non-negative microsecond offset (< 1 hour);
        # an underflow shows up as ~1.8e16.
        var parts = prof.body.split('"ts":')
        assert_equal(len(parts), nblk + 2)
        for i in range(1, len(parts)):
            var num = String(parts[i].split(",")[0])
            var v = atof(num)
            assert_true(v >= 0.0 and v < 3.6e9)
    else:
        assert_equal(ev, 0)
        assert_equal(prof.n_events, 1)


def test_traced_kernel_2d_grid_distinct_slots() raises:
    """A (2, 3) grid has 6 blocks. Slots must be indexed by the linearised block
    id (x + gx * y); indexing by block_idx.x alone would make (0,y) share slots
    for every y and leave the rest at zero."""
    var ctx = shared_gpu_ctx()
    comptime GX = 2
    comptime GY = 3
    comptime NBLK = GX * GY
    var buf = ctx.enqueue_create_buffer[DType.float32](N)
    ctx.enqueue_memset(buf, Float32(-1.0))
    var tr = GpuKernelTrace(ctx, NBLK)
    var kern = ctx.compile_function[_kernel_2d]()
    ctx.enqueue_function(
        kern,
        rebind[MutKernelPtr[DType.float32]](buf.unsafe_ptr()),
        tr.kernel_arg(),
        grid_dim=(GX, GY),
        block_dim=(BLOCK,),
    )
    ctx.synchronize()
    var prof = TraceProfiler(mkdtemp(prefix="llmm_gpu_trace_") + "/trace.json")
    var ev = tr.emit(ctx, prof, "affine2d")
    comptime if GPU_TRACE_ON:
        # Every one of the 6 blocks left a begin/end pair (no slot left zero),
        # so emit() sees 6 distinct events with t1 >= t0 > 0.
        assert_equal(ev, NBLK)
        assert_equal(prof.n_events, NBLK + 1)
        var tids = prof.body.split('"tid":')
        assert_equal(len(tids), NBLK + 1)
        var seen = List[Int]()
        for i in range(1, len(tids)):
            var t = Int(atof(String(tids[i].split(",")[0].split("}")[0])))
            assert_true(t >= 0 and t < NBLK)
            for j in range(len(seen)):
                assert_true(seen[j] != t)
            seen.append(t)
    else:
        assert_equal(ev, 0)


def main() raises:
    # Needs a GPU. With -D LLMM_TRACE_GPU the test expects per-block events from
    # globaltimer, which Metal cannot supply (it records zero timestamps), so
    # Apple runs only the tracing-off build.
    comptime if has_nvidia_gpu_accelerator() or (
        has_apple_gpu_accelerator() and not GPU_TRACE_ON
    ):
        TestSuite.discover_tests[__functions_in_module()]().run()
    else:
        print(
            "SKIP tests/test_gpu_kernel_trace.mojo: needs an NVIDIA GPU (or"
            " Apple with tracing off; Metal records zero timestamps)"
        )
