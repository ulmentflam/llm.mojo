# ===----------------------------------------------------------------------=== #
# Per-kernel GPU trace hook (llmm/profiler.mojo): a kernel that takes
# `trace: KernelTrace` and brackets its body with gpu_trace_begin/end.
#   * default build (no -D LLMM_TRACE_GPU): KernelTrace is NullTrace, nothing is
#     allocated, emit() returns 0, and the kernel result is unchanged.
#   * -D LLMM_TRACE_GPU=1 (run by hand: GmemTrace/globaltimer): one event per
#     block: emit() returns the block count and the profiler holds one
#     process-name event plus one X event per block.
# ===----------------------------------------------------------------------=== #

from std.testing import assert_equal, assert_true, TestSuite

from max.gpu.host import DeviceContext

from llmm.memory import MutKernelPtr
from llmm.profiler import GPU_TRACE_ON, GpuKernelTrace, TraceProfiler
from tests._gpu_test_common import shared_gpu_ctx
from tests._gpu_trace_kernels import _kernel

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
    var prof = TraceProfiler(String("/tmp/llmm_gpu_trace_test.json"))
    var ev = tr.emit(ctx, prof, "affine")
    comptime if GPU_TRACE_ON:
        assert_equal(ev, nblk)
        assert_equal(prof.n_events, nblk + 1)
    else:
        assert_equal(ev, 0)
        assert_equal(prof.n_events, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
