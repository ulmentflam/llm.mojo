# GPU kernels for tests/test_gpu_kernel_trace.mojo, in their own module so the
# TestSuite reflection over the test file never tries to instantiate them on
# the host (same split as tests/_rng_sr_gpu_kernels.mojo).
from max.gpu import block_dim, block_idx, thread_idx

from llmm.memory import MutKernelPtr
from llmm.profiler import (
    KernelTrace,
    gpu_trace_begin,
    gpu_trace_end,
)


def _kernel(
    a: MutKernelPtr[DType.float32],
    n: Int32,
    trace: KernelTrace,
):
    gpu_trace_begin(trace)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < Int(n):
        a[unsafe_offset=i] = Float32(i) * 2.0 + 1.0
    gpu_trace_end(trace)


def _kernel_2d(a: MutKernelPtr[DType.float32], trace: KernelTrace):
    """Same bracket on a 2-D grid: every block (x, y) writes its own slots."""
    gpu_trace_begin(trace)
    var i = Int(thread_idx.x)
    if i == 0:
        a[unsafe_offset=Int(block_idx.x + block_idx.y * 2)] = 1.0
    gpu_trace_end(trace)
