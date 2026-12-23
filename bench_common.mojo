"""Helpers shared by the bench_*.mojo programs: kernel-pointer views of device
buffers, order statistics over per-round timings, and the deterministic input
pattern the attention benches feed to q / k / v / dO."""

from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.memory import MutKernelPtr, ImmutKernelPtr


def _mut[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    """The kernel-ABI mutable pointer to `b` (the origin is erased: kernels take raw pointers).
    """
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _imm[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    """Like `_mut`, for an input buffer."""
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def median(mut v: List[Float64]) -> Float64:
    """Median (upper median for an even count); sorts `v` in place."""
    sort(v)
    return v[len(v) // 2]


def min_of(v: List[Float64]) -> Float64:
    var m = v[0]
    for x in v:
        m = min(m, x)
    return m


def max_of(v: List[Float64]) -> Float64:
    var m = v[0]
    for x in v:
        m = max(m, x)
    return m


def pattern_buffer[
    dt: DType
](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[dt]:
    """A device buffer of n values cycling through 29 levels in [-1.3125, 1.3125]
    (multiples of 0.09375, exact in bf16): non-constant, so softmax and the
    GEMMs do real work, and identical across q / k / v / dO."""
    var h = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        h[i] = (Float32((i * 37 + 3) % 29 - 14) * 0.09375).cast[dt]()
    var d = ctx.enqueue_create_buffer[dt](n)
    ctx.enqueue_copy(d, h.unsafe_ptr())
    ctx.synchronize()
    return d^
