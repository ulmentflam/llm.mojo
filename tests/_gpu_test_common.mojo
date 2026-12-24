# ===----------------------------------------------------------------------=== #
# Shared GPU context helper for GPU-launching test modules (tests/test_hadamard
# .mojo, tests/test_nvfp4_quant.mojo, tests/test_rng_sr.mojo, and any sibling
# added later).
#
# Split into its own module (not `test_`-prefixed, so the Makefile's
# `tests/test_*.mojo` glob never runs it directly and `TestSuite.discover_tests
# [__functions_in_module()]()` in each real test file never reflects over it --
# see tests/_lowp_test_common.mojo's module comment for why that reflection
# split matters) so every GPU test file shares one canonical helper instead of
# one copy per file.
# ===----------------------------------------------------------------------=== #
#
# All GPU tests below share ONE process-wide `DeviceContext` rather than each
# constructing its own. Constructing a *second* fresh `DeviceContext()` in the
# same process -- after a prior context has launched a kernel and done a
# device->host readback -- deadlocks on the GB10 (Mojo 26.5.0.dev2026071006):
# the second `DeviceContext()` constructor never returns (all threads park in
# futex_wait, 0% CPU, GPU idle). The training loop only ever uses a single
# persistent context, so this only ever bites the multi-`DeviceContext()`
# pattern in GPU test files. Holding one context in
# a process global -- never torn down between tests -- sidesteps it, mirroring
# the `persistent_device_buffer` global idiom in `llmm/memory.mojo`.

from std.ffi import _get_global_or_null, external_call
from max.gpu.host import DeviceBuffer, DeviceContext
from llmm.memory import heap_alloc, ImmutKernelPtr, MutKernelPtr
from llmm.vendor import has_apple_gpu_accelerator, has_nvidia_gpu_accelerator

# True when this build targets an accelerator the GPU tests can run on. GPU tests
# gate on it with `comptime if`: a runtime early return is not enough on a host
# with no accelerator, where the GPU launch code fails to BUILD (`mojo build`
# rejects the kernel instantiation), so the test file would never get to run.
comptime HAS_TEST_GPU = (
    has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator()
)


def shared_gpu_ctx() raises -> DeviceContext[]:
    var name = String("LLMM_TEST_SHARED_GPU_CTX")
    var cached = _get_global_or_null(name)
    if cached:
        return cached.value().unsafe_bitcast[DeviceContext[]]()[]
    var ctx = DeviceContext()
    var hp = heap_alloc[DeviceContext[]](1)
    hp.unsafe_write(ctx^)
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(name), hp.unsafe_bitcast[NoneType]()
    )
    return hp[]


def mut_kernel_ptr[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    """The buffer as the any-origin pointer type the hal/attention launchers take.
    """
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def imm_kernel_ptr[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def fill_eighths[
    dt: DType
](p: Pointer[Scalar[dt], MutAnyOrigin], n: Int, salt: Int):
    """Small multiples of 1/8 in [-1, 1]: exact in bf16 and TF32, and their
    products and partial sums are exact in fp32, so a GEMM/MMA result can be
    compared to a reference up to summation order only."""
    for i in range(n):
        p[unsafe_offset=i] = Scalar[dt](
            Float32(((i * 7 + salt * 3) % 17) - 8) * 0.125
        )
