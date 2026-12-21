# Cross-compile gate for every hal kernel. Not a test (not globbed by test-mojo) and not
# meant to be run: build it with a GPU target and look at the result, e.g.
#   mojo build -I . -I tests --target-accelerator apple-m4-metal4 --emit asm tests/mac/hal_xc.mojo
#   mojo build -I . -I tests --target-accelerator sm_120a        --emit asm tests/mac/hal_xc.mojo
# (`make mac-probes` with MAC_PROBES_CROSS=1 does both). Building the hal *test files*
# with --target-accelerator is not a check: their GPU cases only compile when the host arch
# is detected as a GPU, and compile_function below is what forces kernel codegen.
# Under sm_* the NVIDIA-only mbarrier kernel is included; under Apple it is not.
from llmm.hal.gemm import gemm
from test_hal_mma import mma_kernel
from test_hal_pipeline import counter_kernel, mbar_kernel
from test_hal_reduce import (
    stats_kernel,
    partial_kernel,
    finalize_k,
    atomic_kernel,
)
from test_hal_tile_io import tile_kernel, transpose_kernel
from max.gpu.host import DeviceContext
from std.sys.info import _accelerator_arch


def main() raises:
    var ctx = DeviceContext()
    var k1 = ctx.compile_function[
        mma_kernel[DType.bfloat16, False, False, False]
    ]()
    var k2 = ctx.compile_function[mma_kernel[DType.float32, True, True, True]]()
    var k3 = ctx.compile_function[counter_kernel[1]]()
    var k4 = ctx.compile_function[counter_kernel[4]]()
    var k5 = ctx.compile_function[stats_kernel[0]]()
    var k6 = ctx.compile_function[stats_kernel[1]]()
    var k7 = ctx.compile_function[stats_kernel[2]]()
    var k8 = ctx.compile_function[partial_kernel[0]]()
    var k9 = ctx.compile_function[finalize_k[1]]()
    var k10 = ctx.compile_function[atomic_kernel[DType.float32]]()
    var k12 = ctx.compile_function[tile_kernel[DType.bfloat16]]()
    var k13 = ctx.compile_function[transpose_kernel[DType.float32]]()
    # The host program's arch string stays "sm_..." for NVIDIA cross targets (it is
    # not "nvidia:..." like a native build), "apple-..." / "metal:..." for Apple.
    comptime if _accelerator_arch().startswith(
        "sm_"
    ) or _accelerator_arch().startswith("nvidia"):
        var k11 = ctx.compile_function[mbar_kernel[4]]()
    var ab = ctx.enqueue_create_buffer[DType.bfloat16](64)
    var bb = ctx.enqueue_create_buffer[DType.bfloat16](64)
    var bf = ctx.enqueue_create_buffer[DType.float32](64)
    var cb = ctx.enqueue_create_buffer[DType.float32](64)
    var af = ctx.enqueue_create_buffer[DType.float32](64)
    gemm[DType.bfloat16, DType.float32](
        ctx, ab.unsafe_ptr(), bb.unsafe_ptr(), cb.unsafe_ptr(), 8, 8, 8
    )
    gemm[DType.bfloat16, DType.float32, transpose_b=True](
        ctx, ab.unsafe_ptr(), bb.unsafe_ptr(), cb.unsafe_ptr(), 8, 8, 8
    )
    gemm[DType.float32, DType.float32](
        ctx, af.unsafe_ptr(), bf.unsafe_ptr(), cb.unsafe_ptr(), 8, 8, 8
    )
