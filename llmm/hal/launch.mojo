# ===----------------------------------------------------------------------=== #
# hal.launch: launch geometry shared by every rowwise / elementwise kernel.
#
# Replaces the "grid = min(rows, 32 * SMs)" heuristic that is copy-pasted in 16
# places and the aligned/unaligned dispatch test. Host side only.
#
# Not provided (design 2.7 listed them, Mojo 1.3 cannot express them well):
#   * `launch_rows` / `for_target`: forwarding a `*args` pack into
#     `enqueue_function` plus a kernel *function* parameter is not supported,
#     and `is_cpu[target]` / `is_gpu[target]` already is the host dispatch.
#   * `KernelCache`: `compile_function` is cached by MAX; the address caching
#     in attention's KVCache stays where it is.
# `llmm/vendor.mojo` stays the host-routing module (HAS_CUBLAS, HAS_METAL,
# USE_TF32, ctx targets); it is coordinator-owned and not re-exported here.
# ===----------------------------------------------------------------------=== #

from max.gpu.host import DeviceAttribute, DeviceContext
from std.math import ceildiv

from llmm.vendor import has_apple_gpu_accelerator, has_nvidia_gpu_accelerator


struct DeviceInfo(TrivialRegisterPassable):
    """Per-device launch facts. Cheap to build: construct once per op call."""

    var num_sm: Int  # multiprocessors (NVIDIA SMs, Apple GPU cores)
    var max_smem: Int  # usable static+dynamic SMEM per block, bytes
    var warp: Int

    @always_inline
    def __init__(out self, *, num_sm: Int, max_smem: Int, warp: Int):
        self.num_sm = num_sm
        self.max_smem = max_smem
        self.warp = warp

    @staticmethod
    def get(ctx: DeviceContext) raises -> Self:
        var smem = 0
        if has_nvidia_gpu_accelerator():
            smem = 99 * 1024  # sm_120/121 opt-in; 48 KB without the opt-in
        elif has_apple_gpu_accelerator():
            smem = 32 * 1024
        return Self(
            num_sm=Int(
                ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
            ),
            max_smem=smem,
            warp=32,
        )

    @staticmethod
    def cpu(workers: Int) -> Self:
        """The CPU 'device': one worker per 'block', no SMEM, warp 1."""
        return Self(num_sm=workers, max_smem=0, warp=1)


@always_inline
def grid_rows(info: DeviceInfo, rows: Int, overprov: Int = 32) -> Int:
    """Blocks for a grid-strided row kernel: min(rows, overprov * num_sm),
    at least 1. `overprov` is 32 for the usual 256-thread kernels and 3 for
    register-bound ones (LN backward fused)."""
    return max(min(rows, overprov * info.num_sm), 1)


@always_inline
def grid_elems(n: Int, block: Int, width: Int = 1) -> Int:
    """Blocks for an elementwise kernel where each thread handles `width`
    elements: ceil(n / (block * width)), at least 1."""
    return max(ceildiv(n, block * width), 1)


@always_inline
def is_aligned[dt: DType, width: Int](*strides: Int) -> Bool:
    """Host side of the aligned/unaligned kernel split: every stride (row
    pitch, channel count, ...) is a multiple of the vector width. Pointer
    alignment is the caller's allocator's guarantee, as today."""
    for i in range(len(strides)):
        if strides[i] % width != 0:
            return False
    return True
