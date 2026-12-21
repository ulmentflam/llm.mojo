# ===----------------------------------------------------------------------=== #
# hal.target: which backend a kernel body is being compiled for.
#
# `Device` is evaluated per compilation target, so one recipe instantiates as
# `Nvidia` in PTX and `Apple` in AIR from the same source (probe (a)/(b3)).
# Host code that must choose between a CPU worker and a GPU launch keeps using
# `is_cpu[target]` / `is_gpu[target]`; `HAS_CUBLAS` / `HAS_METAL` stay in
# llmm/vendor.mojo and are for host library routing only.
# ===----------------------------------------------------------------------=== #

from std.sys.info import is_nvidia_gpu, is_apple_gpu, is_gpu


trait HalTarget(TrivialRegisterPassable):
    comptime NAME: StaticString
    comptime WARP: Int  # 32 on NVIDIA and Apple, 1 on CPU
    comptime MAX_SMEM_BYTES: Int  # 99 KB sm_120/121 opt-in, 32 KB Metal, 0 CPU
    comptime HAS_ASYNC_COPY: Bool  # cp.async (NVIDIA only)
    comptime HAS_MBARRIER: Bool  # mbarrier (NVIDIA only)
    comptime HAS_RELEASE_ACQUIRE: Bool  # release/acquire atomics usable (NVIDIA; Metal 4)


struct Nvidia(HalTarget):
    comptime NAME: StaticString = "nvidia"
    comptime WARP = 32
    comptime MAX_SMEM_BYTES = 99 * 1024
    comptime HAS_ASYNC_COPY = True
    comptime HAS_MBARRIER = True
    comptime HAS_RELEASE_ACQUIRE = True


struct Apple(HalTarget):
    comptime NAME: StaticString = "apple"
    comptime WARP = 32
    comptime MAX_SMEM_BYTES = 32 * 1024
    comptime HAS_ASYNC_COPY = False
    comptime HAS_MBARRIER = False
    comptime HAS_RELEASE_ACQUIRE = True  # Metal 4 deployment target (decision 3)


struct Cpu(HalTarget):
    comptime NAME: StaticString = "cpu"
    comptime WARP = 1
    comptime MAX_SMEM_BYTES = 0
    comptime HAS_ASYNC_COPY = False
    comptime HAS_MBARRIER = False
    comptime HAS_RELEASE_ACQUIRE = False


comptime Device = Nvidia if is_nvidia_gpu() else (
    Apple if is_apple_gpu() else Cpu
)
