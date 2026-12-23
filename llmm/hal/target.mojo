# ===----------------------------------------------------------------------=== #
# hal.target: which backend a kernel body is being compiled for.
#
# `Device` is evaluated per compilation target, so one recipe instantiates as
# `Nvidia` in PTX and `Apple` in AIR from the same source.
# Host code that must choose between a CPU worker and a GPU launch keeps using
# `is_cpu[target]` / `is_gpu[target]`; `HAS_CUBLAS` / `HAS_METAL` stay in
# llmm/vendor.mojo and are for host library routing only.
#
# Why this abstraction. Before the hal, `llmm/` had no `is_nvidia_gpu()` /
# `is_apple_gpu()` anywhere; vendor forks lived on the host as `HAS_CUBLAS` /
# `HAS_METAL` library routing (35 fork lines in matmul alone) and as one PTX
# special case (`ex2.approx` in the fused classifier). That says which
# library the host links, not which target a kernel body is being compiled
# for, so it cannot serve device code that is cross-compiled to PTX and AIR
# from one source.
#
# - Why a trait of constants (`WARP`, `MAX_SMEM_BYTES`, `HAS_*`): recipes ask
#   for a capability ("is there an async copy to overlap with?") instead of
#   naming a vendor, so a new backend is one more struct, not an edit to
#   every recipe.
# - Why `Device` is a value-level alias: Mojo cannot alias a type on a target
#   condition and still call methods on it, but constants like `Device.WARP`
#   fold fine. Behaviour that differs per backend therefore branches with
#   `comptime if` inside concrete structs (see `mma.mojo`, `pipeline.mojo`).
# - Not covered: zero.mojo's NVIDIA-only collectives stay outside the hal.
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
    comptime HAS_RELEASE_ACQUIRE = True  # Metal 4 deployment target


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
