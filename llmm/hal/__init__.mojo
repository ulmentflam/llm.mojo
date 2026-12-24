# ===----------------------------------------------------------------------=== #
# llmm.hal: the hardware abstraction layer (hal).
#
# "Hardware abstraction layer" here means: the kernel building blocks (tile
# copies, warp matrix-multiply, producer/consumer pipelines, reductions, launch
# geometry, tracing) are written once in Mojo and compile for NVIDIA (sm_121
# GB10, sm_120), Apple Metal 4 and the CPU. Recipes such as softmax, flash
# attention and the GEMM tile are written against these interfaces instead of
# keeping one near-copy per vendor. The backend is picked at compile time, so
# a hal-based kernel has no run-time dispatch cost.
#
# Design principles
# - Recipes are parametric over a backend. On the device the backend follows
#   the target being compiled for (`hal.Device`), so one source cross-compiles
#   to PTX and AIR. On the host, `is_cpu[target]` / `is_gpu[target]` still
#   choose between a CPU worker and a GPU launch; `HAS_CUBLAS` / `HAS_METAL`
#   (llmm/vendor.mojo) only route host libraries and never gate device code.
# - Wrap, do not fork, Modular's portable pieces (`layout.tile_io`,
#   `ProducerConsumerPipeline`, `block` / `warp` primitives). Where Modular has
#   no portable piece (Apple MMA, the Metal pipeline backend, CPU) the hal
#   writes the missing backend.
# - Share what is the same on every backend (tile shapes, loop nests, masking,
#   online-softmax algebra, epilogue math, launch formulas) and hide only what
#   differs: fragment layout, async-copy and barrier mechanism, exp intrinsic,
#   SMEM limits, and on CPU the whole execution shape.
# - Abstract only where duplication was counted. Each module header says what
#   was repeated, why the boundary sits where it does, and what was rejected.
# - Do not change numerics: the same exp variants per target, and each
#   reduction keeps its determinism.
#
# Modules
#   target     Device = Nvidia | Apple | Cpu and its capability constants
#   tile_io    DRAM <-> SMEM tile copies and the padded transpose tile
#   mma        warp-level matrix-multiply atom with an opaque accumulator
#   pipeline   producer/consumer stage ring (mbarrier or SMEM counters)
#   reduce     block / warp / lane-group / CPU reducers, online softmax,
#              cross-block reductions, fast_exp
#   launch     host-side grid and device-limit helpers
#   gemm       the shared structured-kernel GEMM tile built on the above
#   trace      zero-cost-when-off per-kernel device tracing
#
# Import submodules directly, e.g. `from llmm.hal.mma import Mma`.
# Full story: docs/ai/structured_kernels_hal.md (what was built and measured)
# and docs/ai/structured_kernels_hal_design.md (inventory and interfaces).
# ===----------------------------------------------------------------------=== #
