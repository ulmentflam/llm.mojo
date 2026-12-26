from max.gpu.host import DeviceContext
from std.sys import CompilationTarget
from std.sys import is_defined
from std.sys.info import _accelerator_arch
from std.utils import IndexList
from extensibility import Input, MutableInput, TileTensorable
from extensibility.managed_tensor_slice import (
    IOSpec,
    ManagedTensorSlice,
    StaticTensorSpec,
)


# Mojo 1.2 dropped std.sys.has_{nvidia,apple}_gpu_accelerator(); the host
# accelerator's vendor is now only visible via the arch string ("nvidia:sm_121a").
def has_nvidia_gpu_accelerator() -> Bool:
    return _accelerator_arch().startswith("nvidia")


def has_apple_gpu_accelerator() -> Bool:
    # "metal:N" (plain Metal target) or "apple-mN[-metal4]" (--target-accelerator
    # apple-m4-metal4, the only Metal 4 deployment target: release/acquire atomics).
    var arch = _accelerator_arch()
    return arch.startswith("metal") or arch.startswith("apple-")


# ===----------------------------------------------------------------------=== #
# Vendor GPU dispatch — flag glossary
# ===----------------------------------------------------------------------=== #
#
# HAS_CUBLAS — True on NVIDIA: enables the cuBLAS/cuBLASLt FFI fast path
#   (matmul.mojo / attention.mojo) and inline PTX ex2.approx
#   (fused_classifier.mojo). On Apple GPU this is always False; those
#   CUDA-specific code paths are excluded entirely at compile time.
#
#   Auto-detected via has_nvidia_gpu_accelerator(). Override to force the
#   vendor-neutral fallback on NVIDIA hardware (e.g. portability CI):
#     mojo build -D LLMM_FORCE_PORTABLE_GPU=1 ...
#   This flag has no effect on the Metal path (HAS_METAL is unaffected).
#
comptime _FORCE_PORTABLE_GPU = is_defined["LLMM_FORCE_PORTABLE_GPU"]()
comptime HAS_CUBLAS = has_nvidia_gpu_accelerator() and not _FORCE_PORTABLE_GPU

# HAS_METAL — True on Apple Silicon: enables the Metal device path, which
#   uses linalg.matmul for GEMM and the standalone bias_gelu_fwd epilogue
#   (because linalg's fused elementwise_lambda_fn is broken on Metal —
#   see gelu.mojo). On NVIDIA this is always False; those Metal-specific
#   branches are excluded at compile time.
#
#   Auto-detected via has_apple_gpu_accelerator(). Override to force the
#   CPU fallback on Apple Silicon (e.g. for debugging or CI without GPU):
#     mojo build -D LLMM_DISABLE_METAL=1 ...
#   This flag has no effect on the NVIDIA path (HAS_CUBLAS is unaffected).
#
comptime _DISABLE_METAL = is_defined["LLMM_DISABLE_METAL"]()
comptime HAS_METAL = has_apple_gpu_accelerator() and not _DISABLE_METAL

# USE_TF32 — True by default: fp32 cuBLAS(Lt) GEMMs (matmul.mojo's
#   _matmul_cublaslt and attention.mojo's _attn_gemm_batched cuBLAS tail) route
#   through TF32 tensor cores (ComputeType.COMPUTE_32F_FAST_TF32) instead of
#   plain FP32 CUDA cores (ComputeType.COMPUTE_32F). This mirrors llm.c's fp32
#   arm auto-enables CUBLAS_COMPUTE_32F_FAST_TF32 on cc>=8.0 — i.e. llm.c's
#   "fp32" is already TF32-vs-TF32 by definition on Ampere+/Blackwell.
#   bf16/fp16 builds are unaffected either way (input dtype alone already
#   selects tensor cores for those).
#
#   Disable to fall back to true IEEE fp32 math (no tensor cores) for
#   numerical debugging, e.g. to isolate TF32 rounding from a suspected
#   correctness bug:
#     mojo build -D LLMM_NO_TF32=1 ...
#
comptime _DISABLE_TF32 = is_defined["LLMM_NO_TF32"]()
comptime USE_TF32 = not _DISABLE_TF32


# MAX 26.8 made DeviceContext parametric on its CompilationTarget, and each
# target is a distinct type: DeviceContext[] is the accelerator (on this host,
# nvptx), so a CPU context (`api="cpu"`) cannot be stored in a `DeviceContext[]`
# ("DeviceContext with target nvptx64-nvidia-cuda cannot be created with api
# 'cpu'"). Anything that STORES a context (struct field, List, Optional,
# return type) is parametric on `CT: CompilationTarget` and instantiated with
# one of these; a plain `ctx: DeviceContext` argument stays generic.
comptime CPU_CTX_TARGET = CompilationTarget()
comptime GPU_CTX_TARGET = DeviceContext[].target


# MAX custom-op `execute` no longer receives a `target` parameter (26.8); the
# kernels still branch on the "cpu"/"gpu" strings MAX 26.7 passed, so derive
# them from the context's CompilationTarget. MAX only ever passed "cpu" or
# "gpu" (any accelerator, Apple Metal included: Metal is selected separately
# by HAS_METAL from the accelerator arch string), so this is the same mapping.
def ctx_target_name[CT: CompilationTarget]() -> StaticString:
    return "gpu" if CT.is_gpu() else "cpu"


# MAX 26.8 `execute` accepts tensor arguments only as trait-bound `Some[...]`
# types (the ManagedTensorSlice aliases InputTensor/MutableInputTensor are
# rejected at graph build). The kernels below `execute` still take the legacy
# aliases, so each execute rebuilds the legacy view from the trait argument:
# same pointer, same (dense, row-major) shape, unknown static layout.
comptime _LegacyIn[dtype: DType, rank: Int] = ManagedTensorSlice[
    io_spec=IOSpec.Input,
    static_spec=StaticTensorSpec[dtype, rank, ...].get_unknown(),
]
comptime _LegacyMutIn[dtype: DType, rank: Int] = ManagedTensorSlice[
    io_spec=IOSpec.MutableInput,
    static_spec=StaticTensorSpec[dtype, rank, ...].get_unknown(),
]


def _dense_shape[
    dtype: DType, rank: Int
](t: Some[TileTensorable]) -> IndexList[rank]:
    """Checked [d0, ..., d(rank-1)] extents of a MAX trait-bound tensor."""
    comptime assert type_of(t).dtype == dtype, "tensor dtype mismatch"
    comptime assert type_of(t).rank == rank, "tensor rank mismatch"
    var tt = t.to_tile_tensor[dtype]()
    var shape = IndexList[rank]()
    comptime for i in range(rank):
        shape[i] = Int(tt.dim[i]())
    return shape


def as_input_tensor[
    dtype: DType, rank: Int
](t: Some[Input & TileTensorable]) -> _LegacyIn[dtype, rank]:
    var shape = _dense_shape[dtype, rank](t)
    return _LegacyIn[dtype, rank](
        t.to_tile_tensor[dtype]()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin](),
        shape,
    )


def as_mutable_tensor[
    dtype: DType, rank: Int
](t: Some[MutableInput & TileTensorable]) -> _LegacyMutIn[dtype, rank]:
    var shape = _dense_shape[dtype, rank](t)
    return _LegacyMutIn[dtype, rank](
        t.to_tile_tensor[dtype]()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin](),
        shape,
    )
