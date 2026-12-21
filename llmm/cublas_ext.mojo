"""cuBLAS / cuBLASLt bindings that MAX 26.8 dropped from `_cublas`.

Why this file exists: MAX 26.8 trimmed the `_cublas` package and no longer
exports `cublasGemmStridedBatchedEx` (the `_64` entry point, used by
llmm/attention.mojo), `cublasLtMatrixLayoutSetAttribute` and the
`LayoutAttribute` enum (used by llmm/matmul.mojo for strided-batch layouts).
The names, signatures and enum values below are exactly what MAX 1.2 / 26.7
exported, so call sites only change their import line. Symbols are resolved
through the same `_Global` library handles (`CUDA_CUBLAS_LIBRARY`,
`CUDA_CUBLASLT_LIBRARY`) MAX's own bindings use, so the same .so is shared.

Candidate for removal in the structured-kernels swarm (once the batched
attention GEMMs and the strided-batch Lt layouts no longer go through cuBLAS).
"""

from std.ffi import _get_dylib_function as _ffi_get_dylib_function
from std.memory import OpaquePointer
from _cublas.cublas import (
    cublasHandle_t,
    cublasOperation_t,
    ComputeType,
    Algorithm,
    CUDA_CUBLAS_LIBRARY,
)
from _cublas.cublaslt import cublasLtMatrixLayout_t, CUDA_CUBLASLT_LIBRARY
from _cublas.dtype import DataType
from _cublas.result import Result


@always_inline
def _get_cublas_function[
    func_name: StaticString, result_type: TrivialRegisterPassable
]() raises -> result_type:
    return _ffi_get_dylib_function[
        CUDA_CUBLAS_LIBRARY(), func_name, result_type
    ]()


@always_inline
def _get_cublaslt_function[
    func_name: StaticString, result_type: TrivialRegisterPassable
]() raises -> result_type:
    return _ffi_get_dylib_function[
        CUDA_CUBLASLT_LIBRARY(), func_name, result_type
    ]()


@fieldwise_init
struct LayoutAttribute(TrivialRegisterPassable, Writable):
    """Attributes of a cuBLASLt matrix layout (cublasLtMatrixLayoutAttribute_t).
    """

    var _value: Int32
    comptime TYPE = Self(0)
    comptime ORDER = Self(1)
    comptime ROWS = Self(2)
    comptime COLS = Self(3)
    comptime LD = Self(4)
    comptime BATCH_COUNT = Self(5)
    """Number of matmul operations in the batch (int32_t, default 1)."""
    comptime STRIDED_BATCH_OFFSET = Self(6)
    """Stride (in elements) to the next matrix of a strided batch (int64_t)."""
    comptime PLANE_OFFSET = Self(7)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value

    def write_to(self, mut writer: Some[Writer]):
        writer.write("LayoutAttribute(", self._value, ")")

    def __int__(self) -> Int:
        return Int(self._value)


def cublasLtMatrixLayoutSetAttribute(
    mat_layout: cublasLtMatrixLayout_t,
    attr: LayoutAttribute,
    buf: OpaquePointer[ImmAnyOrigin],
    size_in_bytes: Int,
) raises -> Result:
    """Set a matrix layout descriptor attribute."""
    return _get_cublaslt_function[
        "cublasLtMatrixLayoutSetAttribute",
        def(
            cublasLtMatrixLayout_t,
            LayoutAttribute,
            OpaquePointer[ImmAnyOrigin],
            Int,
        ) thin -> Result,
    ]()(mat_layout, attr, buf, size_in_bytes)


def cublasGemmStridedBatchedEx(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: Int64,
    n: Int64,
    k: Int64,
    alpha: OpaquePointer[ImmAnyOrigin],
    _a: OpaquePointer[ImmAnyOrigin],
    _atype: DataType,
    lda: Int64,
    stride_a: Int64,
    _b: OpaquePointer[ImmAnyOrigin],
    _btype: DataType,
    ldb: Int64,
    stride_b: Int64,
    beta: OpaquePointer[ImmAnyOrigin],
    _c: OpaquePointer[MutAnyOrigin],
    _ctype: DataType,
    ldc: Int64,
    stride_c: Int64,
    batch_count: Int64,
    compute_type: ComputeType,
    algo: Algorithm,
) raises -> Result:
    """Strided-batched GEMM with 64-bit dimensions (`_64` cuBLAS entry point).
    """
    return _get_cublas_function[
        "cublasGemmStridedBatchedEx_64",
        def(
            type_of(handle),
            cublasOperation_t,
            cublasOperation_t,
            Int64,
            Int64,
            Int64,
            type_of(alpha),
            type_of(_a),
            DataType,
            Int64,
            Int64,
            type_of(_b),
            DataType,
            Int64,
            Int64,
            type_of(beta),
            type_of(_c),
            DataType,
            Int64,
            Int64,
            Int64,
            ComputeType,
            Algorithm,
        ) thin -> Result,
    ]()(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        _a,
        _atype,
        lda,
        stride_a,
        _b,
        _btype,
        ldb,
        stride_b,
        beta,
        _c,
        _ctype,
        ldc,
        stride_c,
        batch_count,
        compute_type,
        algo,
    )


@always_inline
def _convert_to_cublas_transpose(transpose: Bool) -> cublasOperation_t:
    """True -> CUBLAS_OP_T, False -> CUBLAS_OP_N."""
    return (
        cublasOperation_t.CUBLAS_OP_T if transpose else cublasOperation_t.CUBLAS_OP_N
    )
