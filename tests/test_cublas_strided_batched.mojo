# ===----------------------------------------------------------------------=== #
# GPU numerical check of the two strided-batched GEMM entry points that MAX
# 26.8 stopped exporting and llmm/cublas_ext.mojo re-binds by hand:
#   * cublasGemmStridedBatchedEx_64 (Int64 args)  -- legacy attention path
#   * cublasLtMatrixLayoutSetAttribute BATCH_COUNT / STRIDED_BATCH_OFFSET
#     via matmul._matmul_cublaslt(batch_count > 1) -- (the USE_LT_ATTN attention branch was deleted; kept as a binding check)
# Row-major C[b] = A[b] . B[b] for 3 batches with non-trivial per-batch
# strides (padding between batches), against a float64 host reference. A wrong
# enum value, argument order or width gives wrong numbers or a cuBLAS error.
# ===----------------------------------------------------------------------=== #

from std.testing import assert_true, TestSuite
from max.gpu.host import DeviceContext

from _cublas.cublas import (
    ComputeType,
    Algorithm,
    check_cublas_error,
    cublasOperation_t,
)
from _cublas.dtype import DataType
from linalg.matmul.vendor.blas import _get_global_handle

from llmm.cublas_ext import cublasGemmStridedBatchedEx
from llmm.matmul import _matmul_cublaslt
from llmm.memory import MutKernelPtr, ImmutKernelPtr
from llmm.vendor import has_nvidia_gpu_accelerator
from _gpu_test_common import shared_gpu_ctx

comptime DT = DType.float32
comptime BH = 3
comptime M = 5
comptime N = 7
comptime K = 4
comptime A_STRIDE = M * K + 3
comptime B_STRIDE = K * N + 5
comptime C_STRIDE = M * N + 2


def _host_ref(
    a: List[Float32], b: List[Float32], bi: Int, r: Int, c: Int
) -> Float64:
    var acc = Float64(0)
    for k in range(K):
        acc += Float64(a[bi * A_STRIDE + r * K + k]) * Float64(
            b[bi * B_STRIDE + k * N + c]
        )
    return acc


def _check(ctx: DeviceContext, mode: Int) raises:
    var a = List[Float32](length=BH * A_STRIDE, fill=0)
    var b = List[Float32](length=BH * B_STRIDE, fill=0)
    for i in range(len(a)):
        a[i] = Float32((i * 37 + 3) % 23 - 11) * 0.125
    for i in range(len(b)):
        b[i] = Float32((i * 29 + 5) % 19 - 9) * 0.0625
    var da = ctx.enqueue_create_buffer[DT](len(a))
    var db = ctx.enqueue_create_buffer[DT](len(b))
    var dc = ctx.enqueue_create_buffer[DT](BH * C_STRIDE)
    var hc = ctx.enqueue_create_host_buffer[DT](BH * C_STRIDE)
    ctx.enqueue_copy(da, a.unsafe_ptr())
    ctx.enqueue_copy(db, b.unsafe_ptr())
    ctx.enqueue_memset(dc, Scalar[DT](-7.0))
    ctx.synchronize()

    # Row-major C = A.B  <=>  col-major C^T = B^T.A^T: swap operands, m=N, n=M.
    if mode == 0:
        var handle = _get_global_handle[DT](ctx)
        var alpha = Float32(1.0)
        var beta = Float32(0.0)
        check_cublas_error(
            cublasGemmStridedBatchedEx(
                handle._get_cublas(),
                cublasOperation_t.CUBLAS_OP_N,
                cublasOperation_t.CUBLAS_OP_N,
                Int64(N),
                Int64(M),
                Int64(K),
                Pointer(to=alpha)
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .as_unsafe_any_origin(),
                db.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .as_unsafe_any_origin(),
                DataType.R_32F,
                Int64(N),
                Int64(B_STRIDE),
                da.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .as_unsafe_any_origin(),
                DataType.R_32F,
                Int64(K),
                Int64(A_STRIDE),
                Pointer(to=beta)
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .as_unsafe_any_origin(),
                dc.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .as_unsafe_any_origin(),
                DataType.R_32F,
                Int64(N),
                Int64(C_STRIDE),
                Int64(BH),
                ComputeType.COMPUTE_32F,
                Algorithm.DEFAULT,
            )
        )
    else:
        _matmul_cublaslt[DT, False, False](
            rebind[MutKernelPtr[DT]](dc.unsafe_ptr().as_unsafe_any_origin()),
            rebind[ImmutKernelPtr[DT]](db.unsafe_ptr().as_unsafe_any_origin()),
            rebind[ImmutKernelPtr[DT]](da.unsafe_ptr().as_unsafe_any_origin()),
            rebind[ImmutKernelPtr[DT]](db.unsafe_ptr().as_unsafe_any_origin()),
            rebind[MutKernelPtr[DT]](dc.unsafe_ptr().as_unsafe_any_origin()),
            N,
            M,
            K,
            Int32(1),
            False,
            ctx,
            BH,
            B_STRIDE,
            A_STRIDE,
            C_STRIDE,
        )
    ctx.synchronize()
    ctx.enqueue_copy(hc, dc)
    ctx.synchronize()

    var nonzero = 0
    for bi in range(BH):
        for r in range(M):
            for c in range(N):
                var want = _host_ref(a, b, bi, r, c)
                var got = Float64(
                    hc.unsafe_ptr()[unsafe_offset=bi * C_STRIDE + r * N + c]
                )
                var d = got - want
                if d < 0:
                    d = -d
                assert_true(d < 1e-4, "batched GEMM wrong at element")
                if want > 1e-3 or want < -1e-3:
                    nonzero += 1
    assert_true(nonzero > BH * M * N // 2, "reference trivially zero")


def test_cublas_gemm_strided_batched_ex_64() raises:
    _check(shared_gpu_ctx(), 0)


def test_cublaslt_strided_batch_layout() raises:
    _check(shared_gpu_ctx(), 1)


def main() raises:
    # Both tests call cuBLAS/cuBLASLt bindings: NVIDIA only. Comptime-gate
    # discovery so Metal and CPU-only hosts report a skipped file.
    comptime if has_nvidia_gpu_accelerator():
        TestSuite.discover_tests[__functions_in_module()]().run()
    else:
        print(
            "SKIP tests/test_cublas_strided_batched.mojo: cuBLAS is NVIDIA-only"
        )
