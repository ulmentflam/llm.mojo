# ===----------------------------------------------------------------------=== #
# Numerics of the attention batched GEMM primitive (llmm/attention.mojo
# `_attn_gemm_batched`, the cuBLAS strided-batched / Metal / hal route) and its
# four attention shapes, against an independent float64 host reference built
# from the (bf16-rounded) inputs:
#   QK^T   scoreout  C[T,T]   = Q[T,hd] . K[T,hd]^T     (tb)
#   P.V    headout   C[T,hd]  = P[T,T]  . V[T,hd]
#   dK/dV  transA    C[T,hd]  = dS[T,T]^T . Q[T,hd]     (ta)
# plus padded strides and a T that is not a multiple of any tile.
#
# `_attn_gemm_batched_metal` has no transpose_a form (the Metal dK/dV fork uses
# _launch_headout4_transA instead), so it raises on transpose_a=True instead of
# silently returning the non-transposed product. It is directly callable on a CPU
# context, and the CPU test below pins that rejection.
#
# Routes. A default-flags Metal build (LEGACY_METAL_GEMM) never sends transpose_a
# through `_attn_gemm_batched`: attention_bwd_gemm calls `_launch_headout4_transA`
# for dK/dV. So on that route the transposed-A cases below run that kernel
# (`_check` swaps it in; it takes dense [BH,T,T] x [BH,T,64] planes, so those cases
# use no inter-batch padding). Under -D LLMM_HAL_ATTN_GEMM=1, and on NVIDIA, they
# run the real `_attn_gemm_batched` route. The explicit `_attn_gemm_batched_hal`
# cases are unaffected by the route.
#
# Gating: every case that launches a GPU kernel is comptime-gated on HAS_TEST_GPU
# and prints `SKIP <file>::<test>` on a host with no NVIDIA/Apple accelerator
# (test_log.py reports those as skipped); the CPU-context rejection test always
# runs, and that file still builds there.
# ===----------------------------------------------------------------------=== #

from std.math import nan
from std.sys import is_defined
from std.testing import assert_true, assert_equal, TestSuite
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import (
    LEGACY_METAL_GEMM,
    _launch_headout4_transA,
    _attn_gemm_batched,
    _attn_gemm_batched_hal,
    _attn_gemm_batched_metal,
    _attention_bmm_scoreout,
    _attention_bmm_headout,
)
from llmm.memory import MutKernelPtr, ImmutKernelPtr
from llmm.vendor import CPU_CTX_TARGET, HAS_CUBLAS, USE_TF32
from _gpu_test_common import HAS_TEST_GPU, shared_gpu_ctx


comptime GUARD = 16384  # NaN guard elements around every device buffer


def _val(i: Int, seed: Int) -> Float32:
    return Float32((i * 37 + seed * 11 + 3) % 29 - 14) * 0.0625


def _fine(i: Int, seed: Int) -> Float32:
    # Full-mantissa values (not exactly representable in TF32's 10 bits), so a
    # TF32 product differs from a strict fp32 one by ~1e-4 relative.
    return Float32((i * 7919 + seed * 104729) % 1999 - 999) * 0.0010173 + 0.3217


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _check[
    dt: DType,
    use_metal_fn: Bool = False,
    use_hal: Bool = False,
    stages: Int = 3,
    fine: Bool = False,
](
    ctx: DeviceContext,
    M: Int,
    N: Int,
    K: Int,
    ta: Bool,
    tb: Bool,
    BH: Int,
    pad: Int,
    rel_tol: Float64,
) raises:
    # Logical C[M,N] = op_a(A)[M,K] . op_b(B)[K,N]; A is stored [K,M] when ta,
    # B is stored [N,K] when tb. Per-batch strides carry `pad` extra elements.
    var a_stride = M * K + pad
    var b_stride = K * N + pad
    var c_stride = M * N + pad
    # Every device buffer is a NaN-filled allocation with GUARD elements on
    # both sides, and the per-batch padding is NaN too. A masked-out operand
    # element that is read anyway multiplies NaN into the sum (0 * NaN), so a
    # missing K/M/N mask fails instead of being hidden by finite garbage. C is
    # NOT pre-zeroed: an element the kernel never writes stays NaN and fails.
    var qnan = nan[dt]()
    var na = BH * a_stride
    var nb = BH * b_stride
    var nc = BH * c_stride
    var ha = List[Scalar[dt]](length=na + 2 * GUARD, fill=qnan)
    var hb = List[Scalar[dt]](length=nb + 2 * GUARD, fill=qnan)
    for bi in range(BH):
        for i in range(M * K):
            var j = bi * a_stride + i
            ha[GUARD + j] = (
                _fine(j, 1).cast[dt]() if fine else _val(j, 1).cast[dt]()
            )
        for i in range(K * N):
            var j = bi * b_stride + i
            hb[GUARD + j] = (
                _fine(j, 2).cast[dt]() if fine else _val(j, 2).cast[dt]()
            )
    var da = ctx.enqueue_create_buffer[dt](len(ha))
    var db = ctx.enqueue_create_buffer[dt](len(hb))
    var dc = ctx.enqueue_create_buffer[dt](nc + 2 * GUARD)
    var hc = ctx.enqueue_create_host_buffer[dt](nc + 2 * GUARD)
    var hc_in = List[Scalar[dt]](length=nc + 2 * GUARD, fill=qnan)
    ctx.enqueue_copy(da, ha.unsafe_ptr())
    ctx.enqueue_copy(db, hb.unsafe_ptr())
    ctx.enqueue_copy(dc, hc_in.unsafe_ptr())
    ctx.synchronize()
    var pa = _ik(da) + GUARD
    var pb = _ik(db) + GUARD
    var pc = _mk(dc) + GUARD

    comptime if use_hal:
        _attn_gemm_batched_hal[dt, stages](
            pa,
            pb,
            pc,
            M,
            N,
            K,
            a_stride,
            b_stride,
            c_stride,
            tb,
            BH,
            ctx,
            ta,
        )
    elif use_metal_fn:
        _attn_gemm_batched_metal[dt](
            pa,
            pb,
            pc,
            M,
            N,
            K,
            a_stride,
            b_stride,
            c_stride,
            tb,
            BH,
            ctx,
            ta,
        )
    else:
        var routed = False
        comptime if LEGACY_TA_KERNEL:
            if ta:
                # The real default Metal dK/dV route (see the module comment).
                assert_true(
                    not tb and pad == 0 and M == K,
                    "transA kernel: dense [BH,T,T]^T . [BH,T,HD] only",
                )
                _launch_headout4_transA[dt](pa, pb, pc, BH, M, N, ctx)
                routed = True
        if not routed:
            _attn_gemm_batched[dt, dt, dt](
                pa,
                pb,
                pc,
                M,
                N,
                K,
                a_stride,
                b_stride,
                c_stride,
                tb,
                BH,
                ctx,
                ta,
            )
    ctx.synchronize()
    ctx.enqueue_copy(hc, dc)
    ctx.synchronize()

    var max_ref = Float64(0)
    var max_err = Float64(0)
    var nan_out = 0
    for bi in range(BH):
        for r in range(M):
            for c in range(N):
                var want = Float64(0)
                for k in range(K):
                    var ai = (
                        GUARD + bi * a_stride + (k * M + r if ta else r * K + k)
                    )
                    var bi_ = (
                        GUARD + bi * b_stride + (c * K + k if tb else k * N + c)
                    )
                    want += Float64(ha[ai].cast[DType.float32]()) * Float64(
                        hb[bi_].cast[DType.float32]()
                    )
                var got = Float64(
                    hc.unsafe_ptr()[
                        unsafe_offset=GUARD + bi * c_stride + r * N + c
                    ].cast[DType.float32]()
                )
                if got != got:
                    nan_out += 1
                var d = got - want
                if d < 0:
                    d = -d
                if d > max_err:
                    max_err = d
                var aw = want if want >= 0 else -want
                if aw > max_ref:
                    max_ref = aw
    assert_true(max_ref > 0.5, "reference trivially small")
    assert_true(nan_out == 0, "GEMM output has NaN (unwritten or NaN read)")
    assert_true(
        max_err <= rel_tol * max_ref,
        "batched GEMM mismatch (ta/tb/shape in the test name)",
    )
    # Inter-batch padding and both guard bands of C must stay untouched (NaN),
    # including the guard after the last batch.
    var cp = hc.unsafe_ptr()
    for i in range(GUARD):
        assert_true(
            cp[unsafe_offset=i] != cp[unsafe_offset=i],
            "GEMM wrote before C",
        )
        assert_true(
            cp[unsafe_offset=GUARD + nc + i]
            != cp[unsafe_offset=GUARD + nc + i],
            "GEMM wrote after the last batch of C",
        )
    for bi in range(BH):
        for p in range(pad):
            var v = cp[unsafe_offset=GUARD + bi * c_stride + M * N + p]
            assert_true(v != v, "GEMM wrote into the inter-batch padding")


# --- GPU: the attention shapes (hd=64; T deliberately not a tile multiple) --

comptime T_ODD = 37
comptime HD = 64
comptime TOL_F32 = 5e-3  # TF32 inputs (10-bit mantissa) on tensor cores
comptime TOL_BF16 = 1.5e-2  # bf16 output rounding (8-bit mantissa)
# True where _attn_gemm_batched rejects transpose_a (default Metal): the dK/dV
# cases then run _launch_headout4_transA, which needs dense (unpadded) batches.
# -D LLMM_TEST_TA_KERNEL=1 forces that route on any GPU (the kernel is portable),
# which is how it is exercised without a Mac.
comptime LEGACY_TA_KERNEL = LEGACY_METAL_GEMM or is_defined[
    "LLMM_TEST_TA_KERNEL"
]()
# The legacy transA kernel accumulates in the operand dtype, so bf16 carries
# bf16 rounding through the whole K sum (measured 2.3% of max|C| at K=128, vs
# 0.35% for the fp32-accumulating routes): hence the looser bf16 bound there.
comptime TOL_BF16_TA = 4e-2 if LEGACY_TA_KERNEL else TOL_BF16
comptime TA_PAD = 0 if LEGACY_TA_KERNEL else 5


def _gpu_body_gpu_scoreout_f32[on: Bool]() raises:
    # QK^T: M=N=T, K=hd, tb
    _check[DType.float32](
        shared_gpu_ctx(), T_ODD, T_ODD, HD, False, True, 3, 5, TOL_F32
    )


def test_gpu_scoreout_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_scoreout_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_scoreout_f32: needs"
            " an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_scoreout_bf16[on: Bool]() raises:
    _check[DType.bfloat16](
        shared_gpu_ctx(), T_ODD, T_ODD, HD, False, True, 3, 5, TOL_BF16
    )


def test_gpu_scoreout_bf16() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_scoreout_bf16[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_scoreout_bf16: needs"
            " an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_headout_f32[on: Bool]() raises:
    # P.V / dS.K: M=T, N=hd, K=T
    _check[DType.float32](
        shared_gpu_ctx(), T_ODD, HD, T_ODD, False, False, 3, 5, TOL_F32
    )


def test_gpu_headout_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_headout_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_headout_f32: needs"
            " an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_headout_bf16[on: Bool]() raises:
    _check[DType.bfloat16](
        shared_gpu_ctx(), T_ODD, HD, T_ODD, False, False, 3, 5, TOL_BF16
    )


def test_gpu_headout_bf16() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_headout_bf16[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_headout_bf16: needs"
            " an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_kvgrad_transa_f32[on: Bool]() raises:
    # dK = dS^T . Q, dV = P^T . dO: M=T, N=hd, K=T, ta
    _check[DType.float32](
        shared_gpu_ctx(), T_ODD, HD, T_ODD, True, False, 3, TA_PAD, TOL_F32
    )


def test_gpu_kvgrad_transa_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_kvgrad_transa_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_kvgrad_transa_f32:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_kvgrad_transa_bf16[on: Bool]() raises:
    _check[DType.bfloat16](
        shared_gpu_ctx(), T_ODD, HD, T_ODD, True, False, 3, TA_PAD, TOL_BF16_TA
    )


def test_gpu_kvgrad_transa_bf16() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_kvgrad_transa_bf16[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_kvgrad_transa_bf16:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_aligned_t128_all_f32[on: Bool]() raises:
    var c = shared_gpu_ctx()
    _check[DType.float32](c, 128, 128, HD, False, True, 2, 0, TOL_F32)
    _check[DType.float32](c, 128, HD, 128, False, False, 2, 0, TOL_F32)
    _check[DType.float32](c, 128, HD, 128, True, False, 2, 0, TOL_F32)


def test_gpu_aligned_t128_all_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_aligned_t128_all_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_aligned_t128_all_f32:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_aligned_t128_all_bf16[on: Bool]() raises:
    var c = shared_gpu_ctx()
    _check[DType.bfloat16](c, 128, 128, HD, False, True, 2, 0, TOL_BF16)
    _check[DType.bfloat16](c, 128, HD, 128, False, False, 2, 0, TOL_BF16)
    _check[DType.bfloat16](c, 128, HD, 128, True, False, 2, 0, TOL_BF16_TA)


def test_gpu_aligned_t128_all_bf16() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_aligned_t128_all_bf16[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_aligned_t128_all_bf16:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_gpu_wrappers_match_primitive_f32[on: Bool]() raises:
    # The three `_attention_bmm_*` wrappers (the call sites in attention_fwd /
    # attention_bwd_gemm) must equal the primitive at the same shapes.
    var ctx = shared_gpu_ctx()
    comptime dt = DType.float32
    comptime BH = 2
    comptime T = 48
    var hq = List[Scalar[dt]](length=BH * T * HD, fill=0)
    var hk = List[Scalar[dt]](length=BH * T * HD, fill=0)
    for i in range(len(hq)):
        hq[i] = _val(i, 3)
        hk[i] = _val(i, 4)
    var dq = ctx.enqueue_create_buffer[dt](len(hq))
    var dk = ctx.enqueue_create_buffer[dt](len(hk))
    var ds = ctx.enqueue_create_buffer[dt](BH * T * T)
    var dsr = ctx.enqueue_create_buffer[dt](BH * T * T)
    var ho = ctx.enqueue_create_buffer[dt](BH * T * HD)
    var hor = ctx.enqueue_create_buffer[dt](BH * T * HD)
    var hs = ctx.enqueue_create_host_buffer[dt](BH * T * T)
    var hsr = ctx.enqueue_create_host_buffer[dt](BH * T * T)
    var hh = ctx.enqueue_create_host_buffer[dt](BH * T * HD)
    var hhr = ctx.enqueue_create_host_buffer[dt](BH * T * HD)
    ctx.enqueue_copy(dq, hq.unsafe_ptr())
    ctx.enqueue_copy(dk, hk.unsafe_ptr())
    ctx.synchronize()
    _attention_bmm_scoreout[dt, dt, "gpu"](
        _ik(dq),
        _ik(dk),
        _mk(ds),
        BH,
        T,
        HD,
        ctx,
    )
    _attn_gemm_batched[dt, dt, dt](
        _ik(dq),
        _ik(dk),
        _mk(dsr),
        T,
        T,
        HD,
        T * HD,
        T * HD,
        T * T,
        True,
        BH,
        ctx,
    )
    _attention_bmm_headout[dt, "gpu"](
        _ik(ds),
        _ik(dk),
        _mk(ho),
        BH,
        T,
        HD,
        ctx,
    )
    _attn_gemm_batched[dt, dt, dt](
        _ik(ds),
        _ik(dk),
        _mk(hor),
        T,
        HD,
        T,
        T * T,
        T * HD,
        T * HD,
        False,
        BH,
        ctx,
    )
    ctx.enqueue_copy(hs, ds)
    ctx.enqueue_copy(hsr, dsr)
    ctx.enqueue_copy(hh, ho)
    ctx.enqueue_copy(hhr, hor)
    ctx.synchronize()
    for i in range(BH * T * T):
        assert_true(
            hs.unsafe_ptr()[unsafe_offset=i]
            == hsr.unsafe_ptr()[unsafe_offset=i],
            "scoreout != primitive",
        )
    for i in range(BH * T * HD):
        assert_true(
            hh.unsafe_ptr()[unsafe_offset=i]
            == hhr.unsafe_ptr()[unsafe_offset=i],
            "headout != primitive",
        )


# --- `_attn_gemm_batched_metal` (the Metal per-head linalg.matmul) ---------
# Its numerics run through linalg.matmul on the GPU context here (a CPU-context
# linalg.matmul call hangs on this toolchain, so that is not usable).


def test_gpu_wrappers_match_primitive_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_wrappers_match_primitive_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_gpu_wrappers_match_primitive_f32:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_metal_fn_ta_false_f32[on: Bool]() raises:
    var ctx = shared_gpu_ctx()
    _check[DType.float32, True](
        ctx, T_ODD, HD, T_ODD, False, False, 2, 3, TOL_F32
    )
    _check[DType.float32, True](
        ctx, T_ODD, T_ODD, HD, False, True, 2, 3, TOL_F32
    )


def test_metal_fn_ta_false_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_metal_fn_ta_false_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_metal_fn_ta_false_f32:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_hal_k_tails[on: Bool]() raises:
    # ragged K (not a multiple of any BK): bf16 transpose_b (K2), plain, and
    # transpose_a with m a tile multiple (the cp.async TN fast path with a K tail)
    var c = shared_gpu_ctx()
    comptime for st in range(1, 4):
        _check[DType.bfloat16, False, True, st](
            c, T_ODD, T_ODD, 100, False, True, 2, 3, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 128, 64, 100, True, False, 2, 3, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 64, 64, 100, False, False, 2, 3, TOL_BF16
        )
        _check[DType.float32, False, True, st](
            c, 128, 64, 100, True, False, 2, 3, TOL_F32
        )


def test_hal_k_tails() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_hal_k_tails[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_hal_k_tails: needs an"
            " NVIDIA or Apple GPU"
        )


def _gpu_body_hal_all_shapes_f32[on: Bool]() raises:
    var c = shared_gpu_ctx()
    # ragged (T=37), padded strides, then aligned T=128; all transpose combos
    comptime for st in range(1, 4):
        _check[DType.float32, False, True, st](
            c, T_ODD, T_ODD, HD, False, True, 3, 5, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, T_ODD, HD, T_ODD, False, False, 3, 5, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, T_ODD, HD, T_ODD, True, False, 3, 5, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, 128, 128, HD, False, True, 2, 0, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, 128, HD, 128, False, False, 2, 0, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, 128, HD, 128, True, False, 2, 0, TOL_F32
        )
        _check[DType.float32, False, True, st](
            c, 128, 96, 64, True, True, 2, 0, TOL_F32
        )


def test_hal_all_shapes_f32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_hal_all_shapes_f32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_hal_all_shapes_f32:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_hal_all_shapes_bf16[on: Bool]() raises:
    var c = shared_gpu_ctx()
    comptime for st in range(1, 4):
        _check[DType.bfloat16, False, True, st](
            c, T_ODD, T_ODD, HD, False, True, 3, 5, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, T_ODD, HD, T_ODD, False, False, 3, 5, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, T_ODD, HD, T_ODD, True, False, 3, 5, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 128, 128, HD, False, True, 2, 0, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 128, HD, 128, False, False, 2, 0, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 128, HD, 128, True, False, 2, 0, TOL_BF16
        )
        _check[DType.bfloat16, False, True, st](
            c, 256, 128, 192, True, True, 2, 0, TOL_BF16
        )


def test_hal_all_shapes_bf16() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_hal_all_shapes_bf16[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_hal_all_shapes_bf16:"
            " needs an NVIDIA or Apple GPU"
        )


def _gpu_body_notf32_default_route_is_strict_fp32[on: Bool]() raises:
    # LLMM_NO_TF32 means strict IEEE fp32 on NVIDIA. The default route
    # (_attn_gemm_batched, with or without -D LLMM_HAL_ATTN_GEMM=1) must honour
    # it: hal.gemm's fp32 is always TF32 (~1e-4 relative error on these inputs),
    # so a 1e-5 bound only passes when fp32 went to cuBLAS COMPUTE_32F. Odd T
    # only: for 16-aligned shapes cuBLAS itself may pick a TF32 kernel under
    # COMPUTE_32F (the global handle enables TF32 math; measured 2.4e-4 at
    # 128x64x128 with no hal involved), which is outside this fix.
    comptime if HAS_CUBLAS and not USE_TF32:
        var c = shared_gpu_ctx()
        _check[DType.float32, False, False, 3, True](
            c, T_ODD, T_ODD, HD, False, True, 3, 5, 1e-5
        )
        _check[DType.float32, False, False, 3, True](
            c, T_ODD, HD, T_ODD, False, False, 3, 5, 1e-5
        )
        _check[DType.float32, False, False, 3, True](
            c, T_ODD, HD, T_ODD, True, False, 3, 5, 1e-5
        )


def test_notf32_default_route_is_strict_fp32() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_notf32_default_route_is_strict_fp32[True]()
    else:
        print(
            "SKIP tests/test_attention_gemm.mojo::test_notf32_default_route_is_strict_fp32:"
            " needs an NVIDIA or Apple GPU"
        )


def test_cpu_metal_fn_rejects_transpose_a() raises:
    # Latent bug (fixed): the function ignored transpose_a and returned the
    # non-transposed product. It must refuse, on a CPU context, before touching
    # any device (so this is reachable without a GPU).
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var buf = ctx.enqueue_create_buffer[DType.float32](64)
    var raised = False
    try:
        _attn_gemm_batched_metal[DType.float32](
            _ik(buf),
            _ik(buf),
            _mk(buf),
            4,
            4,
            4,
            16,
            16,
            16,
            False,
            1,
            ctx,
            True,
        )
    except e:
        raised = True
    assert_true(raised, "transpose_a=True must be rejected, not ignored")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
