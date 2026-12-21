# ===----------------------------------------------------------------------=== #
# hal flash attention (llmm/attention.mojo `_launch_flash_fwd_hal`) against an
# independent float64 host reference built from the (dtype-rounded) inputs:
# causal softmax(scale * Q.K^T) . V and its log-sum-exp, for ragged T that is
# not a multiple of the query/KV tile, several heads, bf16 and fp32 (TF32 on the
# tensor cores). The mask is exercised off the diagonal by T > BR and T > BC.
# ===----------------------------------------------------------------------=== #

from std.math import exp, log, sqrt
from std.testing import assert_true, TestSuite
from max.gpu.host import DeviceContext, DeviceBuffer

from llmm.attention import (
    _launch_flash_fwd_hal,
    _launch_flash_bwd_hal,
    _hal_flash_fwd_br,
    _hal_flash_fwd_bc,
    _hal_flash_bwd_br,
)
from llmm.memory import MutKernelPtr, ImmutKernelPtr
from _gpu_test_common import shared_gpu_ctx


def _val(i: Int, seed: Int) -> Float32:
    return Float32((i * 37 + seed * 11 + (i // 7) * 5 + 3) % 29 - 14) * 0.09375


def _mk[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return rebind[MutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _ik[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return rebind[ImmutKernelPtr[dt]](b.unsafe_ptr().as_unsafe_any_origin())


def _f64[dt: DType](v: Scalar[dt]) -> Float64:
    return Float64(v.cast[DType.float32]())


def _check_fwd[
    dt: DType, BR: Int, BC: Int
](ctx: DeviceContext, BH: Int, T: Int, rel_tol: Float64) raises:
    comptime HD = 64
    var n = BH * T * HD
    var hq = List[Scalar[dt]](length=n, fill=0)
    var hk = List[Scalar[dt]](length=n, fill=0)
    var hv = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        hq[i] = _val(i, 1).cast[dt]()
        hk[i] = _val(i, 2).cast[dt]()
        hv[i] = _val(i, 3).cast[dt]()
    var dq = ctx.enqueue_create_buffer[dt](n)
    var dk = ctx.enqueue_create_buffer[dt](n)
    var dv = ctx.enqueue_create_buffer[dt](n)
    var do_ = ctx.enqueue_create_buffer[dt](n)
    var dl = ctx.enqueue_create_buffer[DType.float32](BH * T)
    var dhm = ctx.enqueue_create_buffer[DType.float32](2)
    var hhm = ctx.enqueue_create_host_buffer[DType.float32](2)
    var ho = ctx.enqueue_create_host_buffer[dt](n)
    var hl = ctx.enqueue_create_host_buffer[DType.float32](BH * T)
    ctx.enqueue_copy(dq, hq.unsafe_ptr())
    ctx.enqueue_copy(dk, hk.unsafe_ptr())
    ctx.enqueue_copy(dv, hv.unsafe_ptr())
    ctx.enqueue_memset(do_, Scalar[dt](0))
    ctx.enqueue_memset(dl, Float32(0))
    ctx.enqueue_memset(dhm, Float32(0))
    ctx.synchronize()
    var scale = Float32(1.0) / sqrt(Float32(HD))
    _launch_flash_fwd_hal[dt, BR, BC, HD](
        _mk(do_),
        _ik(dq),
        _ik(dk),
        _ik(dv),
        _mk(dl),
        BH,
        T,
        scale,
        ctx,
        head_max=Optional[MutKernelPtr[DType.float32]](
            rebind[MutKernelPtr[DType.float32]](
                dhm.unsafe_ptr().as_unsafe_any_origin()
            )
        ),
        num_heads=2,
    )
    ctx.synchronize()
    ctx.enqueue_copy(ho, do_)
    ctx.enqueue_copy(hl, dl)
    ctx.enqueue_copy(hhm, dhm)
    ctx.synchronize()

    var max_ref = Float64(0)
    var max_err = Float64(0)
    var max_lse_err = Float64(0)
    var want_hm = List[Float64](length=2, fill=0)
    var s = List[Float64](length=T, fill=0)
    for bh in range(BH):
        var off = bh * T * HD
        for i in range(T):
            var mx = Float64(-1.0e30)
            for j in range(i + 1):
                var acc = Float64(0)
                for d in range(HD):
                    acc += _f64(hq[off + i * HD + d]) * _f64(
                        hk[off + j * HD + d]
                    )
                s[j] = acc * Float64(scale)
                if s[j] > mx:
                    mx = s[j]
            var l = Float64(0)
            for j in range(i + 1):
                s[j] = exp(s[j] - mx)
                l += s[j]
            for d in range(HD):
                var acc = Float64(0)
                for j in range(i + 1):
                    acc += s[j] * _f64(hv[off + j * HD + d])
                var want = acc / l
                var got = _f64(ho.unsafe_ptr()[unsafe_offset=off + i * HD + d])
                var e = got - want
                if e < 0:
                    e = -e
                if e > max_err:
                    max_err = e
                var aw = want if want >= 0 else -want
                if aw > max_ref:
                    max_ref = aw
            var lse = mx + log(l)
            if mx > want_hm[bh % 2]:
                want_hm[bh % 2] = mx
            var el = Float64(hl.unsafe_ptr()[unsafe_offset=bh * T + i]) - lse
            if el < 0:
                el = -el
            if el > max_lse_err:
                max_lse_err = el
    assert_true(max_ref > 0.05, "reference trivially small")
    assert_true(max_err <= rel_tol * max_ref, "flash fwd O mismatch")
    assert_true(max_lse_err <= 2e-2, "flash fwd lse mismatch")
    for h in range(2):
        var got_hm = Float64(hhm.unsafe_ptr()[unsafe_offset=h])
        assert_true(want_hm[h] > 0.1, "head max reference trivial")
        assert_true(
            abs(got_hm - want_hm[h]) <= 1e-2 * want_hm[h],
            "flash fwd head_max mismatch",
        )


comptime TOL_F32 = 6e-3  # TF32 inputs, fp32 output
comptime TOL_BF16 = 2.5e-2  # bf16 P and bf16 output rounding


def test_fwd_bf16_ragged() raises:
    _check_fwd[
        DType.bfloat16,
        _hal_flash_fwd_br[DType.bfloat16](),
        _hal_flash_fwd_bc[DType.bfloat16](),
    ](shared_gpu_ctx(), 3, 197, TOL_BF16)


def test_fwd_bf16_small_t() raises:
    _check_fwd[
        DType.bfloat16,
        _hal_flash_fwd_br[DType.bfloat16](),
        _hal_flash_fwd_bc[DType.bfloat16](),
    ](shared_gpu_ctx(), 2, 37, TOL_BF16)


def test_fwd_bf16_tile_multiple() raises:
    _check_fwd[
        DType.bfloat16,
        _hal_flash_fwd_br[DType.bfloat16](),
        _hal_flash_fwd_bc[DType.bfloat16](),
    ](shared_gpu_ctx(), 2, 128, TOL_BF16)


def test_fwd_bf16_alt_tile() raises:
    _check_fwd[DType.bfloat16, 64, 32](shared_gpu_ctx(), 3, 197, TOL_BF16)


def test_fwd_f32_ragged() raises:
    _check_fwd[
        DType.float32,
        _hal_flash_fwd_br[DType.float32](),
        _hal_flash_fwd_bc[DType.float32](),
    ](shared_gpu_ctx(), 3, 197, TOL_F32)


def test_fwd_f32_small_t() raises:
    _check_fwd[
        DType.float32,
        _hal_flash_fwd_br[DType.float32](),
        _hal_flash_fwd_bc[DType.float32](),
    ](shared_gpu_ctx(), 2, 37, TOL_F32)


def _check_bwd[
    dt: DType, BR: Int, BC: Int
](ctx: DeviceContext, BH: Int, T: Int, rel_tol: Float64) raises:
    """dQ, dK, dV against float64 FA2 formulas. The reference takes O from its
    own float64 forward rounded to `dt` (what the kernel is handed), and lse
    from the same float64 forward rounded to fp32."""
    comptime HD = 64
    var n = BH * T * HD
    var hq = List[Scalar[dt]](length=n, fill=0)
    var hk = List[Scalar[dt]](length=n, fill=0)
    var hv = List[Scalar[dt]](length=n, fill=0)
    var hdo = List[Scalar[dt]](length=n, fill=0)
    var ho = List[Scalar[dt]](length=n, fill=0)
    var hlse = List[Float32](length=BH * T, fill=0)
    for i in range(n):
        hq[i] = _val(i, 1).cast[dt]()
        hk[i] = _val(i, 2).cast[dt]()
        hv[i] = _val(i, 3).cast[dt]()
        hdo[i] = _val(i, 4).cast[dt]()
    var scale = Float64(1.0) / sqrt(Float64(HD))
    # float64 forward (O, lse) and backward reference
    var gq = List[Float64](length=n, fill=0)
    var gk = List[Float64](length=n, fill=0)
    var gv = List[Float64](length=n, fill=0)
    var s = List[Float64](length=T, fill=0)
    for bh in range(BH):
        var off = bh * T * HD
        for i in range(T):
            var mx = Float64(-1.0e30)
            for j in range(i + 1):
                var acc = Float64(0)
                for d in range(HD):
                    acc += _f64(hq[off + i * HD + d]) * _f64(
                        hk[off + j * HD + d]
                    )
                s[j] = acc * scale
                if s[j] > mx:
                    mx = s[j]
            var l = Float64(0)
            for j in range(i + 1):
                l += exp(s[j] - mx)
            hlse[bh * T + i] = Float32(mx + log(l))
            for d in range(HD):
                var acc = Float64(0)
                for j in range(i + 1):
                    acc += exp(s[j] - mx) / l * _f64(hv[off + j * HD + d])
                ho[off + i * HD + d] = Float32(acc).cast[dt]()
    for bh in range(BH):
        var off = bh * T * HD
        for i in range(T):
            var lse = Float64(hlse[bh * T + i])
            var di = Float64(0)
            for d in range(HD):
                di += _f64(hdo[off + i * HD + d]) * _f64(ho[off + i * HD + d])
            for j in range(i + 1):
                var sij = Float64(0)
                var dp = Float64(0)
                for d in range(HD):
                    sij += _f64(hq[off + i * HD + d]) * _f64(
                        hk[off + j * HD + d]
                    )
                    dp += _f64(hdo[off + i * HD + d]) * _f64(
                        hv[off + j * HD + d]
                    )
                var p = exp(sij * scale - lse)
                var ds = p * (dp - di)
                for d in range(HD):
                    gv[off + j * HD + d] += p * _f64(hdo[off + i * HD + d])
                    gq[off + i * HD + d] += (
                        scale * ds * _f64(hk[off + j * HD + d])
                    )
                    gk[off + j * HD + d] += (
                        scale * ds * _f64(hq[off + i * HD + d])
                    )

    var dq = ctx.enqueue_create_buffer[dt](n)
    var dk = ctx.enqueue_create_buffer[dt](n)
    var dv = ctx.enqueue_create_buffer[dt](n)
    var dd = ctx.enqueue_create_buffer[dt](n)
    var do_ = ctx.enqueue_create_buffer[dt](n)
    var do2 = ctx.enqueue_create_buffer[dt](n)
    var dl = ctx.enqueue_create_buffer[DType.float32](BH * T)
    var gdq = ctx.enqueue_create_buffer[dt](n)
    var gdk = ctx.enqueue_create_buffer[dt](n)
    var gdv = ctx.enqueue_create_buffer[dt](n)
    var rq = ctx.enqueue_create_host_buffer[dt](n)
    var rk = ctx.enqueue_create_host_buffer[dt](n)
    var rv = ctx.enqueue_create_host_buffer[dt](n)
    ctx.enqueue_copy(dq, hq.unsafe_ptr())
    ctx.enqueue_copy(dk, hk.unsafe_ptr())
    ctx.enqueue_copy(dv, hv.unsafe_ptr())
    ctx.enqueue_copy(do_, hdo.unsafe_ptr())
    ctx.enqueue_copy(dd, ho.unsafe_ptr())
    ctx.enqueue_copy(dl, hlse.unsafe_ptr())
    ctx.enqueue_memset(gdq, Scalar[dt](0))
    ctx.enqueue_memset(gdk, Scalar[dt](0))
    ctx.enqueue_memset(gdv, Scalar[dt](0))
    ctx.synchronize()
    _launch_flash_bwd_hal[dt, BR, BC, HD](
        _mk(gdq),
        _mk(gdk),
        _mk(gdv),
        _ik(do_),
        _ik(dq),
        _ik(dk),
        _ik(dv),
        _ik(dd),
        _ik(dl),
        BH,
        T,
        Float32(scale),
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(rq, gdq)
    ctx.enqueue_copy(rk, gdk)
    ctx.enqueue_copy(rv, gdv)
    ctx.synchronize()
    var mq = Float64(0)
    var mk = Float64(0)
    var mv = Float64(0)
    var eq = Float64(0)
    var ek = Float64(0)
    var ev = Float64(0)
    for i in range(n):
        var a = _f64(rq.unsafe_ptr()[unsafe_offset=i])
        var b = _f64(rk.unsafe_ptr()[unsafe_offset=i])
        var c = _f64(rv.unsafe_ptr()[unsafe_offset=i])
        eq = max(eq, abs(a - gq[i]))
        ek = max(ek, abs(b - gk[i]))
        ev = max(ev, abs(c - gv[i]))
        mq = max(mq, abs(gq[i]))
        mk = max(mk, abs(gk[i]))
        mv = max(mv, abs(gv[i]))
    assert_true(mq > 0.05 and mk > 0.05 and mv > 0.05, "reference trivial")
    assert_true(eq <= rel_tol * mq, "flash bwd dQ mismatch")
    assert_true(ek <= rel_tol * mk, "flash bwd dK mismatch")
    assert_true(ev <= rel_tol * mv, "flash bwd dV mismatch")


def test_bwd_bf16_ragged() raises:
    _check_bwd[DType.bfloat16, _hal_flash_bwd_br[DType.bfloat16](), 32](
        shared_gpu_ctx(), 3, 197, TOL_BF16
    )


def test_bwd_bf16_small_t() raises:
    _check_bwd[DType.bfloat16, _hal_flash_bwd_br[DType.bfloat16](), 32](
        shared_gpu_ctx(), 2, 37, TOL_BF16
    )


def test_bwd_bf16_alt_tile() raises:
    _check_bwd[DType.bfloat16, 32, 32](shared_gpu_ctx(), 3, 197, TOL_BF16)


def test_bwd_f32_ragged() raises:
    _check_bwd[DType.float32, _hal_flash_bwd_br[DType.float32](), 32](
        shared_gpu_ctx(), 3, 197, TOL_F32
    )


def test_bwd_f32_small_t() raises:
    _check_bwd[DType.float32, _hal_flash_bwd_br[DType.float32](), 32](
        shared_gpu_ctx(), 2, 37, TOL_F32
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
