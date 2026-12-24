# ===----------------------------------------------------------------------=== #
# hal flash attention (llmm/attention.mojo `_launch_flash_fwd_hal`) against an
# independent float64 host reference built from the (dtype-rounded) inputs:
# causal softmax(scale * Q.K^T) . V and its log-sum-exp, for ragged T that is
# not a multiple of the query/KV tile, several heads, bf16 and fp32 (TF32 on the
# tensor cores). The mask is exercised off the diagonal by T > BR and T > BC.
# ===----------------------------------------------------------------------=== #

from std.math import exp, log, sqrt, nan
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
from llmm.vendor import has_apple_gpu_accelerator, has_nvidia_gpu_accelerator
from _gpu_test_common import imm_kernel_ptr, mut_kernel_ptr, shared_gpu_ctx

comptime HD = 64  # head dim every case uses (the kernels' tiles are built for it)
comptime TOL_F32 = 6e-3  # TF32 inputs, fp32 output
comptime TOL_BF16 = 2.5e-2  # bf16 P and bf16 output rounding


def _val(i: Int, seed: Int) -> Float32:
    return Float32((i * 37 + seed * 11 + (i // 7) * 5 + 3) % 29 - 14) * 0.09375


def _f64[dt: DType](v: Scalar[dt]) -> Float64:
    return Float64(v.cast[DType.float32]())


def _inputs[dt: DType](n: Int, seed: Int) -> List[Scalar[dt]]:
    var x = List[Scalar[dt]](length=n, fill=0)
    for i in range(n):
        x[i] = _val(i, seed).cast[dt]()
    return x^


# Every device buffer the kernels see is the middle of a NaN-filled allocation
# with GUARD elements of NaN on both sides. A tile load that is not row-masked
# reads NaN from the guard (the last head's tail rows) and the NaN reaches the
# output through 0 * NaN; a store outside [0, n) overwrites a guard. Outputs
# start as all NaN, so a row the kernel fails to write is caught too.
comptime GUARD = 256 * 64  # >= the tallest tile (256 rows) of head_dim 64


def _upload[
    dt: DType
](ctx: DeviceContext, data: List[Scalar[dt]]) raises -> DeviceBuffer[dt]:
    """Guarded device copy of `data`; the kernel pointer is `_kp(buf)`."""
    var n = len(data)
    var host = List[Scalar[dt]](length=n + 2 * GUARD, fill=nan[dt]())
    for i in range(n):
        host[GUARD + i] = data[i]
    var buf = ctx.enqueue_create_buffer[dt](n + 2 * GUARD)
    ctx.enqueue_copy(buf, host.unsafe_ptr())
    ctx.synchronize()
    return buf


def _out[dt: DType](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[dt]:
    """Guarded output buffer, all NaN (interior included)."""
    return _upload(ctx, List[Scalar[dt]](length=n, fill=nan[dt]()))


def _kp[dt: DType](b: DeviceBuffer[dt]) -> MutKernelPtr[dt]:
    return mut_kernel_ptr(b).unsafe_offset(GUARD)


def _ikp[dt: DType](b: DeviceBuffer[dt]) -> ImmutKernelPtr[dt]:
    return imm_kernel_ptr(b).unsafe_offset(GUARD)


def _download[
    dt: DType
](ctx: DeviceContext, b: DeviceBuffer[dt], n: Int) raises -> List[Scalar[dt]]:
    """Copy back the whole guarded buffer, assert both guard bands are still
    NaN (nothing wrote outside [0, n)), return the n interior elements."""
    var host = List[Scalar[dt]](length=n + 2 * GUARD, fill=0)
    ctx.enqueue_copy(host.unsafe_ptr(), b)
    ctx.synchronize()
    var out = List[Scalar[dt]](length=n, fill=0)
    for i in range(GUARD):
        assert_true(
            host[i] != host[i] and host[GUARD + n + i] != host[GUARD + n + i],
            "kernel wrote into a guard band",
        )
    for i in range(n):
        out[i] = host[GUARD + i]
    return out^


# --- float64 host references (causal attention over [BH, T, HD] heads) -------


def _ref_forward[
    dt: DType
](
    hq: List[Scalar[dt]],
    hk: List[Scalar[dt]],
    hv: List[Scalar[dt]],
    BH: Int,
    T: Int,
    scale: Float64,
) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    """(O [BH*T*HD], natural-log lse [BH*T], head_max [2]): O = softmax(scale *
    Q.K^T, causal) . V from the dtype-rounded inputs. head_max[h] is the largest
    raw (scaled) score over the heads with bh % 2 == h, floored at 0, which is
    what the kernel's `head_max` accumulator reports with num_heads=2."""
    var o = List[Float64](length=BH * T * HD, fill=0)
    var lse = List[Float64](length=BH * T, fill=0)
    var head_max = List[Float64](length=2, fill=0)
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
                mx = max(mx, s[j])
            var l = Float64(0)
            for j in range(i + 1):
                s[j] = exp(s[j] - mx)
                l += s[j]
            for d in range(HD):
                var acc = Float64(0)
                for j in range(i + 1):
                    acc += s[j] * _f64(hv[off + j * HD + d])
                o[off + i * HD + d] = acc / l
            lse[bh * T + i] = mx + log(l)
            head_max[bh % 2] = max(head_max[bh % 2], mx)
    return (o^, lse^, head_max^)


def _ref_backward[
    dt: DType
](
    hq: List[Scalar[dt]],
    hk: List[Scalar[dt]],
    hv: List[Scalar[dt]],
    hdo: List[Scalar[dt]],
    ho: List[Scalar[dt]],
    hlse: List[Float32],
    BH: Int,
    T: Int,
    scale: Float64,
) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    """(dQ, dK, dV) by the FA2 formulas: P = exp(scale*S - lse), dS = P *
    (dP - D) with D = rowsum(dO * O). `ho`/`hlse` are what the kernel is handed.
    """
    var gq = List[Float64](length=BH * T * HD, fill=0)
    var gk = List[Float64](length=BH * T * HD, fill=0)
    var gv = List[Float64](length=BH * T * HD, fill=0)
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
    return (gq^, gk^, gv^)


def _check_fwd[
    dt: DType, BR: Int, BC: Int
](ctx: DeviceContext, BH: Int, T: Int, rel_tol: Float64) raises:
    var n = BH * T * HD
    var hq = _inputs[dt](n, 1)
    var hk = _inputs[dt](n, 2)
    var hv = _inputs[dt](n, 3)
    var dq = _upload(ctx, hq)
    var dk = _upload(ctx, hk)
    var dv = _upload(ctx, hv)
    var do_ = _out[dt](ctx, n)
    var dl = _out[DType.float32](ctx, BH * T)
    var dhm = ctx.enqueue_create_buffer[DType.float32](2)
    var hhm = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_memset(dhm, Float32(0))
    ctx.synchronize()
    var scale = Float32(1.0) / sqrt(Float32(HD))
    _launch_flash_fwd_hal[dt, BR, BC, HD](
        _kp(do_),
        _ikp(dq),
        _ikp(dk),
        _ikp(dv),
        _kp(dl),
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
    ctx.enqueue_copy(hhm, dhm)
    ctx.synchronize()
    var ho = _download(ctx, do_, n)
    var hl = _download(ctx, dl, BH * T)
    # inputs must come back untouched, guards included
    var rq_ = _download(ctx, dq, n)
    var rk_ = _download(ctx, dk, n)
    var rv_ = _download(ctx, dv, n)
    for i in range(n):
        assert_true(
            rq_[i] == hq[i] and rk_[i] == hk[i] and rv_[i] == hv[i],
            "flash fwd modified an input",
        )

    var ref_fwd = _ref_forward(hq, hk, hv, BH, T, Float64(scale))
    var max_ref = Float64(0)
    var max_err = Float64(0)
    for i in range(n):
        var got = _f64(ho[i])
        assert_true(got == got, "flash fwd O has NaN")
        max_err = max(max_err, abs(got - ref_fwd[0][i]))
        max_ref = max(max_ref, abs(ref_fwd[0][i]))
    var max_lse_err = Float64(0)
    for i in range(BH * T):
        var lg = Float64(hl[i])
        assert_true(lg == lg, "flash fwd lse has NaN")
        max_lse_err = max(max_lse_err, abs(lg - ref_fwd[1][i]))
    assert_true(max_ref > 0.05, "reference trivially small")
    assert_true(max_err <= rel_tol * max_ref, "flash fwd O mismatch")
    assert_true(max_lse_err <= 2e-2, "flash fwd lse mismatch")
    for h in range(2):
        var got_hm = Float64(hhm.unsafe_ptr()[unsafe_offset=h])
        assert_true(ref_fwd[2][h] > 0.1, "head max reference trivial")
        assert_true(
            abs(got_hm - ref_fwd[2][h]) <= 1e-2 * ref_fwd[2][h],
            "flash fwd head_max mismatch",
        )


def _check_fwd_default[dt: DType](BH: Int, T: Int, rel_tol: Float64) raises:
    """_check_fwd at the tile shape the dispatcher picks for `dt`."""
    _check_fwd[dt, _hal_flash_fwd_br[dt](), _hal_flash_fwd_bc[dt]()](
        shared_gpu_ctx(), BH, T, rel_tol
    )


def test_fwd_bf16_ragged() raises:
    _check_fwd_default[DType.bfloat16](3, 197, TOL_BF16)


def test_fwd_bf16_small_t() raises:
    _check_fwd_default[DType.bfloat16](2, 37, TOL_BF16)


def test_fwd_bf16_tile_multiple() raises:
    _check_fwd_default[DType.bfloat16](2, 128, TOL_BF16)


def test_fwd_bf16_alt_tile() raises:
    _check_fwd[DType.bfloat16, 64, 32](shared_gpu_ctx(), 3, 197, TOL_BF16)


def test_fwd_f32_ragged() raises:
    _check_fwd_default[DType.float32](3, 197, TOL_F32)


def test_fwd_f32_small_t() raises:
    _check_fwd_default[DType.float32](2, 37, TOL_F32)


def _check_bwd[
    dt: DType, BR: Int, BC: Int, fwd_stats: Bool = False
](ctx: DeviceContext, BH: Int, T: Int, rel_tol: Float64) raises:
    """dQ, dK, dV against float64 FA2 formulas. The reference takes O from its
    own float64 forward rounded to `dt` (what the kernel is handed), and lse
    from the same float64 forward rounded to fp32. With `fwd_stats` the kernel
    is instead handed the O and lse that the flash FORWARD kernel produced on
    the device (the pairing training uses), while the reference stays float64:
    this pins the forward's lse convention (natural log, not log2) against the
    backward's."""
    var n = BH * T * HD
    var hq = _inputs[dt](n, 1)
    var hk = _inputs[dt](n, 2)
    var hv = _inputs[dt](n, 3)
    var hdo = _inputs[dt](n, 4)
    var scale = Float64(1.0) / sqrt(Float64(HD))
    var ref_fwd = _ref_forward(hq, hk, hv, BH, T, scale)
    var ho = List[Scalar[dt]](length=n, fill=0)
    var hlse = List[Float32](length=BH * T, fill=0)
    for i in range(n):
        ho[i] = Float32(ref_fwd[0][i]).cast[dt]()
    for i in range(BH * T):
        hlse[i] = Float32(ref_fwd[1][i])
    var ref_bwd = _ref_backward(hq, hk, hv, hdo, ho, hlse, BH, T, scale)

    var dq = _upload(ctx, hq)
    var dk = _upload(ctx, hk)
    var dv = _upload(ctx, hv)
    var do_ = _upload(ctx, hdo)
    var dd = _upload(ctx, ho)
    var dl = _upload(ctx, hlse)
    var gdq = _out[dt](ctx, n)
    var gdk = _out[dt](ctx, n)
    var gdv = _out[dt](ctx, n)
    comptime if fwd_stats:
        # replace the host O / lse by the forward kernel's own output
        var fo = _out[dt](ctx, n)
        var fl = _out[DType.float32](ctx, BH * T)
        _launch_flash_fwd_hal[
            dt,
            _hal_flash_fwd_br[dt](),
            _hal_flash_fwd_bc[dt](),
            HD,
        ](
            _kp(fo),
            _ikp(dq),
            _ikp(dk),
            _ikp(dv),
            _kp(fl),
            BH,
            T,
            Float32(scale),
            ctx,
        )
        ctx.synchronize()
        dd = fo^
        dl = fl^
    _launch_flash_bwd_hal[dt, BR, BC, HD](
        _kp(gdq),
        _kp(gdk),
        _kp(gdv),
        _ikp(do_),
        _ikp(dq),
        _ikp(dk),
        _ikp(dv),
        _ikp(dd),
        _ikp(dl),
        BH,
        T,
        Float32(scale),
        ctx,
    )
    ctx.synchronize()
    var rq = _download(ctx, gdq, n)
    var rk = _download(ctx, gdk, n)
    var rv = _download(ctx, gdv, n)
    # the kernel must not have written any input (O and lse included) either
    _ = _download(ctx, dq, n)
    _ = _download(ctx, dk, n)
    _ = _download(ctx, dv, n)
    _ = _download(ctx, do_, n)
    _ = _download(ctx, dd, n)
    _ = _download(ctx, dl, BH * T)
    var mq = Float64(0)
    var mk = Float64(0)
    var mv = Float64(0)
    var eq = Float64(0)
    var ek = Float64(0)
    var ev = Float64(0)
    for i in range(n):
        var a = _f64(rq[i])
        var b = _f64(rk[i])
        var c = _f64(rv[i])
        assert_true(a == a and b == b and c == c, "flash bwd grad has NaN")
        eq = max(eq, abs(a - ref_bwd[0][i]))
        ek = max(ek, abs(b - ref_bwd[1][i]))
        ev = max(ev, abs(c - ref_bwd[2][i]))
        mq = max(mq, abs(ref_bwd[0][i]))
        mk = max(mk, abs(ref_bwd[1][i]))
        mv = max(mv, abs(ref_bwd[2][i]))
    assert_true(mq > 0.05 and mk > 0.05 and mv > 0.05, "reference trivial")
    assert_true(eq <= rel_tol * mq, "flash bwd dQ mismatch")
    assert_true(ek <= rel_tol * mk, "flash bwd dK mismatch")
    assert_true(ev <= rel_tol * mv, "flash bwd dV mismatch")


def _check_bwd_default[
    dt: DType, fwd_stats: Bool = False
](BH: Int, T: Int, rel_tol: Float64) raises:
    """_check_bwd at the dispatcher's query tile for `dt` with 32-wide KV tiles.
    """
    _check_bwd[dt, _hal_flash_bwd_br[dt](), 32, fwd_stats](
        shared_gpu_ctx(), BH, T, rel_tol
    )


def test_bwd_bf16_ragged() raises:
    _check_bwd_default[DType.bfloat16](3, 197, TOL_BF16)


def test_bwd_bf16_small_t() raises:
    _check_bwd_default[DType.bfloat16](2, 37, TOL_BF16)


def test_bwd_bf16_alt_tile() raises:
    _check_bwd[DType.bfloat16, 32, 32](shared_gpu_ctx(), 3, 197, TOL_BF16)


def test_bwd_f32_ragged() raises:
    _check_bwd_default[DType.float32](3, 197, TOL_F32)


def test_bwd_bf16_fwd_stats() raises:
    _check_bwd_default[DType.bfloat16, True](3, 197, TOL_BF16)


def test_bwd_f32_fwd_stats() raises:
    _check_bwd_default[DType.float32, True](3, 197, TOL_F32)


def test_bwd_f32_small_t() raises:
    _check_bwd_default[DType.float32](2, 37, TOL_F32)


def main() raises:
    # The hal flash kernels comptime-assert NVIDIA or Apple (_flash_smem_bytes_ok),
    # so on any other host they do not build: comptime-gate discovery so that
    # compiles to a skip (test_log.py reports the file as skipped).
    comptime if has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator():
        TestSuite.discover_tests[__functions_in_module()]().run()
    else:
        print(
            "SKIP tests/test_attention_flash.mojo: hal flash kernels need an"
            " NVIDIA or Apple GPU"
        )
