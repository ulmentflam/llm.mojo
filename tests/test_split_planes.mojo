# ===----------------------------------------------------------------------=== #
# split_fwd / split_bwd skip a plane whose pointer is the head_layout
# placeholder (num_splits=3 but only 2 real pointers passed). Since Mojo 1.3 the
# placeholder is `unsafe_dangling()` (non-zero), so a plain `Int(p) != 0` guard
# would dereference it: this test segfaults/corrupts under that check. It also
# checks the real planes against an independent index formula.
# ===----------------------------------------------------------------------=== #

from std.testing import assert_equal, assert_true, TestSuite

from max.gpu.host import DeviceContext

from llmm.head_layout import (
    is_placeholder_ptr,
    null_immut_ptr,
    null_mut_ptr,
)
from llmm.memory import (
    MutMemPtr,
    as_mut_kernel,
    as_immut_kernel_from_mut,
    heap_alloc,
)
from llmm.split import split_fwd, split_bwd
from llmm.vendor import CPU_CTX_TARGET

comptime DT = DType.float32
comptime B = 2
comptime T = 3
comptime NH = 2
comptime HD = 8
comptime C = NH * HD
comptime NQKV = B * T * 3 * C
comptime NPLANE = B * NH * T * HD


def _alloc(n: Int, v: Float32) -> MutMemPtr[DT]:
    var p = heap_alloc[Scalar[DT]](n)
    var q = rebind[MutMemPtr[DT]](p.as_unsafe_any_origin())
    for i in range(n):
        q[unsafe_offset=i] = v
    return q


def _qkv_index(b: Int, t: Int, plane: Int, h: Int, d: Int) -> Int:
    return (b * T + t) * 3 * C + plane * C + h * HD + d


def _head_index(b: Int, h: Int, t: Int, d: Int) -> Int:
    return ((b * NH + h) * T + t) * HD + d


def test_placeholder_is_detected() raises:
    assert_true(is_placeholder_ptr(null_mut_ptr[DT]()))
    assert_true(is_placeholder_ptr(null_immut_ptr[DT]()))
    var real = _alloc(4, 0.0)
    assert_true(not is_placeholder_ptr(as_mut_kernel[DT](real)))


def test_fwd_skips_placeholder_plane() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var src = _alloc(NQKV, 0.0)
    for i in range(NQKV):
        src[unsafe_offset=i] = Float32(i + 1)
    var d0 = _alloc(NPLANE, -1.0)
    var d1 = _alloc(NPLANE, -1.0)
    var dsts = List[type_of(as_mut_kernel[DT](d0))]()
    dsts.append(as_mut_kernel[DT](d0))
    dsts.append(as_mut_kernel[DT](d1))
    # num_splits=3 with only two destinations: plane 2 must be skipped.
    split_fwd[DT, "cpu", num_splits=3](
        as_mut_kernel[DT](src), dsts, B, T, NH, HD, ctx
    )
    ctx.synchronize()
    for b in range(B):
        for h in range(NH):
            for t in range(T):
                for d in range(HD):
                    assert_equal(
                        d0[unsafe_offset=_head_index(b, h, t, d)],
                        src[unsafe_offset=_qkv_index(b, t, 0, h, d)],
                    )
                    assert_equal(
                        d1[unsafe_offset=_head_index(b, h, t, d)],
                        src[unsafe_offset=_qkv_index(b, t, 1, h, d)],
                    )


def test_bwd_skips_placeholder_plane() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var dsrc = _alloc(NQKV, 99.0)
    var g0 = _alloc(NPLANE, 0.0)
    var g1 = _alloc(NPLANE, 0.0)
    for i in range(NPLANE):
        g0[unsafe_offset=i] = Float32(i + 1)
        g1[unsafe_offset=i] = Float32(-(i + 1))
    var gs = List[type_of(as_immut_kernel_from_mut[DT](g0))]()
    gs.append(as_immut_kernel_from_mut[DT](g0))
    gs.append(as_immut_kernel_from_mut[DT](g1))
    split_bwd[DT, "cpu", num_splits=3](
        as_mut_kernel[DT](dsrc), gs, B, T, NH, HD, ctx
    )
    ctx.synchronize()
    for b in range(B):
        for t in range(T):
            for h in range(NH):
                for d in range(HD):
                    var hi = _head_index(b, h, t, d)
                    assert_equal(
                        dsrc[unsafe_offset=_qkv_index(b, t, 0, h, d)],
                        g0[unsafe_offset=hi],
                    )
                    assert_equal(
                        dsrc[unsafe_offset=_qkv_index(b, t, 1, h, d)],
                        g1[unsafe_offset=hi],
                    )
                    # plane 2 untouched
                    assert_equal(
                        dsrc[unsafe_offset=_qkv_index(b, t, 2, h, d)], 99.0
                    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
