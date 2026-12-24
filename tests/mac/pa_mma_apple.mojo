# Mac probe pa_mma_apple: the Metal backend of hal.Mma = simdgroup_matrix 8x8x8
# (NOT the 16x16x16 MmaOpApple: GPUFamily10/M5+ only, fails pipeline creation on
# M4). Three checks in one probe:
#   1. lane map: apple_mma_load_8x8 of M[r][c] = 8r + c, every lane reports its two
#      fragment elements; they must be (row, col), (row, col+1) with the map that
#      hal.Mma._apple_rc() assumes (qid = lane/4; row = (qid & 4) + (lane/2)%4;
#      col = (qid & 2)*2 + (lane%2)*2).
#   2. hal.Mma bf16 16x16x16 -> fp32 against a CPU reference (exact inputs).
#   3. hal.Mma bounded + transpose_b (tail rows/cols/K) against the reference; A and B
#      are NaN outside the valid region on the device, so a missing K load mask fails.
# Output: probe=pa_mma_apple status=pass|fail detail=...
from layout import TileTensor
from layout.layout import row_major
from llmm.hal.mma import Mma
from max.gpu import lane_id
from max.gpu.compute.arch.mma_apple import apple_mma_load_8x8
from max.gpu.host import DeviceContext
from std.math import nan
from std.memory import Pointer

comptime M = 16
comptime N = 16
comptime K = 32  # two 16-wide K steps
comptime VR = 13
comptime VC = 11
comptime VK = 19


def layout_kernel(
    m_ptr: Pointer[Float32, MutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
):
    var f = apple_mma_load_8x8[DType.float32](m_ptr, 8)
    var l = Int(lane_id())
    out_ptr[l * 2] = f[0]
    out_ptr[l * 2 + 1] = f[1]


def mma_kernel[
    bounded: Bool, tb: Bool
](
    a_ptr: Pointer[BFloat16, MutAnyOrigin],
    b_ptr: Pointer[BFloat16, MutAnyOrigin],
    c_ptr: Pointer[Float32, MutAnyOrigin],
):
    var a = TileTensor(a_ptr, row_major[M, K]())
    var c = TileTensor(c_ptr, row_major[M, N]())
    var mm = Mma[DType.bfloat16, DType.float32, 1, 1, transpose_b=tb]()
    var acc = mm.zero()
    comptime if tb:
        var b = TileTensor(b_ptr, row_major[N, K]())
        comptime if bounded:
            mm.mma_bounded(acc, a, b, VR, VC, VK)
        else:
            mm.mma(acc, a, b)
    else:
        var b = TileTensor(b_ptr, row_major[K, N]())
        comptime if bounded:
            mm.mma_bounded(acc, a, b, VR, VC, VK)
        else:
            mm.mma(acc, a, b)
    comptime if bounded:
        mm.store_bounded(acc, c, VR, VC)
    else:
        mm.store(acc, c)


def _check_mma[
    bounded: Bool, tb: Bool
](
    ctx: DeviceContext,
    a_h: Pointer[BFloat16, MutAnyOrigin],
    b_h: Pointer[BFloat16, MutAnyOrigin],
) raises -> Float32:
    var a_d = ctx.enqueue_create_buffer[DType.bfloat16](M * K)
    var b_d = ctx.enqueue_create_buffer[DType.bfloat16](K * N)
    var c_d = ctx.enqueue_create_buffer[DType.float32](M * N)
    var a_hb = ctx.enqueue_create_host_buffer[DType.bfloat16](M * K)
    var b_hb = ctx.enqueue_create_host_buffer[DType.bfloat16](K * N)
    var c_h = ctx.enqueue_create_host_buffer[DType.float32](M * N)
    ctx.synchronize()
    # Outside the valid region the device copies of A and B are NaN (the host
    # reference below never reads them): a missing K-mask on either operand turns
    # every valid output of that row/column into NaN. (Row masks of A and column
    # masks of B only touch output cells the store mask drops, so those are
    # covered by the sentinel check, not by NaN.)
    var nan_v = BFloat16(nan[DType.float32]())
    for i in range(M):
        for kk in range(K):
            var v = a_h[unsafe_offset=i * K + kk]
            comptime if bounded:
                if i >= VR or kk >= VK:
                    v = nan_v
            a_hb[i * K + kk] = v
    for kk in range(K):
        for j in range(N):
            comptime if tb:
                var v = b_h[unsafe_offset=j * K + kk]
                comptime if bounded:
                    if j >= VC or kk >= VK:
                        v = nan_v
                b_hb[j * K + kk] = v
            else:
                var v = b_h[unsafe_offset=kk * N + j]
                comptime if bounded:
                    if j >= VC or kk >= VK:
                        v = nan_v
                b_hb[kk * N + j] = v
    for i in range(M * N):
        c_h[i] = Float32(-777.0)
    ctx.enqueue_copy(a_d, a_hb)
    ctx.enqueue_copy(b_d, b_hb)
    ctx.enqueue_copy(c_d, c_h)
    var k = ctx.compile_function[mma_kernel[bounded, tb]]()
    ctx.enqueue_function(
        k,
        a_d.unsafe_ptr(),
        b_d.unsafe_ptr(),
        c_d.unsafe_ptr(),
        grid_dim=1,
        block_dim=32,
    )
    ctx.enqueue_copy(c_h, c_d)
    ctx.synchronize()
    var rows = VR if bounded else M
    var cols = VC if bounded else N
    var kk_n = VK if bounded else K
    var worst = Float32(0)
    for i in range(M):
        for j in range(N):
            var got = c_h[i * N + j]
            if i >= rows or j >= cols:
                # outside the valid region the sentinel must be untouched
                if got != Float32(-777.0):
                    worst = Float32(1e9)
                continue
            var r = Float32(0)
            for kk in range(kk_n):
                var bv: Float32
                comptime if tb:
                    bv = b_h[unsafe_offset=j * K + kk].cast[DType.float32]()
                else:
                    bv = b_h[unsafe_offset=kk * N + j].cast[DType.float32]()
                r += a_h[unsafe_offset=i * K + kk].cast[DType.float32]() * bv
            var e = abs(r - got)
            if not (e <= worst):
                worst = e if e == e else Float32(1e9)
    return worst


def main() raises:
    var ctx = DeviceContext()
    # 1. lane map
    var m_h = ctx.enqueue_create_host_buffer[DType.float32](64)
    var o_h = ctx.enqueue_create_host_buffer[DType.float32](64)
    ctx.synchronize()
    for i in range(64):
        m_h[i] = Float32(i)  # element (r, c) = 8 r + c
    var m_d = ctx.enqueue_create_buffer[DType.float32](64)
    var o_d = ctx.enqueue_create_buffer[DType.float32](64)
    ctx.enqueue_copy(m_d, m_h)
    var lk = ctx.compile_function[layout_kernel]()
    ctx.enqueue_function(
        lk, m_d.unsafe_ptr(), o_d.unsafe_ptr(), grid_dim=1, block_dim=32
    )
    ctx.enqueue_copy(o_h, o_d)
    ctx.synchronize()
    var map_bad = 0
    for lane in range(32):
        var qid = lane // 4
        var row = (qid & 4) + ((lane // 2) % 4)
        var col = (qid & 2) * 2 + (lane % 2) * 2
        if o_h[lane * 2] != Float32(row * 8 + col) or o_h[
            lane * 2 + 1
        ] != Float32(row * 8 + col + 1):
            map_bad += 1
    # 2. + 3. hal.Mma on the device
    var a = ctx.enqueue_create_host_buffer[DType.bfloat16](M * K)
    var b = ctx.enqueue_create_host_buffer[DType.bfloat16](K * N)
    ctx.synchronize()
    for i in range(M * K):
        a[i] = BFloat16(Float32((i * 7) % 13 - 6) * 0.25)
    for i in range(K * N):
        b[i] = BFloat16(Float32((i * 5) % 11 - 5) * 0.5)
    var e_full = _check_mma[False, False](ctx, a.unsafe_ptr(), b.unsafe_ptr())
    var e_bounded_tb = _check_mma[True, True](
        ctx, a.unsafe_ptr(), b.unsafe_ptr()
    )
    var e_bounded = _check_mma[True, False](ctx, a.unsafe_ptr(), b.unsafe_ptr())
    var ok = (
        map_bad == 0
        and e_full < 1e-3
        and e_bounded_tb < 1e-3
        and e_bounded < 1e-3
    )
    print(
        "probe=pa_mma_apple status="
        + ("pass" if ok else "fail")
        + " detail=shape=8x8x8 lane_map_bad_lanes="
        + String(map_bad)
        + " err_full="
        + String(e_full)
        + " err_bounded="
        + String(e_bounded)
        + " err_bounded_tb="
        + String(e_bounded_tb)
    )
