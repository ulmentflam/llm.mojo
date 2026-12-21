# Mac probe pa_mma_apple: linalg.arch.apple.mma.MmaOpApple (simdgroup MMA), the Metal
# hal.Mma backend. bf16 16x16x16 -> fp32, one simdgroup, checked numerically against a
# CPU reference (inputs are exact in bf16, so the tolerance is tight).
# Output: probe=pa_mma_apple status=pass|fail detail=...
from layout import TileTensor
from layout.layout import row_major
from linalg.arch.apple.mma import MmaOpApple
from max.gpu.host import DeviceContext
from std.memory import Pointer

comptime M = 16
comptime N = 16
comptime K = 16


def mma_kernel(
    a_ptr: Pointer[BFloat16, MutAnyOrigin],
    b_ptr: Pointer[BFloat16, MutAnyOrigin],
    c_ptr: Pointer[Float32, MutAnyOrigin],
):
    var a = TileTensor(a_ptr, row_major[M, K]())
    var b = TileTensor(b_ptr, row_major[K, N]())
    var c = TileTensor(c_ptr, row_major[M, N]())
    var op = MmaOpApple[DType.float32, DType.bfloat16, 1, 1]()
    var acc = op.zero_accum()
    op.mma(acc, a, b)
    op.store(acc, c)


def main() raises:
    var ctx = DeviceContext()
    var a_h = ctx.enqueue_create_host_buffer[DType.bfloat16](M * K)
    var b_h = ctx.enqueue_create_host_buffer[DType.bfloat16](K * N)
    var c_h = ctx.enqueue_create_host_buffer[DType.float32](M * N)
    ctx.synchronize()
    for i in range(M * K):
        a_h[i] = BFloat16(Float32((i * 7) % 13 - 6) * 0.25)
    for i in range(K * N):
        b_h[i] = BFloat16(Float32((i * 5) % 11 - 5) * 0.5)
    var a_d = ctx.enqueue_create_buffer[DType.bfloat16](M * K)
    var b_d = ctx.enqueue_create_buffer[DType.bfloat16](K * N)
    var c_d = ctx.enqueue_create_buffer[DType.float32](M * N)
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, b_h)
    var k = ctx.compile_function[mma_kernel]()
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
    var max_err = Float32(0)
    for i in range(M):
        for j in range(N):
            var r = Float32(0)
            for kk in range(K):
                r += (
                    a_h[i * K + kk].cast[DType.float32]()
                    * b_h[kk * N + j].cast[DType.float32]()
                )
            max_err = max(max_err, abs(r - c_h[i * N + j]))
    var ok = max_err < 1e-3 and c_h[0] == c_h[0]
    print(
        "probe=pa_mma_apple status="
        + ("pass" if ok else "fail")
        + " detail=max_abs_err="
        + String(max_err)
        + " c00="
        + String(c_h[0])
    )
