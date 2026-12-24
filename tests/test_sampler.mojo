# ===----------------------------------------------------------------------=== #
# Pure-Mojo tests for llmm.sampler.sample_softmax vs llmc/sampler.h reference.
#
# Run with:  make test-mojo
#
# The reference below is an independent transcription of Karpathy's C:
#   llm.c's draw (coin *= norm, first index with coin < cdf), but with the max
#   logit subtracted and norm/cdf both in f64 (llm.c's raw expf underflows to 0
#   for logits below ~-87, which made every <|endoftext|> position fall through
#   to the n - 1 fallback).
# ===----------------------------------------------------------------------=== #

from std.math import exp
from std.testing import assert_equal, TestSuite


from llmm.sampler import random_u32, sample_softmax
from llmm.memory import ImmutMemPtr, MutMemPtr, heap_alloc


def sample_softmax_llmc_reference(
    logits_ptr: ImmutMemPtr[DType.float32],
    n: Int,
    mut coin: Float32,
) -> Int:
    var mx = logits_ptr[unsafe_offset=0].cast[DType.float32]()
    for i in range(1, n):
        mx = max(mx, logits_ptr[unsafe_offset=i].cast[DType.float32]())
    var norm: Float64 = 0.0
    for i in range(n):
        norm += Float64(
            exp(logits_ptr[unsafe_offset=i].cast[DType.float32]() - mx)
        )
    var target = Float64(coin) * norm
    coin = Float32(target)
    var cdf: Float64 = 0.0
    for i in range(n):
        cdf += Float64(
            exp(logits_ptr[unsafe_offset=i].cast[DType.float32]() - mx)
        )
        if target < cdf:
            return i
    return n - 1


def _alloc_logits(n: Int) -> MutMemPtr[DType.float32]:
    return heap_alloc[Scalar[DType.float32]](n)


def _assert_matches_reference(
    logits_ptr: MutMemPtr[DType.float32],
    n: Int,
    coin: Float32,
) raises:
    var logits_immut = rebind[ImmutMemPtr[DType.float32]](logits_ptr)
    var coin_ref = coin
    var coin_got = coin
    var expected = sample_softmax_llmc_reference(logits_immut, n, coin_ref)
    var got = sample_softmax(logits_immut, n, coin_got)
    assert_equal(got, expected)


def test_single_element() raises:
    var logits = _alloc_logits(1)
    logits[unsafe_offset=0] = Scalar[DType.float32](3.5)
    _assert_matches_reference(logits, 1, Float32(0.0))
    _assert_matches_reference(logits, 1, Float32(0.5))
    _assert_matches_reference(logits, 1, Float32(0.999))


def test_uniform_logits() raises:
    var n = 4
    var logits = _alloc_logits(n)
    for i in range(n):
        logits[unsafe_offset=i] = Scalar[DType.float32](0.0)
    for k in range(20):
        var coin = Float32(Float64(k) / 20.0 * 0.99)
        _assert_matches_reference(logits, n, coin)


def test_peaked_distribution() raises:
    var n = 5
    var logits = _alloc_logits(n)
    logits[unsafe_offset=0] = Scalar[DType.float32](-1.0)
    logits[unsafe_offset=1] = Scalar[DType.float32](0.0)
    logits[unsafe_offset=2] = Scalar[DType.float32](10.0)
    logits[unsafe_offset=3] = Scalar[DType.float32](-2.0)
    logits[unsafe_offset=4] = Scalar[DType.float32](-3.0)
    for k in range(50):
        var coin = Float32(Float64(k) / 50.0 * 0.999)
        _assert_matches_reference(logits, n, coin)


def test_arithmetic_progression() raises:
    var n = 8
    var logits = _alloc_logits(n)
    for i in range(n):
        logits[unsafe_offset=i] = Scalar[DType.float32](Float32(i) * 0.25 - 1.0)
    for k in range(100):
        var coin = Float32(Float64(k) / 100.0 * 0.9999)
        _assert_matches_reference(logits, n, coin)


def test_seeded_logits_sweep() raises:
    var sizes = List[Int]()
    sizes.append(16)
    sizes.append(64)
    sizes.append(256)
    sizes.append(1024)
    for s_idx in range(len(sizes)):
        var n = sizes[s_idx]
        var logits = _alloc_logits(n)
        var state = UInt64(0x123456789ABCDEF0 + UInt64(s_idx))
        for i in range(n):
            var u = random_u32(state)
            var x = Float32(Int(u % UInt32(10000))) / 1000.0 - 5.0
            logits[unsafe_offset=i] = Scalar[DType.float32](x)
        for k in range(200):
            var coin = Float32(Float64(k) / 200.0 * 0.9999)
            _assert_matches_reference(logits, n, coin)


def test_large_vocab_like() raises:
    var n = 50304
    var logits = _alloc_logits(n)
    var state = UInt64(42)
    for i in range(n):
        var u = random_u32(state)
        var x = Float32(Int(u % UInt32(10000))) / 500.0 - 10.0
        logits[unsafe_offset=i] = Scalar[DType.float32](x)
    for k in range(50):
        var coin = Float32(Float64(k) / 50.0 * 0.9999)
        _assert_matches_reference(logits, n, coin)


def test_very_negative_logits_do_not_hit_fallback() raises:
    # All logits far below -87.3 (float32 exp underflow): without max
    # subtraction the sum is zero and every coin returns n - 1. The peak at
    # index 3 must win.
    var n = 50257
    var logits = _alloc_logits(n)
    for i in range(n):
        logits[unsafe_offset=i] = Scalar[DType.float32](-200.0 - Float32(i % 7))
    logits[unsafe_offset=3] = Scalar[DType.float32](-100.0)
    var logits_immut = rebind[ImmutMemPtr[DType.float32]](logits)
    for k in range(20):
        var coin = Float32(Float64(k) / 20.0 * 0.999)
        assert_equal(sample_softmax(logits_immut, n, coin), 3)
        _assert_matches_reference(logits, n, Float32(Float64(k) / 20.0 * 0.999))


def test_extreme_logits() raises:
    var n = 6
    var logits = _alloc_logits(n)
    logits[unsafe_offset=0] = Scalar[DType.float32](-100.0)
    logits[unsafe_offset=1] = Scalar[DType.float32](-50.0)
    logits[unsafe_offset=2] = Scalar[DType.float32](0.0)
    logits[unsafe_offset=3] = Scalar[DType.float32](50.0)
    logits[unsafe_offset=4] = Scalar[DType.float32](100.0)
    logits[unsafe_offset=5] = Scalar[DType.float32](-100.0)
    for k in range(30):
        var coin = Float32(Float64(k) / 30.0 * 0.999)
        _assert_matches_reference(logits, n, coin)


def test_bf16_logits_sample_like_widened_fp32() raises:
    # sample_softmax[bfloat16] must sample exactly as the fp32 sampler does on
    # the same values widened to fp32 (bf16 -> fp32 is exact). The training
    # loop once handed a bf16 logits buffer to the fp32 sampler through a raw
    # pointer rebind, which reads 4-byte garbage out of 2-byte storage
    # (docs/ai/attention_stale_upper_triangle_generation_bug.md); the dtype-generic
    # sampler is what makes that rebind unnecessary.
    var n = 50257
    var bf = heap_alloc[Scalar[DType.bfloat16]](n)
    var wide = _alloc_logits(n)
    var state = UInt64(7)
    for i in range(n):
        var u = random_u32(state)
        var x = Float32(Int(u % UInt32(10000))) / 500.0 - 10.0
        bf[unsafe_offset=i] = x.cast[DType.bfloat16]()
        wide[unsafe_offset=i] = bf[unsafe_offset=i].cast[DType.float32]()
    var bf_immut = rebind[ImmutMemPtr[DType.bfloat16]](bf)
    var wide_immut = rebind[ImmutMemPtr[DType.float32]](wide)
    for k in range(50):
        var coin_bf = Float32(Float64(k) / 50.0 * 0.9999)
        var coin_wide = coin_bf
        assert_equal(
            sample_softmax[DType.bfloat16](bf_immut, n, coin_bf),
            sample_softmax(wide_immut, n, coin_wide),
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
