from std.math import exp
from llmm.memory import ImmutMemPtr
from llmm.rand import FLOAT32_SIGNIFICAND_BITS, U32_BITS


# ===----------------------------------------------------------------------=== #
# Constants
# ===----------------------------------------------------------------------=== #


# xorshift64* (Marsaglia's xorshift, Vigna's multiplicative scrambler), with
# llm.c's constants (llmc/sampler.h). max_gpt2_common.py mirrors these under
# the same names; changing any of them breaks sample parity between the two.
comptime XORSHIFT_RIGHT_1 = 12
comptime XORSHIFT_LEFT = 25
comptime XORSHIFT_RIGHT_2 = 27
comptime XORSHIFT_STAR_MULTIPLIER = 0x2545F4914F6CDD1D
# The scrambled state's low bits are weak, so the output keeps the high half.
comptime U32_OUTPUT_SHIFT = U32_BITS
# A float32 carries 24 significant bits: keep the top 24 of the u32 and scale
# by 2^24, so every value in [0, 1) is exactly representable.
comptime F32_DISCARD_BITS = U32_BITS - FLOAT32_SIGNIFICAND_BITS
comptime F32_UNIT_SCALE = Float32(1 << FLOAT32_SIGNIFICAND_BITS)


# ===----------------------------------------------------------------------=== #
# Random Functions
# ===----------------------------------------------------------------------=== #


def random_u32(mut state: UInt64) -> UInt32:
    """One xorshift* step; UInt64 arithmetic wraps like llm.c's uint64_t."""
    state ^= state >> XORSHIFT_RIGHT_1
    state ^= state << XORSHIFT_LEFT
    state ^= state >> XORSHIFT_RIGHT_2
    var scrambled = state * XORSHIFT_STAR_MULTIPLIER
    return (scrambled >> U32_OUTPUT_SHIFT).cast[DType.uint32]()


def random_f32(mut state: UInt64) -> Float32:
    """Uniform float32 in [0, 1)."""
    return Float32(random_u32(state) >> F32_DISCARD_BITS) / F32_UNIT_SCALE


def random_permutation(mut arr: List[Int], mut state: UInt64):
    var n = len(arr)
    for i in range(n - 1, 0, -1):
        var r = Int(random_u32(state) % UInt32(i + 1))
        var tmp = arr[i]
        arr[i] = arr[r]
        arr[r] = tmp


# ===----------------------------------------------------------------------=== #
# Sampling Functions
# ===----------------------------------------------------------------------=== #


def sample_softmax[
    dtype: DType = DType.float32
](logits_ptr: ImmutMemPtr[dtype], n: Int, mut coin: Float32,) -> Int:
    """Sample an index from softmax(logits[0:n]) (llm.c draw, stabilised softmax).

    Generic over the logits' storage dtype: each element is widened to fp32
    on read (exact for bf16/fp16), so callers pass the model's native
    GPT2_DTYPE host buffer as-is. Never `rebind` a bf16 buffer to a float32
    pointer to call this: that reinterprets bytes instead of casting
    (docs/ai/attention_stale_upper_triangle_generation_bug.md).
    """
    # Subtract the max logit before exp (llm.c does not). Raw-logit exp()
    # underflows float32 to exactly 0 below ~-87.3, and GPT-2 logits at an
    # <|endoftext|> position sit at -90..-222, so every exp was 0, norm = cdf =
    # 0, `coin < cdf` never held, and the fallback returned n - 1 = 50256 =
    # <|endoftext|>. With the shift the largest term is exactly 1, so
    # norm >= 1. norm and cdf are accumulated in the same precision (Float64),
    # in the same order, over the same fp32 terms, so the final cdf equals
    # norm bit for bit and coin < 1 always lands inside [0, n).
    var max_logit = logits_ptr[unsafe_offset=0].cast[DType.float32]()
    for i in range(1, n):
        var x = logits_ptr[unsafe_offset=i].cast[DType.float32]()
        if x > max_logit:
            max_logit = x

    var norm: Float64 = 0.0
    for i in range(n):
        var x = logits_ptr[unsafe_offset=i].cast[DType.float32]()
        norm += Float64(exp(x - max_logit))

    var scaled_coin = Float64(coin) * norm
    coin = Float32(scaled_coin)

    var cdf: Float64 = 0.0
    for i in range(n):
        var x = logits_ptr[unsafe_offset=i].cast[DType.float32]()
        cdf += Float64(exp(x - max_logit))
        if scaled_coin < cdf:
            return i
    # Unreachable for finite logits (final cdf == norm > scaled_coin). NaN,
    # all -inf, or any +inf logit (inf - inf = NaN) reach it.
    return n - 1
