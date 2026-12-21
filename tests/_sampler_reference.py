"""Python transcription of llmm/sampler.mojo (the stabilised llmc/sampler.h).

Used by tests/test_sampler.mojo to verify llmm.sampler.sample_softmax matches
the stabilised sampler (max-subtracted expf, float64 norm and cdf).
sample_softmax_llmc_original keeps the unmodified llm.c algorithm for comparison.

Numerics caveat: the algorithm is identical in Mojo and Python, but the float32
exp primitive is not. Mojo's CPU float32 exp differs from numpy's expf by -1 to
+4 ulp (V10 measured 22% bit-equal on normal-range inputs) and flushes to 0
below about -87.3, where numpy returns denormals down to about -103.9. So Mojo
and Python may differ only when a coin lands within ~2e-7 (relative) of a cdf
boundary, or at coin == 0 with logits[0] - max in (-103.9, -87.3).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def expf(x: float | np.floating) -> np.float32:
    """C expf: single-precision exp in, single-precision out."""
    with np.errstate(over="ignore", under="ignore"):
        return np.float32(np.exp(np.asarray(x, dtype=np.float32)))


def sample_softmax_c(logits: Sequence[float] | np.ndarray, coin: float) -> int:
    """Stabilised llm.c sample_softmax, as in llmm/sampler.mojo.

    Differs from llm.c deliberately: the max logit is subtracted (in float32)
    before expf, and norm and cdf are both float64 sums in the same order, so
    the final cdf == norm and the n-1 fallback is unreachable for finite logits
    (NaN, all -inf or any +inf still reach it).
    """
    logits_f32 = np.asarray(logits, dtype=np.float32)
    n = int(logits_f32.shape[0])
    mx = logits_f32[0]
    for i in range(1, n):
        if logits_f32[i] > mx:
            mx = logits_f32[i]

    norm = np.float64(0.0)
    for i in range(n):
        norm += np.float64(expf(logits_f32[i] - mx))

    target = np.float64(np.float32(coin)) * norm

    cdf = np.float64(0.0)
    for i in range(n):
        cdf += np.float64(expf(logits_f32[i] - mx))
        if target < cdf:
            return i
    return n - 1


def sample_softmax_llmc_original(
    logits: Sequence[float] | np.ndarray, coin: float
) -> int:
    """The unstabilised llm.c algorithm (raw expf, float32 cdf); for comparison."""
    logits_f32 = np.asarray(logits, dtype=np.float32)
    n = int(logits_f32.shape[0])
    norm = np.float64(0.0)
    for i in range(n):
        norm += np.float64(expf(logits_f32[i]))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        coin_f32 = np.float32(np.float64(np.float32(coin)) * norm)
    cdf = np.float32(0.0)
    for i in range(n):
        cdf = np.asarray(cdf + expf(logits_f32[i]), dtype=np.float32)
        if coin_f32 < cdf:
            return i
    return n - 1


def make_logits(n: int, seed: int) -> np.ndarray:
    """Deterministic float32 logits in a GPT-2-like range for sweep tests."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n, dtype=np.float32) * np.float32(2.0)


def coin_sweep(num: int) -> np.ndarray:
    """Coins in [0, 1) avoiding exact 1.0 (same domain as random_f32)."""
    return (np.arange(num, dtype=np.float64) / num * 0.999999).astype(np.float32)
