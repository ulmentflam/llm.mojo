"""Reference checks for llmc/sampler.h sample_softmax semantics.

Mojo-vs-llm.c equality is enforced in tests/test_sampler.mojo (make test-mojo).
This file pins the Python reference with closed-form and sweep cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from max_gpt2_common import sample_softmax
from tests._sampler_reference import (
    coin_sweep,
    expf,
    make_logits,
    sample_softmax_c,
    sample_softmax_llmc_original,
)


def test_single_class_always_index_zero() -> None:
    logits = np.array([2.5], dtype=np.float32)
    for coin in (0.0, 0.5, 0.999):
        assert sample_softmax_c(logits, coin) == 0


def test_uniform_four_way_partition() -> None:
    logits = np.zeros(4, dtype=np.float32)
    cases = (0.0, 0.24, 0.25, 0.49, 0.50, 0.74, 0.75, 0.999)
    expected = (0, 0, 1, 1, 2, 2, 3, 3)
    for coin, want in zip(cases, expected, strict=True):
        assert sample_softmax_c(logits, coin) == want


def test_peaked_distribution() -> None:
    logits = np.array([-1.0, 0.0, 10.0, -2.0, -3.0], dtype=np.float32)
    assert sample_softmax_c(logits, 0.0) == 0
    assert sample_softmax_c(logits, 0.999) == 2


@pytest.mark.parametrize("n,seed", [(32, 0), (128, 7), (512, 13), (1024, 21)])
def test_reference_coin_sweep_deterministic(n: int, seed: int) -> None:
    logits = make_logits(n, seed)
    indices = [sample_softmax_c(logits, float(coin)) for coin in coin_sweep(100)]
    assert all(0 <= i < n for i in indices)
    again = [sample_softmax_c(logits, float(coin)) for coin in coin_sweep(100)]
    assert indices == again


def test_large_vocab_like() -> None:
    logits = make_logits(50304, 42)
    for coin in coin_sweep(25):
        idx = sample_softmax_c(logits, float(coin))
        assert 0 <= idx < 50304


def test_extreme_logits() -> None:
    logits = np.array([-100.0, -50.0, 0.0, 50.0, 100.0, -100.0], dtype=np.float32)
    for coin in coin_sweep(30):
        idx = sample_softmax_c(logits, float(coin))
        assert 0 <= idx < len(logits)


def test_expf_is_float32() -> None:
    x = np.float32(88.0)
    assert expf(x) == np.float32(np.exp(x))


def test_very_negative_logits_do_not_hit_fallback() -> None:
    """Mirror of test_sampler.mojo: logits all below -100 (EOT-position regime).

    llm.c's raw expf gave 0 for every term, so every coin returned n-1.
    """
    n = 50257
    rng = np.random.default_rng(5)
    logits = (-110.0 - rng.random(n) * 110.0).astype(np.float32)
    argmax = int(np.argmax(logits))
    assert float(logits.max()) < -100.0
    # The unstabilised algorithm degenerates to the fallback for every coin.
    assert all(
        sample_softmax_llmc_original(logits, c) == n - 1 for c in (0.0, 0.5, 0.9)
    )
    for impl in (sample_softmax_c, sample_softmax):
        assert impl(logits, 0.0) == 0
        picks = {impl(logits, float(c)) for c in coin_sweep(40)}
        assert all(0 <= i < n for i in picks)
        # A coin of 0 lands on index 0; the argmax token carries the mass, so
        # high coins must not be pinned to the fallback token.
        assert impl(logits, 0.999) != n - 1 or argmax == n - 1


def test_extreme_negative_peaked_picks_argmax() -> None:
    n = 1000
    logits = np.full(n, -200.0, dtype=np.float32)
    logits[123] = -150.0
    for impl in (sample_softmax_c, sample_softmax):
        for coin in (0.1, 0.5, 0.99):
            assert impl(logits, coin) == 123


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_original_llmc_in_normal_range(seed: int) -> None:
    """Where raw expf does not underflow, max subtraction changes (almost) nothing.

    The two differ only by float32 rounding of cdf, so a draw can move only
    when a coin lands within ~1e-6 relative of a cdf boundary; allow a tiny
    mismatch fraction rather than exact equality.
    """
    logits = make_logits(2048, seed)
    coins = coin_sweep(400)
    old = [sample_softmax_llmc_original(logits, float(c)) for c in coins]
    new = [sample_softmax_c(logits, float(c)) for c in coins]
    # Every mismatch must sit at a cdf boundary: the float64 scaled coin is
    # within 1e-6 (relative) of the boundary cdf at the unstabilised or
    # stabilised pick.
    x = logits.astype(np.float32)
    cdf = np.cumsum(np.exp(x - x.max()).astype(np.float64))
    mismatches = 0
    for c, a, b in zip(coins, old, new, strict=True):
        if a == b:
            continue
        mismatches += 1
        target = np.float64(np.float32(c)) * cdf[-1]
        gap = min(
            abs(target - cdf[i]) / cdf[i] for i in (a, b, min(a, b) - 1) if i >= 0
        )
        assert gap < 1e-6, (float(c), a, b, float(gap))
    # Deterministic: 1 mismatch in 1600 draws over seeds 0-3 (seed 3).
    assert mismatches <= 1, mismatches


def test_python_port_matches_reference_in_underflow_regime() -> None:
    logits = (np.linspace(-220.0, -95.0, 4096)).astype(np.float32)
    for c in coin_sweep(64):
        assert sample_softmax(logits, float(c)) == sample_softmax_c(logits, float(c))
