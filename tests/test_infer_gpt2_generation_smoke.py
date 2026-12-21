import os
import subprocess

import pytest

# Coarse, direct regression guard for the f0da883 attention-softmax alignment
# bug (docs/ai/bf16_generation_misaligned_address_bug.md): runs the actual
# checkpoint-load + B=1 generation path a handful of times via the standalone
# infer_gpt2_bf16 binary and asserts none of them crash. This complements
# tests/test_attention_equivalence.py's kernel-level equivalence cases
# (bf16_seq_len_9_unaligned / bf16_seq_len_17_unaligned), which pin down the
# exact fault; this test instead exercises the full production path (real
# checkpoint, real tokenizer, real end-to-end forward) the way the crash
# actually happened. Kept short (few trials, short generation length) so it
# stays fast.
#
# Skips (does not fail) if the inference binary or a checkpoint aren't
# present — this is a smoke test on top of already-produced artifacts
# (`make build-infer-bf16`, a trained checkpoint), not something every CI
# environment is expected to have built/downloaded.

# Overridable so the same guard can run against a variant build, e.g. a rotary
# one: LLMM_SMOKE_BIN=build/infer_gpt2_bf16_rotary
# LLMM_SMOKE_CHECKPOINT=<rotary run>/model_*.bin pytest -k generation_smoke
_BIN = os.environ.get("LLMM_SMOKE_BIN", "build/infer_gpt2_bf16")
_CHECKPOINT = os.environ.get("LLMM_SMOKE_CHECKPOINT", "log124M/model_19552.bin")
_GEN_LENGTH = 24
_SEEDS = (1, 2, 3, 4, 5)


def _mojo_python_library_env() -> dict:
    env = os.environ.copy()
    if "MOJO_PYTHON_LIBRARY" not in env:
        lib_dir = ".pixi/envs/default/lib"
        if os.path.exists(lib_dir):
            for filename in os.listdir(lib_dir):
                if filename.startswith("libpython3") and (
                    filename.endswith(".dylib") or filename.endswith(".so")
                ):
                    env["MOJO_PYTHON_LIBRARY"] = os.path.join(lib_dir, filename)
                    break
    return env


@pytest.mark.parametrize("seed", _SEEDS)
def test_generation_does_not_crash(seed: int) -> None:
    if not os.path.exists(_BIN):
        pytest.skip(f"{_BIN} not built — run `make build-infer-bf16` first")
    if not os.path.exists(_CHECKPOINT):
        pytest.skip(f"{_CHECKPOINT} not present — no trained checkpoint to load")

    env = _mojo_python_library_env()
    cmd = [_BIN, _CHECKPOINT, str(_GEN_LENGTH), str(seed)]
    # GPT-2's byte-level BPE can legitimately decode to a partial multi-byte
    # UTF-8 sequence at a generation boundary; errors="replace" avoids a
    # spurious UnicodeDecodeError in the test harness for output we're only
    # scanning for crash/error markers, not validating byte-for-byte.
    res = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )

    if res.returncode != 0:
        print("STDOUT:")
        print(res.stdout)
        print("STDERR:")
        print(res.stderr)

    assert res.returncode == 0, (
        f"infer_gpt2_bf16 crashed (seed={seed}, exit={res.returncode}) — "
        f"possible regression of the f0da883 misaligned-address fix.\n"
        f"STDERR: {res.stderr}"
    )
    assert "CUDA_ERROR" not in res.stderr
    assert "generating:" in res.stdout


# End-to-end correctness guard for the stale-upper-triangle attention bug
# (docs/ai/attention_stale_upper_triangle_generation_bug.md): token-by-token
# generation walks T = 1, 2, 3, ..., and the persistent causal probability
# plane kept stale values from the previous (larger) T, so every sample was
# word salad while training/val loss looked fine. The crash test above cannot
# see that -- it only checks the exit code.
#
# Reference: Hugging Face `gpt2` (transformers, CPU fp32), sampled with the
# same xorshift* RNG (seed 1337) and the max-subtracted sample_softmax of
# max_gpt2_common.py, starting from <|endoftext|>. Its first 8 tokens are
# [51, 615, 396, 735, 5451, 198, 198, 1899]. Only the first 7 are pinned
# ("Tavistock Island\n\n"): at token 8 the coin lands close enough to a CDF
# boundary that TF32-vs-fp32 GEMM differences pick a different token (Mojo
# gives "For", HF "60"), after which the runs legitimately diverge. V10
# confirmed the cause is TF32 GEMMs, not flash attention: a NO_TF32 build
# matches HF 15/15 (second parametrization below), while a TF32 GEMM-attention
# build still emits "For". The
# earlier pin ("...Island\n<|endoftext|>After") was a sampler artifact: the
# raw-expf sampler's n-1 fallback returned <|endoftext|> whenever it
# underflowed, in the HF reference run and in llm.mojo alike. Pre-fix of the
# stale-upper-triangle bug, llm.mojo's fp32 output started "ToughTough things".
_FP32_BIN = "build/infer_gpt2"
_FP32_CHECKPOINT = "gpt2_124M.bin"
_HF_REFERENCE_PREFIX = "Tavistock Island\n\n"


# Built with -D LLMM_NO_TF32=1 (strict fp32 GEMMs; see the Makefile's
# build-infer-notf32). V10 verified it matches HF GPT-2 for all 15 tokens
# [51,615,396,735,5451,198,198,1899,1528,2084,198,198,15496,612,0] (smallest
# margin-to-error ratio ~94x), so the full text can be pinned.
_NOTF32_BIN = "build/infer_gpt2_notf32"
_HF_REFERENCE_FULL = "Tavistock Island\n\n60 days ago\n\nHello there!"


@pytest.mark.parametrize(
    ("binary", "prefix", "n_tokens"),
    [
        (_FP32_BIN, _HF_REFERENCE_PREFIX, "9"),
        (_NOTF32_BIN, _HF_REFERENCE_FULL, "16"),
    ],
    ids=["tf32-7-tokens", "no-tf32-15-tokens"],
)
def test_fp32_generation_matches_hf_reference(
    binary: str, prefix: str, n_tokens: str
) -> None:
    if not os.path.exists(binary):
        pytest.skip(
            f"{binary} not built — run `make build-infer` (or build-infer-notf32)"
        )
    if not os.path.exists(_FP32_CHECKPOINT):
        pytest.skip(f"{_FP32_CHECKPOINT} not present")

    res = subprocess.run(
        [binary, _FP32_CHECKPOINT, n_tokens, "1337"],
        env=_mojo_python_library_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    sample = res.stdout.split("generating:\n---\n", 1)[-1]
    assert sample.startswith(prefix), (
        f"fp32 generation diverged from the HF GPT-2 reference: {sample!r}"
    )
