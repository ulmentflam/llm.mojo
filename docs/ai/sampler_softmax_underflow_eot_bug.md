# The sampler `<|endoftext|>` runs (expf underflow in `sample_softmax`)

A root-cause writeup of the generation bug where pretrained GPT-2 124M samples
filled up with `<|endoftext|>` tokens, and the fix merged from `sc/s1-sampler`
(verified by V10, wording and test follow-ups in `sc/s2-sampler`).

---

## The symptom

Generation from the pretrained `gpt2_124M.bin` (fp32, seed 1337) contained runs
of `<|endoftext|>` (EOT, token 50256): 27 of 63 sampled tokens in the X7 check
during the Mojo 1.3 migration. The token ids were identical on Mojo 1.2 and 1.3,
and the Hugging Face reference sampled with the same RNG also produced EOT at
token 7, so it was not a migration regression. The trained 124M checkpoint
(logits near +8) showed 0 EOT.

Before the fix (`s1_infer_before gpt2_124M.bin 24 1337`):

```
Tavistock Island
<|endoftext|>After being<|endoftext|>Image copyright AFP Image<|endoftext|>The top Republican<|endoftext|>Copyright by WCM
```

After the fix (`s1_infer_after gpt2_124M.bin 24 1337`):

```
Tavistock Island

For my primary studies of archaeology, I have studied the geography of a consistent
```

## Root cause

`sample_softmax` followed llm.c's `llmc/sampler.h`: `norm = sum(expf(logit))`,
`coin *= norm`, return the first index with `coin < cdf`, and `return n - 1`
if none. There is no max subtraction. float32 `expf` returns exactly 0 below
about -87.3. At EOT positions the pretrained model emits logits of -90 to
-222, so every term was 0, `norm` was 0, `coin < cdf` (0 < 0) never held, and
the loop fell through to the fallback `n - 1` = 50256 = EOT. Once EOT is in the
context, the next logits also stay near -88, so the run continued.

## How it was found

X7, the generation-equivalence check during the Mojo 1.3 migration, saw the EOT
runs on both toolchains and traced them to the sampler instead of the port. The
user's Mac agent then hit the same symptom independently, which prompted the
fix (user-directed).

## The fix

`llmm/sampler.mojo` (and the Python ports in `max_gpt2_common.py` and
`tests/_sampler_reference.py`) now:

1. find the max logit in float32;
2. compute `exp(x - max)` in float32 and widen each term to Float64;
3. accumulate `norm` and the running `cdf` as sequential Float64 sums over the
   same terms in the same order, so the final `cdf` equals `norm` bit for bit;
4. draw with `Float64(coin) * norm < cdf`.

Since `coin <= 1 - 2^-24` and `norm >= 1` (the max term is 1), the scaled coin is
strictly below the final cdf and the `n - 1` fallback is unreachable for finite
logits. It is still reached for NaN, all `-inf`, or any `+inf` logit
(`inf - inf = NaN`); an earlier comment said "only NaN", corrected in
`sc/s2-sampler`.

## Deliberate divergence from llm.c draws

The new sampler does not reproduce llm.c's draws bit for bit. In the normal
range (no underflow) the two differ only by float32 rounding of the old running
cdf, so a draw moves only when a coin lands within ~1e-6 relative of a cdf
boundary. Where llm.c underflows it was simply wrong (always EOT). The smoke
test pin ("...Island\n<|endoftext|>After") was itself the fallback artifact and
was re-derived against HF `gpt2` with the fixed sampler.

## V10's evidence

**Algorithm.** Edge cases run against the real Mojo `sample_softmax` and the
Python versions: one huge logit (1e30) returns that index; last token with zero
mass and the top coin returns n-2; n=1 returns 0; all `-inf`, one `+inf` and
any NaN return n-1 in both languages.

**TF32 token-8 analysis.** The smoke test could pin only 7 tokens under the
default build. V10 dumped full logits rows and compared with HF gpt2 (fp32 and
fp64, CPU), seed 1337:

| build | tokens 1-7 | token 8 | tokens 9-15 vs HF |
|---|---|---|---|
| default fp32 (TF32, flash attention) | match | 1890 "For" | diverged |
| TF32, `-D LLMM_GEMM_ATTENTION=1` | match | 1890 | diverged |
| `-D LLMM_NO_TF32=1` | match | 1899 "60" | 15/15 match |

The cause is TF32 GEMMs, not flash attention. The coin at t=8 is 0.4257583 and
HF's interval for 1899 is [0.4256467, 0.4258520), a margin of 9.4e-5. TF32 shifts
the cdf below index 1890 by +4.7e-4 (0.4229007 to 0.4233704), moving the coin
into 1890's interval. Under NO_TF32 the max |cdf - HF64| is 1e-6 or less at every
step through t=15 (6e-6 worst), and the smallest margin-to-error ratio is about
94x, at t=8. The 7-token TF32 pin itself has only 1.5x headroom at t=2 (margin
4.24e-4 vs TF32 cdf error 2.85e-4). The smoke test therefore keeps the 7-token
TF32 pin and adds a 15-token NO_TF32 pin
`[51,615,396,735,5451,198,198,1899,1528,2084,198,198,15496,612,0]`
("Tavistock Island\n\n60 days ago\n\nHello there!"), which skips until a
`build/infer_gpt2_notf32` binary exists.

**1/1600 mismatch analysis.** `test_matches_original_llmc_in_normal_range` over
seeds 0-3 x 400 coins has exactly one mismatch vs the old sampler: seed 3,
coin 0.959999, old=1942, new=1941. The true `coin*norm` is 1.57e-7 (relative)
below the f64 cdf through 1941, so new=1941 is correct; the old float32 running
cdf[1941] = 12769.459 was underestimated (exact 12769.464). Over 1000 seeds the
count is 190 of 400000, the worst seed 3. The test now asserts every mismatch
sits within 1e-6 of a cdf boundary.

**Mojo vs numpy exp.** The algorithm is identical across languages but the exp
primitive is not: Mojo's CPU float32 `exp` differs from numpy's by -1 to +4 ulp
(22% bit-equal in the normal range) and flushes to 0 below about -87.3 where
numpy returns denormals to about -103.9. Draws can differ only within ~2e-7 of a
boundary (or at coin == 0 with logits[0] - max in (-103.9, -87.3)). No
Mojo-vs-Python cross-check test exists; it would need new plumbing.

**Info: bias without the full fallback.** At step 13 of the HF seed-1337 run
the max logit is -97.3 and old vs new differ (14291 vs 15496). The old sampler
summed only the denormal-range terms there, so the underflow bias was not
limited to the all-zero fallback case.

## Verification

V10 reran `make lint`, `make check`, `make test-mojo` (406 passed, 0 failed,
test_sampler 9/9) and `make test-python` on the fix, and the bf16 smokes
produced varied text with 0 EOT in 64 tokens.

---

## AI use statement

Written with AI assistance (Claude Code, Sonnet 5.5 agent in a coordinated swarm), directed by Evan Owen.
