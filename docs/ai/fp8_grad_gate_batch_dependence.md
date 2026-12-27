# The fp8 gradient gate that passed on one batch

`make verify-fp8-grads` passed when it was written (2026-07-10) and has been
red since 2026-10-22. No kernel regressed. The gate's thresholds had been fitted
to one 256-token batch, and that batch lived in an untracked file that was
later regenerated with different tokens. This document records how that was
isolated, why the old criteria could not be repaired by loosening them, and
what the gate measures now.

Date: 2026-12-26. Box: NVIDIA GB10 (sm_121), the machine the gate was
calibrated on. Branch `mojo-1.3`, on top of `c4c67df`.

## The symptom

The gate dumps all 148 parameter-gradient tensors after one forward+backward
step under an fp8 build and a bf16 build and compares them per tensor.

| | cosine min | relL2 median | relL2 max | depth violations | verdict |
|---|---:|---:|---:|---:|---|
| 2026-07-10, as codified (`low_precision_gotchas.md` FF1) | 0.9366 | 0.1742 | 0.4616 | 0 | PASS |
| `main` on Mojo 1.2 (`mojo_1_3_migration.md` section 3) | 0.7550 | 0.2451 | 0.6611 | 4 | FAIL |
| `mojo-1.3` HEAD before this change | 0.7545 | 0.1648 | 0.9667 | 4 | FAIL |

Ten tensors sat under the 0.93 cosine floor, led by `ln_1_gamma_layer01` at
0.7545. An earlier investigation on a different box (sm_120) attributed the
failure to hardware lineage; that cannot explain a failure on the box where
the thresholds were set.

## What it was not

Each of these was measured on the failing tree, on the gate's own batch.

- **Not nondeterminism.** Two runs of each dump binary are byte-identical
  across all 148 files (bf16 and fp8).
- **Not the comparer.** `git log -p tests/compare_grad_dumps.py` since FF1
  shows two changes, both stricter (a dead tensor fails; mismatched tensor
  sets exit 2). The thresholds were untouched.
- **Not the reference arm.** The bf16 dump against an fp32 dump: cosine min
  0.9569, median 0.9983. (It is not free of error either; see "Things this
  turned up".)
- **Not a wiring fault.** With all four `LLMM_FP8_SITE_*=0` the fp8 binary
  reproduces the bf16 dump byte for byte.
- **Not the requantize default.** `-D LLMM_FP8_STASH_LEGACY=1` gives the
  same summary to four decimals.
- **Not flash attention.** `-D LLMM_GEMM_ATTENTION=1` on both arms gives
  cosine min 0.7550, relL2 median 0.2451, max 0.6611: the Mojo 1.2 `main`
  numbers exactly. Flash moves the numbers; it does not move the verdict.

Per-site ablation, fp8 against bf16 on the gate's batch:

| build | cosine min | tensors <= 0.93 | relL2 median | relL2 max |
|---|---:|---:|---:|---:|
| fp8 (default) | 0.7545 | 10 | 0.1648 | 0.9667 |
| `LLMM_FP8_FWD_ONLY=1` | 0.7691 | 6 | 0.1453 | 0.9503 |
| `LLMM_FP8_SITE_QKV=0` | 0.9372 | 0 | 0.1140 | 0.3497 |
| `LLMM_FP8_SITE_ATTN_PROJ=0` | 0.8413 | 4 | 0.1574 | 0.5570 |
| `LLMM_FP8_SITE_FC=0` | 0.8041 | 1 | 0.1351 | 0.6779 |
| `LLMM_FP8_SITE_PROJ=0` | 0.7387 | 3 | 0.1648 | 0.7223 |

The tail is there with the fp8 backward switched off entirely, so it comes
from the forward, and most of it from the QKV site. That is a description of
where the error is, not of what changed.

## Root cause

The July toolchain is still in the pixi cache, so the 2026-07-11 tree
(`66e9fec`, documented as PASS with 0.9366 / 0.1742 / 0.4616 and fp8 loss
`5.289448`) could be rebuilt unmodified from `git archive`. Run against
today's files it fails:

| July binaries, today's `gpt2_124M_debug_state.bin` | value |
|---|---|
| bf16 loss / fp8 loss | 5.2530065 / 5.205296 |
| cosine min | 0.5974 |
| relL2 median / max | 0.2429 / 0.8716 |

Same code, same compiler, different answer, and a different loss: the input
changed. The model files are not it (the bf16 checkpoint is the exact
round-to-nearest-even image of the fp32 one, checked over all 124,475,904
weights). The debug state is. It is untracked, and
[`tiletensor_migration.md`](tiletensor_migration.md) section 2 records that
on 2026-10-22 this machine's copy "had been written by an older
`train_gpt2.py` with a different first batch" (stored loss 5.3544) and was
regenerated onto llm.c's batch (5.2700) to fix `make verify`. Nobody connected
that to the fp8 gate, which reads its tokens from the same file.

The old batch turned out to be the first 257 tokens of
`tiny_shakespeare_train.bin` (fp32 loss 5.356073 through the dump tool,
against the 5.3561563 recorded for the stale state); the current one is the
first 257 of `tiny_shakespeare_val.bin`. With a state file rebuilt from the
train tokens, the July binaries reproduce the July numbers to the last digit:

| July binaries, old batch (train tokens 0..256) | value |
|---|---|
| fp8 loss | 5.289448 |
| cosine min / median / max | 0.9366 / 0.9870 / 0.9993 |
| relL2 min / median / max | 0.0412 / 0.1742 / 0.4616 |
| depth violations | 0 |
| verdict | PASS |

So the gate went red on the day its batch was swapped, with no code change.
Today's code on the old batch gives cosine min 0.9383, relL2 median 0.1576,
max 0.3483, and fails only the depth criterion (2 violations at 2.02x and
2.24x against a 2.0x limit).

## Why the old criteria could not be saved

The margin on the calibration batch was 0.9366 against a floor of 0.93. Nine
256-token batches (five from the val shard, four from the train shard), same
healthy build:

| statistic, fp8 vs bf16 | range over 9 batches |
|---|---|
| worst per-tensor cosine | 0.675 .. 0.938 |
| tensors at or below 0.93 | 0 .. 15 |
| relL2 max | 0.348 .. 0.967 |
| depth violations (2.0x) | 1 .. 5 |
| relL2 median | 0.158 .. 0.209 |
| cosine median | 0.980 .. 0.989 |

One batch in nine passes criteria (a) and (b), and it is the one the
thresholds were fitted to. The bottom rows barely move; the top rows are
dominated by the batch.

The tensors in the tail are almost always `ln_1_gamma` and `ln_2_gamma`.
`dgamma[c]` is a sum over B*T tokens of `dout * normalized_input`, signed
terms that mostly cancel, so a fixed absolute error is a large fraction of
what survives. The same tensors lead the bf16-vs-fp32 comparison
(`ln_1_gamma_layer00`: cosine 0.9569, relL2 0.33) with no fp8 anywhere. And
the error is not a computation error in the usual sense: the fp8 forward
rounds weights and activations, so the two arms differentiate slightly
different functions. More tokens do not average that away (B=64, T=64: worst
cosine 0.927, relL2 median 0.119).

Loosening the floor until nine batches pass would put it near 0.6. Injected
faults (below) show what that buys: with a ×16 scale fault on one backward
operand, the fp8-vs-bf16 worst cosine on the gate's batch is still 0.7545,
set by the same healthy `ln_1_gamma_layer01`. The fault is underneath the
noise. On the old lucky batch the old gate did catch five of six such
faults, so it was a working gate there; it was never a gate on the batch.

## The fix

Two comparisons instead of one (`tests/compare_grad_dumps.py --criteria`).

**`backward`: fp8 against the same build with `-D LLMM_FP8_FWD_ONLY=1`.**
Both arms run the identical fp8 forward, so every difference is the
quantization of the four backward GEMM sites. This is the E5 forward/backward
split, used as the gate rather than as a one-off diagnostic. It is tight and
nearly batch-independent:

| statistic, fp8 vs fp8-forward-only | 9 batches B=4,T=64 | 5 batches B=4,T=1024 |
|---|---|---|
| worst cosine, LayerNorm gamma | 0.951 .. 0.988 | 0.955 .. 0.990 |
| worst cosine, every other class | 0.986 .. 0.993 | 0.989 .. 0.990 |
| relL2 median | 0.063 .. 0.082 | 0.043 .. 0.046 |
| worst relL2, gamma / other | 0.32 / 0.165 | 0.31 / 0.152 |
| worst depth spike outside gamma | 2.04x | none above 2x |

Criteria: per-tensor cosine > 0.97 (gamma > 0.90); relL2 median < 0.12 and
per tensor < 0.25 (gamma < 0.50); outside gamma, no layer above 3x the median
of its two neighbours in the same class.

**`reference`: fp8 against bf16**, bulk statistics only: cosine median > 0.96
and 10th percentile > 0.88; relL2 median < 0.30 and 90th percentile < 0.55.
Healthy worst values over the calibration set: 0.980, 0.932, 0.222, 0.382.
No per-tensor floor, no maximum, no depth criterion.

Both keep the NaN/Inf and all-zero checks. Thresholds sit 1.35x to 2.2x
outside the worst healthy value. All 14 dynamic-scale runs and all 4
static-scale runs at the calibrated shape pass both profiles.

### What it catches

`dump_grads_gpt2.mojo` takes `LLMM_DUMP_FAULT=site:role:layer:factor[:mismatch]`
and multiplies one operand's quantization scale: before the forward in a
static-scale build, and between forward and backward in a dynamic one (the
forward recomputes input and weight scales, so that is the only window, and
it is what the backward's requantize reads). The fault goes into both arms.

Dynamic scales, the gate's batch (B=4, T=64):

| fault | backward profile | reference profile | old criteria (a)/(b) on this batch |
|---|---|---|---|
| none | pass (cos min 0.9882) | pass | fail (0.7545 / 0.9667) |
| `qkv:input:5:2` | **fail** (spike 3.83x, relL2 0.264) | pass | unchanged: 0.7545 / 0.9667 |
| `fc:input:3:16` | **fail** (`fc_weight_layer03` 0.886) | pass | unchanged |
| `proj:input:6:16` | **fail** (`proj_weight_layer06` 0.868) | pass | unchanged |
| `qkv:input:0:16` | **fail** (`qkv_weight_layer00` 0.864) | pass | unchanged |
| `qkv:weight:0:16` | **fail** (0.893 gamma, 0.920 other) | pass | unchanged |
| `fc:weight:3:16` | **fail** (0.857 gamma, 0.956 other) | pass | 0.6962 / 1.279 |
| `attn_proj:weight:11:16` | **fail** (`ln_1_gamma_layer11` 0.41) | pass | 0.5112 / 1.116 |
| `fc:weight:3:2:mismatch` | **fail** (37 tensors) | **fail** (p10 0.854) | 0.6981 / 1.016 |
| `fc:weight:3:4` | pass (cos min 0.969) | pass | 0.6930 / 1.343 |
| `fc:weight:3:2`, `proj:weight:6:4` | pass | pass | within noise |
| `fc:weight:3:0.0625` | pass | pass | within noise |

"Unchanged" means the fault did not move the old summary at all: the worst
tensor was still the healthy one.

What the backward profile misses is small by construction. A weight scale 2x
to 4x too large clips only the handful of weights above amax/4, and a scale
up to 16x too small costs nothing because fp8 is floating point (a
power-of-two rescale inside the normal range is bit-exact). One fault is
batch-dependent: `attn_proj:weight:11:16` is caught on the gate's batch
through a single gamma tensor and passes on the old train batch (cosine min
0.9838).

The reference profile is the only one that can see a forward fault, since
both backward arms share the forward. It catches gross ones, measured on the
static-scale build at B=4, T=1024: `qkv:input:5:16` (cosine median 0.910,
relL2 median 0.424) clearly, and `fc:input:7:2:mismatch` (0.954, 0.326)
narrowly, against limits of 0.96 and 0.30. It does not see a mild forward
saturation (static `fc:input:3:16` on the tiled batch: 0.978, 0.222); the
per-GEMM kernel tests and the loss gates cover the forward. Sharpening the
forward side needs a different measurement than gradient dumps, such as
comparing activations site by site.

`make verify-fp8-grads-selftest` runs ten of these faults and requires the
comparer to exit 1 on each, so the claim "this gate can fail" is checked
rather than remembered.

## Things this turned up

- **`make verify-fp8-static-grads` was never green.** The entry that added it
  records `FAIL (close)` (cosine min 0.8933). It ran the static-scale build on
  the B=4, T=64 debug batch, but the static table is calibrated at B=4,
  T=1024, and the loss is a mean over B*T tokens: at B*T=256 every backward
  operand is 16x larger than calibrated, against a 2x safety factor. The
  `doutput` operands saturate. Backward profile, static scales: worst cosine
  0.59 .. 0.97 over nine T=64 batches, 0.962 .. 0.989 over four T=1024
  batches. The gate now runs at B=4, T=1024 on the first 4097 tokens of
  `tiny_shakespeare_val.bin` (the dump tool takes a token shard as a fourth
  argument), and `FP8StaticScaleD12`'s docstring says the batch shape is part
  of the calibration.
- **Tiling the debug tokens to T=1024 is not real text.** The dump tool's
  `[T] [B]` override repeats the 256 debug tokens. The model then copies, fp8
  hurts copying more than prediction (bf16 loss 3.673, fp8 3.893), and the
  static build fails the backward profile there (one `ln_1_beta` outlier at
  0.961). Use a shard for anything but shape reproduction.
- **bf16 gradients are about 3.5% short of fp32 in norm.** Per-tensor norm
  ratio bf16/fp32 on the debug batch: median 0.965, 94% of the 148 tensors
  below 1; the bf16 loss is 5.2484 against fp32's 5.2695. Unbiased rounding
  would not shrink nearly every tensor. Not investigated here; it does not
  bear on this gate, which compares fp8 to bf16.
  Followed up 2026-12-26 in
  [`bf16_gradient_norm_deficit.md`](bf16_gradient_norm_deficit.md): not a
  kernel bias. The bf16 checkpoint is the rounded image of the fp32 one, and
  fp32 arithmetic on the rounded weights reproduces the deficit; rounding
  `wte` accounts for nearly all of it.
- **Each dump now prints its batch.** `batch: B=4 T=64 x[0]=50256
  fnv1a=7526302298491001046` is the current debug batch. A different checksum
  means different tokens, and the reference comparison's numbers will move.

## Verification

All on the GB10, one process at a time; another tenant held the GPU and RAM
throughout, so nothing here is a performance statement.

| check | result |
|---|---|
| July tree (`66e9fec`) + old batch | reproduces 0.9366 / 0.9870 / 0.9993, 0.0412 / 0.1742 / 0.4616, loss 5.289448 |
| July tree + current batch | cosine min 0.5974, FAIL |
| dump tool default path after the changes | byte-identical to the dumps from `c4c67df` (148 files, fp8 and bf16) |
| shard argument vs a hand-built state file with the same tokens | byte-identical (148 files) |
| `make verify-fp8-grads` | backward pass (cos min 0.9882, relL2 median 0.0638, max 0.1615); reference pass (cos median 0.9871, p10 0.9477, relL2 median 0.1648, p90 0.3191) |
| `make verify-fp8-static-grads` | backward pass (0.9863, 0.0448, 0.1694); reference pass (0.9817, 0.9581, 0.2222, 0.2942) |
| `make verify-fp8-grads-selftest` | 10 of 10 faults caught |

Not verified: the gates on any other box (the sm_120 machine in
`fp8_multirank_nan_investigation.md` is the obvious one); the d36 static
table; whether the thresholds hold on batches outside tinyshakespeare.

## Reproducing

```sh
make verify-fp8-grads            # dynamic scales, debug batch
make verify-fp8-static-grads     # static scales, B=4 T=1024 from the val shard
make verify-fp8-grads-selftest   # injected faults must fail

# one fault by hand
LLMM_DUMP_FAULT=fc:weight:3:16 ./build/dump_grads_gpt2_fp8 /tmp/t
LLMM_DUMP_FAULT=fc:weight:3:16 ./build/dump_grads_gpt2_fp8_fwdonly /tmp/r
pixi run -e cuda python3 tests/compare_grad_dumps.py /tmp/t /tmp/r --criteria backward
```

To reproduce the old numbers, write a state file holding the 256-int32 header
of the current one (B=4, T=64) followed by tokens 0..255 and 1..256 of
`data/.tinyshakespeare/tiny_shakespeare_train.bin`, and run the dump binaries
from a directory where that file is `gpt2_124M_debug_state.bin`.

## AI use statement

Written with AI assistance (Claude Code, Fable 5.2 agent), directed by Evan Owen.
