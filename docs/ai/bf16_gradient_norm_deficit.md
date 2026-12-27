# The bf16 gradient-norm "deficit" against fp32

[`fp8_grad_gate_batch_dependence.md`](fp8_grad_gate_batch_dependence.md)
noted in passing that a bf16 build's gradients were about 3.5% short of an
fp32 build's on the debug batch, in nearly every one of the 148 tensors, with
a lower loss (5.2484 against 5.2695). Unbiased rounding error should scatter
around 1, so this looked like a truncating cast or a bf16 accumulation
somewhere in a kernel. This document records the investigation.

**Verdict: no kernel is biased, and nothing was changed.** The deficit is
real and reproducible, but it is a property of the *weights*, not of the
arithmetic. `gpt2_124M_bf16.bin` is the round-to-nearest-even image of
`gpt2_124M.bin`; the two builds therefore evaluate two slightly different
models. PyTorch, computing in strict fp32 on weights rounded to bf16 (no bf16
arithmetic anywhere), reproduces the deficit tensor by tensor to the third
decimal. 91% of the loss change comes from rounding one tensor, `wte`, in its
LM-head role.

Date: 2026-12-26. Box: NVIDIA GB10 (sm_121). Branch `mojo-1.3` at `9ca490f`.
Another tenant held the GPU throughout; nothing here is a performance
statement.

---

## The symptom

One forward+backward step, GPT-2 124M pretrained checkpoint, debug batch
(B=4, T=64), per-tensor gradient norm ratio against strict fp32
(`-D LLMM_NO_TF32=1`):

| arm | loss | median ratio | tensors below 1 | global-norm ratio | cosine min / median |
|---|---:|---:|---:|---:|---|
| fp32 strict | 5.270011 | 1 | | 1 | |
| fp32 TF32 (the default fp32 build) | 5.269519 | 1.0013 | 11% | 1.0005 | 1.0000 / 1.0000 |
| bf16 | 5.248359 | 0.9668 | 94% | 0.9822 | 0.9581 / 0.9984 |

By layer the bf16 ratio is U-shaped (`fc_weight`, layers 0..11: 0.978 0.967
0.963 0.959 0.959 0.963 0.955 0.961 0.957 0.973 0.989 0.992), and one tensor
goes the other way by a lot: `ln_f_gamma` at 1.856.

## Is it real

- **Deterministic.** Two bf16 dumps are byte-identical. Two fp32 dumps differ
  in low bits only (every per-tensor norm ratio and cosine is 1.0000).
- **Not TF32.** TF32 moves the loss by 5e-4 and the median norm by 0.13%, in
  the other direction. The fp32 arm is the fp32 it claims to be: strict fp32
  from `dump_grads_gpt2` against PyTorch strict fp32 gives ratio 0.9998 to
  1.0002 on every tensor, loss 5.270011 against 5.270008.
- **Not one batch, but not constant either.** Ten more batches (tinyshakespeare
  train at five offsets, FineWeb val at three; B=4 with T=64 or T=1024):

| batch | loss fp32 / bf16 | median ratio bf16/fp32 | below 1 | global norm |
|---|---|---:|---:|---:|
| debug (shakespeare val 0), T=64 | 5.2700 / 5.2484 | 0.9668 | 94% | 0.9822 |
| shakespeare 0, T=64 | 5.3562 / 5.3169 | 0.9886 | 91% | 0.9832 |
| shakespeare 5000, T=64 | 5.0415 / 5.0421 | 0.9670 | 80% | 0.9802 |
| shakespeare 50000, T=64 | 5.0917 / 5.0876 | 0.9916 | 90% | 0.9867 |
| shakespeare 100000, T=64 | 4.8837 / 4.8360 | 0.9780 | 95% | 0.9854 |
| shakespeare 200000, T=64 | 5.8553 / 5.8534 | 0.9936 | 59% | 0.9952 |
| shakespeare 0, T=1024 | 4.3679 / 4.3616 | 0.9845 | 75% | 0.9755 |
| shakespeare 100000, T=1024 | 4.4333 / 4.4209 | 0.9718 | 91% | 0.9744 |
| FineWeb 1000, T=64 | 4.3516 / 4.3428 | 0.9775 | 98% | 0.9856 |
| FineWeb 300000, T=64 | 4.5360 / 4.5412 | 1.0088 | 9% | 1.0050 |
| FineWeb 50000, T=1024 | 3.2924 / 3.3054 | 1.0253 | 26% | 1.0133 |

Every Shakespeare batch is short; two of three FineWeb batches are long. Sixteen
times more tokens (T=1024) do not shrink the effect. So: a real, signed,
batch-dependent difference of 1% to 3% that does not average out, and within
any one batch nearly all tensors move the same way.

That last property is what made it look like a bias, and it is not evidence
of one. All 148 tensors are driven by the same `dL/dlogits`, so any change to
the function moves them together. Six *random* (stochastic, exactly unbiased)
roundings of the fp32 weights to bf16, fp32 arithmetic, debug batch:

| rounding of all weights | loss change | median ratio | tensors below 1 |
|---|---:|---:|---:|
| nearest-even (what the checkpoint is) | -0.0357 | 0.9672 | 91% |
| stochastic, seeds 0..5 | +0.023 +0.035 +0.051 -0.016 -0.022 +0.043 | 1.016 1.013 1.018 0.990 0.991 1.009 | 13% 10% 7% 89% 76% 6% |
| toward zero | -0.0269 | 0.9623 | 98% |
| away from zero | +0.0222 | 1.0374 | 1% |

Nearest-even is one draw from a distribution that is centred near 1 and a
few percent wide, and each draw is lopsided across tensors.

## Root cause

**The two arms hold different weights.** Strict fp32 PyTorch
(`train_gpt2.py`'s `GPT`, loaded from `gpt2_124M.bin`), same debug batch:

| PyTorch arm | loss | median ratio vs fp32 | below 1 | global norm |
|---|---:|---:|---:|---:|
| fp32 | 5.270008 | 1 | | 1 |
| fp32 arithmetic, weights rounded to bf16 | 5.234296 | 0.9674 | 91% | 0.9806 |
| `autocast(bfloat16)`, fp32 weights | 5.266977 | 0.9803 | 88% | 0.9837 |
| autocast, rounded weights | 5.261399 | 0.9828 | 90% | 0.9824 |
| autocast, rounded weights, fp32 LayerNorm statistics | 5.257655 | 0.9739 | 93% | 0.9752 |
| llm.mojo bf16 (for comparison) | 5.248359 | 0.9668 | 94% | 0.9822 |

The second row has no bf16 arithmetic in it at all and shows the whole
effect, including the layer profile (`fc_weight`: 0.984 0.970 0.966 0.962
0.963 0.964 0.958 0.960 0.956 0.972 0.990 0.992) and `ln_f_gamma` at 1.863.
Stock autocast shows it too, because autocast casts the weight operand of
every matmul to bf16.

**Which weights.** With `delta = bf16(w) - w`, the first-order loss change is
`g . delta`, summed per tensor class from the fp32 gradient, and checked by
rounding only that class:

| rounded class | `g . delta` | measured loss change | median ratio |
|---|---:|---:|---:|
| `wte` | -0.03827 | -0.03269 | 0.9709 |
| `ln_2_gamma` | -0.00215 | -0.00211 | 0.9972 |
| `proj_weight` | -0.00114 | -0.00114 | 0.9994 |
| `ln_f_gamma` | +0.00071 | +0.00071 | 1.0018 |
| each of the other 12 | under 0.0005 in magnitude | agrees to 1e-5 | 0.998 .. 1.001 |
| all 16 | -0.04138 | -0.03571 | 0.9672 |

**Why `wte`, and why it does not average out.** GPT-2's final hidden state
is dominated by a component shared by every position: on the debug batch
`|h_t|` averages 231 and the mean over positions has norm 224 (87% of the
energy; the largest coordinate is dimension 496 at 193). The head computes
`logit[t, v] = h_t . wte[v]`, so rounding `wte` shifts logit `v` by
`h_t . delta[v]`, and because `h_t` is mostly the shared vector, that shift is
mostly the same number at every position: a fixed per-token logit offset
`b[v] = mean_t(h_t) . delta[v]`.

| logit change from rounding `wte` in the head, debug batch | rms |
|---|---:|
| total | 0.127 |
| position-shared offset `b[v]` | 0.116 |
| position-dependent remainder | 0.052 |

A bf16 ulp on a typical `wte` entry (about 0.1) is 0.0005, and 193 times a
fraction of that, summed over 768 coordinates, is a tenth of a logit. Applied
through the head alone this gives a loss change of -0.0327 (exact, the head is
linear); the shared offset by itself gives -0.0245. An offset that is the same
at every position is not noise over positions, which is why T=1024 does not
help: its effect is a weighted sum over which tokens the batch contains, hence
the sign that follows the corpus.

The gradient norms follow (inferred, not separately measured): the offset
changes `dL/dlogits` by the same vector pattern at every position. The norm of
`dL/dlogits` itself moves only 0.2%, but parameter gradients are sums over
positions, and a coherent change adds linearly where the rest adds in
quadrature.

## What it was not

Each of these was tested, not read.

- **Not the fp32 -> bf16 cast.** A probe kernel casting 1,048,576 fp32 values
  (262,144 exact ties, 262,144 one bit either side of a tie, the rest random
  over 17 decades) with `.cast[DType.bfloat16]()`, on the device and on the
  host, in an fp32 build and a bf16 build: 0 mismatches against PyTorch's
  nearest-even cast in all four. Truncation would have mismatched 523,291.
- **Not a kernel (bf16 accumulation, cuBLAS bf16 GEMM, the fused LayerNorm,
  GELU, classifier or embedding paths).** Compare the bf16 build against fp32
  arithmetic *on the same rounded weights*, so that the weight effect cancels
  and only the bf16 arithmetic is left:

| batch | median ratio, llm.mojo bf16 / PyTorch fp32 on rounded weights | below 1 | global norm |
|---|---:|---:|---:|
| debug | 0.9978 | 67% | 1.0016 |
| shakespeare 0 / 5000 / 50000 / 100000 / 200000, T=64 | 1.0101 / 1.0063 / 1.0024 / 1.0095 / 1.0150 | 12% / 18% / 26% / 12% / 7% | 1.0019 / 0.9979 / 1.0007 / 0.9990 / 1.0073 |
| shakespeare 0 / 100000, T=1024 | 1.0037 / 1.0056 | 12% / 13% | 0.9995 / 0.9988 |
| FineWeb 1000 / 300000, T=64 | 0.9908 / 0.9978 | 89% / 65% | 0.9969 / 0.9983 |
| FineWeb 50000, T=1024 | 1.0077 | 5% | 1.0082 |

  Medians from 0.991 to 1.015, eight of eleven above 1; global norm from
  0.9969 to 1.0082, six of eleven below 1; cosine minimum 0.9981 on the debug
  batch. This would have shown a one-sided error of about 1% or more in any
  op on the main gradient path. It cannot see a bias under about half a
  percent, or one confined to a few small tensors. What remains is the bf16
  rounding of activations, which is again a perturbation of the function and
  again moves the tensors of one batch together; PyTorch autocast differs
  from the same reference by a similar amount with the opposite lean (debug
  batch: 1.0100 to 1.0139).
- **Not the loss scale.** A wrong `1/(B*T)` seed or classifier scalar would
  multiply every tensor by one constant. fp32 matches PyTorch to 2e-4 per
  tensor, and the bf16 ratio is not constant across tensors or batches.
- **Not flash attention.** `-D LLMM_GEMM_ATTENTION=1`, bf16, debug batch: loss
  5.2530, median ratio against fp32 0.9715, against PyTorch fp32 on rounded
  weights 1.0026 (flash: 0.9978). The two attention routes sit either side
  of 1.
- **Not the optimizer.** `dump_grads_gpt2.mojo` calls `forward`,
  `zero_gradients`, `backward` and dumps; there is no update.

## Does it matter for training

**The 3.5% is not a per-step bias, and training cannot see it.** It measures
the distance between two fixed checkpoints. During bf16 training the forward
always runs on the rounded view, the gradient is the gradient of that
function (to the 1% shown above), and the offset pattern changes whenever
`wte` moves. Twenty fine-tuning steps from the pretrained checkpoint
(tinyshakespeare, B=4, T=256, lr 1e-4, clip 1.0, `make train-gpt2-124m-fp32`
and `-bf16`): the bf16/fp32 ratio of the logged pre-clip gradient norm ranges
from 0.919 to 1.234, median 1.008, below 1 on 9 steps of 20.

Even a constant factor would be invisible to the update. Global-norm
clipping at 1.0 was active on every one of those steps (norms 7 to 21) and
rescales the gradient to the threshold; below the threshold AdamW divides by
`sqrt(v)`, which carries the same factor (up to `eps = 1e-8`); Muon
orthogonalizes each matrix. A few-percent norm offset *is* visible in
anything that reads the raw norm: the `norm=` log field, the gradient
z-score, a clip threshold set close to the typical norm, and any comparison
of gradient norms between an fp32 and a bf16 run of a pretrained checkpoint.
Plain SGD would see it too; nothing here uses it.

**Gates.** `make verify` checks fp32 only (`test_gpt2.mojo` against the
PyTorch debug state: per tensor `maxdiff <= 0.01 + 0.05 * ref_maxabs`, L2
within 3x, per-step loss within 0.01, or 0.02 with TF32). No make target
compares bf16 gradients or losses with a reference; the fp8 gates compare
fp8 with bf16. A bf16 gradient gate would have to use a reference computed
on the rounded weights, because against the fp32 debug state a correct bf16
build is 3% off in norm and `ln_f_gamma` is 86% off.

## A separate thing this turned up

The same 20-step run shows bf16 fine-tuning behind fp32, and this has nothing
to do with the gradient norm:

| arm | train loss minus fp32, mean over 20 steps | val loss at step 10 | at step 20 |
|---|---:|---:|---:|
| fp32 | 0 | 3.9196 | 3.8811 |
| bf16 (default, nearest-even store) | +0.0462 | 3.9759 | 3.9109 |
| bf16, `-D LLMM_SR_MASTER=1` | +0.0104 | 3.9301 | 3.8920 |

Step 1 is level (-0.0045); steps 2 and 3 are +0.076 and +0.133. Stochastic
rounding of the master-to-bf16 store removes most of the gap, which points at
the known mechanism in `llmm/adamw.mojo`: at lr 1e-4 one AdamW step moves a
weight about a fifth of a bf16 ulp at 0.1, so the nearest-even view does not
move until the fp32 master has accumulated several steps. PyTorch autocast,
which rounds the same way inside each matmul, trails its own fp32 run by
+0.016 on average over 20 steps (different batch order, so not comparable
step for step). One run per arm on a shared GPU: an observation, not a
measurement of the size. From-scratch runs use larger learning rates
and were not examined here.

## Verification

| check | result |
|---|---|
| bf16 dump twice | byte-identical, 148 files |
| fp32 strict vs PyTorch strict fp32, 11 batches | median ratio 0.9999 to 1.0000, cosine 1.0000 |
| PyTorch fp32 on rounded weights vs fp32, debug batch | 0.9674 median, 91% below 1 (llm.mojo bf16: 0.9668, 94%) |
| same, 10 more batches | same sign as llm.mojo bf16 on 10 of 10; medians within 0.014 |
| per-class `g . delta` vs rounding that class | agree; `wte` carries -0.0327 of -0.0357 |
| cast probe, device and host, fp32 and bf16 builds | 0 of 1,048,576 differ from nearest-even |
| llm.mojo bf16 vs PyTorch fp32 on rounded weights, 11 batches | medians 0.991 to 1.015, both sides of 1 |

No source file changed, so no gate was re-run. The checkpoint is the
exact nearest-even image of the fp32 file: casting all 124,475,904 weights of
`gpt2_124M.bin` to bf16 with PyTorch reproduces `gpt2_124M_bf16.bin` with 0
mismatching elements. Not verified: any box
other than the GB10; checkpoints other than pretrained GPT-2 124M (a
from-scratch model has no large shared hidden component at init, so the
effect should start small; not measured); llm.c's bf16 build as a second
reference.

## Reproducing

There is no make target for an fp32 dump binary, so the fp32 arms were built
with the bf16 rule's command line minus the precision define; the PyTorch
arms ran under `pixi run -e cuda python3`.

```sh
make build/dump_grads_gpt2_bf16
pixi run mojo build -D WORLD_SIZE=1 -D LLMM_NO_TF32=1 -I . -Xlinker -lm \
    -o build/bb_fp32s dump_grads_gpt2.mojo
./build/dump_grads_gpt2_bf16 /tmp/g_bf16     # [T] [B] [tokens.bin] for other batches
./build/bb_fp32s /tmp/g_fp32
```

The comparison is, per tensor file, `norm(bf16) / norm(fp32)`. The PyTorch
side is `train_gpt2.GPT` with the 16 tensors of `gpt2_124M.bin` loaded in
file order, strict fp32 (`allow_tf32 = False`), and for the decisive arm

```python
for p in model.parameters():
    p.copy_(p.to(torch.bfloat16).float())    # weights rounded, arithmetic fp32
```

followed by one `loss.backward()`. The attribution is
`(p.grad * (p.to(torch.bfloat16).float() - p)).sum()` per tensor, taken from
the unrounded model.

## AI use statement

Written with AI assistance (Claude Code, Fable 5.2 agent), directed by Evan Owen.
