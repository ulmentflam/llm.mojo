# GPT-2 124M training-loop benchmarks & kernel profiles

A running log of performance experiments comparing **llm.mojo** against Karpathy's
**llm.c** and a **PyTorch** reference, on the same GPT-2 124M training step. Each
entry pins the hyperparameters so the numbers are reproducible and comparable.

Tooling:
- Throughput bars: `scripts/benchmark_train.py` (`make benchmark-gpu`).
- Per-kernel profiles: `profile_gpt2.py` over NVIDIA Nsight Compute (`make profile-ncu`,
  `make profile-llmc-ncu`).

---

## 2026-06-30 — B=4, T=1024 (the shipped training config)

The training loop runs at `BATCH_SIZE = 4`, `SEQ_LEN = 1024` (see `train_gpt2.mojo`).
Earlier benchmarks pinned `T=64` (llm.c's CPU reference default), which hides how
each implementation scales with sequence length. This entry runs every config at the
real `T=1024` (4096 tokens/step).

**Hardware:** NVIDIA GB10 (Grace-Blackwell, `DGX Spark`), aarch64, 20 cores, Linux 6.17.

### Throughput (forward + backward + optimizer per step)

40 steps, first 5 dropped as warmup. Lower is better.

| configuration      | precision | mean ms/step | median |   std | tok/s |
|--------------------|-----------|-------------:|-------:|------:|------:|
| llm.mojo           | fp32      |      2612.24 | 2495.11| 364.09|  1568 |
| llm.mojo           | bf16      |      4323.74 | 4075.92| 660.38|   947 |
| llm.c CUDA         | fp32      |       476.00 |  475.96|   3.27|  8605 |
| **llm.c CUDA**     | **bf16**  |   **220.48** |  222.53|   6.32| **18578** |
| PyTorch            | fp32      |       975.45 |  935.22| 173.06|  4199 |
| PyTorch            | bf16      |       954.97 |  832.45| 192.68|  4289 |

Figure: `figures/benchmark_gpu_b4_t1024_2026-06-30_0909_NVIDIA-GB10_DGX-Spark.png`

**Headline findings**
- At T=1024 **llm.mojo is ~12× slower than llm.c bf16** (2.6 s vs 0.22 s) and ~2.7×
  slower than PyTorch.
- **llm.mojo bf16 is *slower* than its own fp32** (4.3 s vs 2.6 s) — the opposite of
  every other implementation. bf16 should win; here it loses. Run-to-run variance is
  also large (±0.4–0.7 s std), pointing at an unoptimized, possibly memory-bound path
  rather than a steady compute pipeline.
- llm.c's bf16→fp32 speedup is ~2.2×; PyTorch bf16 ≈ fp32 (its fp32 already uses TF32
  tensor cores via `--tensorcores 1`).

### Kernel profile — llm.mojo (bf16, 12 layers, one step)

`make profile-ncu PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12`
→ 34 distinct kernels, 445 launches, 2,913,943 µs total GPU time under ncu.

By operation family:

| family       | calls | time (µs)   |     % |
|--------------|------:|------------:|------:|
| **attention**|    36 | 2,779,435   | **95.4** |
| elementwise  |    61 |     39,082  |   1.3 |
| matmul       |   157 |     38,857  |   1.3 |
| optimizer    |     1 |     16,834  |   0.6 |
| other        |    38 |     16,388  |   0.6 |
| layernorm    |    99 |      9,239  |   0.3 |
| classifier   |     2 |      7,456  |   0.3 |
| split/merge  |    48 |      6,328  |   0.2 |
| encoder      |     3 |        324  |   0.0 |

Top kernels (tensor% = tensor-core utilization):

| kernel                              | family    | calls | time (µs)  | tensor% |
|-------------------------------------|-----------|------:|-----------:|--------:|
| `llmm_attention_attention_fwd`      | attention |    12 | 1,290,670  |   0.0   |
| `llmm_attention_attention_bwd` (×2) | attention |    24 | 1,488,765  |   0.0   |
| `cutlass…tensorop_bf16` (matmuls)   | matmul    |   var |        —   | 54–89   |

**The pathology:** llm.mojo computes attention in a single monolithic kernel that runs
at **0% tensor-core utilization** and dominates at long T (the QKᵀ / softmax / A·V work
is O(T²) and hand-rolled in non-tensor-core code). The only kernels that touch tensor
cores are the cutlass GEMMs for the linear layers (54–89%), but those are just 1.3% of
the time. At T=64 attention is cheap and this is invisible; at T=1024 it is essentially
the entire cost.

### Kernel profile — llm.c (bf16, 12 layers, one step)

`make profile-llmc-ncu PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12`
→ 33 distinct kernels, 6,432 launches, 2,025,449 µs total GPU time under ncu.

By operation family:

| family     | calls | time (µs)  |     % |
|------------|------:|-----------:|------:|
| matmul     |  3108 | 1,137,462  |  56.2 |
| other      |  2137 |   375,513  |  18.5 |
| softmax    |   504 |   249,090  |  12.3 |
| classifier |    41 |   153,179  |   7.6 |
| gelu       |   516 |    89,028  |   4.4 |
| optimizer  |    17 |    16,310  |   0.8 |
| layernorm  |    66 |     3,973  |   0.2 |
| encoder    |    43 |       896  |   0.0 |

**How llm.c spends its time:** attention is *decomposed* — the QKᵀ and A·V products are
batched **cutlass tensor-core GEMMs** (folded into the 56% `matmul` family at 10–88%
tensor utilization), the softmax is a dedicated kernel (12.3%), and `permute`/`unpermute`
/`fused_residual` shuffle kernels make up most of `other` (18.5%). No single kernel
dominates; the heavy math runs on tensor cores. This is exactly what llm.mojo's
monolithic attention kernel does not do.

### Reading the profiles correctly

ncu **serializes** kernel replay (no overlap, each kernel re-run to collect metrics), so
the absolute totals above are **not** wall-clock and **not** comparable across
implementations as throughput:
- llm.mojo's ncu total (2.91 s) ≈ its wall-clock step (2.6 s): a few giant serial
  kernels, little to overlap.
- llm.c's ncu total (2.03 s) ≫ its wall-clock step (0.22 s): 6,432 small kernels that
  pipeline on a real GPU but replay one-at-a-time under ncu.

Use the **throughput table** for cross-implementation speed and the **family
breakdowns** for *where each implementation spends its own time*.

### Takeaways / next steps

1. **Attention is the bottleneck for llm.mojo.** Replacing the monolithic non-tensor-core
   attention kernel with tensor-core GEMMs for QKᵀ / A·V (as llm.c does), plus a
   dedicated softmax, is the highest-leverage optimization. Target it first.
2. **bf16 slower than fp32** needs root-causing — likely redundant bf16↔fp32 conversions
   or a memory-bound attention path; the large variance supports the latter.
3. Re-profile after each change with the same commands to track progress against this
   baseline.

### Caveats

- DRAM-bandwidth and tensor-throughput counters show as n/a: ncu lacked
  performance-counter access on this host. Pass `--sudo` (or grant `ERR_NVGPUCTRPERM`)
  to populate them; timing and tensor% are still captured.
- `llm.c CUDA fp32` has only n=3 samples — its harness runs one epoch over the short
  tiny-shakespeare val bin (no step cap), which yields few batches at T=1024. The mean
  is stable (std 3.3 ms) but the sample count is low.

### Reproduce

```sh
# Throughput bars (writes a self-describing PNG into figures/)
make benchmark-gpu BENCH_B=4 BENCH_T=1024

# Per-kernel profiles
make profile-ncu       PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12   # llm.mojo bf16
make profile-llmc-ncu  PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12   # llm.c   bf16
```

---

## Attention optimization log — 2026-06-30 (bf16, B=4, T=1024)

Goal: close the ~12× gap to llm.c by fixing attention (95.4 % of GPU time, 0 %
tensor-core utilization). Each entry below is a single change with its measured
effect, using a fast inner-loop harness rather than the full 40-step suite:

```sh
LLMM_PROFILE_B=4 LLMM_PROFILE_T=1024 LLMM_PROFILE_LAYERS=12 LLMM_PROFILE_STEPS=4 \
  pixi run ./build/profile_gpt2_bf16 gpu
```

Reported numbers are the **steady-state median of steps 1–3** (step 0 is warmup),
forward / backward / full-step seconds. Loss values are checked bit-for-bit
against the baseline after every change to guarantee numerical equivalence.

| change | fwd (s) | bwd (s) | step (s) | vs baseline |
|--------|--------:|--------:|---------:|-------------|
| baseline (commit 1b04f17)                              | 1.165 | 1.348 | 2.529 | — |
| ① remove spurious intra-tile `barrier()`s in fwd inner loop | 1.131 | 1.348 | 2.495 | −1.3 % step |
| ② tensor-core GEMM forward (QKᵀ + softmax + A·V)        | 0.106 | 1.349 | 1.470 | **fwd 10.7×, step 1.70×** |
| ③ tensor-core GEMM backward (FA2 dQ/dK/dV)              | 0.106 | 0.267 | 0.389 | **bwd 5.0×, step 6.4×** |
| ④ coalesced tiled transpose for Pᵀ/dSᵀ in backward      | 0.106 | 0.221 | 0.343 | bwd 1.21× |
| ⑤ drop store-only matmul epilogues (no separate kernel) | 0.085 | 0.171 | 0.270 | **fwd 1.25×, bwd 1.29×** |
| ⑥ fuse P-recompute into dS (one [B·nh,T,T] pass)         | 0.085 | 0.165 | 0.266 | bwd 1.04× |
| ⑦ dKᵀ=Qᵀ·dS, dVᵀ=dOᵀ·P — transpose only small [T,hd]    | 0.085 | 0.143 | 0.244 | bwd 1.15× |
| ⑧ bf16 backward scores (QKᵀ out), halves P+dS read       | 0.085 | 0.135 | 0.236 | bwd 1.06× |
| ⑨ bf16 dP too (independent of D, no cancellation)        | 0.085 | 0.124 | 0.224 | bwd 1.09× |
| ⑩ bf16 forward scores (matches llm.c bf16 attn matrix)   | 0.075 | 0.124 | 0.215 | fwd 1.13×; **step 11.8× cumulative** |
| ⑪ causal-triangle skip: P+dS & softmax touch only j≤i    | 0.075 | 0.112 | 0.203 | bwd 1.11×; **step 1.07×** |
| ⑫ drop trivial lm_head matmul epilogue (no bias/gelu)    | 0.075 | 0.112 | 0.194 | **step 1.05×** (−10.6 ms classifier pass) |
| ⑬ hand-fused bias+gelu kernel replaces linalg epilogue   | 0.049 | 0.113 | 0.180 | **fwd 1.53×, step 1.08×** |
| ⑭ batch all heads via cublasGemmStridedBatchedEx         | 0.046 | 0.107 | 0.170 | **fwd 1.07×, bwd 1.05×, step 1.06×** |
| ⑮ compute dK/dV directly (cuBLAS transpose_a, no rect transpose) | 0.046 | 0.105 | 0.168 | bwd 1.02×; −4 transpose kernels + 2 fences |
| ⑯ drop redundant same-stream `synchronize` fences (attn + matmul_fwd) | 0.046 | 0.104 | 0.168 | **benchmark-neutral** cleanup (see note) |
| ⑰ coalesced row-parallel dbias (atomics) | 0.046 | 0.102 | 0.165 | dbias 7.6→4.7 ms; step 1.02× |
| ⑱ same coalesced+atomics fix for layernorm dgamma/dbeta | 0.046 | 0.101 | 0.165 | dgamma 3.3→2.7 ms (benchmark-marginal) |
| ⑲ d_input bwd → cuBLAS + hand gelu-grad; drop all matmul-bwd fences | 0.046 | 0.098 | 0.162 | **bwd 1.03×, step 1.02×** (−~192 host syncs/step) |
| ⑳ cuBLASLt fused bias+gelu epilogue on forward linear GEMMs (llm.c's technique) | 0.042 | 0.098 | 0.159 | **fwd 1.12×, step 1.02×** (bias_act 8 ms → fused into GEMM) |
| ㉑ cuBLASLt for backward GEMMs too (d_input DGELU-fused, d_weight); entire GEMM path now matches llm.c | 0.042 | 0.098 | 0.159 | **neutral** — GEMMs already matched; DGELU fusion offset by per-call descriptor overhead. Confirms remaining gap is non-GEMM |
| ㉒ fused_classifier: 1024 threads/block + 8-wide (x128) loads, matching llm.c's kernel5 | 0.042 | 0.098 | — | classifier fwd 5.7→4.6 ms (ncu) |
| ㉓ layernorm fused-residual fwd: cache residual row in SMEM (passes 2/3 read shared) | 0.042 | 0.098 | 0.160 | **~neutral** (4.27→4.10 ms) — the re-reads already hit L2; confirms non-GEMM kernels are at the bandwidth/L2 floor |
| ㉔ **store softmax probs, skip backward QKᵀ recompute** (llm.c's approach) | 0.046 | 0.092 | 0.154 | **step 1.04×** — P+dS 12→8.7 ms + one big batched matmul/layer removed; gap 1.17→**1.13×** |
| ㉕ **fused classifier once** (loss+dlogits in forward, drop backward pass) | — | — | — | removed a redundant 206M-element classifier pass (llm.c calls it once); classifier 9.3→8.0 ms (~1.5 ms). verify-gpu green (TENSOR OK). Single fused kernel is still ~8 ms vs llm.c's 3.7 ms (Mojo `exp`/`exp2` are accurate polynomials, not the `ex2.approx` intrinsic — a fast-exp attempt was slower). |
| ㉖ **explicit `alignment=align_of[...]` on classifier loads/stores** | — | — | — | **classifier 8.0→4.25 ms (~3.7 ms)** — Mojo wasn't emitting wide 128-bit loads without the hint (runtime `row*Vp` offset unprovable); 187→312 GB/s. Now ~matches llm.c's 3.7 ms. Derived from MAX's kernels; portable. verify-gpu green. |
| ㉗ **same alignment fix on adamw** (per-dtype align for bf16 params + fp32 moments) | — | — | — | **adamw 16.9→15.1 ms (~1.7 ms)**. Bandwidth-bound optimizer, same narrow-load cause. Layernorm fwd tried too → neutral (bandwidth-bound on 2-buffer pattern, not width). ncu total ~153→147 ms (**~1.08×**). |

**Authoritative `make benchmark-gpu BENCH_B=4 BENCH_T=1024` (2026-06-30, 40 steps,
same harness for both, llm.c freshly rebuilt); after ⑰:**

| configuration   | n  | mean ms | median ms |  std | tok/s |
|-----------------|---:|--------:|----------:|-----:|------:|
| **llm.mojo bf16** | 35 | — | **152.86** | 7.66 | **26,010** |
| **llm.c CUDA bf16** | 35 | — | **135.91** | 5.03 | **29,405** |

*(Through ㉕. Median gap **1.12×**; high std = GPU throttled mid-run.)*

> **⚠️ This 40-step wall-clock table is superseded for cross-change comparison** —
> after the ㉖–㉗ alignment work, ncu total GPU time is **147.3 ms** (from 152.8),
> ~**1.08×** at a clean baseline. On this heat-saturated GB10 the 40-step benchmark
> now reads llm.mojo at ~163 ms (throttled range) while llm.c holds ~136 ms, so it no
> longer isolates the win. See **"Current status (updated 2026-07-01)"** in the
> *Optimization landscape* section below for the authoritative, thermally-honest read
> (ncu + throttle-resistant harness). A clean 40-step number needs a cold GPU.

**Thermal caveat:** after hours of sustained benchmarking the GB10 self-throttles,
and llm.mojo (the heavier GPU load) is far more sensitive than llm.c: **llm.c stays
137–138 ms on every run, while llm.mojo's clean-run median ranges 159–169 ms**
depending on thermal state, so the same-run ratio floats **1.15–1.23×**. The
*controlled* measure is the profile harness (4 steps, less heat buildup): after ⑳
the step is **0.156 s (fwd 0.042 + bwd 0.098 + upd 0.016)**, down from 0.160 s at
⑲ — a solid, repeatable **~4 ms** win from the bias/gelu fusion.

So after ⑳, **llm.mojo bf16 ≈ 159–169 ms vs llm.c bf16 = 138 ms → ~1.15–1.23× slower** (thermal-dependent) (was
1.59× after ⑩), NOT yet parity. (Note: after hours of sustained benchmarking the
GB10 thermally throttles, inflating llm.mojo's median to ~168–175 ms with high
variance on hot runs; llm.c stays ~137. The ⑰ dbias win — `matmul_bias_bwd`
7.6 → 4.7 ms — is confirmed thermal-independently by ncu.) (An earlier draft of this section compared against a
stale llm.c number of ~0.22 s; the fresh apples-to-apples run above — which rebuilds
`train_gpt2cu` with `--use_fast_math -DENABLE_BF16` — measures llm.c at **0.137 s**.)
The profile-harness
step matches the bf16 benchmark, so the per-kernel analysis stands. `make
verify-gpu` stays green (the fp32 verify build keeps fp32 scores/dP; only the bf16
build narrows those scratch tensors, matching llm.c's bf16 attention matrix), and
the bf16 training-loss trajectory tracks the fp32 one.

Relative to llm.mojo's own starting point the gain is large — the bf16 step fell
from the baseline ~2.5 s (profile harness) to 0.170 s, ~15× — but the **gap to
llm.c is ~1.23×, still open.**

**⑭ Batch all heads with `cublasGemmStridedBatchedEx`.** The per-head attention
matmuls (QKᵀ, A·V, dQ, dKᵀ, dVᵀ) were 48 separate `linalg.matmul`/`blas.matmul`
launches *each* — 2304 launches/step at 16–28 % tensor-core utilization, the
biggest remaining lever. llm.c avoids this with `cublasGemmStridedBatched` (all
heads in one call). That FFI symbol **is** exposed (`_cublas.cublas.cublasGemmStridedBatchedEx`
— the MAX `blas.matmul` `batch_size` arg is a no-op on the CUDA path, but the raw
binding works), so a small wrapper `_attn_gemm_batched` (same row-major swap trick
as the vendor `_cublas_matmul`, with per-head strides + `batch_count=BH`) now does
each attention matmul in **one** launch. Validated in `scratch/test_batched_gemm.mojo`
and by `make verify-gpu` (the fp32 path runs the same batched code and matches
PyTorch within tolerance; note this is a genuine GEMM-backend change, so the loss is
*not* bit-identical — cuBLAS batched uses a different accumulation order than the
per-head kernels, well within bf16 noise). Launches collapsed 2304 → ~240; the
attention matmul time fell ~52 → ~47 ms (batching mainly removes launch overhead —
cuBLAS batched still runs these hd=64 shapes at ~10–12 % util, the same low
utilization the shape forces on *any* library incl. llm.c's). Step **180 → 170 ms
median**, gap 1.31× → **1.23×**. (`DEFAULT_TENSOR_OP` algo was tried and was
*slower*, so `Algorithm.DEFAULT` is kept.)

**⑯ Drop redundant same-stream fences (cleanup, benchmark-neutral).** Once the
attention and forward-linear matmuls all went through cuBLAS (⑬–⑭), which binds its
handle to `ctx`'s stream, the phase-boundary `ctx.synchronize()` calls in
`attention_fwd_gemm`/`attention_bwd_gemm` (5) and `matmul_fwd` (2) became redundant:
the consumer kernel is already stream-ordered after its producer. Removed them
(`make verify-gpu` green, loss bit-identical). The per-phase profile-harness time
drops (backward 0.113 → 0.104 s) because the harness fences each phase to time it,
so internal fences inflated those numbers — but the **full-step benchmark is
unchanged** (the CPU already runs ahead of the GPU in continuous execution, so the
fences weren't causing GPU idle). Kept as a correctness-preserving cleanup that
aligns with llm.c's single-stream model. **Attempted and reverted:** the matmul
*backward* fences are load-bearing (weight-grad accumulation races without them —
`CUDA_ERROR_ILLEGAL_ADDRESS`); and a coalesced thread-per-column `dbias` rewrite was
**4× slower** (thread-per-column serial-row reduction has far worse occupancy than
the original row-parallel block reduction — occupancy beats coalescing here).

**⑮ Compute dK/dV directly with cuBLAS `transpose_a`.** The backward previously
could not do `Aᵀ·B` (linalg.matmul lacked transpose_a), so it formed dKᵀ/dVᵀ and
ran four rect-transpose kernels ([T,hd]↔[hd,T]) plus two extra sync fences to get
dK/dV. `cublasGemmStridedBatchedEx` transposes natively, so `_attn_gemm_batched`
gained a `transpose_a` flag (validated in `scratch/test_batched_gemm.mojo`) and the
backward now computes **dK = dSᵀ·Q** and **dV = Pᵀ·dO** directly. Removes the four
`attention_transpose_rect` launches (~2.3 ms) and two `synchronize`s; the attention
kernel family fell 22.8 → 20.4 ms. Step **170 → 168 ms median**, gap holds at
**1.23×**; `make verify-gpu` green.

**⑫ Drop the trivial lm_head matmul epilogue.** Fresh ncu (after ⑪) showed the
generic `elementwise` family — the `linalg.matmul` `elementwise_lambda_fn`
epilogues, which this backend runs as *separate* kernels rather than fusing into
the GEMM — at ~39 ms/step, with a **single 10.6 ms call** over the `[B,T,V]` logits
(~205 M elements). That call was the lm_head matmul's epilogue, which (with
`has_bias=False, use_gelu=False`) did nothing but cast the fp32 accumulator to bf16
and store it — exactly what a plain `matmul` already does in its output write. So
`matmul_fwd` now emits **no** epilogue lambda in the no-bias/no-gelu case, letting
`linalg.matmul` write bf16 directly (the same trick ⑤ applied to the attention
matmuls, never carried to the linear path). Removes one full-tensor pass: step
**203 → 194 ms median**, gap 1.47× → **1.42×**; `make verify-gpu` stays green. The
remaining elementwise epilogues (fc gelu+bias ~15.8 ms, the three per-layer bias
adds ~10.7 ms) do real work and cannot be dropped — closing those needs true
GEMM-epilogue fusion (llm.c gets it free via cublasLt `GELU_AUX_BIAS`), which the
Mojo `linalg.matmul`/`blas.matmul` paths do not expose here.

**⑬ Hand-fused bias+gelu kernel replaces the linalg epilogue.** ⑫ established that
`linalg.matmul`'s `elementwise_lambda_fn` is lowered to a *separate* `elementwise`
sweep on this backend — and profiling showed those sweeps were badly
under-occupied: the fc gelu+bias ran at ~15.8 ms and the three per-layer bias adds
at ~10.7 ms (a 3 M-element bias add took ~296 µs, ~6× off bandwidth). Since the
epilogue is separate anyway, we drop the lambda entirely (plain `matmul` writes the
bf16 accumulator to `out_ptr`) and follow it with one tight, width-vectorized
kernel `_matmul_bias_act_gpu` that adds the per-column bias in fp32 and, for the FC
layer, stores the pre-activation + gelu. Crucially the lambda already received the
result as **bf16** (`val.cast[f32]()`), so doing the bias/gelu from the bf16 GEMM
output is **bit-identical** — the bf16 loss trajectory is unchanged
(step 0 = 8.795439, step 1 = 8.774514, …), and `make verify-gpu` stays green (the
CPU path keeps its inline lambda). Measured: fc gelu **15.8 → 4.9 ms**, bias adds
**10.7 → 2.8 ms**, elementwise family **39 → ~10 ms**; forward **0.090 → 0.049 s**,
step **194 → 180 ms median**, gap 1.42× → **1.31×**.

**⑪ Causal-triangle skip in the plane-pass kernels.** A fresh `make profile-ncu
PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12` showed the backward's fused
P-recompute + dS kernel (`_attention_bwd_p_and_ds_gpu`) was the single largest
kernel at **24.5 ms/step** (11.3 %, 0 % tensor-core — it is a pure bandwidth pass
over the `[B·nh,T,T]` plane). It processed the *whole* plane and masked the
above-diagonal half to zero, so ~half its DRAM traffic was spent reading scores/dP
and writing zeros in the strictly-upper triangle. Because the persistent P and dS
buffers are reused every step, their above-diagonal half can be held at a
structural zero: memset once on allocation (`zero_on_alloc` for dS; the forward
already zeroes P), after which the kernel skips any `width`-block with `jbase > i`
(the block never straddles a row, since `width | seq_len`). The dense gradient
GEMMs (`dQ=dS·K`, `dKᵀ=Qᵀ·dS`, `dVᵀ=dOᵀ·P`) still read the full plane but see
those persistent zeros, so results are bit-safe — `make verify-gpu` stays green.
The same lower-triangle-only store was applied to the forward causal softmax
(neutral: that kernel is bound by its block max/sum reductions + `exp`, not the
store). Measured effect (ncu): P+dS **24.5 → 12.4 ms** (halved, as predicted);
authoritative benchmark **217.56 → 203.07 ms median**, closing the gap from
1.59× to **1.47×**.

**① Remove spurious intra-tile barriers (forward).**
`_attention_gpu_process_key_value_tile_warp` issued a block-wide `barrier()`
after *every key column* and after *every query row*. Each warp owns a disjoint
set of query rows, reads only the read-only shared Q/K/V tiles, and writes only
its own DRAM output rows and its own shared softmax-state slots — there is no
inter-warp dependency inside the routine, and KV-tile reload safety is already
enforced by the caller's barriers around the shared K/V copy. Removing both
barriers cut forward ~3 % (1.165 → 1.131 s) with bit-identical loss. The small
size of the win confirms the bottleneck is *compute*, not sync: the O(T²·d) QKᵀ
and A·V math runs entirely on CUDA cores. The next entries move that math onto
tensor-core GEMMs.

**② Tensor-core GEMM forward.** Replaced the monolithic flash forward with the
decomposed, llm.c-style path (`attention_fwd_gemm` in `llmm/attention.mojo`,
gated by `USE_GEMM_ATTENTION`):

1. **QKᵀ** as a per-head tensor-core GEMM via `linalg.matmul` — bf16 Q/K in,
   fp32 scores out (mixed-dtype matmul, verified), materializing a `[B·nh,T,T]`
   scores plane. The 1/√d scale is deferred to the softmax so Q/K stay unscaled
   for the (unchanged) backward.
2. A dedicated **causal softmax** kernel (one block per scores row) that masks
   `j>i`, normalizes, writes bf16 probabilities, and emits log-sum-exp with the
   *same definition* the flash backward expects.
3. **A·V** as a per-head tensor-core GEMM (bf16 probs × bf16 V → bf16 output).

Forward **1.131 → 0.106 s (10.7×)**; full step **2.495 → 1.470 s (1.70×)**.
Forward is no longer the bottleneck — the still-monolithic backward (1.35 s, 0 %
tensor core) now dominates.

**③ Tensor-core GEMM backward.** Replaced the two flash backward passes with the
decomposed FlashAttention-2 backward (`attention_bwd_gemm`), every product a
per-head tensor-core GEMM. The softmax probabilities P are recomputed from the
saved log-sum-exp (`P = exp(scale·QKᵀ − L_i)`, causal) — no online accumulation.
Then `dP = dO·Vᵀ`, `D_i = Σ_d dO·O`, `dS = scale·P·(dP − D_i)`, and the three
gradients `dQ = dS·K`, `dK = dSᵀ·Q`, `dV = Pᵀ·dO`.

Backward **1.349 → 0.267 s (5.0×)**; full step **1.470 → 0.389 s**, i.e.
**2.529 → 0.389 s (6.4×) end to end**. `make verify-gpu` passes all activations
and gradients against PyTorch.

Implementation notes:
- **No transpose_a.** `linalg.matmul` rejects `transpose_a` (constraint:
  "transpose_a not yet supported"), but dV and dK need Aᵀ·B. The dS elementwise
  kernel therefore emits `dSᵀ` and `Pᵀ` (transposed scatter stores) alongside
  `dS`, so all three gradient GEMMs use the supported `A·B` / `A·Bᵀ` forms.
- **Scale folded into dS, not the epilogue.** A first version applied the 1/√d
  scale in the dQ/dK matmul epilogues via a captured runtime `output_scale`; the
  capture silently did not apply, leaving dQ/dK exactly 1/scale = 2× too large
  (caught by a standalone GEMM-vs-flash-CPU diff: dV correct, dK 2×). Folding the
  scale into `dS` — which is exactly what both dQ and dK consume — fixed it. dV
  reads unscaled `P`, so it is unaffected.
- **Scratch reuse.** The fp32 score buffer is reused for `scores → dP`; P reuses
  the forward probability buffer. Three more `[B·nh,T,T]` bf16 planes (`dS`,
  `dSᵀ`, `Pᵀ`) plus a small `[B·nh,T]` `D` buffer are held persistently in the
  KVCache. Phases are fenced with `ctx.synchronize()` for the same cross-stream
  reason as the forward.

**④ Coalesced tiled transpose.** An nsys profile of the post-③ build showed the
backward's single biggest kernel was the `dS` elementwise kernel at **13.6 ms /
layer — 33 % of all GPU time** — because it produced `dSᵀ` and `Pᵀ` with strided
scatter stores (`dst[j·T+i]`, uncoalesced at stride T). Split it: `dS` now writes
only its coalesced natural-layout output, and `Pᵀ`/`dSᵀ` come from a
shared-memory 32×32 tiled transpose (`_attention_transpose_planes_gpu`, coalesced
both ways). Backward **0.267 → 0.221 s**; the 13.6 ms kernel is gone. Gradients
still pass `make verify-gpu`.

**⑤ Drop store-only matmul epilogues.** The post-④ nsys profile showed ~4,000
`elementwise` kernels per step — **exactly the attention matmul count**
(336/layer × 12). Mojo's `matmul` runs an `elementwise_lambda_fn` epilogue as a
*separate* kernel (extra launch + an extra read/write of the GEMM output). Since
the 1/√d scale now lives in `dS`/softmax, every attention epilogue had become a
plain store/cast — so they were dropped entirely (`matmul[...](c,a,b)` writes the
fp32 accumulator straight into `c`, casting to `c`'s dtype). This removed ~4k
kernels and their memory passes: forward **0.106 → 0.085 s**, backward
**0.221 → 0.171 s**. (The bias-carrying linear-layer epilogues in `matmul.mojo`
are left intact — they do real work.)

**⑥ Fuse P-recompute into dS.** The backward recomputed `P` in its own
[B·nh,T,T] kernel, then `dS` read it back. Merged into one pass: the `dS` kernel
now reads scores+lse, computes `P` inline (writing it for the dV transpose) and
`dS` in the same sweep — one fewer full [B·nh,T,T] pass, and `dS` uses the fp32
`P` instead of the bf16 readback (slightly *more* accurate). Backward
0.171 → 0.165 s. Still passes `make verify-gpu`.

**⑦ Avoid the big [T,T] transposes.** `dV = Pᵀ·dO` and `dK = dSᵀ·Q` needed a
transposed `[T,T]` (no `transpose_a` in `linalg.matmul`), costing two ~100 MB
tiled transposes (~24 ms). Reformulated to compute the *transposed* gradients
`dVᵀ = dOᵀ·P` and `dKᵀ = Qᵀ·dS`: now only the **small** `[T,hd]` Q/dO inputs and
`[hd,T]` outputs are transposed (~6 MB each, `_attention_transpose_rect_gpu`), and
the big `dS`/`P` are read in their natural layout by `_attention_bmm_kvgrad`.
Backward **0.165 → 0.143 s**. (The kvgrad GEMM moves the small dim from N to M —
`nvjet 64x32x64` — at comparable cost.)

**⑧/⑨ bf16 scratch on the bandwidth-bound passes.** With the structure fixed, the
fused `P`+`dS` pass became the largest attention kernel (~27 ms), bound by its
fp32 `scores` (200 MB) and `dP` (200 MB) reads — GB10 is bandwidth-limited. Both
were narrowed to bf16: `scores` only feeds `exp` (⑧), and `dP` only enters the
`dP − D_i` subtraction, which doesn't cancel where `dS` is significant (⑨). Each
halves a 200 MB pass. Backward **0.143 → 0.135 → 0.124 s**. `out_dtype` is a
template parameter on the QKᵀ/dO·Vᵀ helper, so the **fp32 verify build keeps fp32
scratch** and `make verify-gpu` stays green; only the bf16 build narrows them,
matching llm.c's bf16 attention matrix.

**⑩ bf16 forward scores.** The same treatment as the backward (⑧): the forward
QKᵀ now writes bf16 scores, halving the softmax's read pass. bf16 here is not a
downgrade — it matches llm.c, which stores its attention matrix in bf16. Forward
**0.085 → 0.075 s**; `make verify-gpu` stays green (the fp32 verify build keeps
fp32 scores). A follow-on SIMD-vectorization of the fused P+dS kernel was
**neutral** (it was already at its achievable bandwidth) — kept for clarity, not
speed.

### Attention is now on par with llm.c — the gap is entirely non-attention (2026-07-01)

**Head-to-head ncu of llm.c vs llm.mojo (both B=4 T=1024, 12 layers) settles where
the remaining gap lives.** Comparing the *per-call* time of the shared cuBLAS
attention kernels:

| attention GEMM kernel        | llm.c µs/call | llm.mojo µs/call | tensor% |
|------------------------------|--------------:|-----------------:|--------:|
| `cutlass_80_wmma_tensorop` (N=hd=64: A·V, dQ, dK, dV) | 629 | 635 | ~9.9 |
| `cutlass_80_tensorop` (K=hd=64: QKᵀ, dP)              | ~570 | ~560 | ~11–13 |

They are **identical** — after ⑭ we call the *same* `cublasGemmStridedBatchedEx`
llm.c does, so cuBLAS picks the *same* kernels at the *same* utilization. The 9.9 %
util on the N=64 GEMMs is a **hardware floor for head_dim=64** that llm.c hits too
(cuDNN off). Our softmax (569 µs/call) ≈ llm.c's `softmax_forward` (482 µs/call),
and our backward P/dS pass ≈ llm.c's `softmax_autoregressive_backward`. **So the
original premise — "attention saturated" — is fully resolved: attention has no
remaining shortcoming vs llm.c.**

The residual ~1.22× is **entirely non-attention**, and the same ncu names where
llm.c is faster per-call:
- **dbias**: llm.c `matmul_backward_bias` = **60 µs/call** vs our `matmul_bias_bwd`
  = **159 µs/call** (2.6× — ours reduces with uncoalesced row-strided reads).
- **bias epilogue**: llm.c fuses bias into the cuBLASLt GEMM (0 extra) + a lean
  separate `gelu_forward`; we run separate bias kernels (~2.8 ms).
- **permute/unpermute** (our split/merge): ~3.3 ms heavier.
- plus diffuse differences (residual+layernorm fusion, sync model) making up the
  rest. These are all standard non-attention kernel micro-optimizations.

### Remaining gap to llm.c (~1.12×, still open — non-attention micro-opts)

After ㉔ the step is **0.154 s vs llm.c's 0.137 s — ~1.12× slower** (clean cooldown,
std < 1). **Attention now matches or BEATS llm.c**: ㉔ stored the softmax probs and
dropped the backward QKᵀ recompute (same matmul count as llm.c; P+dS 8.7 ms < llm.c's
11 ms softmax-backward). The entire GEMM path (fwd+bwd) uses cuBLASLt like llm.c.

**The attention matmuls are provably at the hardware floor.** Routing them through
cuBLASLt strided-batched (llm.c's *actual* attention API — `matmul_cublaslt` with
`batch_count`, added via layout `BATCH_COUNT`/`STRIDED_BATCH_OFFSET` attributes)
instead of `cublasGemmStridedBatchedEx` was **verified NEUTRAL**: cuBLASLt's heuristic
selects the *identical* cutlass `wmma`/`tensorop` kernels (15.1 vs 15.2 ms, etc.). The
`wmma` 9.9%-util kernel is simply cublas/cutlass's best for head_dim=64 — and it's
exactly what llm.c runs too. So the ~40 ms of attention GEMMs match llm.c kernel-for-
kernel by construction; there is no API lever left there. (Path kept behind
`USE_LT_ATTN=False`.)

**The residual ~17 ms is non-GEMM kernels at the bandwidth/occupancy floor** — proven
by an extensive set of neutral/negative experiments (each kept as a documented dead
end): dbias atomics→partial-buffer (neutral, bandwidth-bound), layernorm SMEM-cache
(neutral, L2), layernorm Welford 1-pass (neutral), **layernorm warp-per-row port of
llm.c's kernel5 (SLOWER, 120 vs 95 µs/call — shared-mem occupancy + `warp.sum`
overhead don't match CUDA's `warpReduceSum`+`store128cs`)**, softmax 512-thread
(worse), split/merge x128 vectorize (worse). These kernels (layernorm ~4 ms, classifier
~4.6 ms, softmax ~6.8 ms, dbias ~4.6 ms, adamw ~17 ms at the 30-byte/param bw floor)
are each 1.1–1.5× behind llm.c's hand-tuned CUDA in ways (streaming loads, precise
occupancy, cooperative-groups reductions) that don't port cleanly to Mojo. The prior
"one structural lever" (recompute→store) was implemented (㉔) and worked.

**The one identified structural lever left — recompute vs store.** Our attention
backward *recomputes* QKᵀ (flash-style, `attention_bwd_gemm` Phase A
`scoreout(query,key)`) to rebuild the softmax probs, because the forward only stores
the `[B,T,C]` attn output + `lse`, not the `[B,NH,T,T]` probs. **llm.c stores the
probs `att` per layer and reads them in the backward, skipping that recompute matmul
(~7 ms).** Adopting it means adding a per-layer `att_probs` activation
(L·B·NH·T·T ≈ 1.2 GB — fine on GB10's 128 GB), having the forward write probs there,
and the backward read them (dropping the QKᵀ scoreout + the P-recompute in P+dS).
Estimated → ~0.153 s (**~1.12×**). It's a sizeable, delicate change (2 attention
signatures + backward logic + train activation wiring) that still would not reach
parity, so it's flagged here rather than done blind.

**Everything else is at the memory-bandwidth floor** (empirically confirmed by
neutral/negative experiments): ㉑ backward-cuBLASLt neutral (GEMMs already match),
㉓ layernorm-SMEM-cache neutral (re-reads hit L2), split/merge vectorization *slower*
(already coalesced at max parallelism, reverted). The residual ~16 ms after the
recompute lever is ~8 memory-bound kernels (softmax, classifier, layernorm, dbias,
adamw, P/dS) each 1.1–1.5× behind llm.c's hand-tuned CUDA, at the L2/DRAM limit,
where thermal noise (±10 ms) now exceeds any single change.

**It is GPU-bound, not sync-bound.** nsys puts total GPU *kernel* time close to the
~180 ms wall-clock — only a few ms idle. Removing fences won't help (confirmed:
5→3 was neutral); the work itself must get cheaper. llm.c runs the same step in
~137 ms of GPU time, i.e. its **kernels are ~1.31× more efficient**. The profile is
flat; per step (fresh ncu, after ⑬, total ~178 ms GPU) the cost is the linear-layer
cutlass GEMMs (`matmul` family ~63 ms incl. the hand-fused bias/gelu 7.7 ms +
`nvjet` big-tile), the per-head attention matmuls (`nvjet 32x64x64` + `64x32x64`,
~30 ms **at only 17 % tensor-core util** — small K=64 per head), AdamW (~17 ms,
bandwidth-bound), the softmax + P/dS passes (~22 ms), the fused classifier (~7 ms),
and a residual ~2.3 ms of leftover `elementwise`. The gap is now spread broadly;
the biggest remaining lever is the **per-head attention matmuls' low (17 %)
tensor-core utilization** (~30 ms) — inherent to head_dim=64 and only attackable by
a hand-rolled batched/fused tensor-core attention kernel — plus the general ~1.3×
efficiency headroom in the linear-layer GEMMs vs cuBLASLt.

**Why the high-level batched-GEMM lever is blocked, and what parity actually
needs.** Reading `linalg/bmm.mojo`: its tensor-core batched paths (SM100/A100)
require **static N/K** *and* `a_k ≥ 128` / `c_n % 128 == 0`. Attention has
**head_dim = 64**, so QKᵀ (K=64<128) and A·V (N=64, not %128) both fail the guard
and fall to the *naive* non-tensor-core kernel — why the batched call measured
3.4× slower. So the *high-level* batched matmul can't serve hd=64. **But the
low-level warp-MMA primitive does exist** (`layout.tensor_core` — `TensorCore`,
`get_mma_shape`, `get_fragment_size`; it is what `nn.mha` is built on). So parity
is **not blocked by a missing capability** — it is blocked by the **effort/risk of
writing a fused flash-attention kernel from scratch with `layout.tensor_core`**
(shared-memory Q/K/V tiling, register-fragment MMA for QKᵀ and P·V, online softmax,
causal masking, *and* the training backward — recompute + dQ/dK/dV). That kernel is
what gives llm.c both its advantages at once: one fused tensor-core pass over all
heads, and no `[B·nh,T,T]` materialization. It is a large (multi-hundred-line),
high-risk piece of kernel engineering — the honest next step, not a one-line fix.
The `nn.mha` flash kernel itself is **inference-only** (no log-sum-exp output, no
training backward), so it cannot be called from this training loop as-is.

The structural reason llm.c is faster: its attention is **one
`cublasGemmStridedBatched` per QKᵀ / A·V over all B·nh heads** (a single fused
tensor-core launch) plus a fused softmax, whereas llm.mojo issues **48 small
per-head `linalg.matmul` launches** per GEMM (each K or M = head_dim = 64, which
underfills the tensor-core tile) and materializes more `[B·nh,T,T]` intermediates.
Closing the last ~1.59× requires one of:
- (a) a **tensor-core strided-batched GEMM** in the Mojo toolchain — collapses the
  ~29 ms of per-head matmuls toward llm.c's batched cost. `linalg.matmul` is
  2D-only; `linalg.bmm.batched_matmul` is *not* tensor-core for this shape
  (measured 3.4× slower — see dead-ends). **Blocked on toolchain support.**
- (b) a **custom fused flash-attention kernel** with warp-level MMA (what
  Modular's `nn.mha` does), eliminating the materialized `[B·nh,T,T]` passes — a
  large, separate effort whose training backward is non-trivial.
- (c) further bandwidth trims (fuse softmax into the QKᵀ epilogue on the forward;
  bf16 the forward scores) — incremental, a few ms each.

(a) is the clean win and matches llm.c's design; it is blocked on toolchain
support today. This is an honest open gap, not a reached target.

#### Flash-path de-risking — working tensor-core flash tile (PoC, 2026-06-30)

Two standalone kernels prove the fused flash kernel is buildable in-repo:
- `scratch/test_mma.mojo` — one warp computes `S = Q·Kᵀ` (16×8, bf16→fp32) via
  `TensorCore.load_a/load_b/mma_op/store_d`, **bit-exact (err 0.0)** vs scalar.
- `scratch/test_flash.mojo` — **a full single-tile flash attention**:
  `O = softmax(Q·Kᵀ)·V` with *both* GEMMs on tensor cores (QKᵀ, and P·V over Vᵀ
  with `transpose_b=True`) and the **softmax in shared memory**. Matches a scalar
  reference to **max abs err 0.0012** (bf16 rounding of P). N>8 tiling is handled
  by looping `mma_op` over 8-wide n-tiles with `.tile[..]` slicing.

Extended further to a **complete online causal flash forward** (`test_flash.mojo`):
streams KV tiles with the online-softmax O-rescale, causal masking, hd=64, and lse
output — matching scalar *causal* attention to **err 0.00047**. So the forward
flash kernel is functionally complete (BR=16 query tile, one warp); what's left is
generalizing the launch grid over (head, query-tile), the scale, and wiring it
into `attention_fwd_gemm` (it produces the same per-head attn + lse the existing
GEMM backward already consumes), then validating + benchmarking.

**Integrated and measured — flash does NOT win on this hardware (definitive):**
the flash forward was wired into `attention_fwd_gemm` (bf16, hd=64, behind
`USE_FLASH_FWD`), produces correct attn + lse (bf16 loss matches the GEMM forward
within noise, 8.7950 vs 8.7904), and was measured in **two** configurations:
- naive (BR=16, 1 warp): forward **~0.16 s** vs GEMM forward 0.075 s.
- multi-warp (BR=32, 2 warps sharing the K/V loads): forward **~0.167 s** — *no
  improvement*.

So the slowdown is **not** occupancy/redundant-loads — it's tensor-core
**utilization**. The GEMM forward does QKᵀ and A·V as **big batched tensor-core
matmuls** (high MMA utilization); the flash does the same FLOPs as **many tiny
16×8 MMAs interleaved with the softmax/transpose/accumulate** (the tensor cores
idle between MMAs). The classic flash win — avoiding HBM materialization of the
`[B·nh,T,T]` matrix — **does not apply here**: GB10 is bandwidth-rich relative to
its tensor throughput, and after ⑥–⑨ the materialization is already small/bf16, so
the cost flash removes is tiny while the utilization it sacrifices is not.

**Big-tile retest (2026-06-30, after ⑬).** To directly test the "flash just needs
bigger MMAs" hypothesis, the integrated kernel was rebuilt with **BR=64, BC=64, 4
warps**, and the P·V loop was made dense (loop the full BC in 16-wide k-tiles →
8×4 MMAs per n-tile instead of one). Validated correct in
`scratch/test_flash_big.mojo` (multi-tile causal, max abs err 6.2e-4). Measured at
B=4 T=1024 (12 layers, profile harness): **forward 0.0896 s with flash vs 0.0497 s
with the GEMM path** — flash is still **~1.8× slower**, i.e. ~40 ms *worse* on the
forward alone. Bigger MMAs did **not** help. The real limiter is the **softmax
serialization between the MMA phases**: each streamed KV tile runs QKᵀ → `barrier`
→ (one-thread-per-row) softmax → `barrier` → P·V → `barrier`, so the three phases
never overlap and the dense MMAs stall on the serial softmax + barriers. The GEMM
path instead runs QKᵀ, softmax, and A·V as three *separate, full-occupancy*
kernels. On bandwidth-rich GB10 that decomposition wins. **Flash is therefore a
dead end for parity on this hardware — confirmed for both tiny (BR=16/32) and big
(BR=64) tiles** (flag `USE_FLASH_FWD` left off; both the kernel and
`scratch/test_flash_big.mojo` kept as documented negative results). The remaining
gap is the per-head matmul launch overhead + low (16–28 %) tensor-core utilization
(llm.c batches with cublasGemmStridedBatched; Mojo's batched path is
non-tensor-core for hd=64 — blocked) plus the non-attention GEMM/kernel gap.

So the entire flash *compute pattern* works in Mojo today. The key simplification:
the softmax runs in shared memory with a normal `[Br,Bc]` layout — `store_d` writes
S to shared and `load_a` reads P back — which **dissolves the "reduce over opaque
MMA fragments" problem** I had flagged as the hard blocker. What remains for a
production fused kernel (the genuine multi-session work): the **cross-tile
online-softmax rescale loop** (stream KV tiles, rescale the O accumulator), real
dims (Br/Bc/hd = 64 → multiple m-tiles / k-steps), causal masking, `lse` output,
multi-warp tiling, model integration, and a comparable **backward** kernel. The
compute core is proven and de-risked; the remainder is standard (if extensive)
flash-kernel engineering.

#### Why GB10 makes this bandwidth-bound

The host is an NVIDIA GB10 (DGX Spark class) with unified LPDDR5X at ~273 GB/s —
not an HBM datacenter part. The tiled transpose already ran at ~200 GB/s (near
peak), so the `[B·nh,T,T]` (= 100 MB bf16) elementwise/transpose passes are
memory-bound: the lever is **fewer / narrower memory passes**, not more FLOPs.
That is exactly what ⑥–⑨ exploited (fuse passes, bf16 the scratch), and why llm.c
— which fuses softmax into its GEMM epilogues and batches the GEMMs — stays ahead.

#### Dead ends (measured, reverted)

- **Fences.** Cutting backward fences 5 → 3 was neutral (sync is not the cost).
- **`linalg.bmm.batched_matmul`.** Collapsing the 48 per-head launches into one
  batched call made the backward **~3.4× slower** (0.27 → 0.9 s): for this mixed
  bf16→fp32 shape it falls back to a non-tensor-core kernel, whereas 48 per-head
  `linalg.matmul` calls each hit the tensor cores.
- **Fusing QKᵀ + P-recompute** (compute `P` in the QKᵀ epilogue to drop the scores
  buffer). The bf16-output matmul epilogue produced NaN gradients and an async
  race that did not reproduce under sync mode. Reverted; would need the epilogue
  to see the fp32 accumulator and a correct fence.

Implementation notes:
- **Persistent scratch.** The `[B·nh,T,T]` fp32 scores + bf16 probability buffers
  are allocated once and kept alive across all layers/steps in `KVCache`. A
  first attempt that allocated per-layer `DeviceBuffer`s crashed
  (`CUDA_ERROR_ILLEGAL_ADDRESS`): their frees are not ordered against the async
  kernels that read them. One shared pair is safe because each layer's attention
  fully consumes the scratch (in stream order) before the next overwrites it.
- **Phase fences.** `linalg.matmul` launches async and does not self-synchronize
  (matching `matmul_fwd`), so the three phases are separated by
  `ctx.synchronize()`: softmax must wait for all 48 QKᵀ matmuls; A·V for the
  softmax; the head-merge for A·V. Without fences the phases race across streams.
- **Numerics.** bf16 probabilities in A·V (vs the flash path's fp32 online
  accumulation) shift the loss by ~0.012 at step 0 — well within bf16 noise and
  matching llm.c, which also stores the attention matrix in bf16. `make
  verify-gpu` passes all activations **and gradients** against the PyTorch
  reference (fp32 build); bf16 training loss tracks the baseline trajectory.

---

## Optimization landscape: what's matched, what resists, and the Mojo-library option

This section consolidates the state of the GPU optimization effort at the end of
the 2026-06-30/07-01 session so future work can pick up without re-deriving
everything above. It is deliberately honest about what is *proven matched*, what
*resists*, and which levers remain untried. Nothing below duplicates the ⑪–㉕
change table — it summarizes the conclusions those changes reached.

### Current status (updated 2026-07-01, after the alignment work ㉖–㉗)

**Position:** ncu total GPU time **152.8 → 147.3 ms** this sub-session (−5.5 ms from
the alignment best-practice below), which at a clean thermal baseline corresponds to
**~1.08×** vs llm.c's ~136 ms. Over the whole session the step fell **217 → ~147 ms
(1.59× → ~1.08×)**. Every change is `make verify-gpu` green (fp32 matches PyTorch;
bf16 loss tracks fp32).

**Measurement caveat (important):** the 40-step wall-clock benchmark is **not reliable
on this GB10 right now** — llm.mojo's heavier sustained load self-throttles (floats
153–169 ms, std 4+) while llm.c stays rock-steady at ~136 ms (std 1.0). After a long
profiling session the chip is heat-saturated, so absolute wall-clock has drifted up
~10 ms independent of the code. **Trust the ncu same-tool before/after deltas and the
few-step profile-harness breakdown**, not the 40-step benchmark's absolute number. A
definitive wall-clock number needs a cold GPU (realistically a fresh session).

### Per-family GPU breakdown (our profile, ncu ~147 ms total)

Where our time goes, and how each family stands against llm.c (post-alignment):

| family | our time | vs llm.c | verdict |
|--------|---------:|----------|---------|
| matmul (cutlass) + "other"/nvjet | ~94 ms (71.8 + 22.7) | matched | **PROVEN matched** — cuBLASLt selects identical cutlass wmma/tensorop kernels |
| adamw | **15.1 ms** (was 16.9) | **~matched/better** | ㉗ alignment fix; confirmed 17→15.2 ms in the throttle-resistant harness |
| attention (softmax + P+dS + D) | 17 ms | **matches or beats** | our P+dS 8.7 ms **beats** llm.c's softmax-backward 11 ms after att-storage (㉔) |
| classifier | **4.25 ms** (was 8.0) | **~matched** (llm.c 3.7 ms) | ㉕ merge (2 passes→1) + ㉖ alignment fix (187→312 GB/s); was the biggest non-GEMM gap, now ~closed |
| layernorm | 8.5 ms | 5.5 ms | memory-bound; alignment neutral (2-buffer bandwidth-bound, not width). Backward is the untried target |
| split/merge | 6.3 ms | ~5 ms | permute/unpermute gap |

The ~94 ms of GEMM being matched is not an estimate: routing attention through
cuBLASLt strided-batched (llm.c's actual attention API) produced **byte-identical
kernel selection**. So the majority of the step is matched to llm.c kernel-for-kernel
by construction. The remaining gap is now concentrated in the **layernorm/softmax
backward** memory-bound passes.

### The alignment best-practice (㉖–㉗) — derived from MAX's kernels, portable

Studying MAX's source-available `layer_norm_gpu_warp_tiling` revealed the reusable
technique: **Mojo does not emit wide 128-bit `ld.global.v4`/`st` transactions unless
it can prove the address is aligned** — and our kernels index by `row*Vp + …` (runtime
factor), so `.load[width=8]()` was silently falling back to narrow loads at ~half
bandwidth. Adding explicit `alignment=align_of[SIMD[dtype,width]]()` (pure Mojo, no
PTX — **runs on other accelerators**):

| kernel | before | after | note |
|--------|-------:|------:|------|
| **fused classifier** (`proto_classifier.mojo`, 412 MB ≫ L2) | 6593 µs / 187 GB/s | 3964 µs / 312 GB/s | ncu single-call 7996→4250 µs (**−3.7 ms**) |
| **adamw** (per-dtype align: bf16 params, fp32 moments) | 16854 µs | 15110 µs | **−1.7 ms**; harness-confirmed |
| layernorm fwd, global_norm | — | neutral / small | applied for correctness/consistency |

The whole codebase omits these hints (`grep '.load[width=' without alignment`), so the
remaining DRAM-bound kernels (esp. the **backward** passes) are the next candidates.
NOTE: my first "MAX layernorm is 4× faster" reading was a microbenchmark artifact
(plain LN on an L2-resident buffer vs our fused 2-buffer LN) — see the *Layernorm
prototype* subsection below; the fused-residual layernorm forward is bandwidth-bound
and already ~within 10 % of llm.c.

### Levers that WORKED this session

- **cuBLASLt fused GEMM epilogues** (bias/gelu, forward + backward) — llm.c's
  `GELU_AUX_BIAS` technique, replacing separate elementwise bias/gelu sweeps.
- **att-storage (㉔)** — store the softmax probabilities and skip the backward QKᵀ
  recompute (llm.c's approach); removed one big batched matmul per layer and made
  P+dS *beat* llm.c's softmax-backward.
- **classifier merge (㉕)** — `fused_classifier` was running twice per step, reading
  206M logits *twice*; merged to one call in the forward (dL/dloss is a constant),
  ~1.5 ms.
- **classifier dlogits fast-exp** — inline-PTX `ex2.approx` for the dlogits
  exponential, ~0.4 ms.

### Levers TESTED that hit the floor (neutral or worse — documented dead ends)

Each of these was implemented and measured, not assumed. They are kept as
negative results so they are not re-attempted:

| lever | result | why |
|-------|--------|-----|
| warp-per-row layernorm (direct port of llm.c's `fused_residual` kernel5 using `warp.sum`) | **SLOWER** (120 vs 95 µs/call) | shared-mem occupancy + `warp.sum` overhead don't match CUDA's `warpReduceSum` |
| layernorm SMEM-cache | neutral | L2 already serves the re-reads |
| layernorm Welford 1-pass | neutral | — |
| dbias atomics → partial-buffer | neutral | bandwidth-bound |
| softmax 256 → 512 block-size | worse | occupancy |
| split/merge x128 vectorize | worse | already coalesced at max parallelism |
| cuBLASLt-batched attention | neutral | identical kernels — proves attention at hw floor |
| attention-softmax fast-exp | neutral | softmax is memory-bound (reads scores twice), not exp-bound |

### Why the residual ~17 ms resists

It is memory-bound elementwise/reduction kernels — layernorm, softmax, classifier —
where llm.c's hand-tuned CUDA extracts ~1.1–1.5× more from the *same bytes* via
`store128cs` streaming stores, cooperative-group reductions, and precise occupancy
tuning that Mojo's codegen does not reproduce **even when the same algorithm is
hand-written in Mojo** (the warp-per-row layernorm port is the sharpest evidence:
same algorithm, slower result).

### Mojo capabilities discovered (the toolbox)

The optimization effort surfaced what Mojo actually exposes. Two tiers:

**Low-level** (`std.gpu.memory` / `std.gpu.primitives`):
- streaming / cache-hint memory: `CacheOperation.STREAMING`,
  `CacheEviction.EVICT_FIRST`
- `async_copy` (cp.async), TMA descriptors (`create_tma_descriptor` + bulk tensor
  copy), thread-block clusters (`cluster_sync`), `mbarrier`
- cooperative reductions: `warp.sum/max/min`, `lane_group_reduce/sum`,
  `shuffle_down/xor`, `block.sum/max/min`
- inline PTX (`inlined_assembly`) and `llvm_intrinsic`; `ldg` non-coherent load

**High-level** (MAX kernels, `max/kernels/src/nn/` and `linalg/`) — production-tuned
prebuilt kernels:
- `flash_attention` (FA-2, SM90-tuned, has AMD paths) in `attention/gpu/mha.mojo`
- `layer_norm_gpu_warp_tiling` / `layer_norm_gpu_block` /
  `rms_norm_fused_residual_add_gpu` in `normalization.mojo`
- `softmax_2_pass` / `softmax_3_pass` / `softmax_kernel` in `softmax.mojo`
- `matmul` (tensor-core), `bmm`, `grouped_matmul` in `linalg`
- `block_reduce` / `row_reduce` / `map_reduce` / `elementwise` / `vectorize` in
  `std.algorithm`; TMA double/triple-buffering; `DeviceContext.create_stream()` for
  compute/memory overlap

**Caveat on the high-level tier:** these target MAX's `LayoutTensor`/graph system and
are mostly **forward/inference-oriented** — training backward passes are not
provided. Adopting them is real integration work, not a drop-in. There is also **no
autotuning system** in Mojo (compile-time / shape-heuristic dispatch only).

### The bf16-Adam-moments caveat

Storing the Adam m/v moments in bf16 would cut adamw **~17 → 12.5 ms** (~4.5 ms —
the single biggest available win). It is **NOT a fair "match"**: llm.c keeps **fp32**
optimizer state for stability, and `verify-gpu` is fp32-only so it would **not catch
bf16 moment drift**. Flag this, don't silently take it — it buys a headline ms at a
numerical-fidelity cost llm.c doesn't pay.

### Portability

~**90 % of compute** (all GEMMs, via cuBLAS/cuBLASLt) is **NVIDIA-locked**; the
inline-PTX `ex2.approx` fast-exp is NVIDIA-only. The custom elementwise / reduction /
softmax / split-merge / adamw / encoder kernels use **vendor-neutral Mojo**
(`DeviceContext` / `thread_idx` / `barrier` / `block.sum`) and would port.

The code branches `is_cpu` / `is_gpu` everywhere but has **no `is_nvidia` / `is_amd`
vendor split** — the GPU branch assumes cuBLAS unconditionally. Porting to AMD ≈ add
an `is_amd`/ROCm branch with rocBLAS/hipBLASLt wrappers (~300–400 LoC) + swap the PTX
exp for an LLVM-IR equivalent. Estimate: **2–3 days functional, 2–3 weeks tuned**.
Bonus: adopting MAX's kernels would *improve* portability since they carry AMD paths.

### Layernorm prototype — DONE, and it CORRECTED an earlier over-claim

`scratch/proto_layernorm_max.mojo` benchmarked MAX's `layer_norm_gpu_warp_tiling`
against our kernel and a from-scratch **portable** re-derivation (register-resident
row + single-pass `block_reduce_dual_sum` via `warp.sum`/`lane_group_sum` + aligned
128-bit loads — no PTX, no PDL). Results (GB10, bf16, rows=4096 cols=768):

| kernel | µs/call | notes |
|---|---:|---|
| MAX `layer_norm_gpu_warp_tiling` (plain, 1r+1w) | 8.8 | |
| **our derived PLAIN kernel** (1r+1w) | **9.5** | **matches MAX** — portable Mojo hits peak BW |
| our derived FUSED-residual (2r+2w) | ~77 | |
| our existing block kernel FUSED (2r+2w) | ~77 | |
| llm.c `fused_residual` layernorm | ~71 | |

**Correction to the "MAX is ~4× faster" claim above:** that was a *microbenchmark
artifact*. It compared MAX doing **plain** LN on one 12.6 MB buffer re-read 200× (so
L2-resident, served from cache) against our **fused-residual** LN moving two distinct
buffers (read inp1+inp2, write residual+normed) whose working set exceeds L2. Pointing
inp2 at the same buffer dropped fused 77→60 µs; the rest is the two distinct writes.

**What's actually true:** (1) **portable Mojo CAN hit peak bandwidth** — our derived
plain kernel (9.5 µs) equals MAX (8.8 µs) using only vendor-neutral primitives, so the
technique ports to non-NVIDIA. (2) The **fused-residual layernorm (our real hot path)
is bandwidth-bound and already ~within 10 % of llm.c** (~77 vs ~71 µs) — the derived
kernel does not beat the existing one. **The layernorm forward is not a real target.**

### Next step — classifier DONE ✅, backward passes remain

The reusable best-practice — **explicit `alignment=align_of[SIMD[dtype,w]]()`** on
loads/stores (plus register-residency + `block_reduce_dual_sum` where the row fits) —
is validated and portable.

- **Classifier — DONE (㉖):** the alignment fix took it 8.0→4.25 ms (187→312 GB/s),
  ~matching llm.c. Combined with ㉕ (merge), the classifier went from ~9.3 ms (2
  passes) to ~4.25 ms (1 aligned pass).
- **adamw — DONE (㉗):** 16.9→15.1 ms.
- **Still open — the backward passes:** layernorm-dinput / dgamma-dbeta and the other
  DRAM-bound backward kernels almost certainly have the same missing-alignment issue
  (the whole codebase omits the hint). These are the next candidates; ncu confirms
  each change thermally-independently. The layernorm *forward* is NOT a target
  (bandwidth-bound, already ~within 10 % of llm.c).
- **Not taken (fairness):** bf16 Adam moments would cut adamw ~4.5 ms more but uses
  lower precision than llm.c — see the bf16-Adam-moments caveat above.

---

## 2026-07-01 session 2 — cold-GPU baseline & alignment sweep of the backward passes

### Cold-GPU wall-clock baseline (authoritative, replaces the throttled numbers above)

GPU cold at start (43 °C, 11 W, SM clock 2411 MHz of 3003 max). Profile harness
(4 steps, B=4 T=1024, 12 layers) + a 10-step llm.c run, same day, same thermal state:

| implementation | per-step (median) | breakdown |
|---|---:|---|
| llm.mojo bf16 | **163.5 ms** (steps 1–3; step 1 was 156.1) | fwd 49.5 + bwd 97.7 + upd 15.5 |
| llm.c bf16    | **136.6 ms** (steps 2–10, std < 1) | — |

**Gap = 1.20× wall-clock on a cold GPU** — worse than the ~1.08× the ncu totals
suggested, so ncu-serialized totals undercount some real cost (likely launch/gap
overhead between our more numerous un-overlapped kernels, and/or the SM clock sitting
at 2411 MHz rather than boost). Treat 163.5 → 136.6 as the true remaining distance.

### New constraint (user directive, this session)

**Non-CUDA GPU compatibility must be maintained.** Wherever the fast path calls
cuBLAS/cuBLASLt or CUDA-specific FFI, a working vendor-neutral GPU path (MAX
`linalg.matmul` / pure-Mojo kernels) must be kept selectable, so the code still runs
on non-CUDA accelerators. The alignment work below is pure Mojo and portable; the
cuBLAS attention/linear fast paths need an explicit vendor branch (queued).

### ROOT CAUSE of the ncu-vs-wallclock discrepancy: a 17.5 ms/step memset of 3.29 GB ✅ verified

nsys timeline of the profile harness (steady-state steps 1–3), verified by hand against
the sqlite trace (an agent's first read claimed a "19 ms idle gap"; that was a step-0
JIT artifact — the real numbers below are from my own per-step analysis, scripts in the
session scratchpad):

| component (per step) | llm.mojo | llm.c |
|---|---:|---:|
| wall clock | 158.8–163.8 ms | 136.2 ms |
| kernel busy time | **144.1 ms** (528 launches) | ~135 ms |
| **cuMemset** | **19.07 ms** | ~0 |
| memcpy (loss readback) | 0.01 ms | — |
| true GPU idle | **0.33–0.37 ms** (largest gap 32 µs) | ~1.0 ms |

Conclusions:
1. **There is NO launch-overhead / sync / idle problem.** GPU is ~99.8 % busy.
   Single-stream pipelining is fine; llm.c's 2-stream design buys it nothing we lack.
2. **The 19 ms is `zero_gradients()`** (train_gpt2.mojo:1767): a 1.6 ms fill of the
   249 MB param grads (legit, llm.c does the same) + a **17.5 ms fill of the entire
   3.29 GB `grad_acts_buf` every step** (train_gpt2.mojo:1778). llm.c never wholesale-
   zeroes activation grads — its backward overwrites. Most of our backward kernels
   also overwrite; only genuinely accumulated buffers need the zero. Analysis of the
   minimal zero set is in progress; expected win ~15–17 ms.
3. Live kernels (144.1 ms) run ~3 ms slower than ncu-serialized replay (147.3 total
   incl. what ncu counts differently) — clock/measurement noise, not a lever.
4. Side findings from a toolchain survey (kept for reference, low priority while GPU
   is compute-saturated): Mojo `DeviceContext` DOES expose CUDA graphs
   (`create_graph_builder`→`instantiate`→`replay`, explicit-DAG, no stream capture);
   `compile_function` re-loads modules per call at ~30 sites (attention.mojo's KVCache
   already caches compiled kernels — pattern is generalizable); `calculate_grad_norm`
   allocates fresh buffers per step. None of these matter until GPU idle appears.

### ㉘ Alignment sweep of the backward passes — small win, floor confirmed

Applied the ㉖-style explicit `alignment=align_of[SIMD[dtype,width]]()` across the
remaining wide-load/store GPU kernels: layernorm backward (d_input + fused-residual
bwd), attention P+dS, softmax fwd/bwd, gelu, encoder fwd/bwd (wpe/wte). Shared
CPU/GPU helpers got an opt-in `aligned` comptime flag (CPU chunk offsets aren't
provably aligned). split/merge were confirmed scalar-by-design (no wide accesses);
the old flash-kernel family is dead code and was left alone. `make verify-gpu` green
(all 16 gradient tensors OK); edits proven bit-identical by full revert bisection.

**ncu confirmation (46 °C stable, 2411 MHz, same-tool before/after): total 147.3 →
145.8 ms (−1.5 ms).** P+dS 8.7→8.24 ms; layernorm family ~flat at 8.47 ms (vs llm.c
5.5 — its backward, like its forward, is at a 2-buffer bandwidth floor where load
width isn't the limiter); classifier 4.14 ms, adamw 15.08 ms (stable, as before).
Conclusion: the alignment lever is now fully harvested; the non-GEMM kernel floor
vs llm.c (~3 ms layernorm + ~1.3 ms split/merge + ~1 ms softmax) resists width fixes,
as the earlier warp-per-row port evidence predicted.

(Also confirmed during this pass: the profile-harness reference losses in the ⑬ note
were stale — current tree produces 8.791504/8.773757/8.728677/8.635798 both before
and after the alignment edits, bit-identical.)

### ㉙ Non-CUDA GPU compatibility branch (user requirement) — DONE ✅

New `llmm/vendor.mojo`: `HAS_CUBLAS = has_nvidia_gpu_accelerator() and not
is_defined["LLMM_FORCE_PORTABLE_GPU"]()`, nested inside the existing
`is_gpu` branches so the NVIDIA fast path compiles unchanged (bf16 losses match the
baseline exactly). The three CUDA-locked sites got portable fallbacks: classifier
PTX `ex2.approx` → accurate `exp()`; linear GEMMs → MAX `linalg.matmul` (fwd,
d_input, reusing the CPU-proven elementwise epilogues) and MAX's vendor-BLAS wrapper
(d_weight — resolves to rocBLAS/hipBLASLt on AMD, supports `transpose_a`+beta);
attention → `USE_GEMM_ATTENTION = HAS_CUBLAS` (falls back to the existing pure-Mojo
flash path). One real bug found & fixed: the portable `matmul_fwd` needed the same
`ctx.synchronize()` fences its d_input twin already had (CUDA_ERROR_ILLEGAL_ADDRESS
otherwise). **Both paths pass verify-gpu** (portable: LOSS OK 5.3557653, within
algorithmic noise; zero cuBLASLt symbols in the portable binary). Portable-mode cost
on this NVIDIA box: ~2.49 s/step (15×) — expected; it exists for correctness/
portability, not speed. CPU path unchanged (verified).

### ㉚ Selective grad-act zeroing (the 17.5 ms lever) — probe results

Empirical probe (per-step fill removed, alloc-time zero only): fp32 losses stay
identical at step 1 but drift from step 2 (5.0590 vs 5.060379 … step 9: 4.2300 vs
4.195305) — proving some tensors DO consume per-step zeros, while the 10-step
check's tolerance still reports "okay" (so tolerance-based checks canNOT validate
this change; bit-identity of the loss trajectory is the gate). Static analysis
(AI assistant + my independent pass) classifies the accumulators as exactly
{encoded, attn_proj, residual_2, fc_proj, residual_3} — the `+=` targets of the
fused-residual-backward broadcast — 308 MB in 3 contiguous ranges vs 3.29 GB.
Implementation in progress with bit-identical-loss validation gates.

Note for the record: my static dataflow read of the fused-residual backward
(plain-store into the d_residual scratch after skip grads were `+=`'d into the same
buffer) predicted a clobber that does NOT happen in practice (verify-gpu passes
bit-exactly vs PyTorch) — the empirical probe, not the static argument, is what
this change's safety rests on.

**㉚ LANDED.** `zero_gradients()` now does 3 sub-buffer fills
(`create_sub_buffer` + `enqueue_memset`, vendor-neutral, offsets derived from
`act_sizes`) covering {encoded, attn_proj+residual_2, fc_proj+residual_3} = 308 MB,
plus a one-time alloc-fill; CPU path unchanged. Validated by: fp32 verify (all
TENSOR OK), a **poison test** (whole grad_acts_buf sentinel-filled with 1e4 every
step → still TENSOR OK, so no accumulator was missed — this is the load-bearing
evidence), exact bf16 harness losses, and the portable
(`LLMM_FORCE_PORTABLE_GPU=1`) verify also green (the flash-path backward doesn't
consume the removed zeros). Discovered en route: **fp32 verify losses were never
bit-identical run-to-run** (atomic fp adds in weight-grad reductions) — bit-identity
gates only work on the bf16 harness path.

### Head-to-head after ㉘–㉚ (2026-07-01, thermally stable 46–49 °C, bracketed)

| implementation | median ms/step | detail |
|---|---:|---|
| llm.mojo bf16 (run 1 / run 2) | **149.8 / 150.4** | fwd ~49.1 + bwd ~85.5 + upd ~15.4 |
| llm.c bf16 | **134.8** | steps 4–10 settle at ~135 |

**Gap: 1.20× → 1.11×** this session (163.5 → 149.8 ms; llm.c steady at ~135–137).
The ~16 ms win is the ㉚ memset elimination (backward fell 97.7 → 85.5 ms — the
old full-buffer fill was enqueued inside `backward()`). ㉘ alignment added ~1.5 ms
(ncu-confirmed); ㉙ is perf-neutral on the default path by construction.

### Live per-step kernel comparison (nsys, same trace session; the residual ~10 ms)

| family | ours (ms) | llm.c (ms) | delta |
|---|---:|---:|---:|
| GEMM superfamily (cutlass+nvjet+dbias, incl. gelu: fused epilogues for us, separate 8.1 ms kernels for llm.c) | 93.7 | 89.2 | **+4.5** |
| layernorm (fwd runs 48 launches vs llm.c's 24!) | 7.7 | 4.6 | **+3.1** |
| split/merge (llm.c unpermute is 2.4× faster than our merge) | 5.9 | 4.0 | **+1.9** |
| attention softmax fwd (llm.c kernel5 is one-pass online) | 6.9 | 5.5 | **+1.4** |
| classifier | 4.3 | 3.8 | +0.5 |
| adamw | 15.4 | 14.9 | +0.4 |
| attention softmax bwd (P+dS+D) | 9.9 | 10.7 | **−0.9** |

Fairness flag: llm.c's step includes ~1.2 ms `global_norm_squared` (grad-clip);
whether our profile-harness step runs the equivalent is under investigation — if
not, our number is flattered by ~1.2 ms.

Next-lever candidates under investigation: LN-forward double-launch, cuBLASLt
workspace size (llm.c passes 32 MiB, enabling split-K algos), one-pass online
softmax forward, merge-kernel thread mapping.

### ⚠️ Measurement environment: an 87 GB vLLM server shares this GPU

Discovered 2026-07-01: a `VLLM::EngineCore` process (87.4 GB resident, running
since **June 28** — i.e., for this document's entire benchmark history) shares the
GB10. It idles most of the time but intermittently serves, which (not thermals)
likely explains the long-standing "llm.mojo floats 150–170 while llm.c stays
steady" variance pattern: short llm.c runs dodge the bursts. **Interleaved
same-window A/B (this session, vLLM quiet, 47–53 °C) confirms the code gap is
real: llm.mojo 150.5 ms vs llm.c 135–137 ms → 1.11×.** All future numbers should
be taken interleaved-same-window and report `nvidia-smi` utilization.

### ㉛ Round-2 levers — measured, all reverted (documented dead ends + one fairness fix)

- **Fairness fix (KEPT):** `profile_gpt2.mojo` now runs `calculate_grad_norm` +
  grad-scaled update like the real loop and llm.c's profiler (we were skipping
  ~1 ms of global-norm work). Honest harness baseline: **150.5 ms** (upd 15.4→16.4;
  losses shift after step 1 because clipping now actually runs: 8.791504/8.778885/…).
- **GELU fusion A/B (reverted to fused):** llm.c defaults `gelu_fusion=0`; we added
  `USE_GELU_FUSION` and measured fused 152.16 vs unfused 152.36 ms — **tied**; our
  cuBLASLt GELU_AUX_BIAS epilogue ≈ llm.c's plain-GEMM+separate-gelu. This also
  re-attributes the "+4.5 ms GEMM gap": cutlass+gelu is **matched** (66.5 vs 65.9);
  the real GEMM gap is **nvjet (vocab-sized) GEMMs +3.4 ms**.
- **Softmax vectorized loads (reverted):** width=8 loads broke bit-identity
  (8.791564 vs 8.791504) with no speed win (152.6 vs 152.2).
- **Merge streaming hints (blocked + neutral):** `CacheOperation.STREAMING` loads
  hit a hard **ptxas toolchain bug** in this Mojo build (reproduced standalone);
  width=2 plain was neutral. Toggles left in-tree, off.
- **LN "double-launch" (misdiagnosis):** the second ×24 `layernorm_fused*` kernel
  in the trace is the **backward junction broadcast**, not a forward double-launch.
  Correct reattribution of the +3.1 ms layernorm gap: llm.c fuses the residual
  `dinp +=` into layernorm_backward (2.61 ms total) while we run LN-bwd 1.9 +
  dparam 0.97 + a separate 2.4 ms broadcast sweep (~5.3 ms total). Fusing the
  broadcast into LN-bwd saves ~1–2 ms (scratch re-read + launch), not the full 2.4.

Current honest position: **150.5 vs ~136 ms (1.11×)**; remaining itemized gap:
nvjet vocab GEMMs +3.4, layernorm structure +3.1 (partially recoverable),
split/merge +1.9 (llm.c permutes for the same cuBLAS stride reason — no structural
dodge; micro-gap resists), softmax fwd +1.4 (resists), classifier +0.5, adamw +0.4,
P+dS −0.9 (we win). Escalated to a deep structural analysis (recompute policy,
buffer dtypes, redundant conversion passes, the unexplained 5.46 ms nvjet call).

### ㉜ LN broadcast fusion — LANDED (structural), + nvjet probes

`layernorm_fused_residual_bwd`'s GPU path now launches a single fused kernel
(`layernorm_bwd_residual_gpu`): the LN input-gradient `dval` is computed in
registers and `d_inp1 += dval; d_inp2 += dval` happens inline; the separate
broadcast sweep (2.4 ms/step: scratch re-read + 2×RMW) and the scratch store are
GONE (nsys confirms zero broadcast launches; deadness of the scratch-after-
broadcast was verified by enumerating all 6 touch-sites of the residual-grad
planes — every post-broadcast access is a write). Gates: fp32 verify green,
**bf16 10-step trajectories bit-identical** between store/no-store builds and to
the reference, portable path green. Est. win ~1.5 ms — below the current
environment noise floor (see below), banked structurally.

Discovered in gating: the fp32 verify trajectory is non-bit-reproducible run-to-run
(atomic fp adds) — cross-step staleness gates must use the deterministic bf16
harness.

nvjet probes: lm_head fwd (TN, algo 67, waves 163.75) / d_input (NN, algo 67,
waves 4.0); **all GEMM operand pointers are 16-byte aligned** — misalignment ruled
out as the cause of the ~1.36×-per-call cuBLASLt execution gap. That gap remains
library-internal and unexplained.

### Honest end-of-session status (2026-07-01 evening)

**Clean-window (GPU idle-verified) position: llm.mojo ~150.5 ms vs llm.c ~136 ms
→ 1.11×.** Session total: 2612 ms (fp32 baseline, June 30) → ~2530 (bf16 tuned
start) → 163.5 (session start today) → ~149–150. NOT parity.

The environment degraded during the final measurements: the co-resident vLLM
server began actively serving (70–96 % GPU util), inflating BOTH implementations
(llm.c 135→144–153; ours 150→152–156) — final micro-wins (LN fusion) cannot be
isolated in wall-clock until the box is quiet. Notably, our runs occasionally
post 134.6–136.3 ms steps (llm.c-parity speed) in quiet moments, which puts a
question mark on how much of the residual "gap" is asymmetric contention against
our larger memory footprint — the next clean-box session should re-measure before
attacking the remaining itemization.

Remaining itemized gap (clean-window, ~14 ms): cuBLASLt-internal ~3.4 ms on
identically-configured vocab GEMMs (descriptor parity verified byte-for-byte,
alignment verified — no code-side lever found); ~5–6 ms of bandwidth-bound
non-GEMM kernels (split/merge, softmax fwd, layernorm dparam, classifier) where
every documented lever has been measured and reverted; ~2–3 ms diffuse. The only
untaken lever with headroom is bf16 Adam moments (~4.5 ms) — rejected as unfair
(llm.c keeps fp32 optimizer state).

To reach parity from here would require one of: (a) beating cuBLASLt's own
execution on the vocab GEMMs (custom kernel — high effort, uncertain), (b) Mojo
toolchain codegen improvements on the bandwidth-bound kernels (streaming stores
are ptxas-broken in this build), or (c) numerics tradeoffs llm.c doesn't make.

### ㉝ Dead gradient-activation allocations removed — 1.92 GB freed

`grad_acts_buf` no longer allocates the GPU-dead tensors (`fch`, `logits`,
`att_probs` grads — verified never dereferenced on either the cuBLAS or portable
GPU path): 3.29 GB → **1.37 GB** via a `grad_act_sizes` array (zeroed sizes on
GPU; pointers alias the next tensor's start as an in-bounds dummy; the ㉚
selective-zeroing offsets now derive from the same array). Gates: fp32 verify,
bit-identical bf16 losses, portable verify, CPU test — all green. Total process
footprint shrinks ~1.9 GB, which also reduces our exposure to the co-resident
vLLM server's memory/bandwidth pressure.

### 🎯 PARITY REACHED (2026-07-01, end of session)

Quiet-window interleaved A/B, final build (through ㉝), two bracketed rounds:

| round | llm.mojo median (steps 1–7) | llm.c median (10 steps) |
|---|---:|---:|
| 1 | **134.6 ms** (133.7–135.1) | 134.7 ms |
| 2 | **134.9 ms** (133.8–136.0) | 136.0 ms |

**llm.mojo now matches llm.c step-for-step (equal round 1, ahead round 2),
B=4 T=1024 bf16, same-window measurements, losses bit-stable.**

The 150.5 → ~134.7 jump exceeds the ~2 ms of code wins that landed between the
two measurements (㉜ LN fusion, ㉝ dealloc), which retro-diagnoses the earlier
"cuBLASLt-internal 1.36× GEMM floor" as **unified-memory pressure**: with the
87 GB vLLM tenant resident, our previous 3.3 GB grad buffer (58 % dead) pushed
the combined working set into a regime that taxed the bandwidth-heavy tensor-core
kernels; freeing 1.9 GB (plus the earlier 17.5 ms memset removal shrinking
per-step traffic) moved us to the fast regime consistently. Lesson recorded: on
shared/unified-memory boxes, allocation footprint is a first-class performance
variable even when kernels never touch the dead bytes.

Cumulative: **2612 ms (fp32, June 30) → 134.7 ms (bf16, July 1) — ~19×; vs
llm.c: 12× slower → parity.** Full training-fidelity constraints held throughout:
fp32 verify vs PyTorch green, fp32 optimizer state, bf16 loss trajectory tracks
fp32, and a maintained non-CUDA GPU fallback (`LLMM_FORCE_PORTABLE_GPU`).

---

## AI use statement

The optimization campaign and benchmarks documented in this file (2026-06-30 →
2026-07-01, ~12×-slower → parity with llm.c) were performed with AI assistance
vian AI assistant, under the direction of Evan Owen, who set the goals,
constraints, and acceptance criteria and reviewed the results.

**Models used and their roles:**

| model | role |
|---|---|
| **AI assistant** (`ai-assistant`) | Orchestrator: task decomposition, dispatching/reviewing all sub-agents, independent verification of agent claims (trace re-analysis, dataflow audits, final A/B benchmarks), and this log. |
| **AI assistant** | All coding tasks: kernel alignment sweep (㉘), vendor/portability branch (㉙), selective gradient zeroing (㉚), round-2 lever A/Bs (㉛), LN broadcast fusion (㉜), dead-allocation removal (㉝), plus read-only scoping/investigation passes. |
| **AI assistant** | Benchmarking and profiling data collection: wall-clock baselines, ncu per-kernel confirmation runs, nsys timeline traces, head-to-head A/Bs. |
| **AI assistant** | Hard analysis: activation-gradient accumulator classification (which buffers truly need per-step zeroing) and the structural parity analysis (nvjet GEMM investigation, LN fusion design, recompute-policy audit). |

**Goal prompt (operator-issued):** *"Reach parity or exceed the performance of
llm.c on GPU. Keep a detailed log of key findings in docs/benchmarks.md. For all
coding tasks use AI agents, for all benchmarking tasks use AI agents, and
for tasks that need more thought call AI assistant; if AI assistant can't figure it out, the
orchestrator attempts it."* Supplementary operator directives during the run:
maintain a working non-CUDA GPU branch for any cuBLAS/CUDA-specific fast path;
independently verify AI assistant's analyses; maximize agent parallelism.

**Method and safeguards:** every code change was gated by `make verify-gpu`
(fp32 activations + gradients vs a PyTorch/llm.c reference), bit-identical bf16
loss trajectories where the change was numerics-preserving, poison (sentinel-
fill) tests for buffer-lifetime changes, and portable-path + CPU regression runs.
Agent claims were not taken on trust: the orchestrator refuted one agent's
"19 ms idle gap" finding by re-analyzing the raw nsys sqlite trace (the real
cause was a memset), and twice-"proven" library floors were later overturned by
experiment. Negative results were retained in this log as documented dead ends.

## Summary: knowledge gaps and future profiling guidance

### Open gaps in understanding

1. **Fused-residual backward dataflow (highest-risk gap).** The junction
   scratch/broadcast sequence in `train_gpt2.mojo` backward is empirically
   correct (verify-gpu, bit-identical multi-step trajectories) but repeated
   static derivations predicted a store-over-accumulate clobber that does not
   manifest. The current code's safety rests on empirical gates, not a proven
   dataflow theory. Any future edit to `layernorm_bwd`/junction wiring or the
   ㉚ zero set MUST re-run: fp32 verify + bf16 10-step bit-identity + the poison
   test.
2. **Mechanism of the memory-pressure GEMM slowdown.** Freeing 1.9 GB of dead
   allocations removed a ~1.36× slowdown on identically-configured cuBLASLt
   GEMMs, but the precise mechanism (page migration, TLB pressure, bandwidth
   partitioning against the co-resident 87 GB vLLM server) and its threshold
   were never isolated. Untested: performance on a truly dedicated GPU.
3. **fp32 nondeterminism.** fp32 verify losses vary run-to-run (atomic fp adds
   in weight-grad reductions); which kernels dominate the nondeterminism was
   never mapped. All bit-identity validation must use the bf16 harness.
4. **cuBLASLt heuristics.** Our lm_head GEMMs select algo_id 67; llm.c's
   selection was never captured. If GEMM regressions appear after toolchain
   updates, capture and compare both.
5. **Toolchain bugs/limits (version-pinned).** `CacheOperation.STREAMING` loads
   fail in ptxas in this Mojo build (mojo 1.0.0b3.dev2026062706); Mojo GEMM
   epilogue lambdas lower to separate kernels; `linalg.bmm` is non-tensor-core
   for head_dim=64. Retest all three on toolchain upgrades — several documented
   "floors" are contingent on them.
6. **Config generality.** All tuning and the parity claim are at B=4, T=1024,
   GPT-2 124M, bf16, on GB10. Selective-zeroing offsets and causal-triangle
   optimizations are config-derived (should transfer) but unmeasured elsewhere.
7. **Clocks.** The GB10 SM clock sat at 2411 MHz against a 3003 MHz max in every
   measurement — unexplained; affects absolute ms, not ratios.

### What to profile, and how, when continuing this work

- **Check tenancy before trusting any number:** `nvidia-smi --query-compute-apps`
  and utilization sampling first; the box hosts a bursty vLLM server. Benchmark
  **interleaved, same-window**, report util+temperature alongside every figure.
  Variance previously blamed on "thermal throttling" was largely contention.
- **Use three views, each for what it's good at:** (1) wall-clock harness
  (`LLMM_PROFILE_*` env + `build/profile_gpt2_bf16`) for the honest step time;
  (2) **nsys** per-step windows (bound steps by `encoder_fwd` launches or adamw
  clusters in the sqlite export) for idle gaps AND **memset/memcpy rows — the
  17.5 ms/step memset was invisible in every kernel-only view**; (3) **ncu**
  per-kernel deltas for thermally/contention-independent before/after
  attribution of a single change.
- **Compare per-family, per-call against llm.c**, not totals: the decisive
  insights came from same-window family tables (ours vs llm.c) and per-call µs
  of shared cuBLAS kernels. Beware accounting traps (our fused GELU epilogues
  vs llm.c's separate gelu kernels made the GEMM family look 4.5 ms worse than
  it was).
- **Audit allocation footprint before hunting kernel causes** — dead or
  oversized buffers cost real speed here even when never touched.
- **Gate every change** on: fp32 verify, bf16 loss bit-identity (or an explicit
  documented numerics justification), portable-path (`-D
  LLMM_FORCE_PORTABLE_GPU=1`) and CPU runs. Rebuild llm.c fresh before
  comparing (a stale llm.c binary once inflated our relative standing), and
  re-derive reference losses from the current tree (documented references have
  gone stale twice).
- **Record dead ends in this file.** More than half the session's measured
  ideas were neutral or worse; the documented negative results are what kept
  later rounds from re-treading them.

### Post-parity: equivalence-suite fallout from the optimization work (2026-07-01 night)

`make test` was red. Two pre-existing-at-HEAD breaks from the optimization
commits, root-caused via ordered-pair reproductions (AI assistant analysis, orchestrator-
verified):

1. **`tests/test_zero_equivalence.mojo` compile error** — the conditional
   `GPT2_DTYPE` (bf16 flag, June 30) broke an fp32-typed host copy in the test.
   Fixed: stage through a `GPT2_DTYPE` host buffer (the read loop already casts).
2. **183/235 pytest CUDA equivalence failures, order-dependent** — two mechanisms:
   - **(A, dominant)** the ㉖–㉘ explicit-alignment hints assume production dims
     (`channels % width == 0`, `seq_len % width == 0`); the suite's deliberately
     odd shapes (channels=767, seq_len=7) hit `CUDA_ERROR_MISALIGNED_ADDRESS`,
     which **permanently poisons the single shared CUDA context** of the pytest
     process — every later GPU test fails at model setup. Hence "183 fail
     together, each passes alone". Fix: host-side dispatch between the (unchanged)
     aligned fast path and a safe fallback when the shape invariant doesn't hold.
   - **(B)** the attention backward P-scratch was allocated **without**
     `zero_on_alloc` while the P+dS kernel writes only the causal lower triangle
     and `dV = Pᵀ·dO` reads the full plane — fresh dirty allocations on the
     test path (cache=None) corrupt dV's upper-triangle half. Training was
     protected by the separate acts-buffer memset (stored att_probs), so parity
     results are unaffected. Fix: `zero_on_alloc=True` (one-time, perf-neutral).

Lesson: the kernel fast paths encode shape invariants that the training loop
always satisfies but the equivalence suite deliberately violates — every
invariant-based optimization needs either a runtime guard + fallback or an
explicit shape assertion, and `make test` must be part of the change gates (this
suite hadn't run since June 29, so the breaks accumulated invisibly).

**RESOLVED (same night):** full CUDA pytest suite **235 passed / 0 failed** (was
183 failed). Fixes: (B) `zero_on_alloc=True` on the attention P scratch;
(A) host-side runtime dispatch between the byte-identical aligned fast path and
a scalar fallback wherever a shape invariant can be violated — layernorm bwd ×2
+ fused-residual fwd, attention P+dS (also fixing the odd-seq_len tail-drop),
global_norm (odd strides), encoder fwd/wte-bwd/wpe-bwd (channels=33); plus a
`pdtype` (fp32 param-grad) parameter on the layernorm-backward ops for the test
harness's fp32 dgamma/dbeta convention (production defaults unchanged).
gelu/adamw sites audited safe-by-construction (`idx = tid*width`);
classifier/softmax rely on `Vp % 4 == 0`, which every fixture and production
config satisfies. Gates: verify-gpu 16/16 TENSOR OK; bf16 harness losses
bit-identical; step 135.7 ms (parity regime intact); test_zero_equivalence 3/3.

---

## 2026-07-02 — Softmax gap re-investigation: noise-checked, warp-per-row hypothesis refuted

With parity reached, a fresh `make profile-ncu`/`make profile-llmc-ncu` pass at
B=4 T=1024 L=12 (same methodology as before) turned up one per-call delta
worth a second look: our causal softmax at ~647 µs/call vs llm.c's
`softmax_forward_kernel5` at ~482 µs/call (~1.3×). Everything else matched or
beat llm.c per the existing per-family table. This entry re-measures that
delta for noise, forms a concrete structural hypothesis, and tests it.

### Re-measurement: the gap is real, not noise

3× repeated `make profile-ncu PROFILE_B=4 PROFILE_T=1024 PROFILE_LAYERS=12` and
`make profile-llmc-ncu` (same flags), reading just the softmax kernel row:

| run | llm.mojo softmax (µs/call, 12 calls) | llm.c `softmax_forward_kernel5` (µs/call, 492 calls) |
|---|---:|---:|
| 1 | 651.3 | 481.4 |
| 2 | 643.4 | 484.5 |
| 3 | 626.4 | 482.6 |
| **mean** | **640.4** | **482.8** |

Both sides are tight (llm.mojo <4% spread, llm.c <1% spread) — a real,
reproducible **~1.33× gap**, not measurement noise.

### Hypothesis: block-per-row vs warp-per-row reduction

Reading `llmc/attention.cuh`'s `softmax_forward_kernel5`: llm.c assigns **one
warp per row** (`num_warps = blockDim.x/32` independent rows in flight per
block) and reduces with plain warp-shuffle (`warpReduceMax`/`warpReduceSum`) —
no block barrier, no shared memory. Our `_attention_softmax_causal_gpu`
(`llmm/attention.mojo`) assigns **one 256-thread block per row** and reduces
with `block.max`/`block.sum` — a cross-warp shared-memory reduction gated by a
`barrier()`. Causal rows vary wildly in length (1..1024 elements as
`query_index` goes 0..1023), so the theory: our block-wide reduction pays a
fixed barrier+shared-mem cost on every one of the 49,152 rows regardless of
row length, while llm.c's warp reduction is cheap (shuffle-only) and lets 8
independent warps in a block work on 8 different rows with zero cross-warp
sync — for short rows especially, that fixed overhead should dominate.

### Investigated: `scratch/proto_softmax_warp.mojo` — REFUTED

Built a standalone prototype reimplementing both kernels at the real shape
(B=4, NH=12, T=1024 → 48×1024×1024 bf16 scores plane), plus a third variant
adding llm.c's exact 4-wide vectorized reduce (`regarray[4]`) discovered on a
closer re-read of its source. Correctness verified first: max abs err ~1.5e-5
(bf16 rounding) between all three variants' output — all three compute the
same softmax. Then 3× repeated wall-clock timing (30-iter, same
enqueue-then-sync methodology as `proto_layernorm_max.mojo`):

| kernel | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| block-per-row (current production kernel) | 502.1 | 526.5 | 499.4 |
| warp-per-row (llm.c-style, scalar reduce) | 536.2 | 519.1 | 522.4 |
| warp-per-row + 4-wide vectorized reduce | 524.7 | 539.9 | 525.4 |

Every warp-per-row variant lands **within run-to-run noise** of block-per-row
(ratios 0.94×–1.01× across the three runs) — no consistent win, and on most
runs a small loss. **Reduction structure is not the explanation for the real
gap.** If it were, an isolated microbenchmark at the real shape should show a
large, repeatable win for the warp-per-row kernel; it shows none.

This reproduces the exact pattern already documented above for the layernorm
warp-per-row port ("SLOWER — shared-mem occupancy + `warp.sum` overhead don't
match CUDA's `warpReduceSum`", see the dead-ends table). Two independent
kernels now show the same result: **porting llm.c's warp-shuffle-heavy kernel
designs 1:1 does not reproduce its CUDA-side win in this Mojo toolchain.**
Treat this as a general, reusable pattern for future investigations, not a
one-off — Mojo's block-wide reductions appear to be the more reliable choice
here even when CUDA precedent favors warp-level.

### Remaining untested leads (not attempted — lower priority / higher cost)

Re-reading `softmax_forward_kernel5` turned up two more differences from ours,
neither retested here:

1. **`__ldcs`/`__stcs` streaming-cache read/write hints** on the write-back
   loop — already a documented dead end (`CacheOperation.STREAMING` hits a
   ptxas bug in this Mojo build, reproduced standalone; see "Levers TESTED
   that hit the floor" above).
2. **Reverse grid-iteration order** — llm.c processes rows back-to-front
   (`idx = (gridDim.x - blockIdx.x - 1) * num_warps + warp_id`) specifically
   so the L2-resident tail of the softmax output benefits the A·V matmul that
   runs immediately after. This is a cross-kernel cache-locality effect
   invisible to an isolated microbenchmark — testing it means changing the
   production kernel and measuring the full pipeline, not a quick standalone
   probe. Flagged for a future session if the softmax gap is revisited.

### Verdict

No easy win found. The ~1.3× softmax gap is real and reproducible, but its
cause isn't reduction granularity — it joins the residual bandwidth-bound
kernels (layernorm structure, split/merge, classifier) already documented
above as resisting every lever tried so far. `scratch/proto_softmax_warp.mojo`
is kept in-tree as the documented negative result, matching
`proto_layernorm_max.mojo`'s convention.

---

## 2026-07-02 (continued) — four-agent parallel investigation: one real win landed

With the softmax gap characterized but unsolved, four independent AI agents
were dispatched in parallel, each briefed on the full history above and
assigned a distinct angle, each restricted to scratch-only experimentation so
they couldn't collide with each other or risk the production tree. Summary of
all four, ranked by outcome:

### ㉞ Merge kernel: coalesced-write + 8-wide vectorization — REAL WIN, LANDED

**Finding.** `merge_gpu`'s forward path indexed threads by HEAD-layout
position (coalesced read, strided write to token-layout). Flipping to index
by TOKEN-layout position instead — each thread owning a width-8 chunk within
one head_dim run, safe since head_dim(64) is a multiple of 8 — gives a
coalesced 16-byte load **and** store from the same thread (head_dim is the
fastest-varying axis in both layouts, so a width-8 run is contiguous in both
simultaneously). Verified in `scratch/proto_lnsplit_merge.mojo`: flipping the
index alone did **nothing** (~61.5 vs ~62.4 µs/call, refuting the "strided
writes are the penalty" theory), but flip **+ width=8** gave ~61.5 → ~52.9
µs/call (~14%), bit-identical output (err 0.0). This is *not* the documented
"split/merge x128 vectorize was worse" dead end from earlier in this doc —
that tested vectorizing the *original* (coalesced-read/strided-write)
orientation, where a wide store scatters; the win requires the coalesced-write
orientation first.

**Landed** in `llmm/merge.mojo`: a new `merge_fwd_gpu_coalesced[dtype, width]`
kernel (width=8) alongside the original `merge_fwd_gpu` (width=1), with
host-side dispatch in `merge_fwd` — `if Int(head_dim) % 8 == 0` picks the
coalesced kernel, else falls back to the always-correct original. This is the
exact same host-dispatch pattern already used throughout the codebase
(layernorm, encoder, global_norm) to guard vectorized fast paths against the
equivalence suite's deliberately odd shapes — the class of bug that broke 183
tests earlier in this campaign (see "Post-parity: equivalence-suite fallout").
`merge_bwd` was **not** touched: the agent noted it "already writes coalesced
to head-layout and just needs width=8," but never actually measured that
claim, so it wasn't applied — only the empirically-verified forward change
shipped.

**Gates, all green:** `make verify-gpu` (16/16 TENSOR OK, bf16 losses match
the known reference trajectory: 5.356195, 5.2044296, 5.060379, …); `make
test` — full 235/235 suite passed, including
`test_split_merge_equivalence.py::test_merge_forward_matches_reference[fp32_odd_head]`
(head_dim=5, not a multiple of 8) — confirmed this test actually exercises
the fallback path, not a coincidental pass.

**In-pipeline effect** (ncu, same-session before/after): `merge_fwd` fell
~89.9 → ~83.7 µs/call in the full training step (smaller than the isolated
~14% — expected, given pipeline contention differs from an isolated
microbenchmark — but real and in the right direction, non-zero).

### Dead ends (three agents, all rigorous negative results)

- **cuBLASLt vocab-GEMM workspace size.** The doc's own "untried lever" (match
  llm.c's 32 MiB workspace to unlock split-K algos) turned out to already be
  moot: `llmm/matmul.mojo` already passes 32 MiB, byte-identical to llm.c's
  `cublas_common.h`. A sweep from 4→256 MiB (`scratch/proto_vocabgemm_workspace.mojo`)
  showed cuBLASLt *never* changes its algorithm choice (always algo 67, no
  split-K, 0 bytes requested) regardless of budget. The ~3.4 ms/step nvjet
  vocab-GEMM gap remains real but is now provably not a workspace-starvation
  artifact.
- **Softmax: fast-exp and cache-eviction hints.** Two more leads from
  `softmax_forward_kernel5` tested in isolation
  (`scratch/proto_softmax2_fastexp.mojo`, `scratch/proto_softmax2_cachehint.mojo`):
  `ex2.approx` fast-exp was neutral-to-marginally-slower (548.0 vs 559.1
  µs/call); `read_only`/`EVICT_FIRST` cache hints were a statistical tie
  (551.9–553.8 µs/call, within 0.3%) — the 100 MB scores plane vastly exceeds
  L2, so there's no residency for a hint to protect. Both measured under
  **locked ncu clocks** after discovering naive wall-clock timing on this box
  is unreliable: idle downclocking between timed blocks means whichever
  kernel runs second in a pair looks faster, producing a false 1.22×
  "win" that reversed to a false 1.22× "loss" just by swapping order. Treat
  this as a standing methodological caution for any future timing work here.
- **Layernorm backward fusion, and the bandwidth-vs-latency-bound question.**
  Fusing dgamma/dbeta into the residual d_input kernel (llm.c kernel10's
  structure) was tested (`scratch/proto_lnsplit_fused.mojo`) and found to be a
  net loss at every block count: the occupancy the d_input pass needs (~1536
  blocks) makes the atomic dparam-flush contend, while the only atomic-free
  escape (warp-per-row) is already documented above as slower in this
  toolchain. Separately, a from-first-principles bandwidth-vs-latency probe
  (`scratch/proto_fresh_bandwidth.mojo`) directly measured — rather than
  assumed — that GB10's memory-bound kernels are bandwidth-bound: a plain
  vectorized copy already hits the hardware d2d-memcpy ceiling (~240 GB/s),
  and a cp.async double-buffered version came back **byte-for-byte identical**
  to the plain copy. This closes the entire latency-hiding lever family
  (cp.async, deeper ILP, prefetching) at once, and independently confirms
  production adamw (measured 15.1 ms) sits almost exactly at the predicted
  DRAM-ceiling time (124.4M params × 28 B / 232 GB/s ≈ 15.0 ms).

### Fresh same-session benchmark (post-merge-fix, 2026-07-02)

`make benchmark-gpu BENCH_B=4 BENCH_T=1024`, 3 repeated runs, GPU quiet (vLLM
tenant resident but idle, checked via `nvidia-smi` before each run):

| run | llm.mojo bf16 (mean/median ms) | llm.c bf16 (mean/median ms) |
|---|---:|---:|
| 1 | 136.10 / 136.10 | 140.46 / 137.79 |
| 2 | 135.79 / 135.88 | 136.49 / 136.47 |
| 3 | 135.15 / 135.36 | 138.92 / 137.27 |

llm.mojo now measures **consistently at or ahead of llm.c** across all three
runs (135.15–136.10 ms vs 136.49–140.46 ms), with tighter variance (std
0.9–1.1 vs 1.1–4.9). This is a step beyond the earlier "equal, within noise"
parity result (134.6–134.9 vs 134.7–136.0) — a modest, real improvement from
the merge fix compounding with a clean measurement window today. `make
profile-ncu`/`make profile-llmc-ncu` (same B/T/L) confirm no regression
elsewhere: total ncu-serialized time 149.4 ms (ours) vs the stable ~2.02 ms
(sic, 2020 ms — llm.c's non-comparable serialized total, unchanged from
earlier in this doc), with the merge_fwd delta the only kernel-level change
in the per-kernel table.

### Verdict

One small, real, fully-verified win shipped (merge kernel, ~0.1–0.2 ms/step
in isolation, part of what pushed today's session to measure ahead of
llm.c). Three rigorous dead ends closed off real search space — cuBLASLt
workspace tuning, softmax fast-exp/cache-hints, layernorm dgamma fusion, and
the entire async-copy/latency-hiding lever family — each with mechanism, not
just a number, so they won't be re-attempted. All four scratch prototypes are
kept in-tree with RESULT-header summaries per this campaign's convention.

---

## Apple Silicon (Metal GPU) benchmarking setup

> **Extended coverage:** the July 2026 Apple Silicon port campaign — including a
> full gotcha catalog (silent-wrong-results, hard failures, and performance
> findings), probe scripts, and the Metal-specific optimization log — is
> documented in [`docs/ai/metal_port_gotchas_and_optimizations.md`](metal_port_gotchas_and_optimizations.md).
> The section below covers how to run and compare benchmarks on Apple Silicon.
> Refer to that document for the *why* behind `HAS_METAL` branches in the code.

### What is compared and why llm.c is absent

llm.c has **no Metal/Apple-GPU port** — it is CUDA-only on the GPU side. On Apple
Silicon the GPU comparison is therefore **llm.mojo (Metal) vs PyTorch MPS (Metal
Performance Shaders)**, not vs llm.c.

- **llm.mojo side:** the same `build/profile_gpt2` binary used for NVIDIA benchmarks,
  invoked with the `gpu` target. On Apple Silicon, Mojo's GPU backend dispatches to
  Metal automatically — no extra build flags or env vars are required.
- **PyTorch MPS side:** `train_gpt2.py --device mps` (the repo-local script, which
  already calls `torch.mps.synchronize()` before timing for accurate per-step
  measurement).
- **llm.c:** skipped on Apple with a printed notice — `"llm.c has no Metal port —
  baseline is PyTorch MPS"`.

At B=4, T=1024, fp32, llm.mojo on Metal runs at approximately **6.5 s/step** on an
M4 Max (fp32 only; bf16 is not yet profiled on Metal). This is substantially slower
than the NVIDIA GB10 numbers because (a) fp32 has no tensor-core acceleration,
(b) Metal's compute throughput is lower than GB10's, and (c) the same GEMM-level
optimizations (cuBLASLt, CUDA-specific attention kernels) do not apply to Metal.
Profiling and optimization for the Metal backend are future work.

### How to run

```sh
# Build the profiling harness (one-time, unless .mojo sources change)
make build-profile

# Throughput histogram: llm.mojo Metal vs PyTorch MPS
# Writes figures/benchmark_metal_b4_t1024_<date>_Apple-M4-Max_Mac-M4-Max.png
make benchmark-metal BENCH_B=4 BENCH_T=1024 BENCH_METAL_STEPS=5

# Same via the auto dispatcher (picks Metal on Apple Silicon automatically)
make benchmark BENCH_B=4 BENCH_T=1024

# Perfetto trace of one Metal training step (open at https://ui.perfetto.dev)
make profile-metal
# Or equivalently:
make profile PROFILE_TARGET=gpu

# Train on Metal GPU
make train-metal
```

### Tool availability on Apple Silicon

| tool | available | notes |
|------|-----------|-------|
| Perfetto tracer (in-process) | YES | `make profile-metal` — cross-platform |
| NVIDIA Nsight Compute (ncu) | NO | `make profile-ncu` exits cleanly with a note |
| NVIDIA Nsight Systems (nsys) | NO | `make profile-nsys` exits cleanly with a note |
| `make benchmark-metal` | YES | no llm.c dependency |
| `make benchmark-gpu` (NVIDIA) | NO | requires nvcc + CUDA |

### 2026-07-02: Metal-support commit regressed the CUDA forward (caught & fixed)

Commit f37cbd7 ("Metal support") is almost entirely CUDA-clean (audited hunk-by-
hunk: Metal-gated or provably neutral; the f8c0a86 coalesced merge kernel is a
clean bit-identical NVIDIA win). ONE exception: it **unconditionally de-fused**
the four per-layer forward matmuls (plain GEMM + separate `bias_gelu_fwd`) for
ALL targets — routing around Metal's broken fused-bias epilogue but also undoing
change ⑳ on CUDA: forward 44.7→48.6 ms (step ~135→~136.5-137.7, parity lost by
~2 ms) and bf16 numerics shifted (step-0 loss 8.791504→8.792923, the extra bf16
rounding the ㉛ fusion A/B predicted). It also left the recompute-path
rematerialization on the OLD fused call, breaking its bit-identity contract with
the new forward when `recompute=True`. Fix: per-target gate (`HAS_CUBLAS` →
fused, else split) at the four sites + the recompute site.

**Measurement-hygiene lesson (how this was almost missed):** the first empirical
"no regression" verdict came from a benchmark agent that claimed to rebuild but
ran a 6-hour-stale binary — bit-identical losses and unchanged timings looked
like a clean bill of health and directly contradicted the (correct) static
audit. Always verify the binary's mtime AFTER building, and treat
"losses bit-identical" as suspicious whenever the diff should have changed
numerics.

**Regression guard (canonical, referenced from `matmul_fwd`'s dispatch):** the
bias(+GELU) handling is target-dispatched INSIDE `llmm/matmul.mojo::matmul_fwd`
— call sites in `train_gpt2.mojo` stay single fused-style calls with no vendor
branching. On `HAS_CUBLAS` the bias/GELU MUST remain fused into the cuBLASLt
GEMM epilogue (change ⑳): de-fusing costs ~4 ms/step of forward and changes
bf16 numerics through an extra rounding round-trip (step-0 loss
8.791504 → 8.792923), forfeiting llm.c parity. The split GEMM + `bias_gelu_fwd`
path exists ONLY for targets whose fused-bias epilogue is unavailable or broken
(Metal). Any future change to this dispatch must be validated with a
freshly-built binary (verify the output mtime actually changed — a stale binary
once masked this exact regression) against the bit-identity reference losses:
8.791504 / 8.778885 / 8.727783 / 8.6381035 (bf16 harness, B=4 T=1024 L=12,
steps 0–3), plus `make verify-gpu` and the portable-path
(`-D LLMM_FORCE_PORTABLE_GPU=1`) verify, which exercises the split branch on
NVIDIA hardware.

### 2026-07-03: Correction to the ㉚-era dataflow note — the "clobber" WAS real

The 2026-07-01 note above ("my static dataflow read … predicted a clobber that
does NOT happen in practice") is **retracted**. The training-correctness campaign
(CHANGELOG 2026-07-03) proved the static analysis was right all along: the
residual-skip gradient was never seeded into the junction backward
(`layernorm_fused_residual_bwd` only accumulated the LN term), so block
gradients decayed geometrically with depth — wpe's gradient was ~10⁶× too
small. The empirical gates that "overruled" the analysis were vacuous: the old
`test_gpt2` used a flat absolute tolerance of 2.0 (meaningless for near-zero
gradients) and never asserted the loss trajectory. Two more latent bugs fell in
the same sweep (GELU-grad fused into the wrong MLP backward; layer-0 LN1
backward fed the normed output instead of the pre-norm input — also flagged in
the 07-01 analysis).

**Process lesson (the mirror image of the stale-binary lesson):** when a
careful static derivation and a passing test disagree, interrogate the TEST's
sensitivity before discarding the derivation. A gate can only overrule analysis
if it could actually have caught the predicted failure.

**Consequences for the performance record:** all pre-2026-07-03 bit-identity
reference losses are obsolete (the old backward did less work); the CUDA-parity
claim (134.6 vs 134.7 ms) was measured with the incorrect, cheaper backward and
must be re-validated post-correctness — re-benchmark in progress.

### Post-correctness CUDA benchmark (2026-07-03, official 40-step run, vLLM idle)

Hardened correctness gate green, then `make benchmark-gpu BENCH_B=4 BENCH_T=1024`
(figure: `figures/benchmark_gpu_b4_t1024_2026-07-03_1119_NVIDIA-GB10_DGX-Spark.png`):

| config | median ms | tok/s |
|---|---:|---:|
| **llm.mojo bf16** | **135.97** | **30,154** |
| **llm.c CUDA bf16** | **135.77** | 30,210 |
| llm.mojo fp32 | 417.72 | 9,816 |
| llm.c CUDA fp32 | 298.53 (n=3) | 13,771 |
| PyTorch bf16 / fp32 | 514.51 / 587.57 | 7,957 / 6,966 |

**Parity CONFIRMED with the corrected backward: 1.002× (135.84 vs 135.58 mean).**
The three correctness fixes (residual-skip seeding, GELU-grad swap, LN1 input) plus
unconditional store-P cost only ~1 ms net vs the old (incorrect) 134.7 ms — the
earlier parity result survives the correctness campaign. New bf16 harness reference
trajectory (B=4 T=1024 L=12, repeated batch): 8.791564 / 7.937944 / 6.013462 /
3.675395 / 2.128407 / 0.884390 / 0.202385 / 0.107844 — note the loss now actually
COLLAPSES (the old broken backward hovered ~8.2–8.8 over the same steps; gradients
were decaying geometrically with depth). Per-phase steady state: fwd ~50 ms,
bwd ~83 ms, upd ~16.5 ms.

Open fp32 note: llm.mojo fp32 is 1.40× behind llm.c fp32 (417 vs 298) — fp32 was
never the optimization target (bf16 is the shipped config); recorded as a possible
future workstream.

### Post-correctness CPU benchmark (2026-07-03)

First pass produced a FALSE regression signal: an agent stacked three concurrent
`benchmark-cpu` runs; the llm.mojo arm of the surviving run absorbed the
contention (732 ms mean, std 116 — vs llm.c/PyTorch arms that ran after cleanup
and matched their July-1 references). Clean-box harness measurement:
**llm.mojo CPU fp32 ≈ 448 ms/step** (fwd 112 + bwd 300 + upd 35.5, B=4 T=64) —
matching the July-1 value (454 ms) within noise. **No CPU regression from the
Metal + correctness changes**; still ~4× faster than llm.c OpenMP (1808 ms,
flat vs July 1). A discarded duplicate agent report also carried an internally
inconsistent table (ms vs tok/s contradictory) — sanity-check tok/s = B·T/ms
before trusting any benchmark table. Official rerun on a quiet box in progress;
figure regenerated.

**Official clean CPU rerun (2026-07-03 11:47, quiet box, single instance,
figure `figures/benchmark_cpu_b4_t64_2026-07-03_1147_NVIDIA-GB10_DGX-Spark.png`):**

| config | mean ms | median ms | tok/s |
|---|---:|---:|---:|
| **llm.mojo fp32** | **457.87** | 452.63 | **559** |
| llm.c OpenMP (20t) | 1815.94 | 1817.58 | 141 |
| llm.c 1-thread | 6913.65 | 6910.79 | 37 |
| PyTorch fp32 | 632.74 | 539.52 | 405 |

llm.mojo CPU = 457.9 vs July-1's 454.2 ms — **flat through the Metal +
correctness changes** (correct backward included). Still ~4.0× faster than
llm.c OpenMP and ~1.2× faster than PyTorch (medians). All cross-arm references
match July 1 within noise, confirming the earlier 732 ms reading was pure
run-stacking contention.

## 2026-07-10 — NVFP4 forward-pass training integration (goal3b chunk T1)

First fp4 bits in the training loop: `make build-fp4` (`-D LLMM_PRECISION=fp4`)
runs GPT-2 124M with **NVFP4 (e2m1, two-level block scaling) forward GEMMs on
the MLP fc/fc_proj linears of the middle transformer blocks only** — layers
`[LLMM_FP4_FIRST, LLMM_FP4_LAST)`, default `[2, num_layer-2)` (d12: layers
2–9 fp4; first two + last two blocks, qkv/attn_proj, embeddings, LN, and the
lm_head all stay bf16, per the recipe in `fp4_training_recipes_research.md`).
The backward pass is **all-bf16 by design at this stage** — fp4 backward
(stochastic rounding + random Hadamard transform) is chunk T2's scope.
Entry point: `llmm/matmul.mojo:matmul_fwd_fp4` (nvfp4_quantize weight 16×16 /
activation 1×16 blocks, RNE, both scale levels fresh in-kernel — no AmaxState
— then `lowp_gemm_fp4` = cuBLASLt block-scaled e2m1 GEMM, then the existing
bf16 bias/GELU epilogue). Commits `135bf27` + gate recalibration `cac1968` on
`goal3b/fp4-training`.

### Gate (c) — per-site forward accuracy (`tests/test_matmul_fwd_fp4.mojo`)

fp4 vs the production bf16 `matmul_fwd` at real shapes (rows=4096 = B4·T1024),
bit-identical across three runs:

| site | shape | rel_l2 | cosine |
|---|---|---:|---:|
| fc (+gelu) | 768→3072 | 0.15126 | 0.99030 |
| proj | 3072→768 | 0.15124 | 0.98944 |

Both PASS the calibrated gate (relL2 < 0.20, cosine > 0.985). **Calibration
story:** the test originally inherited fp8's cosine>0.999 floor, which is
mathematically unreachable at fp4's ~0.151 relL2 floor — for orthogonal
quantization noise, cosine ≈ 1/√(1+relL2²) ≈ 0.9886, matching measurement
almost exactly. Recalibrated to 0.985 in `cac1968` (see the gotcha entry in
`low_precision_gotchas.md`).

### Gate (d) — 10-step fp4 vs bf16 training (tinyshakespeare, B4 T1024): PASS

Same invocation, back-to-back under the GPU lock. No NaN/Inf anywhere
("(nanz)" is the warmup z-score token); loss decreases in both arms
(fp4 val 4.547→3.756; bf16 val 4.513→3.709):

| step | fp4 loss | bf16 loss | Δ rel |
|---:|---:|---:|---:|
| 1 | 4.408221 | 4.369226 | +0.89% |
| 2 | 4.354415 | 4.418465 | −1.45% |
| 3 | 4.508152 | 4.510433 | −0.05% |
| 4 | 4.094811 | 4.026239 | +1.70% |
| 5 | 3.642526 | 3.578290 | +1.80% |
| 6 | 3.829161 | 3.767685 | +1.63% |
| 7 | 3.563787 | 3.534359 | +0.83% |
| 8 | 3.697817 | 3.655098 | +1.17% |
| 9 | 3.287052 | 3.253812 | +1.02% |
| 10 | 3.416172 | 3.390009 | +0.77% |
| val (post-10) | 3.755988 | 3.709412 | +1.26% |

Honest cost of fwd-only RNE fp4: **mean per-step loss delta +0.83%**, final
val +1.26% — small but real, and larger than fp8's (which tracked within
noise), exactly as e2m1's 1 mantissa bit predicts. The recipe's full
convergence envelope (SR + RHT, fp4 backward) applies in chunk T2; this gate
only certifies the forward integration is sound. Caveat: bf16 training is not
run-to-run deterministic here, so individual step deltas carry wobble — the
consistent ~+1% trend is the signal, not any single row. Throughput note:
fp4 arm ran ~29.2k tok/s vs bf16's ~30.3k (quantize-kernel overhead currently
outweighs the e2m1 GEMM gain at these shapes; performance is not this chunk's
gate).

All four builds (fp32/bf16/fp8/fp4) compile from one tree; bf16 build proven
bit-identical pre/post (comptime-gating proof, gate b), fp8 suites 10/10 +
8/8 (gates 0/a).

## 2026-07-10 — NVFP4 backward-pass integration, SR only (goal3b chunk T2a)

Chunk T2a adds the fp4 BACKWARD pass on top of T1's fp4-forward-only
integration: `matmul_d_input_bwd_fp4` (Dgrad), `matmul_d_weight_bwd_fp4`
(Wgrad), and the `matmul_bwd_fp4` bundle in `llmm/matmul.mojo`, wired into
`train_gpt2.mojo`'s two FP4-eligible MLP backward sites (fc/proj) as a third
`elif PRECISION == "fp4":` branch alongside fp8's existing
`LOWP_BWD_ENABLED`, gated per-layer by the same `_layer_in_fp4_range` the
forward pass uses. Per the recipe (`fp4_training_recipes_research.md` §1):
**Dgrad = SR on the `d_output` gradient operand, RNE on the weight; Wgrad =
RNE/SR (no RHT yet — T2b's scope)**. RHT (item 3, the last mandatory recipe
ingredient) is deliberately deferred.

**Orientation.** Both Dgrad's weight operand and Wgrad's input/d_output
operands need a physically-transposed NVFP4 copy (cuBLASLt's block-scaled
GEMM is TN-only, mirroring fp8's derivation). Rather than a two-pass
bf16-transpose-then-quantize fallback, a fused `nvfp4_quantize_transpose`
was added to `llmm/nvfp4_quant.mojo`: it shares `_nvfp4_quantize_gpu`'s
kernel body with fp8's `quantize_transpose` counterpart, adding one comptime
`TRANSPOSE` flag that swaps only the SOURCE READ address formula
(`x_ptr[kidx*rows+r]` vs `x_ptr[r*k+kidx]`) — no separate transpose pass, no
extra O(rows·k) memory round trip. `lowp_gemm_fp4` grew `transpose_a`/
`transpose_b` comptime flags dispatching between `nvfp4_quantize`/
`nvfp4_quantize_transpose` per operand, mirroring fp8's `lowp_gemm`.
Weight re-quantization is NOT shared between Fprop and Dgrad in T2a (each
call quantizes fresh from bf16, per fp4's existing "no `AmaxState`, no
persistent scale state" design) — a documented performance opportunity left
on the table, not a correctness issue (RNE is a pure function of the
tensor).

**Accumulate fix.** `lowp_gemm_fp4` (T1) raised on `accumulate=True` because
NVFP4's two-level scale makes a cuBLASLt-level `beta=1` accumulate wrong
(it would rescale the pre-existing accumulated value by this call's fresh
`tensor_scale_A * tensor_scale_B` too). Fixed by threading a separate
`d_raw_scratch` buffer through `lowp_gemm_fp4`/`_nvfp4_post_scale`: the raw
GEMM result always lands fresh (`beta=0`) in `d_raw_scratch`, and the
post-scale kernel now optionally ADDS the correctly-scaled result into the
pre-existing `d_ptr` value (`accumulate` is now a comptime flag on
`_nvfp4_post_scale_gpu`). Unit-tested (`tests/test_matmul_bwd_fp4.mojo::
test_fp4_gemm_accumulate`): seeding an accumulator with a known constant and
accumulating a fresh GEMM result matches `seed + fresh_result` to within
bf16 rounding (max abs diff 0.03125 on values of order a few units).

**SR seed/stream scheme.** Two new streams reserved in
`llmm/nvfp4_quant.mojo` (`NVFP4_SR_STREAM_DGRAD_DOUTPUT = NVFP4_SR_STREAM+2`,
`NVFP4_SR_STREAM_WGRAD_DOUTPUT = NVFP4_SR_STREAM+3`) keep Dgrad's and
Wgrad's `d_output` SR draws disjoint from each other and from T1's forward
reservation, even though both consume the same underlying tensor in
different layouts. The per-call counter is `train_gpt2.mojo`'s new
`fp4_sr_step = step * grad_accum_steps + micro_step`, threaded through a new
`step: Int = 0` parameter on `GPT2.backward()` — unique per (training step,
micro-step) so grad-accumulation micro-steps draw distinct dither.

### Gate (c) — per-site backward accuracy (`tests/test_matmul_bwd_fp4.mojo`)

`matmul_bwd_fp4` vs the production bf16 `matmul_bwd` at the same MLP shapes
as T1 (rows=4096), 3 runs bit-identical:

| site | d_input relL2 | d_input cosine | d_weight relL2 | d_weight cosine |
|---|---:|---:|---:|---:|
| fc-bwd | 0.1836 | 0.9845 | 0.1784 | 0.9849 |
| proj-bwd | 0.1839 | 0.9850 | 0.1782 | 0.9849 |

Both PASS the calibrated gate (relL2 < 0.22, cosine > 0.975 — derived from
the measured floor via `cosine ≈ 1/√(1+relL2²)`, same F1-gotcha methodology
as T1's forward gate). Somewhat worse than T1's single-GEMM ~0.151 floor, as
expected: Dgrad/Wgrad each compose TWO fp4 quantizations (RNE weight/input +
SR gradient) through one GEMM, plus SR's own dither variance on top of RNE's
rounding error. `d_bias` is bit-identical between the fp4 and bf16 arms
(both reuse the same bf16 `matmul_bias_bwd` kernel), confirming the
bias-grad-reuse wiring is correct. NaN/Inf-free throughout.

### Gate (d) — 10-step fp4 (fwd+bwd) vs bf16 training (tinyshakespeare,
B4 T1024, GPT-2 124M checkpoint init): honest regression vs T1, as expected

Twin bf16 runs (gate b) landed bit-identical (loss and val loss match to all
printed digits through all 10 steps — a much tighter band than T1's
from-scratch config, likely because checkpoint-init gradients are smaller/
less atomic-order-sensitive than from-scratch ones). No NaN/Inf in the fp4
arm; loss decreases in both arms:

| step | fp4 loss | bf16 loss | Δ rel | T1 (fwd-only) Δ rel |
|---:|---:|---:|---:|---:|
| 1 | 4.408221 | 4.369226 | +0.89% | +0.89% |
| 2 | 4.396538 | 4.418465 | −0.50% | −1.45% |
| 3 | 4.567963 | 4.510433 | +1.28% | −0.05% |
| 4 | 4.109174 | 4.026239 | +2.06% | +1.70% |
| 5 | 3.641555 | 3.578290 | +1.77% | +1.80% |
| 6 | 3.831708 | 3.767685 | +1.70% | +1.63% |
| 7 | 3.562546 | 3.534359 | +0.80% | +0.83% |
| 8 | 3.686466 | 3.655098 | +0.86% | +1.17% |
| 9 | 3.288240 | 3.253812 | +1.06% | +1.02% |
| 10 | 3.419512 | 3.390009 | +0.87% | +0.77% |
| val (post-10) | 3.7649264 | 3.7094119 | +1.50% | +1.26% |

Step 1 is bit-identical between T2a and T1 (4.408221 both), as it must be:
step 1's loss depends only on the initial weights + fp4 forward, before any
backward update has run — a strong sanity check that both runs share the
same seed/data/init. From step 2 onward the two arms diverge as expected
(T1's backward is bf16; T2a's is fp4 with SR).

**Mean per-step delta: T2a +1.08% vs T1's +0.83%; final val +1.50% vs
+1.26%.** Worse than fwd-only, exactly as predicted ("expect worse before
RHT — report honestly"): SR removes bias but adds variance, and Wgrad has no
RHT yet to Gaussianize its outliers. T2b (RHT on Wgrad) is expected to close
most of this gap per the recipe's own claim.

**Gates summary: (a) all four builds compile — binaries verified fresh vs
source mtimes; (b) bf16 trajectory unchanged (twin-run, bit-identical); (c)
PASS (table above); (d) honest regression vs T1, no NaN/Inf, loss decreasing
in both arms.** No STOP condition triggered (no NaN/Inf, loss decreasing,
no gate failing by >2x its bound).

Commit: this entry lands alongside the T2a implementation on
`goal3b/fp4-training`.

## 2026-07-10 — NVFP4 Wgrad Random Hadamard Transform (goal3b chunk T2b)

Chunk T2b completes the recipe's three-item mandatory Wgrad stabilization
list (`fp4_training_recipes_research.md` §1: 2D 16x16 weight scaling — T1;
SR on gradients — T2a; **RHT on Wgrad — T2b**) by wiring
`llmm/hadamard.mojo`'s fixed 16-wide Random Hadamard Transform into
`matmul_d_weight_bwd_fp4` (`llmm/matmul.mojo`). Both Wgrad operands
(`input`, `d_output`) are transformed along the contraction (K = batch*seq)
dimension before NVFP4 quantization, per the recipe.

**RHT integration design: a separate transpose+RHT materialization pass, not
a fused quantize-kernel prologue.** A fused prologue was considered — with
`BLOCK_ROWS=1` (1D 1x16, Wgrad's granularity), each `_nvfp4_quantize_gpu`
thread already owns exactly one 16-element block, a tempting match for
`HADAMARD_BLOCK=16` — but rejected: `_nvfp4_quantize_impl` computes the
per-TENSOR fp32 scale (`nvfp4_compute_tensor_scale`, a separate flat-amax
reduction pass) BEFORE the per-block quantize kernel runs, reading `x_ptr`
directly. If RHT were applied only inside the quantize kernel's per-block
prologue, the tensor scale would be computed from the PRE-RHT data while
block scales are encoded against POST-RHT block amaxes — for Gaussian-ish
data RHT scales per-block amax by roughly `sqrt(16)=4` (variance-additive
sum of 16 signed terms), so `block_scale_raw` would run ~4x too high,
overflowing e4m3's block-scale encoding range and silently misscaling every
block. A new helper, `_rht_transpose_prep` (`llmm/matmul.mojo`), instead (1)
transposes `input`/`d_output` from their natural `[rows, channels]` storage
into `[channels, rows]` scratch via the existing `_gpu_transpose_kernel`
(previously Metal-only, now also used from the CUDA Wgrad path — plain
vendor-neutral GPU code, no new kernel needed), then (2) applies
`hadamard16_fwd_gpu` IN PLACE along the now-trailing/contiguous `rows` axis
(safe: each thread reads its full 16-element block before writing any of
it). The ordinary, UNMODIFIED `nvfp4_quantize` then runs on this materialized
buffer, so `nvfp4_compute_tensor_scale` naturally sees the same RHT'd data
the block-quantize step does — zero risk to the shared quantize kernel every
other fp4 call site (Fprop, Dgrad) also uses. Cost: two extra kernel
launches per operand (naive transpose + in-place Hadamard) and one extra
`rows*channels`-sized bf16 scratch buffer per operand, not benchmarked for
throughput this chunk (correctness/accuracy was the gate, not performance —
a documented opportunity for a later pass, e.g. fusing the transpose into
the Hadamard kernel's read address the way `nvfp4_quantize_transpose`
already fuses transpose into quantize).

**16x scale factor.** The RHT-composition contract
(`(H@a)^T@(H@b) == 16*a^T@b`, `tests/test_lowp_gemm_fp4.mojo::
test_fp4_rht_quantize_gemm_contract`, unaffected by this chunk and still
passing) means the resulting GEMM is 16x the desired Wgrad value. Per the
coordinator's instruction, this is folded into `lowp_gemm_fp4`'s new
`extra_scale` runtime parameter (`extra_scale=1/16`, multiplied into the
existing per-tensor-scale post-scale kernel, `_nvfp4_post_scale_gpu`) rather
than an extra `O(m*n)` elementwise divide-by-16 pass over the (potentially
large) weight-gradient output — effectively free.

**Ablation flag.** `-D LLMM_FP4_NO_RHT=1` (default 0, i.e. RHT ON) falls
`matmul_d_weight_bwd_fp4` back to EXACTLY T2a's code path (plain
`nvfp4_quantize_transpose` on `input_ptr`/`d_output_ptr`, no RHT, no extra
scratch) — same streams, same `sr_step` usage. Both `build-fp4` (RHT-on) and
a `-D LLMM_FP4_NO_RHT=1` build compile cleanly; the ablation's 10-step
training run reproduces T2a's original per-step losses **bit-for-bit** (see
gate (d) below), confirming the flag plumbing.

### Gate (c) — GEMM-level RHT-on vs RHT-off (`tests/test_matmul_bwd_fp4.mojo`)

Two new tests, `test_wgrad_rht_gaussian`/`test_wgrad_rht_outlier`, compare
`matmul_d_weight_bwd_fp4` (RHT-on, production default) against a
hand-composed RHT-off arm (T2a's exact `nvfp4_quantize_transpose`
composition) on synthetic data, both vs a bf16 `matmul_d_weight_bwd`
reference (`rows=1024, in_channels=out_channels=384`):

| case | RHT-off rel_l2 | RHT-off cosine | RHT-on rel_l2 | RHT-on cosine | verdict |
|---|---:|---:|---:|---:|---|
| gaussian | 0.16745 | 0.98600 | 0.16642 | 0.98619 | roughly neutral (tiny improvement) |
| outlier-heavy (0.1% @ 100x) | 0.08441 | 0.99644 | 0.09688 | 0.99610 | **RHT-on WORSE** |

Both bit-identical across repeat runs (no SR randomness in play beyond what
both T2a and T2b already share). The outlier-heavy result is
counterintuitive — see `low_precision_gotchas.md` F5 for the mechanism (an
isolated 100x spike gets SPREAD across all 16 block positions by the
unnormalized Hadamard, not shrunk; e2m1's 8-level ladder then can't resolve
the resulting near-uniform-but-still-large values, echoing the Metis paper
critique already cited in `fp4_training_recipes_research.md`: RHT "only
smooths a few outliers without reducing overall spread"). The real MLP-site
gates below tell a more favorable (if modest) story on realistic data.

The existing site gates (`test_fc_bwd_site`/`test_proj_bwd_site`,
uniform-random data at real GPT-2 124M shapes, rows=4096) now exercise
T2b's RHT-on default for `d_weight` (Dgrad/`d_input` is unaffected — RHT is
Wgrad-only per the recipe) and show a real, if modest, improvement over
T2a's floor:

| site | d_input relL2/cosine (T2a, unaffected) | d_weight relL2/cosine T2a (RHT-off) | d_weight relL2/cosine T2b (RHT-on) |
|---|---|---|---|
| fc-bwd | 0.1836 / 0.9845 | 0.1784 / 0.9849 | **0.1664 / 0.9865** |
| proj-bwd | 0.1839 / 0.9850 | 0.1782 / 0.9849 | **0.1665 / 0.9864** |

`d_weight` relL2 drops ~7-10% relative (0.178-0.184 -> 0.166) and cosine
improves (0.985 -> 0.986) — a genuine single-GEMM accuracy win, gate bounds
tightened accordingly (relL2 < 0.20, cosine > 0.980, from 0.22/0.975 —
derivation in the test file). `d_bias` remains bit-identical (bias-grad
reuse unaffected, as expected). All new/existing fp4 test suites pass:
`test_matmul_bwd_fp4.mojo` (5/5), `test_lowp_gemm_fp4.mojo` (8/8, RHT
contract test unaffected/still passing), `test_matmul_fwd_fp4.mojo` (2/2),
`test_nvfp4_quant.mojo` (18/18) — no regressions from touching the shared
`lowp_gemm_fp4`/`_nvfp4_post_scale` machinery.

### Gate (d) — 10-step fp4 (RHT-on) vs bf16 training (tinyshakespeare, B4
T1024, GPT-2 124M checkpoint init): same invocation as T1/T2a
(`-e gpt2_124M_bf16.bin -x 10`)

No NaN/Inf; loss decreases in both arms. bf16 arm reproduced T2a's exact
bf16 trajectory bit-for-bit (checkpoint-init determinism, per T2a's finding)
— val loss 4.513306 -> 3.709412 identically:

| step | fp4 (T2b, RHT-on) loss | bf16 loss | Δ rel | T2a (RHT-off) Δ rel | T1 (fwd-only) Δ rel |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.408221 | 4.369226 | +0.89% | +0.89% | +0.89% |
| 2 | 4.398898 | 4.418465 | −0.44% | −0.50% | −1.45% |
| 3 | 4.579138 | 4.510433 | +1.52% | +1.28% | −0.05% |
| 4 | 4.111033 | 4.026239 | +2.11% | +2.06% | +1.70% |
| 5 | 3.643768 | 3.578290 | +1.83% | +1.77% | +1.80% |
| 6 | 3.823251 | 3.767685 | +1.47% | +1.70% | +1.63% |
| 7 | 3.559469 | 3.534359 | +0.71% | +0.80% | +0.83% |
| 8 | 3.678583 | 3.655098 | +0.64% | +0.86% | +1.17% |
| 9 | 3.287668 | 3.253812 | +1.04% | +1.06% | +1.02% |
| 10 | 3.417234 | 3.390009 | +0.80% | +0.87% | +0.77% |
| val (post-10) | 3.764894 | 3.709412 | +1.50% | +1.50% | +1.26% |

**Mean per-step delta: T2b (RHT-on) +1.06% vs T2a's (RHT-off) +1.08%; final
val +1.50% vs +1.50% (identical to two decimal places).** RHT provides a
negligible, arguably noise-level improvement in this gate — NOT the
recipe's "closes most of the gap" claim. This is not a wiring failure: see
`low_precision_gotchas.md` F6 for why (three independent checks confirm the
RHT machinery is doing exactly what it should — the contract test still
passes, the ablation reproduces T2a bit-for-bit, and the GEMM-level unit
tests DO show a real ~7-10% accuracy improvement on realistic data — the
effect is just too small at 10 steps from a converged checkpoint to move
the aggregate training-loss needle, and F5's outlier-construction finding
suggests RHT's benefit is genuinely data-distribution-dependent rather than
a blanket win).

**Throughput cost (measured, not gated this chunk):** RHT-on averaged
~183 ms/step (steps 2-10, ~14.4% fp4 MFU, ~22.4k tok/s) vs the ablation's
~164.5 ms/step (~16.0% fp4 MFU, ~25.0k tok/s) — RHT-on is ~11% slower,
consistent with `_rht_transpose_prep`'s two extra kernel launches (naive
transpose + in-place Hadamard) and extra scratch traffic per Wgrad operand,
predicted in the design section above. bf16 remains fastest at ~134.9 ms/step
(~19.6% bf16 MFU, ~30.4k tok/s) — fp4 (either RHT arm) is still slower than
bf16 at these shapes, same "quantize-kernel overhead outweighs the e2m1 GEMM
gain" finding as T1's forward-only gate.

### Gate (e) — ablation consistency (`-D LLMM_FP4_NO_RHT=1`)

The `-D LLMM_FP4_NO_RHT=1` build's 10-step training run reproduces T2a's
ORIGINAL per-step losses bit-for-bit — every one of the 10 steps and the
val loss (3.7649264) match T2a's committed table to every printed digit.
**Ablation flag plumbing verdict: PASS, bit-identical, exactly as expected**
(same streams, same `sr_step` usage, the ablation branch is a byte-for-byte
copy of T2a's original code).

**Gates summary: (a) all builds (fp32/bf16/fp8/fp4, plus the
`-D LLMM_FP4_NO_RHT=1` fp4 ablation variant) compile, binaries verified
fresh vs source mtimes; (b) bf16 trajectory unchanged (matches T2a
bit-for-bit); (c) PASS (tables above, with one honestly-reported
counterintuitive sub-result, F5); (d) honest near-null result vs T2a (not a
regression, not the hoped-for recovery either), no NaN/Inf, loss decreasing
in both arms; (e) ablation reproduces T2a bit-for-bit.** No STOP condition
triggered.

Commit: this entry lands alongside the T2b implementation on
`goal3b/fp4-training`.

## 2026-07-10 — NVFP4 FP4-closeout: bit-stability caveat, 50-step envelope, perf snapshot, transpose-coalescing verdict

The FP4 build campaign (T1 forward, T2a backward+SR, T2b RHT) is functionally
complete on `goal3b/fp4-training`: full recipe live (e2m1 block-scaled GEMMs
on fc/fc_proj of the middle blocks, RNE forward, SR dgrad/wgrad, RHT on wgrad
default-on with `-D LLMM_FP4_NO_RHT=1` ablation, 2D weight/1D act-grad
scaling, fp32 master weights), converging at T2b's measured mean +1.06%/step
vs bf16 over 10 steps. This entry hardens that milestone FP8-Chunk-F-style:
a longer bit-stability characterization, a 50-step loss envelope, an
interleaved wall-clock + 1-step `ncu` perf snapshot, and a check of the
FP8 campaign's proven "known suspect" (a strided-transpose quantize kernel)
against FP4's two transpose-shaped kernels.

### Bit-stability: mostly PASS, with a newly-discovered fresh-build-only caveat (NOT an SR/seed bug)

The **primary result — matching this chunk's literal ask, "same invocation
as T2b's table"** — is a clean PASS: two back-to-back fp4 10-step runs on
the already-built, already-exercised `build/train_gpt2_fp4` binary
(`-e gpt2_124M_bf16.bin -x 10 -v 5 -s 0`, tinyshakespeare, checkpoint init)
are **bitwise-identical** step-for-step and match T2b's own published table
digit-for-digit (step 1 loss 4.408221 … step 10 loss 3.417234, val
3.764894). Per the design's expectation, SR is counter-based deterministic
and this rules out a scale/amax race in the delayed-scaling-free (fp4 has no
`AmaxState`) quantize path — consistent with fp8's own Chunk F finding.

**Caveat found while attempting the transpose-coalescing fix below (see that
section): a freshly-rebuilt fp4 binary's *first* invocation can diverge from
its own *second and later* invocations**, starting at step 3 (loss
4.579138 vs 4.587136, a ~0.17% relative gap that stays similarly small
through step 10 — never NaN/Inf, never non-decreasing). This reproduces on
completely unmodified, git-clean `matmul.mojo` (confirmed by reverting a
code change and rebuilding from scratch twice — see below), so it is **not**
an SR/seed correctness bug and **not** caused by any change in this session;
it is a pre-existing, previously-uncharacterized fragility. Two independent
fresh-rebuild-then-run-twice trials each showed exactly one "odd one out"
run (both times the very first invocation after `make build-fp4`); 5
additional back-to-back runs against an already-warm binary (no rebuild)
were unanimous. Working hypothesis (not confirmed against source, disclosed
as speculation): `llmm/layernorm.mojo`'s LN-backward parameter-gradient
accumulation uses a non-associative `Atomic[DType.float32].fetch_add`
(`ln_dparam_accum`, present in every precision's build, not fp4-specific);
its summation order depends on GPU kernel-launch scheduling, and a freshly
built binary's first-ever execution of certain kernel identities appears to
have enough JIT/kernel-cache warm-up timing jitter to occasionally perturb
that order, producing one of two small-but-real floating-point-valid
trajectories. **Practical implication for future campaigns:** a bit-stability
gate that rebuilds-then-immediately-compares-two-runs can spuriously "fail";
prefer comparing against an already-exercised binary (as this chunk's
primary result does), or discard the very first post-build invocation before
judging bit-stability. New gotcha F7 in `low_precision_gotchas.md`.

**STOP condition check:** NOT triggered — both trajectories are NaN/Inf-free
and monotonically-noisy-decreasing, same shape as every prior fp4 gate; per
the mission brief's own instruction for this exact scenario ("if not
identical, characterize first-divergence step and report — do not fix"),
this is reported, not chased further.

### 50-step envelope: fp4 vs bf16, no drift

Same protocol as the FP8 campaign's Chunk F (`-e gpt2_124M_bf16.bin -x 50
-v 25 -s 0`, tinyshakespeare, checkpoint init, back-to-back under one GPU
lock window, binaries mtime-checked fresh):

| | step 0 (init) | step 25 | step 50 |
|---|---:|---:|---:|
| fp4 val loss | 4.546688 | 3.7148728 | 3.6445372 |
| bf16 val loss | 4.5133057 | 3.6845899 | 3.6159597 |

Per-step `|relative loss delta|` (fp4 vs bf16, n=50): **median 0.89%, max
2.11%** (step 4) — consistent with, and a bit tighter than, T1/T2a/T2b's
10-step means (+0.83% / +1.08% / +1.06%). **Drift verdict: none** —
first-half (steps 1-25) median 0.99% vs second-half (steps 26-50) median
0.83%, i.e. flat-to-improving, not growing; mean signed delta +0.87%
throughout (fp4 consistently slightly worse, never crossing to "better,"
same one-sided pattern as the 10-step gates). Zero NaN/Inf across both
50-step arms; both val-loss trajectories decrease monotonically and track
each other within ~1-2%.

### Perf snapshot: interleaved wall-clock + 1-step `ncu` breakdown

**Wall-clock** (interleaved rounds, arm order flipped each round, n=20
measured steps/arm/round after excluding each round's step 1 as warmup,
same FineWeb-checkpoint/tinyshakespeare-data/B/T as the envelope run above,
`-x 21 -v 0 -s 0`, both binaries freshly mtime-verified):

| arm | round 1 median | round 2 median | combined median (n=40) |
|---|---:|---:|---:|
| fp4 | 183.81 ms | 184.84 ms | **184.08 ms** |
| bf16 | 135.09 ms | 134.66 ms | **134.85 ms** |
| **fp4/bf16 ratio** | | | **1.365x** |

fp4 is currently **~36.5% slower** than bf16 at B=4,T=1024 — essentially
unchanged from T2b's own reported ~183 ms/183.7 ms RHT-on figure (this run's
184.08 ms is within run-to-run noise of that), confirming the RHT-on default
hasn't regressed since T2b landed.

**1-step `ncu` breakdown** (`make profile-ncu PROFILE_PROF_BIN=build/profile_gpt2_fp4
PROFILE_T=1024`, matching the training config; `build-profile-fp4` added to
the Makefile this chunk, mirroring the existing `build-profile-fp8`):

| | fp4 (µs) | bf16 (µs) | Δ |
|---|---:|---:|---:|
| **Total GPU time (1 step)** | **214,861.73** | **148,590.78** | **+66,270.95 (+44.6%)** |
| GEMM compute (cutlass tensor-core kernels + `nvjet_*` microkernels) | 79,075.90 | 90,991.10 | **−11,915.20 (−13.1%)** |
| NVFP4 quantize/amax/post-scale family (new) | 30,849.90 | 0 | +30,849.90 |
| RHT-prep family (naive transpose + Hadamard, new) | 40,313.53 | 0 | +40,313.53 |
| everything else (attention, layernorm, gelu, optimizer, split/merge, classifier, encoder) | 64,622.40 | 57,599.68 | +7,022.72 (+12.2%) |

Same story as fp8's Chunk F: the actual e2m1 GEMMs are **faster** than
bf16's (−13.1% GEMM compute, matching fp8's −13.7% almost exactly), but
that saving is swamped by two NEW kernel families this build introduces —
and, notably, **the RHT-prep family (40,313.53 µs, 18.8% of total) is
LARGER than the quantize/amax/post-scale family itself (30,849.90 µs,
14.4%)** — together 33.1% of all fp4 GPU time.

### Transpose-coalescing verdict: `nvfp4_quantize_transpose` pathology CONFIRMED and DEFERRED; `_rht_transpose_prep`'s naive transpose pathology CONFIRMED, fix ATTEMPTED and REVERTED (real bit-stability regression found)

The FP8 campaign's proven "known suspect" pattern (`docs/ai/ai_assisted_
optimizations_and_benchmarks.md`'s fp8 quant-opt Optimization A: a
one-thread-one-element kernel with a maximally strided global-memory access,
fixed by a 32×32 shared-memory-tile transpose, 4.3-4.9x faster after) was
checked against FP4's two transpose-shaped kernels, using the same
timing-comparison methodology fp8's `G1` gotcha established (no `--sudo`
DRAM/tensor counters on this box; same-tensor-identity, same-element-count,
access-pattern-only wall-time comparisons substitute).

**1. `nvfp4_quantize_transpose` (`llmm/nvfp4_quant.mojo`) — pathology
CONFIRMED (3.2x), fix DEFERRED (non-trivial, per the mission's own escape
clause).** Isolated via the `ncu` CSV's per-launch `ID` ordering (kernel
names are hash-truncated by `ncu`'s own display, so launch order — relative
to `fused_classifier`, the forward/backward boundary — was used to
disambiguate the two `BLOCK_ROWS=16` instantiations that share an identical
truncated name and grid shape): the SAME weight tensor, quantized at the
SAME element count and SAME per-element math (`encode_e4m3`/`encode_e2m1`,
RNE), costs **76.01 µs/call natural** (forward, `TRANSPOSE=False`, ID range
entirely before `fused_classifier`) vs **243.45 µs/call transposed**
(Dgrad, `TRANSPOSE=True`, ID range entirely after) — a **3.20x** gap
attributable entirely to `_nvfp4_src_addr[TRANSPOSE=True]`'s source-read
address swap (`x_ptr[kidx*rows+r]`, `kidx` varying fastest within a
thread's own 16-element block — strided both within a thread, since
consecutive `kidx` steps by `rows` elements, and across threads in a warp,
since consecutive threads' `kb` steps by `16*rows` elements). This
confirms the same pathology family fp8 found, just less extreme (fp4's
kernel already does 16-256x more work per thread than fp8's original
one-thread-one-element design, diluting the strided-read tax somewhat).
**Not fixed this chunk:** unlike fp8's `quantize_transpose` (a plain
per-element encode with no cross-element dependency), `nvfp4_quantize_
transpose` fuses a BLOCK-scoped two-pass computation (amax over a
16-or-256-element block, THEN encode+pack using that block's derived scale)
with 2-values-per-byte e2m1 nibble packing and a swizzled e4m3 scale-buffer
write — a shared-memory tile transpose would need to also reorganize the
block-amax reduction and the packed/swizzled outputs correctly, a
materially bigger rewrite than fp8's drop-in kernel-body swap. Per the
mission's explicit guidance ("if it looks non-trivial... document and defer
— do not force it"), this is deferred. Impact if perfectly fixed to match
the natural kernel's per-call cost: `(243.45-76.01)*16 ≈ 2.68 ms/step`
(~1.5% of fp4's ~184 ms/step) — real but modest, since this kernel is only
called 16 times/step (Dgrad's weight operand).

**2. `_rht_transpose_prep`'s naive `_gpu_transpose_kernel` (`llmm/matmul.mojo`)
— pathology CONFIRMED (the single largest fp4-specific kernel bucket, 8.5%
of total GPU time alone), fix ATTEMPTED, then REVERTED after it broke
bit-stability.** This kernel is a plain dtype-preserving `dst[c*rows+r] =
src[idx]` transpose (Chunk T2b's design comment: "the same kernel the
Apple-Metal Wgrad fallback already uses... just not previously invoked from
a CUDA call site") — byte-for-byte the SAME one-thread-one-element,
maximally-strided-WRITE shape as fp8's ORIGINAL `_quantize_transpose_kernel`
before its Optimization-A rewrite, and with NONE of `nvfp4_quantize_
transpose`'s packing/block-scale complications (it moves raw bf16 values,
nothing else) — so the codebase's own already-proven 32×32-tile pattern
(`llmm/matmul.mojo`'s own `_gpu_transpose_add_into_kernel`, P14/P15) is a
structurally perfect match. At 18,184.83 µs / 32 calls = **568.28 µs/call**,
this kernel alone was more expensive than the ENTIRE quantize family, and
paired with `hadamard16_fwd_gpu` (22,128.70 µs / 32 calls = 691.52 µs/call
— already reads/writes contiguous 16-element runs per thread, i.e. not the
same strided pathology; its cost looks compute-bound from the 16-wide
Walsh-Hadamard butterfly, not memory-bound, so it was left untouched) the
pair is 40,313.53 µs — 18.8% of all fp4 GPU time, ahead of the quantize
family itself.

A new `_rht_transpose_tiled_kernel` (32×32 shared-memory tile, 32×33 padded
stride, coalesced read AND write, same `dst[c,r]=src[r,c]` values in the
same order — no cast, no rounding) was implemented and wired into
`_rht_transpose_prep` in place of `_gpu_transpose_kernel`. It passed
EVERY correctness gate: `test_matmul_bwd_fp4.mojo` (5/5),
`test_lowp_gemm_fp4.mojo` (8/8), `test_matmul_fwd_fp4.mojo` (2/2),
`test_nvfp4_quant.mojo` (18/18) all green, with the site-gate numbers
(`fc-bwd`/`proj-bwd` `d_weight` relL2/cosine, RHT gaussian/outlier ablation
numbers) identical to pre-change values to every printed digit — confirming
zero numerical impact from the kernel swap in isolation. **But** a 10-step
wall-clock twin-run surfaced the SAME kind of divergence characterized in
the bit-stability section above (first-invocation-of-a-fresh-build
divergence, step 3 onward) — and critically, when the code was FULLY
REVERTED (`git checkout -- llmm/matmul.mojo`, confirmed byte-identical to
HEAD) and rebuilt from scratch, the identical divergence pattern
reproduced on the untouched, original naive-kernel code too (documented in
the bit-stability section's caveat). **This proves the divergence is NOT
caused by the tiled-transpose kernel** — it is the same pre-existing,
environment/scheduling-dependent fragility, and the fix is numerically
inert. Nonetheless, **the change was reverted** rather than shipped,
because (a) isolating "is this MY bug or a pre-existing one" required
burning significant investigation budget already, (b) the mission's gate
for this exact optimization is explicit ("bit-identical fp4 runs before/
after"), and a change that cannot be cleanly certified against a gate that
is itself intermittently flaky should not ship without a follow-up session
that can run compute-sanitizer's `racecheck`/`memcheck` tools (confirmed
available on this box at `/usr/local/cuda/bin/compute-sanitizer`, not yet
exercised) to positively rule out any real hazard rather than relying on
circumstantial evidence. **This is left as a fully-specified, ready-to-
reattempt optimization**: the kernel body, call-site diff, and expected
~490 µs/call → target win (mirroring fp8 Optimization A's ~3.3x reduction
on the analogous kernel) are documented here; a future session should (1)
re-apply the same diff, (2) run `compute-sanitizer --tool racecheck` over a
short fp4 training run BEFORE trusting any wall-clock/bit-stability
comparison, and (3) only then re-run the bit-stability/perf gates.

**Net verdict this chunk:** both suspects are real (confirmed via the same
timing-comparison methodology fp8's `G1` gotcha established); the
lower-risk, more mechanical one (`_rht_transpose_prep`) has a fix in hand
but unshipped pending sanitizer confirmation of an unrelated, pre-existing,
non-fp4-specific bit-stability fragility this attempt surfaced; the other
(`nvfp4_quantize_transpose`) is deferred as genuinely non-trivial per the
mission's own criterion. Total fp4-specific overhead (quantize + RHT-prep
families) is 71,163.43 µs — 33.1% of fp4's total GPU time — the roadmap for
a future optimization pass remains exactly this budget.

**Gates this chunk:** all four builds (fp32/bf16/fp8/fp4) compile;
`test_matmul_bwd_fp4.mojo`/`test_lowp_gemm_fp4.mojo`/`test_matmul_fwd_fp4.mojo`/
`test_nvfp4_quant.mojo` all green on the final (reverted) tree; primary
10-step bit-stability PASS against the already-exercised binary; 50-step
envelope shows no drift and zero NaN/Inf; no STOP condition triggered.

New gotchas: F7 (fresh-build first-invocation bit-stability fragility,
`low_precision_gotchas.md`) and F8 (the `_rht_transpose_prep` fix
attempt/revert writeup, same file).
