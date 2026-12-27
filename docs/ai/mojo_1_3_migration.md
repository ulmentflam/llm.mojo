# Mojo 1.3.0 / MAX 26.8 migration: what broke, what we adopted, what we verified

A technical log of the December 2026 campaign that moved `llm.mojo` from
Mojo 1.2.0 / MAX 26.7 to **Mojo 1.3.0 / MAX 26.8** (both released 2026-12-17).
It is the companion to [`mojo_1_0_migration.md`](mojo_1_0_migration.md) (the
1.0 break list) and to the plan, [`mojo_1_3_migration_plan.md`](mojo_1_3_migration_plan.md),
which was written before the work and carries dated corrections where it turned
out wrong. The structured-kernel (`llmm/hal/`) follow-up is design-only so far:
[`structured_kernels_hal_design.md`](structured_kernels_hal_design.md).

**Validation gates:** "passes" below means the Makefile gate printed its
`result ... status=pass` / `tests result=pass` line under `LLMM_LOG=llm`, run
from a worktree whose binary mtime was checked against the source. Baseline
numbers are from a read-only Mojo 1.2 worktree (`main` at `c1f83d3`) run in the
same session; every 1.2-vs-1.3 comparison in this document is against that
worktree, not against numbers recalled from older docs.

**Scope:** this is a pure toolchain migration. No kernel was rewritten for
performance and no behaviour was meant to change. Where behaviour did change
(or nearly did), it is listed under "Bugs found by verification".

---

## 1. What changed in Mojo 1.3 / MAX 26.8 and the idiom we adopted

The first `make check` on 1.3 failed `typecheck` (38 pyrefly errors from the MAX
Python reorganisation); once fixed, `mojo precompile llmm` reported about 250
errors in 29 of 40 package files before the compiler stopped. The plan has the
first-pass error table. This section is the end state: one entry per change that
hit us, with the pattern the tree now uses.

### 1.1 Closures: capture lists replace `capturing` and `@__parameter`

`capturing` is gone, as are `@__parameter` / `@__copy_capture`. A closure now
declares a capture list after its signature (after `raises`, before `->`), and
is passed to `sync_parallelize` as a runtime value.

```mojo
def _worker(w: Int) {imm}:               # was: @__parameter def _worker(w: Int):
    ...
sync_parallelize(_worker, n)             # closure is a value
traced_parallelize["label"](_worker, n)  # was traced_parallelize["label", _worker](n)
```

Forms: `{imm}`, `{var}`, `{var x, y}`, `{mut x}`, `{var^}`. `read` was removed
(use `imm`). We default to `{imm}`: the old capture was by reference, so an
immutable-reference capture reads the same values, and a write to a captured
variable fails to compile instead of silently landing in a copy (`{var}` would
allow that silent write). Writes through a captured pointer (`p[i] = v`) are
fine under `{imm}` and are how every parallel worker here stores results.
`llmm/profiler.mojo` `traced_parallelize` now takes the worker as a runtime
argument. 64 `{imm}` sites after the sweep; no `{var}`, `{mut}`, `{var^}` or
`{read}` anywhere in the tree (V1 grepped).

### 1.2 `DeviceContext` is parametric on a `CompilationTarget`

MAX 26.8's `DeviceContext` carries its target, and each target is a distinct
type. `DeviceContext[]` is the *accelerator* type, so a CPU context cannot be
stored in one. Gen 1 wrote `DeviceContext[]` wherever a context was stored, and
`make verify-cpu` aborted with "DeviceContext with target nvptx64-nvidia-cuda
cannot be created with api 'cpu'". Idiom (`llmm/vendor.mojo`, commit `b9659af`):

```mojo
from llmm.vendor import CPU_CTX_TARGET, GPU_CTX_TARGET
struct Holder[target: StaticString, CT: CompilationTarget]:
    var ctx: DeviceContext[Self.CT]        # stored => parametric on CT
def use_ctx(ctx: DeviceContext) raises: ...  # argument => stays generic
Holder["cpu", CPU_CTX_TARGET](DeviceContext[CPU_CTX_TARGET](api="cpu"))
```

Anything that *stores* a context (field, `List`, `Optional`, global, return
type) takes a `CT` parameter. In the trainer `GPT2` is now
`GPT2[target, CT, WORLD_SIZE=1, recompute=False]` (callers write
`GPT2["cpu", _, 1]`; CT is inferred from the context argument) and
`ZeroContext[target, N=1, CT=GPU_CTX_TARGET]`. `train()` splits into
`train -> _train[target, CT, WS]` so each branch of the former runtime
CPU-vs-GPU switch instantiates its own typed path. `tests/_gpu_test_common.mojo`
is GPU-only, so `DeviceContext[]` is right there (it must bind
`DeviceContext[]` explicitly: `DeviceContext[_] is not concrete` blocked every
GPU test, `9077231`).

Related: `linalg.matmul` now infers its target from the context *type*
(`ctx: Optional[DeviceContext[target]]`); the `target=` parameter and the
`max.gpu.host._nvidia_cuda` module are gone (`from max.gpu.host import CUDA`).
Our own kernels still branch on the `target` string, so a CPU string paired
with a GPU-typed context would silently split devices. That is bug R2 below,
now a compile-time guard.

### 1.3 `Pointer` is non-nullable: `unsafe_dangling()` placeholders

`Pointer(unsafe_from_address=0)` aborts at run time on CPU, and at compile time
when evaluated in a comptime context (default argument values in
`attention_bwd` / `qk_norm` made `train_gpt2` die during instantiation at
`head_layout.mojo:109`, `e49d931`). Every one of the placeholder sites is an
operand a comptime variant never touches. `null_mut_ptr` / `null_immut_ptr`
(`llmm/head_layout.mojo`) and the ~35 sites in `train_gpt2.mojo` now return
`Ptr.unsafe_dangling()`.

**Stdlib caveat, and why we still use it.** The 1.3 doc for `unsafe_dangling`
says the address "may potentially be that of a valid pointer, which means this
must not be used as a 'not yet initialized' sentinel value." Some of our
placeholders *are* compared by equality (`targets == NULL_INT32_PTR`,
`params_memory == NULL_DTYPE_PTR`). V2 probed what the toolchain actually does:
`unsafe_dangling()` is `align_of[T]` (f32/i32 = 4, bf16 = 2, int8/fp8 = 1),
identical across calls, comptime vs runtime, origins, and host vs inside a GPU
kernel. No real allocation can equal it (`vm.mmap_min_addr = 32768`; CUDA device
VAs start near 13.9 GB; zero-size host buffers return real malloc addresses and
zero-size device buffers return -1), and every equality is same-typed (the
pointer `__eq__` requires equal `T`). So the equality use is safe on this
toolchain, exercised at run time (every 74-step run prints `sample step=74`,
which goes through the targets-absent branch), and **not guaranteed by the
docs**. Converting those sentinels to `Optional` is an open follow-up (section 7).
The one place an `Int`-zero test meets a dangling-initialised field is
`kv_cache.att_probs_addr = Int(self.acts.att_probs)`; it is always re-pointed
into `acts_memory` first, so latent only.

### 1.4 `FileHandle` ownership

`FileHandle` is no longer implicitly copyable and `close()` consumes it
(`f^.close()`); a `mut FileHandle` argument cannot be consumed. The
`allocate_parameters` path takes the model handle as `var` and closes it at the
end of the call (`36a971c`); profiler, checkpointing (13 sites), safetensors,
tokenizer and the tests use `f^.close()`. V1 verified each site closes once at
the same point as before: `FileHandle.__deinit__` closes ignoring errors, so a
raise still closes through the destructor, same as 1.2.

### 1.5 `String.find` / `rfind` return `Optional[Int]`

`s.find(x) == -1` would now be always false. The three `rfind` call sites
(`infer_gpt2.mojo`, two in `train_gpt2.mojo`) use `.or_else(-1)`, reproducing
the 1.2 sentinel exactly. Grep found no other `find`/`index`, no `== -1` on an
Optional, no `splitlines`, no negative integral powers, no `SIMD.ne`, and
`ord('"')` is a single codepoint.

Not silent after all (measured, not assumed, on 1.2 and 1.3): `SIMD.cast`
results for integer narrowing and in-range fp8 are identical, and scalar float
`!= NaN` is identical (only `SIMD.ne` changed, which nothing here uses).
fp8 *overflow* (value above max normal) was not measured. A gen-1 agent added an
fp8 clamp to the `test_lowp_gemm` oracle on that unmeasured premise; it was
reverted (`9e7cbab`) under the pure-migration rule: the test stays as on `main`.
It passes unchanged on 1.3.

### 1.6 cuBLAS bindings removed: `llmm/cublas_ext.mojo`

MAX dropped `cublasGemmStridedBatchedEx`, `cublasLtMatrixLayoutSetAttribute`
and `LayoutAttribute`. The new `llmm/cublas_ext.mojo` re-adds them as FFI
(`external_call` to the `_64` symbol with Int64 arguments, which is what our
callers already used on 1.2) plus `_convert_to_cublas_transpose`. V1 checked it
against the CUDA 13.0 headers in `/usr/local/cuda-13.0/targets/sbsa-linux/include`:
`cublasLtMatrixLayoutAttribute_t` values (TYPE=0, ORDER=1, ROWS=2, COLS=3, LD=4,
BATCH_COUNT=5, STRIDED_BATCH_OFFSET=6, PLANE_OFFSET=7), the
`cublasGemmStridedBatchedEx_64` argument list arg for arg, CUBLAS_OP_N=0 /
OP_T=1, and the Int32 / Int64 sizes passed for BATCH_COUNT and
STRIDED_BATCH_OFFSET. Runtime evidence: `test_attention_shape_change` 4/4 (same
as baseline), plus two new tests, `test_cublas_strided_batched` (2, mutation
checked) and `test_matmul_epilogues_cpu` (5). The Lt batched-layout path itself
is dead in production (`USE_LT_ATTN=False`), so for it the header check is the
only check.

`linalg.matmul` epilogues are now a value argument:
`matmul[...](c, a, b, epilogue_fn, ctx=ctx)`. V1 confirmed on CPU (probe at
M=7, K=13, N=10) that bias, no-bias and bias+gelu match a naive fp32 reference
exactly, and that `use_tf32` defaults to True on both versions.

### 1.7 Custom ops: `execute` has no `target`, tensor args are trait-bound

In MAX 26.8 every `@register` custom op's `execute[...]` drops the `target`
parameter (use `ctx.target.is_gpu()`; our `ctx_target_name` / `as_*_tensor`
helpers in `llmm/vendor.mojo`) and tensor arguments are
`Some[Input/MutableInput & TileTensorable]`. 29 sites across 15 files
(`1c176d2`). The `adamw` / `muon` ops keep a `dtype` op parameter, so the Python
caller passes `parameters={'dtype': ...}`. Effect: `pytest tests/` went from 308
failures (all "execute target") to 5 immediately after the merge.

### 1.8 MAX Python: `max.experimental.*` graduated; graph layers moved to legacy

`max.experimental.{nn,tensor,functional}` became `max.nn` / `max.tensor` /
`max.functional` (the pyrefly errors). The graph-API layer classes
(`Linear`, `LayerNorm`, `Embedding`, `LayerList`) moved to `max.nn.legacy`,
deprecated with removal slated for MAX 27.1, and `max.nn` is now the eager API.
`infer_gpt2_max_graph.py` therefore defines its own ~100-line scaffold over
`max.graph.Weight` and ops (`7984193`), keeping weight names (dotted attribute
paths, `h.<i>.` for blocks) and strict loading, and additionally checking shape
and dtype per weight. This is a reimplementation, not a rename, and deserves
its own review (V1 N3).

### 1.9 `TestSuite` prints lowercase result lines

Mojo 1.3 prints `    pass [ 0.001 ] test_x` and a `Summary [t] N tests run`
line. `scripts/test_log.py`'s `RESULT` regex expected `PASS|FAIL|SKIP`, so every
file reported `passed=0`, **a failure line would not have been counted** (only
the exit code gated), and "tied build" skip lines marked whole files as skipped.
`4269cc4` parses the lowercase lines and cross-checks the `Summary` line.

### 1.10 Smaller renames

`layout.tile_layout` -> `layout.layout` (`row_major`), `MIN_FINITE` ->
`min_finite`, `AddressSpace.SHARED` -> `.shared`, `UnsafePointer` removed
(`Pointer`, `unsafe_*` accessors), `alloc` returns an owning `Allocation`
(routed through `llmm/memory.mojo` `heap_alloc`). The `TensorCore`
`load_a`/`load_b`/`store_d` rewrite in flash attention is dead code
(`USE_FLASH_FWD=False`), so a green build proves nothing about it; by the API
dump it is equivalent, but it has never run (V1 N1).

---

## 2. Bugs found by verification

AI assistant verifier agents reviewed merged gen-1 work read-only and rebuilt probes.
Each finding below was routed to the owning agent, fixed, and re-proven.

| ID | Bug | Why the compiler accepted it | How the fix was proven |
| --- | --- | --- | --- |
| **B1** | `CpuBarrier` pump context in `llmm/zero.mojo` (`Optional[DeviceContext[]]` created with `api="cpu"`) would abort on the first CPU multi-rank barrier wait | `DeviceContext[]` is a valid type; it only fails when the CPU context is created | Pump context typed `DeviceContext[CPU_CTX_TARGET]` (`48ec2de`). Exercised by CPU multi-rank tests (test_zero family) plus X4's ZeRO CPU WORLD_SIZE=2 stage 1/2/3 runs: per-step losses identical to 1.2 (5 steps each, diffed) |
| **B2** | A dataloader shard that fails to open **aborted** (non-catchable) on the next read instead of raising `invalid file handle`. 1.2 left a closed handle in the field; 1.3's `Optional[FileHandle].take()` leaves it empty, so `.value()` aborts | `Optional.value()` on empty is a runtime abort, not a type error | V1 reproduced both behaviours with probes (1.2 raised, 1.3 `ABORT`, rc=133). Fix raises a catchable error before `.value()` (`e16d717`), with a new regression test in `tests/test_dataloader.mojo` (6 tests; baseline 5) |
| **R1** | `llmm/split.mojo` skipped absent planes with `Int(p) != 0`; after `unsafe_dangling()` the placeholder address is nonzero, so an absent plane would be read or written. Also the `head_layout.mojo` comment claiming nothing null-tests them was false | Both are plain integer compares. Unreachable today (all four callers pass three real pointers), so no test could fail | `is_placeholder_ptr` compares against the same-dtype sentinel (`71109a1`); new `tests/test_split_planes.mojo` passes 2 pointers for 3 splits, 3/3. V2 re-ran it from the merged sources (3/3) and probed that host-made and device-computed sentinels are equal for f32/bf16/i32 |
| **R2** | `linalg.matmul` picks CPU or GPU from the context *type*, our kernels from the `target` string; a mismatch silently runs hand-written kernels on CPU and only the GEMMs on GPU | A GPU-typed context with a `"cpu"` string compiles; it was masked only because context creation aborted first | `comptime assert` in `matmul_fwd` / `matmul_d_input_bwd` / `matmul_d_weight_bwd` that the target string agrees with the context type. It fired at the then-unfixed `train_gpt2.mojo:8558`, and stopped firing after the typed split landed; all six train configs and the lm_head/epilogue tests build with it on |

V1 also recorded as nits/risks: R3 (gen-1 narrowed generic `ctx: DeviceContext`
arguments to `DeviceContext[]`; compile errors, not silent), N2 (non-cuBLAS GPU
epilogue captures by reference; unreachable on GB10 and Metal), N4
(`traced_parallelize` runtime worker; same semantics).

---

## 3. Pre-existing problems this migration surfaced

None of these is caused by 1.3; each was found because the comparison needed a
baseline.

1. **`make verify-fp8-grads` is red on `main` (1.2).** `OVERALL GATE: FAIL`:
   cosine min 0.7550 (floor 0.93, 5 tensors at or below), relL2 median 0.2451 /
   max 0.6611 (envelope median<0.2, max<0.5), 4 depth-monotonicity violations.
   The 1.3 run prints the same summary lines as the 1.2 log. Treat it as a known-red
   gate and compare numbers, not the verdict.
   **Update 2026-12-26:** root-caused. The gate's debug-state batch was swapped on
   2026-10-22 and its thresholds had been fitted to the old one; no kernel
   regressed. The gate was redesigned and is green:
   [`fp8_grad_gate_batch_dependence.md`](fp8_grad_gate_batch_dependence.md).
2. **`make test-python`'s `--last-failed` retry masked a collection error.**
   The 1.2 baseline "17 passed, 3 xfailed, exit 0" ran **17 of roughly 440
   tests**: a collection error failed the first pass and the retry reran only
   `--last-failed`. The Makefile fix is merged (`69b8427`): it warms the MAX kernel
   cache serially first, retries only on pytest exit 1 with no collection errors,
   and requires the retry to re-pass at least the failed count. The valid 1.2
   baseline is 448 collected, 424 passed, 5 failed (the TF32-helper attention
   cases); 1.3 is 429 passed / 16 skipped / 3 xfailed.
3. **The sampler underflows into `<|endoftext|>` runs. FIXED** (sc/s1-sampler,
   verified by V10, follow-ups in sc/s2-sampler). `llmm/sampler.mojo`
   `sample_softmax` (llm.c semantics) took `exp(logit)` with no max
   subtraction. float32 `exp` returns exactly 0 below about -87.3, so when the
   step's max logit was below that, `norm=0`, `coin < cdf` was never true and it
   fell through to `return n - 1` = 50256 = EOT. Pretrained GPT-2 124M emits
   such logits, and once EOT is in context the next logits stay near -88,
   giving a trailing run (X7: fp32 seed 1337 gave 27/63 EOT tokens, identical on
   1.2 and 1.3, so not a migration bug). The sampler now subtracts the max logit
   and accumulates in Float64. Root cause and evidence:
   [`sampler_softmax_underflow_eot_bug.md`](sampler_softmax_underflow_eot_bug.md).
4. **GPU training is nondeterministic run to run, on 1.2 too.** V2 repeated the
   74-step runs: fp32 val_loss at step 74 spans 3.50228-3.50342 on 1.2 and
   3.50196-3.50271 on 1.3; step 1 is bit-identical in all six runs and every pair
   first differs at step 2 or 3 (two values, 4.717007 / 4.71702, produced by both
   toolchains). bf16 is bit-identical through step 42, then forks into discrete
   trajectories: 1.2 reproduced the 3.5068514 that gen-1 had seen on 1.3, and 1.3
   reproduced the 1.2 baseline 3.5054305 bit for bit. Likely a reduction-order
   effect; the kernel was not isolated. **A single-run val_loss gate needs a
   tolerance of at least 2e-3 (or a 3-run band); an exact match is not a valid
   gate.**
5. **fp8 gradient dump is nondeterministic** below print precision
   (`ln_1_gamma_layer00` differs run to run); the verify-fp8-grads table was
   byte-identical between 1.2 and 1.3 at the printed precision.

---

## 4. Verification evidence: 1.2 vs 1.3

Baseline = `main` `c1f83d3` on Mojo 1.2 (logs captured before the swarm). 1.3 =
`mojo-1.3` at or near the merge tips noted.

| Gate | 1.2 (`main`) | 1.3 | Verdict |
| --- | --- | --- | --- |
| `make check` / `make lint` | pass | pass at `1e32014` | same |
| `verify-cpu` | loss 5.2700706, steps final 0.37700075, grads 16/16, pass | identical numbers, pass (clean-worktree rerun, `99c17fc`) | bit-identical |
| `verify-gpu` | loss 5.2700114, steps final 0.3764951, grads 16/16, pass | steps final 0.37649554, pass | within 4.4e-7 |
| `verify-gpu-tf32` | loss 5.269666, steps final 0.3781826, pass | loss 5.269666, steps final 0.3784309, pass | steps differ by 2.5e-4 (tol 0.02) |
| `verify-init` | pass | pass | same |
| `verify-fp8-grads` | **FAIL** (cos min 0.7550, relL2 median 0.2451, max 0.6611, 4 violations) | same summary lines | same (red on both) |
| `make test-mojo` | 32 files, 325 passed, 1 skipped, 0 failed | 35 files, 336 passed, 1 skipped, 0 failed (`e140dfc`) | +3 new files, +10 new tests, +1 dataloader test |
| 74-step `make train` (fp32) val_loss | 3.503417 (r0); 3.50228-3.50342 over 3 runs | 3.5027106 (r0); 3.50196-3.50271 over 3 runs | inside 1.2 spread |
| 74-step `make train-bf16` val_loss | 3.5054305 (r0); trajectories A/B | 3.5068514; trajectories A/B/C | each 1.2 trajectory reproduced bit-exact on 1.3 |
| ZeRO CPU, WORLD_SIZE=2, z1/z2/z3, 5 steps | per-step losses | per-step losses identical to 1.2 (diffed from the X4 logs) | bit-identical |
| `test-python` (full, `make test-python`) | 424 passed, 5 failed (valid run, 448 collected; the 5 are the attention TF32-helper tolerance failures, below) | 429 passed, 16 skipped, 3 xfailed of 448 collected (gate fix merged, `69b8427`) | 1.3 fixes a test bug present on both |
| infer_gpt2 generation | fp32/bf16 token ids | identical token ids, smoke 6/6 | same |
| Performance (GPU B=4 T=1024, fp32/bf16/fp8/fp4) | 653.4 / 326.2 / 361.3 / 374.8 ms | 652.8 / 325.8 / 362.3 / 371.1 ms | within 2% each (shared GPU, ratios only; section 5) |
| Performance (CPU) | 1 rank 977 ms; 2-rank ZeRO 877 ms | 1 rank 979 ms; 2-rank ZeRO 964 ms | 1 rank equal; **multi-rank ZeRO +2.5% step time (95% CI +1.7..+3.3%), upstream runtime cause, accepted (section 5.2)** |

Notes on the table:

- The test-python failures (5 on the valid 1.2 default-env run; an earlier invalid-baseline accelerator run showed 12) were
  `prefer_accelerator` attention equivalence cases that got the strict fp32
  tolerance because the test asked CPU-only `torch.cuda` whether the box had a
  TF32 accelerator. `59f7eed` asks MAX's `Accelerator().api` instead; the same
  cases failed on 1.2. `-W error::DeprecationWarning` is clean on our Python.
- test-mojo extra tests: 10 new (5 `test_matmul_epilogues_cpu`, 2
  `test_cublas_strided_batched`, 3 `test_split_planes`) plus 1 in
  `test_dataloader`, which accounts for 325 + 11 = 336.
- `test_zero` skips 1 case at 1 GPU ("requires >=3 GPUs, found 1") on both.
- A ZeRO CPU run of 5 steps once printed 33-56 tok/s on 1.2 and 325-366 on 1.3.
  Those runs were not interleaved and are an ordering/load artifact, **not** a
  performance claim; section 5.2 has the paired result (multi-rank 1.3 is +2.5% slower).

---

## 5. Performance

Gate G1P (agent g1-perf), `mojo-1.3` @ `1e32014` vs the 1.2 baseline `c1f83d3`.
No source edits were made for it. Raw logs and drivers are in the session
scratchpad (`g1p/`), not committed.

**Verdict: no GPU regression (all four precisions within 2%); CPU single-rank
equal; CPU multi-rank ZeRO is +2.5% slower on 1.3 (paired, 95% CI +1.7..+3.3%; upstream runtime cause, section 5.2);
`-D WORLD_SIZE=16` compiles.**

**Caveat: the GPU was shared.** A stratum tenant (pid 3961456, about 33 GB,
94-96% GPU utilization) was present in every run; `nvidia-smi` samples before,
after and every second during each run showed no other foreign pid. Absolute
speed is therefore about 2.4x worse than on a quiet box (bf16 326 ms/step here
against 134 ms). **Only the 1.2/1.3 ratios are meaningful; do not quote the
absolute ms or tok/s as 1.3 performance.** Because the tenant sometimes went idle
for individual runs, the best-5-steps column is included as a less-contended view.

### 5.1 GPU training

Setup: `-i tiny_shakespeare_train -j val -b 4 -t 1024 -x 25 -v 0 -s 0 -g 0`
(fp32 `-e gpt2_124M.bin`; bf16/fp8/fp4 `-e gpt2_124M_bf16.bin`). 6 interleaved
1.2/1.3 pairs per config, order flipped each repetition, each run inside the GPU
slot; steps 1-3 excluded, the median of steps 4-25 is the trainer's own
step ms. Binary mtimes were checked against the last source change. "Range" is
the spread of the per-run medians.

| Config | 1.2 median ms (range) | 1.3 median ms (range) | Delta (median) | Delta (best 5 steps) | Verdict |
| --- | --- | --- | --- | --- | --- |
| fp32 | 653.4 (650-658) | 652.8 (647-655) | -0.1% | -1.3% | within 2% |
| bf16 | 326.2 (305-329) | 325.8 (306-327) | -0.1% | +0.7% | within 2% |
| fp8 | 361.3 (340-365) | 362.3 (361-365) | +0.3% | -0.8% | within 2% |
| fp4 | 374.8 (369-378) | 371.1 (370-373) | -1.0% | -1.2% | within 2% (noise) |

An earlier 12-step batch (4 pairs per config) agreed: bf16 -0.4%, fp8 +0.5%;
fp32 and fp4 were noisier because the tenant idled for some runs. The best
near-uncontended bf16 steps were 192-193 ms on 1.2 and 193-194 ms on 1.3.
0 runs were discarded for real contamination (the driver logged 18 false-positive
discards from its own filter flagging the run's own binary or teardown pid; those
runs completed rc=0 and are kept).

Not run: a separate long-seqlen configuration (the benchmarks doc defines none;
its parity-with-llm.c config is the B=4 T=1024 bf16 row, and `wpe` is 1024 so
T>1024 is impossible with this checkpoint). No `ncu`/`nsys`/SASS comparison was
made because no GPU configuration moved by more than 2%.

### 5.2 CPU

`LLMM_USE_CPU=1`, fp32, `-e gpt2_124M.bin -b 2 -t 64 -d 256 -x 7`; median of steps
3-7, 10 interleaved pairs, box load 8-10 from other agents on both sides.

| Config | 1.2 median ms (range) | 1.3 median ms (range) | Delta | Verdict |
| --- | --- | --- | --- | --- |
| 1 rank (`build/train_gpt2`) | 977 (930-1020) | 979 (948-1057) | +0.2% | equal, within noise |
| 2-rank ZeRO z1 (`-z 1 -pn 2`) | 877 (823-989) | 964 (881-1002) | +9.9% | superseded by the paired X11 result below (+2.5%) |

A second 2-rank batch (4 pairs, under `/usr/bin/time`) gave 917 vs 973 ms (+6%).
In that batch user+sys CPU time was equal (about 73 s on both) while voluntary
context switches were about 51k on 1.3 vs 46k on 1.2 (+12%); whole-process wall
was equal (9.2 vs 9.3 s) because start-up differs.

The +6-10% above is **superseded**: it was a ratio of medians-of-medians taken
at high box load. Agent X11 re-measured it paired and found the real gap is
small and has an upstream cause.

**X11 paired measurement.** Interleaved pairs with the order flipped each pair,
`uptime` logged per run, same args plus `-x 12`; statistic is the per-run mean of
steps 4-12 and the paired log-ratio with a t-CI. Box load 2.5-11 on both sides.
1.2 = `baseline/build/train_gpt2_w2` (`c1f83d3`), 1.3 = `g1-perf/build/train_gpt2_w2`
(`1e32014`; zero/profiler/train_gpt2 sources identical to `mojo-1.3` @ `69b8427`).

| Config | Pairs | 1.2 ms | 1.3 ms | 1.3 / 1.2 (95% CI) | Voluntary ctx switches 1.2 -> 1.3 |
| --- | --- | --- | --- | --- | --- |
| WS=1 | 6 | 972 | 976 | 0.989 [0.965, 1.013] | 190.3k -> 191.0k (equal) |
| `-z 1 -pn 2` | 12 | 929 | 951 | 1.018 [1.002, 1.034] | 78.8k -> 86.3k (+9.5%) |
| `-z 2 -pn 2` | 8 | 981 | 985 | 1.013 [1.000, 1.025] | 128.6k -> 139.1k (+8%) |
| `-z 3 -pn 2` | 8 | 1053 | 1074 | 1.029 [1.003, 1.056] | 135.7k -> 144.4k (+6%) |
| `-z 1 -pn 4` (`-b 1`, same tokens/step) | 8 | 1047 | 1073 | 1.028 [0.987, 1.071] | 66.3k -> 80.5k (+21%) |
| **all multi-rank pooled** | 54 | | | **1.025 [1.017, 1.033]** | |
| all WS=1 pooled | 12 | | | 0.994 [0.976, 1.014] | |

Result: **multi-rank CPU ZeRO is +2.5% step time (95% CI +1.7% to +3.3%, 54
interleaved pairs)** across z1/z2/z3 and 2 and 4 ranks; the gap does not grow
with ZeRO stage; WS=1 is equal. Multi-rank configs also use 1-3% *less* user+sys
CPU while taking longer wall time. G1P's own data analysed paired (mean of steps
3-7) gives 1.028 [1.011, 1.045] for 2 ranks and 1.011 [0.999, 1.024] for 1 rank,
so the +9.9% was noise from the ratio-of-medians under load (per-step spread is
about +/-10%).

**Root cause (upstream runtime).** In MAX 26.8 a rank thread (an AsyncRT worker)
waiting in CPU `DeviceContext.synchronize()` goes through the new `libMDriver.so`
and parks on `AsyncRT::Semaphore::wait` (futex); on 26.7 the same wait stayed
active in `libKGENCompilerRTShared`. gdb stack sampling of the real trainer
(`-z 1 -pn 2`, 3 interleaved runs per version, 40 samples x 21 threads, after
step 3), rank-thread stacks only:

| State | 1.2 (146 stacks) | 1.3 (177 stacks) |
| --- | --- | --- |
| computing | 56.8% | 52.0% |
| in `synchronize`, active | 39.0% (+1.4% in barrier pump) | 14.7% (+1.1%) |
| in `synchronize`, parked on semaphore/futex | **0.0%** | **31.6%** |

This explains the aggregates: each park is a voluntary context switch, active
waiting is gone (less CPU time), and each park adds wake-up latency (about 470
extra switches per step for 2 ranks, tens of us each, on a box at load 8-11, which
is the same order as the roughly 25 ms/step gap). WS=1 is unaffected because there
the trainer runs on the main thread, which is not a runtime worker and parks on
both versions. The callers are the `ctx.synchronize()` brackets in
`llmm/matmul.mojo` `_portable_matmul` and the ones inside linalg's CPU matmul
dispatch.

**Our code is not the cause** (all measured on both toolchains):

- `CpuBarrier` and its pump (instrumented copy of `zero.mojo`, medians of 10
  runs, both ranks summed): barrier wait 36.9 ms/step on 1.2 vs 32.1 on 1.3,
  pumps 992 vs 831 per step, pump time 28.0 vs 25.2 ms/step, 16 waits/step on
  both. Balanced 2-rank barrier round trip 21-25 us vs 14-19 us.
- CPU collectives at 124M fp32, WS=2: reducescatter 41.7 vs 38.5 ms, allgather
  37.2 vs 37.2 ms.
- `traced_parallelize` and every traced CPU kernel: equal within noise
  (about +/-1-4 ms per label, mixed signs); nested parallelize from a rank worker
  equal; CPU matmul under 2 concurrent ranks 0.997 [0.974, 1.021].
- Liveness: the pump assumes a worker waiting in `synchronize` re-enters the run
  loop; `tests/test_zero.mojo` built on 1.3 passes 21 / 0 failed / 1 skipped in
  3 of 3 runs, `test_barrier_does_not_strand_parked_asyncrt_work` 3/3.

**Disposition.** Owner is the upstream Mojo/MAX runtime (26.8 CPU
`DeviceContext.synchronize` wait strategy); no fix in `llmm/zero.mojo` or
`llmm/profiler.mojo`. Severity is low (the multi-rank CPU path is a dev/test
path), so the +2.5% is accepted. A report to Modular should carry X11's repro: R
ranks via `sync_parallelize`, each owning a `DeviceContext(api="cpu")` looping
`enqueue_cpu_function(work); synchronize()`. The microprobe shows the same
direction (R=2: vcsw +8.6%, R=4: +12%) but no significant latency difference; the
evidence for the report is the trainer stack sampling above. An untested
mitigation is in section 7, item 10.

**Earlier "1.3 is ~10x faster on CPU ZeRO" claim (X4) is refuted.** That number
(33-56 tok/s on 1.2 vs 325-366 on 1.3) came from non-interleaved runs: the file
mtimes show every 1.3 run (22:38:44-22:39:01) finished before the 1.2 runs
(22:39:42-22:41:46, 60 s each, at box load ~36). Re-run interleaved, the same
binaries do about 0.9 s/step on both sides. Ignore the old tok/s figures.

### 5.3 Compile

`mojo build -D WORLD_SIZE=16 ... train_gpt2.mojo` on 1.3 succeeds: 65.6 s wall,
2.3 GB max RSS, 0 errors (only the `MIN_FINITE` deprecation note every build
prints), using the Makefile's exact flags with an alternate `-o`.

`-D WORLD_SIZE=2` is not a distinct compile in practice: the 1.3 `WORLD_SIZE=2`
binary is the same size as the default one (4,780,112 B), and
`train_gpt2.mojo` selects the rank count at run time from {1, 2, 4, 8} (see the
"Supported values: 1, 2, 4, 8, or the compile-time WORLD_SIZE" message). Only
sizes outside that set (such as 16) need their own compile, which is why 16 was
the one built.

| Measurement | Status |
| --- | --- |
| `profile-ncu` top kernels, SASS diff | not run (no GPU config moved >2%) |
| Cold build time (`x10_old_cold` / `x10_new_cold`) | not measured by G1P; no figure is claimed here |

---

## 6. Process notes

- **Swarm generations.** Gen 1 (six AI agents, one per kernel family, each
  owning a disjoint file set in its own worktree) got every file parse-clean and
  all six `train_gpt2` configs *building* (default, bf16, fp8, fp4,
  rotary+qk_norm, WORLD_SIZE=2). Nothing ran: both runtime patterns (CPU
  context type, null pointers) only appear when code executes. Gen 2 was
  launched fresh with a written brief rather than resuming gen 1, and ran 9
  agents in parallel (six owners, a Python/MAX runtime agent, an AI assistant reviewer,
  an AI assistant design agent). Later, narrow one-task agents (X1-X10, P2, V2) handled
  integration, gates and the Python suite. Disjoint ownership is what made every
  merge mechanical; files an agent did not own went through a request file.
- **The compiler accepted behaviour changes.** B1, B2, R1 and R2 all compiled.
  They were found by AI assistant verifiers reading the diff against 1.3 semantics and
  by probes, not by the build or by any existing test. A second kind of catch was
  a claim that did not match the tree: a gen-1 agent reported reverting an
  unverified fp8 test clamp, but the revert had never been committed.
- **Measure before auditing.** The plan listed "`SIMD.cast` wraps on overflow" as
  a silent change; probing both toolchains showed identical results for the cases
  we use, which saved a tree-wide audit. The plan's other silent-change list
  (`find`, float `!=`) was likewise reduced to the three real `rfind` sites.
- **Weak comparisons.** A 74-step single-run val_loss comparison against one 1.2
  number looked like a regression until the run-to-run spread was measured (section
  3, item 4). The 1.2 `test-python` "baseline" was invalid for the same reason
  (item 2): check what a green number actually ran.
- **Coordinator discipline.** Per standing instruction the coordinator did no
  coding or investigation itself; code went to AI agents, investigation to
  Explore/AI agents, verification to AI assistant.

---

## 7. Open follow-ups

1. **`Optional` for absence sentinels.** Convert `train_gpt2.mojo` forward
   `targets` and the `NULL_*` sentinels to `Optional[Ptr]`, and route
   `is_placeholder_ptr` through the same place (V2 Q1). The current equality use
   depends on `unsafe_dangling()` being `align_of[T]`, which the stdlib doc does
   not promise.
2. **Sampler max-subtraction.** DONE: see item 3 of the findings above and
   [`sampler_softmax_underflow_eot_bug.md`](sampler_softmax_underflow_eot_bug.md).
3. **Extend the R2 guard** to the `_lowp` / `_fp4` matmul variants and to the
   attention Metal matmul calls.
4. **Metal / Mac run.** Nothing here was run on Apple Silicon; `make test` on a
   Mac session is required before the Metal path is called migrated. C0 also
   recorded a latent bug: `_attn_gemm_batched_metal` ignores `transpose_a`
   (`attention.mojo:4368`).
5. **RTX PRO 6000 ZeRO run.** WORLD_SIZE=4 ZeRO 1/2/3 smoke on the multi-GPU box
   has not been run; GPU collectives are not exercised on the GB10 (the 1-GPU
   skip above).
6. **Deprecation warnings** (positional `p[i]` -> `p[unsafe_offset=i]`,
   `ImmutAnyOrigin`, AnyOrigin captures) were recorded, not fixed.
7. **`make test-python` gate fix: done** (`69b8427`). Remaining related item:
   verify-fp8-grads stays red on `main` until its thresholds or the underlying fp8
   gradient quality are addressed.
8. **Swarm C** (`llmm/hal/` structured kernels) has not started; the design is in
   `structured_kernels_hal_design.md`. It starts only after 1.3 is on `main` (the perf gate
   in section 5 is filled).
9. **`infer_gpt2_max_graph.py` scaffold review**, and removal of any remaining
   dependence on `max.nn.legacy` before MAX 27.1.
10. **CPU ZeRO multi-rank +2.5% on 1.3: root-caused, accepted** (section 5.2).
    Upstream: file the MAX 26.8 CPU `DeviceContext.synchronize()` parking
    behaviour with Modular, with X11's repro (probe_sync) and the stack-sampling
    method. Optional, **untested** mitigation (owner `llmm/matmul.mojo` and
    `train_gpt2.mojo`): on the CPU target skip the `ctx.synchronize()` brackets
    around `linalg.matmul` in `_portable_matmul` (our CPU kernels run
    synchronously under `traced_parallelize`, and the stacks show linalg
    synchronizes internally). Gate it with `make verify-cpu` plus a WS=2
    loss-identity run against the unpatched binary before measuring.
11. **Barrier pump competes for worker threads.** In a probe where rank 0 does
    nested-parallel work (about 600 us per iteration) and rank 1 only waits at
    the barrier, rank 0 slows from about 560-620 us (alone) to 690-770 us (1.3) /
    790-1280 us (1.2), because the waiter's pump (8 no-op enqueue+synchronize
    round trips every 32 yields) competes for the pool. In training the barrier
    waits are short (about 2% of rank time), so the effect there is small.
12. **CPU multi-rank training under-subscribes the machine.** About 12 of 20
    runtime workers are parked at any instant in WS=2 training, on both
    toolchains, and CPU-s/wall-s is about 7.7. Possible perf work later.
13. **`WORLD_SIZE=2` binary is the same size as the default** (answered, no action):
    `-pn` dispatches at runtime to WS 1/2/4/8 instantiations compiled into every
    binary (`_dispatch_world_size`); the binaries differ only through
    `WORLD_SIZE_DEF` (section 5.3).

## 8. Swarm C (structured kernels)

Swarm C moved the hand-written GPU/Metal/CPU kernels onto a small shared layer,
`llmm/hal/` (tile I/O, Mma, pipeline, reduce, launch, trace, gemm), built on
Modular's portable pieces, under one rule: no performance regression on NVIDIA.
Wherever a hal kernel was not measured as not-slower on GB10, the old
implementation stays the NVIDIA route and the hal one ships for the other targets
or as an opt-in. Docs, one per family:

- [`structured_kernels_hal_design.md`](structured_kernels_hal_design.md): the plan and the probe results it rests on.
- [`structured_kernels_hal.md`](structured_kernels_hal.md): what `llmm/hal/` became, departures from the plan, first Mac run.
- [`structured_kernels_flash_attention.md`](structured_kernels_flash_attention.md): FlashAttention-2 fwd+bwd on hal; the GB10 default.
- [`structured_kernels_attention_gemm.md`](structured_kernels_attention_gemm.md): the batched attention GEMMs on `hal.gemm`; stays on cuBLAS on NVIDIA.
- [`structured_kernels_rowwise.md`](structured_kernels_rowwise.md): softmax, fused classifier, LayerNorm, global norm, Muon on hal reducers.
- [`structured_kernels_lowp.md`](structured_kernels_lowp.md): fp8/fp4 transpose kernels on `TransposeTile`; GEMMs stay on cuBLASLt.
- [`structured_kernels_cleanup.md`](structured_kernels_cleanup.md): dead code, deprecation sweep, GPU trace hook, ctx/target guard.

### 8.1 Routing after Swarm C

Compile-verified means `--target-accelerator apple-m4-metal4` cross-compiles
only. Mac batch 2 (below) ran the hal tests, probes, flash and hal.gemm on an M4 Max;
where it measured a route the cell says "measured slower on M4 Max, stays opt-in". sm_120 has never been measured
(no such card on the dev box), so it keeps the pre-Swarm-C route wherever the
rule needed a measurement.

| Kernel family | NVIDIA GB10 (sm_121) | NVIDIA sm_120 (RTX PRO 6000) | Metal | Portable GPU (`LLMM_FORCE_PORTABLE_GPU`) | CPU |
| --- | --- | --- | --- | --- | --- |
| Attention fwd+bwd, head_dim 64 | hal flash (default) | cuBLAS GEMM attention; flash opt-in via `-D LLMM_HAL_FLASH_FWD=1 -D LLMM_HAL_FLASH_BWD=1` | legacy scalar GEMM attention; hal flash measured slower on M4 Max, stays opt-in | hal flash (default) | unchanged vectorized row kernel |
| Attention, head_dim != 64 or fp32 with `LLMM_NO_TF32` | legacy GEMM route | same | same | legacy scalar kernels | unchanged |
| Attention batched GEMMs (GEMM route only) | cuBLAS strided-batched; `-D LLMM_HAL_ATTN_GEMM=1` opts in | same | legacy kernels; hal.gemm measured slower on M4 Max, stays opt-in | not reached (flash route) | not reached |
| Linear-layer GEMMs | cuBLAS / cuBLASLt (untouched) | same | existing Metal path (untouched) | untouched | untouched |
| fp8 / fp4 GEMMs and quantize | cuBLASLt; the transpose kernels use `hal.TransposeTile` | same, unmeasured | none (no fp8/fp4 path); wgrad transpose-add uses `TransposeTile`, compile-verified only | none | none |
| Row-wise: softmax, fused classifier, LayerNorm, global norm, Muon momentum | hal `BlockReducer` / `OnlineSoftmax` / `fast_exp` (`ex2.approx.ftz`) | same, unmeasured | same source, accurate `exp`; `pc_reduce` and the hal reduce tests pass on M4 Max, not A/B'd | same source | softmax keeps its SIMD `vectorize` path; `CpuReducer` elsewhere |
| Dead code, trace hook, ctx/target guard | all targets (trace is NVIDIA-only; `-D LLMM_TRACE_GPU=1`) | same | guard yes, trace stamps 0 | yes | guard yes |

Headline numbers (each from its doc, GB10 shared with a tenant, paired
interleaved A/B with an A/A arm): flash step time 0.718x bf16 and 0.712x fp32
versus GEMM attention (V9); row-wise kernels new/old within A/A noise, most with
byte-identical PTX; fp8 transposes byte-identical gradients on all 148 tensors;
attention GEMMs on hal 0.94-1.00x of cuBLAS, parity within noise, so cuBLAS stays.

**Mac batch 2** (M4 Max, GPU family 9, Metal 4, commit 875fa7c; mac/run2 fixed
`bench_attn_gemm`). Correctness: `mac_probes` 14 pass, 0 fail, 1 xfail
(`pb_pipe_own_relaxed`, expected), 0 hung; `pa_mma_apple` passes at 8x8x8 with zero
error. `make test-mojo`: 46 files, 7 skipped, 0 failed, 378 passed, 1 skipped (all skips
NVIDIA-only). `verify` cpu and gpu gates pass. The legacy `_launch_headout4_transA`
(default Metal dK/dV) worst bf16 relative error is 2.31e-2 against a 4e-2 bound, fp32
exact. `infer_gpt2` text is identical on GPU and CPU (the sampler fix holds). Speed
(ratio = hal / current Metal route, so >1 means hal is slower; 6 interleaved rounds,
rotated order): attention GEMM QK^T bf16 4.878, fp32 1.932; PV bf16 2.048, fp32 1.294;
dK/dV bf16 2.049, fp32 1.274 (A/A about +-2%); with the best hal tile config (cfg4) only
fp32 dK/dV wins (0.966). Flash against the current route: fwd bf16 0.674 (hal faster),
bwd bf16 1.823, fwd fp32 1.472, bwd fp32 4.544 (A/A +-0.6%). Train step B=4 T=1024 fp32:
flash/GEMM 2.086 [2.058, 2.097], A/A 1.001 [0.992, 1.005]; loss trajectories match
(max diff 5e-6 against A/A 4e-6). Both verify gates first failed STALE DEBUG STATE from
an old fixture in the Mac clone; regenerating it from `train_gpt2.py` gave a file
byte-identical to the September regen, so a local issue, not a code bug.

### 8.2 Open items

1. **The RTX PRO 6000 (sm_120) has not been measured.** Flash, `hal.gemm` and the
   hal row-wise kernels were only A/B'd on GB10; sm_120 keeps cuBLAS GEMM attention
   until `bench_attn_flash` and a trainer A/B run on that card.
2. **Mac run 2: done, Metal stays on the legacy routes.** Run 2 (batch 2 above) passed
   the hal tests, `pa_mma_apple` (8x8x8, zero error) and the probe pack, so hal is
   correct on Metal. It is not fast enough: hal.gemm is slower for every attention GEMM
   in bf16 and fp32 except fp32 dK/dV at the best tile config (0.966), and hal flash
   is faster only in bf16 forward (0.674); backward is 1.8-4.5x slower and the fp32 train
   step is 2.09x slower. Under the no-regression rule the coordinator decided: Metal keeps
   its legacy attention-GEMM and attention routes, and hal flash and hal.gemm stay opt-in
   there (`-D LLMM_HAL_FLASH_FWD=1 -D LLMM_HAL_FLASH_BWD=1`, `-D LLMM_HAL_ATTN_GEMM=1`). No
   routing code changed. Not measured on M5/family 10 (16x16 MMA) or with `ldmatrix`-style
   fragment loads; those could change the ratios.
3. **fp8 val loss shifts under flash.** 74-step fp8 val is 3.5196 with flash against
   3.5361 with GEMM attention, both deterministic; `verify-fp8-grads` (already a FAIL
   on mojo-1.3 and main) changes its table: median cosine improves, the worst
   tensors get worse. Unexplained; needs an owner.
4. **cuBLAS `COMPUTE_32F` is not strict for aligned shapes.** Pre-existing: cuBLAS can
   still pick a TF32 kernel for 16-aligned shapes on this handle, which affects the
   `LLMM_NO_TF32` verify gate (`verify-gpu`) and why the NO_TF32 attention route
   stays on cuBLAS.
5. **The quiet-GPU perf confirmation is pending.** Every Swarm C A/B ran with a
   resident ~39 GB tenant at 65-96% utilisation, so the paired ratios are
   trustworthy but absolute step times are about 2.3x inflated and a few-percent
   difference cannot be ruled out. A final no-regression pass on an idle GPU is
   still to do.

## AI use statement

Written with AI assistance (AI coding tools), directed by Evan
Owen. The section 5.2 CPU ZeRO result and follow-ups 10-13 come from agent X11
(AI assistant), written up by agent D3 (AI assistant). The migration itself was done by a coordinator session (AI assistant) directing
AI assistant implementation agents, AI assistant verifier agents (V1, V2, X7) and AI assistant/AI assistant
integration agents, each in its own git worktree. The facts in this document
come from those agents' handoffs and from the session's baseline and gate logs,
each cross-checked against the log or commit it came from while writing;
numbers in section 4 were re-read from the logs. The 1.3 behaviours were
established by compiling and running probes against the installed 1.3.0
toolchain (the unsafe_dangling, FileHandle and DeviceContext findings) and by
the CUDA 13.0 headers (the cuBLAS bindings), not from release notes alone.

Section 8 (Swarm C routing and open items) was written by agent Z1 (AI assistant) from the
`structured_kernels_*.md` docs and the integration tree, directed by Evan Owen.
The Mac batch 2 paragraph and open item 2 were written by agent Z2 (AI assistant) from the Mac agent's report.
