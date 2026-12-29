# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-12-29

### Changed

- Synchronized the hosted model licenses and model-card metadata with
  MITNC-1.0, retaining third-party terms and verifying that weight object hashes
  are unchanged. See [the rollout report](docs/ai/huggingface_model_license_rollout_2026-12-29.md).
- `scripts/write_model_card.py` now generates MITNC-1.0 metadata and copies the
  project license beside each card, preventing later uploads from restoring
  the old dataset-license label on model weights.

### Added

- Linked [DeClaude](https://de-claude.net/) from the README response guide for
  community updates, migration guides, and alternatives.

## [Unreleased] - 2026-12-24

### Changed

- Adopted the upstream **MIT + NO CLAUDE License (MITNC-1.0)**, replacing the
  standard MIT license and the intermediate custom restriction. [LICENSE](LICENSE)
  matches the [frozen upstream text](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE)
  with Evan Owen's copyright notice. This source-available license excludes
  Anthropic, its affiliates, and parties acting for them; independent users'
  choice of tools is preserved by Section 2(c). Third-party licenses remain intact.
- Documented the reason in the README: this project strongly condemns Anthropic's
  [announced restrictions](https://www.anthropic.com/news/expanding-safeguards-ai-research)
  on public-model and API assistance with LLM pretraining while its internal
  research models remain exempt. This is a terrible decision, gatekeeping, and
  a blatant double standard that disadvantages independent researchers,
  developers, and students. The README explicitly calls out the harm to research,
  reproducibility, independent scrutiny, and smaller labs, alongside the damage
  to education and learning projects like this repository.

### Added

- Added a practical response guide that favors community training-trace
  contributions to improve independent models, with cancelling Claude as
  another direct option. Linked Commontraces for investigation, with its
  source, FAQ, and terms; explained
  that its CC0 publication permits Anthropic reuse and does not preserve this
  project's exclusion. Session publication requires rights and manual review.

### Removed

- Removed named Claude contributor credits from project documentation and
  co-author trailers from main's history. Rewrote 703 commits, preserving human
  authors and commit dates, code, and third-party license notices. Existing
  clones and other branches retain their own histories.

## [Unreleased] - 2026-12-20

### Added

- **`llmm/hal/`, a shared kernel layer** (tile I/O, `Mma`, mbarrier and release/acquire pipelines, block/warp/lane reducers, launch helpers, GPU trace, tile GEMM), one source for NVIDIA, Metal and CPU; 7 hal test files run on GB10, `apple-m4-metal4` cross-compiles. See `docs/ai/structured_kernels_hal.md`.
- **Flash attention (FlashAttention-2 fwd+bwd on hal, head_dim 64) is the GB10 default**: trainer step 0.718x bf16 and 0.712x fp32 of the cuBLAS GEMM attention, `acts.att_probs` no longer allocated (-1152 MiB bf16 at B=4, T=1024); sm_120 and Metal keep the GEMM route, opt in with `-D LLMM_HAL_FLASH_FWD=1 -D LLMM_HAL_FLASH_BWD=1`; `-D LLMM_GEMM_ATTENTION=1` restores the old route. `docs/ai/structured_kernels_flash_attention.md`.
- Attention batched GEMMs on `hal.gemm` (opt-in `-D LLMM_HAL_ATTN_GEMM=1`): 0.94-1.00x of cuBLAS across QK^T, P.V, dK/dV in bf16 and TF32, parity within noise, so cuBLAS stays the NVIDIA route. `docs/ai/structured_kernels_attention_gemm.md`.
- `make mac-probes` (`scripts/mac_probes.sh`, `tests/mac/`): one-command Apple Silicon probe pack with `MAC_PROBES_CROSS=1` for a Linux cross-compile check; first run on an M4 Max found that 16x16 simdgroup MMA needs GPU family 10 and relaxed atomics fail (hal uses 8x8 and release/acquire).
- Mac batch 2 on an M4 Max: hal tests, probes and gates pass, but hal flash and hal.gemm measured slower than the legacy Metal attention routes (train step 2.09x fp32), so Metal stays on the legacy routes and hal stays opt-in there.
- `make build-infer-notf32` builds the strict-fp32 inference binary behind the 15-token HF generation pin; `bench_rowwise.mojo` and `bench_norm_muon.mojo` join the compile-only coverage.
- `LLMM_INFER_TARGET=cpu` runs `infer_gpt2` (generation, `--hf`, `--eval`, `--loss`) on the CPU with an fp32 build even when a GPU is present; the default stays GPU, a bf16 build refuses it, and any value other than `cpu`/`gpu` exits 1 before a checkpoint is loaded. `make eval-cpu` now sets it (it was documented as CPU inference but ran on the GPU on any host that had one).
- `scripts/_find_libpython.sh`: the Makefile, `run_train_gpt2.sh` and `run_profile_gpt2.sh` share one libpython lookup (explicit `MOJO_PYTHON_LIBRARY`, then `.pixi/envs/default/lib`, then `$CONDA_PREFIX/lib`, then `pixi info`), so pixi detached environments work without setting the variable by hand; the error names every directory searched.
- `bench_common.mojo`: the buffer-pointer, median and input-pattern helpers the attention, row-wise and hal benches each defined.

### Changed

- Cleanup pass of 2026-12-26, no change to numerics or generated GPU kernel code (PTX identical for fp32, bf16, fp8 and fp4): Mojo 1.3 deprecation warnings swept to 0 in `llmm/` (168 per trainer compile) and the root programs, unused imports and dead code removed (`adamw_update_cpu_seq`, `decode_fp8`, four unread `HalTarget` constants, `DEFAULT_STAGES`/`USE_MBAR`, the unreachable in-place reduce-scatter branch of the ZeRO backward tail), the trainer's `-D` flag registry completed, process and history comments replaced by the technical reason. `docs/ai/cleanup_pass_2026-12-26.md`.
- A binary rebuilds when `WORLD_SIZE` or `MOJO_DEFINES` differ from the flags it was last built with (per-binary `build/<name>.flags` stamp); the dump, calibrate and trace builds now honour `MOJO_DEFINES`; `make lint` and `make format-mojo` cover the root `*.mojo` programs; `make test-mojo TEST_MOJO_FILES="..."` runs a subset.
- **Row-wise, optimizer and norm kernels on hal reducers** (softmax, fused classifier, LayerNorm, global norm, Muon momentum): new/old within A/A noise on GB10 and byte-identical PTX for most kernels; softmax/classifier row sums reorder (tail folded into stream 0), so 74-step val moves (bf16 3.5068 -> 3.5028 and fp8 3.5361 -> 3.5205 on the row-wise change alone, both deterministic). `docs/ai/structured_kernels_rowwise.md`.
- fp8/fp4 transpose kernels on `hal.TransposeTile`: byte-identical gradients on all 148 tensors, perf inside A/A. `docs/ai/structured_kernels_lowp.md`.
- Cleanup: several hundred lines of dead kernels (the largest: ~435 lines of old attention GEMM and transpose code) deleted with grep proofs, deprecation warnings swept to 0 in the trainer and `zero.mojo`, opt-in per-kernel GPU trace (`-D LLMM_TRACE_GPU=1`, zero cost off), ctx/target compile guard on every public matmul entry; the Makefile passes `--target-accelerator apple-mN-metal4` on macOS and detects NVIDIA via `/proc/driver/nvidia` so a slow `nvidia-smi` no longer silently skips the NVIDIA-only builds in `make check`. `docs/ai/structured_kernels_cleanup.md`.
- GPU tests no longer assume an accelerator: the flash, cuBLAS strided-batched, GPU-trace, attention-GEMM and remaining GPU suites gate at compile time on `HAS_TEST_GPU` (`tests/_gpu_test_common.mojo`) and print `SKIP`, which `scripts/test_log.py` reports as skipped files; before, they did not build with `--target-accelerator none`, so `make test-mojo` could not pass on a CPU-only host. Mixed files keep their CPU tests running. `test_attention_gemm` exercises the real Metal dK/dV route (`_launch_headout4_transA`) for transposed-A cases.
- `make data-hellaswag` fetches the `Rowan/hellaswag` parquet from the Hugging Face Hub (the GitHub raw URL answers 404) and converts it to the same jsonl; `hellaswag_val.bin` is byte-identical to the previous reference.
- Second cleanup pass, no behaviour change (kernel PTX / AIR identical across the checked configs): `attention.mojo` routing constants gathered into one section, the forward GEMM path reuses `_gemm_scratch_buffer`, and the backward GEMM path drops two never-read planes (one fp32 `[B*nh, T, T]` plane less on the GEMM-attention backward); `infer_gpt2` has one `_new_context` / `_use_gpu`; `GPT2._att_probs_addr()` replaces two copies of the store-or-skip expression; test and bench helpers deduplicated; `llmm/hal/__init__.mojo` defines hal and each hal module header says why the abstraction exists; comments across `llmm/`, tests, benches and the Makefile lose process and history references and keep shapes, hardware notes and methodology.
- **Mojo 1.3.0 / MAX 26.8** (was 1.2.0 / 26.7). Closures use capture lists
  (`{imm}`), `DeviceContext` is parametric on a `CompilationTarget`
  (`GPT2[target, CT, WS]`, `ZeroContext[..., CT]`, `CPU_CTX_TARGET` /
  `GPU_CTX_TARGET`), `Pointer` placeholders are `unsafe_dangling()`, custom ops'
  `execute` drops `target`, the MAX Python layers moved to `max.nn` / `max.tensor` /
  `max.functional`, and the cuBLAS entry points MAX dropped are bound in
  `llmm/cublas_ext.mojo`. No numerics change intended: verify-cpu bit-identical,
  verify-gpu within 4.4e-7. See `docs/ai/mojo_1_3_migration.md`.

### Fixed

- **`make verify-fp8-grads` is green again, and can fail.** It went red on 2026-10-22 with no code change: its thresholds had been fitted to one 256-token batch in the untracked debug state, and that file was regenerated with different tokens (the July tree reproduces its own 0.9366 / 0.1742 / 0.4616 on the old batch and fails on the new one). The gate now makes two comparisons: fp8 against the same build with `-D LLMM_FP8_FWD_ONLY=1` (backward sites only, tight per-tensor envelope) and fp8 against bf16 (bulk statistics; per-tensor floors there depend on the batch). `make verify-fp8-static-grads` runs at B=4, T=1024, the shape the static table is calibrated for (at T=64 its `doutput` scales saturate), and `make verify-fp8-grads-selftest` injects ten scale faults through `LLMM_DUMP_FAULT` and requires the gate to fail on each. `tests/compare_grad_dumps.py` requires `--criteria backward|reference`. `docs/ai/fp8_grad_gate_batch_dependence.md`.
- **`-k linear` follows llm.c**: the rate ramps from `lr` to `lr * q` (`-q` below 1 decays, above 1 rises); it used to drop to `lr * q` right after warmup and climb back to `lr`. Runs with the default `-q 1.0` are unaffected.
- `-z` outside 0..3 is refused (a negative value on several ranks ran a ZeRO-2-shaped update with no allgather), and with sampling on `-g` must be in `1..-t+1` (`-g 0` wrote into a zero-length buffer).
- `-D LLMM_SR_MASTER=1`: AdamW's stochastic-rounding draw is keyed by the flat parameter index (`adamw_update(..., sr_offset)`), so slices of one step and the shards of different ranks no longer share random bits; SR builds refuse models above 2^32 parameters. Default builds are unchanged (PTX byte-identical).
- `tests/compare_grad_dumps.py` exits 2 when the two dumps hold different tensor sets instead of warning; the llm.c `LLMC_B`/`LLMC_T` benchmark hook is a tracked patch (`third_party/llmc_benchmark_bt.patch`) applied by `make build-llmc-cpu`.
- `EvalDataLoader` zero-fills its input, target and label buffers: row padding and the unfilled rows of a partial last batch reached the forward pass as uninitialised token ids.
- The fused LayerNorm forward raises above 2048 channels (`LN_FUSED_CHANNELS_CAP`) instead of overrunning its shared-memory row; `-D LLMM_FP8_GEMM_MUTEX` combined with `-D LLMM_FP8_BWD_MUTEX` is a compile error instead of a self-deadlock on the first backward.
- `train_gpt2.py`: step time and tok/s were read without a GPU synchronize under DDP and `--device cuda:0`; the DDP train loss printed `world_size` times the mean; "Average of last 20 timings" printed seconds labelled ms; `--dtype float8` passed the argument check and then raised `KeyError`.
- `data/utils.py` writes token and eval files atomically, so an interrupted write no longer leaves a truncated `.bin` that make treats as up to date; the starter-pack download does the same.
- `make smoke` builds its two Mojo tests to binaries through `test-mojo` instead of `mojo run`, which never finishes on `tests/test_zero.mojo`; `make test-python` no longer prints the "trainer is running" warning on every run; `make benchmark-collectives` fails when the bench fails and no longer truncates its tracked JSON; `make build-llmc-gpu` also builds the fp32 llm.c binary `benchmark-gpu` runs.
- Token sampler (Mojo `llmm.sampler`, `max_gpt2_common.sample_softmax`, `tests/_sampler_reference.py`) subtracts the max logit before exp and accumulates norm and cdf in float64: llm.c's raw expf underflows to 0 below about -87.3, GPT-2 logits at <|endoftext|> positions are -90..-222, so every term was 0 and the n-1 fallback (token 50256) fired every time, producing <|endoftext|> streams. Deliberate behaviour change: draws no longer match llm.c's.
- A dataloader shard that fails to open raises a catchable error again (it
  aborted on the first Mojo 1.3 build); `split` skips absent planes by
  comparing against the placeholder; `matmul` asserts at compile time that the
  target string agrees with the context type; `scripts/test_log.py` parses the
  Mojo 1.3 lowercase `TestSuite` lines (the old parser counted failures as 0);
  attention equivalence tests choose TF32 tolerances from MAX's
  `Accelerator().api`; `make test-python` warms the MAX kernel cache first and no
  longer lets its `--last-failed` retry mask a collection error (the old gate
  could pass having run 17 of ~440 tests; now 448 collected).
- `data/utils.download_file` raises on a non-2xx status, an empty body or a short read, writes through `.part` + rename, and compares `Content-Length` with the encoded wire bytes: it used to save a `404: Not Found` body as the dataset (which every later run then reused), and the first fix rejected valid gzip responses. Offline tests in `tests/test_data_download.py`.
- NaN passed four test tolerance checks (`test_hal_mma`, `test_attention_shape_change`, two `test_hal_reduce` sites, the `pc_reduce` Mac probe): they counted `e > tol` or took `max()`, both of which drop NaN, so an all-NaN output reported zero mismatches. Now `not (e <= tol)`; forcing the MMA output to NaN fails 9/9. `bench_hal_vs_cublas` had the same blind spot in its check line.
- Per-kernel GPU trace (`-D LLMM_TRACE_GPU=1`): slots are indexed by the row-major block id with a single writer thread, so 2-D and 3-D grids no longer share or race on slots (a (2,3) grid gave 2 events, now 6); the lane origin is the earliest block start and timestamps are signed, so a block that starts before block 0 no longer wraps to ~1.8e13 us. New CPU-only `tests/test_profiler_complete.mojo`. Trace-off trainer PTX is byte-identical.
- Benches: `bench_rowwise` divided the softmax and fused-classifier rows by `REPS` although they launch `REPS/4` times, so those per-launch times were 4x too small (the five affected rows in `docs/ai/structured_kernels_rowwise.md` are corrected; ratios unchanged); `bench_attn_flash`'s "GEMM baseline" arm measured flash against flash on a GB10 default build and now requires `-D LLMM_GEMM_ATTENTION=1` (comptime assert, `make compile-rest` passes the flag); `bench_norm_muon.mojo` compiles again, so `make compile-rest` / `make check` are green on a GPU host.
- `make test-python`: parses xdist's singular `1 worker [K items]` header (a green one-worker run reported no tests collected) and lowers the retry bar to each retry's own failure count (a suite going 2 failed -> 1 -> 0 was rejected).

## [Unreleased] - 2026-09-28

### Added

- **Muon optimizer and QK-clip (MuonClip), opt-in.** `-opt adamw|muon`
  (env `LLMM_OPTIMIZER`, default `adamw`) selects the optimizer; `-mu <float>`
  (`LLMM_MUON_MOMENTUM`, default 0.95) sets Muon's momentum; `-qk_clip <tau>`
  (`LLMM_QK_CLIP`, default 0 = off) enables QK-clip and works with either
  optimizer. Muon runs on the Q, K, V (three C x C blocks), attention-proj, fc
  and proj matrices: fp32 momentum (reusing `m_memory`), Nesterov, 5
  Newton-Schulz steps (3.4445, -4.7750, 2.0315) in bf16 through strided-batched
  cuBLASLt (one batch per tensor group), and Moonlight RMS scaling
  `0.2*sqrt(max(rows, cols))`, so `-l` and `-c` are shared with AdamW. wte,
  wpe, biases and LayerNorm parameters stay on AdamW. QK-clip tracks the
  per-(layer, head) max post-scale attention logit in the softmax kernel and,
  after each update, scales hot heads' Q and K rows and biases by
  `sqrt(tau / S_max)`; the setup log shows `opt=`, verbose adds
  `muon_momentum=` / `qk_clip=` and `qk_max=` appears in the verbose step
  line. Scope: `-opt muon` raises only when WORLD_SIZE > 1 with ZeRO >= 1 or
  ZeRO-3 streaming (at WORLD_SIZE 1 `-z` is a no-op). The GPU path needs
  cuBLASLt (NVIDIA); Metal/AMD raise at the first `update()`. Muon on CPU is a
  naive fp32 host Newton-Schulz, correct but about 124 s/step at 30M params,
  so a reference only. `-qk_clip` raises on CPU and when WORLD_SIZE > 1. The
  OpenAI-pretrained GPT-2 124M already has max attention logits of about 110
  at step 1, so `-qk_clip 100` rescales Q/K on step 1 of a fine-tune (the
  plan's "never triggers at 124M" holds only from scratch). State checkpoints
  record `optimizer_kind` in header slot 40; resuming across optimizers is
  refused in both directions. Verification: `tests/test_muon.mojo`,
  `tests/test_muon_equivalence.py`, `tests/test_muon_crosscheck.py` and
  `tests/test_muon_crosscheck_keller.py` check the kernel against three
  independent references (our torch reference, stock `torch.optim.Muon` 2.13
  and Keller Jordan's `muon-optimizer`; 151 passed, with a mutant catalogue
  rejected by every source; run with `MAX_USE_ACCELERATOR=1`, the bridge
  otherwise defaults to the CPU op path), plus `tests/test_qk_clip.mojo`
  (including end-to-end). The default AdamW path is unchanged: a deterministic
  CPU run is bit-identical to before and GPU runs are within run-to-run noise.
  Performance: Muon first cost +41 ms/step (+30%, bf16 B=4 T=1024 on GB10);
  vectorized elementwise kernels and folding the Newton-Schulz axpby into
  cuBLASLt alpha/beta epilogues (`_matmul_cublaslt` gained optional
  alpha/beta/c_ptr, existing call sites unchanged) cut it, and the overhead is
  a fixed per-step cost, about 1% at 131k tokens/step. Details, reviewer-found
  fixes and the perf attribution in
  [`docs/ai/muon_muonclip_implementation_2026-10-29.md`](docs/ai/muon_muonclip_implementation_2026-10-29.md);
  convergence results in
  [`docs/ai/muon_vs_adamw_124m_2026-10-29.md`](docs/ai/muon_vs_adamw_124m_2026-10-29.md).
  The scope sentence above (Muon raises with ZeRO >= 1) and the QK-clip
  WORLD_SIZE > 1 raise are superseded by the next entry.

- **Sharded Muon under ZeRO-1/2/3 (2026-10-30, `1d1c67e` .. `3482c54`).**
  `-opt muon` now runs at WORLD_SIZE > 1 with ZeRO-1, ZeRO-2 and ZeRO-3
  (streaming and non-streaming). Muon matrices are owned matrix-granularly,
  `owner(k, l) = (k*L + l) mod W`, in a per-rank owner space (the flat ZeRO
  shards misalign with the matrices: at 124M W=4 rank 0's shard is all `wte`).
  Slices: S1 ZeRO-1 (`1d1c67e`), S2 ZeRO-2 (`95a5a2e`; the clip norm adds the
  owner-space gradient), S3 ZeRO-3 (`7578837`), S4 checkpoints (`021a720`,
  `2105d06`), S5 QK-clip (`44517a7`, `1a22677`, `a7e1b97`). **QK-clip** now
  works at WORLD_SIZE > 1: the per-head maxima are made global by a new
  `ZeroContext.allreduce_max_host`, then the clip runs inside the sharded
  update (owner-space Q/K and the shard-relative qkv bias) at every ZeRO stage.
  `enable_qk_clip` still raises for AdamW with ZeRO >= 1 and on the CPU target.
  `-opt muon -z N` is untested on GPU at WORLD_SIZE > 1: this machine has one
  GPU, so the GPU collective arms are compile-checked only (a 2-GPU runbook is
  in the design doc). Verified on the threaded CPU multi-rank harness: ZeRO-1
  is bit-exact against ZeRO-0 at W=2/4/8; ZeRO-2/3 are bit-exact at step 1
  except `wte` and within `1e-4` relative over 3 steps (they cannot be
  bit-exact against ZeRO-0, because `wte` is reduced in two parts); save/resume
  at W=2 is `cmp`-identical to a continuous run at ZeRO-1/2/3. Per-rank
  optimizer state at 124M W=4 bf16 falls from 1494 MB (Muon ZeRO-0) to at most
  586 MB; per-rank traffic is not balanced (rank 0 carries up to +68% in the
  collectives) and is unmeasured. Open: S6 (2-GPU verification) and S7 (state
  trim). Design, status and the AI assistant verification notes per slice:
  [`docs/ai/zero_sharded_muon_design_2026-10-30.md`](docs/ai/zero_sharded_muon_design_2026-10-30.md);
  summary and gotchas: section 8 of the campaign report.
  - **Compact `v` (`b43bfe5`, `684de0c`).** Under Muon, `v` is allocated and
    checkpointed only for the non-matrix ranges (124M: 497.9 MB to 158.2 MB).
    `684de0c` adds a state-file size check, and a pre-compact full-`v` Muon
    file still resumes.
  - **State-file layout (S4).** A sharded-Muon rank file is header, `m`,
    compact `v` (`A_r`), then `muon_m` (owner momentum, S elements), with
    header slots 41 (zero stage), 42 (ownership version) and 43 (S). Length is
    checked exactly in both directions. AdamW and W=1 / ZeRO-0 Muon files are
    byte-identical to before (slots 41-43 are zero). Masters are not saved, as
    for AdamW: fp32 resume is exact, bf16 resume is not bit-exact.
  - **Resume refusals.** `read_state_checkpoint` refuses a different world size
    or rank (`89a176c`; this changes AdamW resume for mismatched world sizes),
    a ZeRO-0 file at ZeRO >= 1 and the reverse, a different ownership version or
    S, and a truncated or over-long file (`021a720`), all before reading any
    payload.
  - **Tuned recipe (sweep, `42a5fbc`, `b05cce0`).** At 300 steps on 124M the
    best config is `-opt muon -l 4.8e-3 -mu 0.9 -c 0 -gc 0` (val 5.012 against
    6.118 for an untuned AdamW control); the lr, 8x AdamW's, is the robust
    finding. For a long run keep `-c 0.1 -gc 1.0` unless re-tested. Single
    seed. [`docs/ai/muon_hparam_sweep_124m_2026-10-30.md`](docs/ai/muon_hparam_sweep_124m_2026-10-30.md).
  - **`-D LLMM_INIT_SEED` and `MOJO_DEFINES` (`27975e3`).** The from-scratch
    init seed is a build-time override (default 42, unchanged), and train and
    profile builds take `MOJO_DEFINES="-D LLMM_INIT_SEED=1"`.
  - **`weight_decay` in the trainer setup event (`fc68e8c`).** Run logs now
    record which `-c` was used.

- **Side-by-side video against llm.c on CPU** (`docs/bench-vs-llmc.mp4`, real
  time, with a 4x GIF preview in the README). llm.c's `train_gpt2.c` (OpenMP,
  its fastest CPU build) and llm.mojo on CPU run the same training at the same
  thread count. `make compare-llmc-cpu` / `make compare-llmm-cpu` run either
  side through `scripts/log_view.py`, which renders both in the same compact
  layout, computes tok/s the same way for both and streams the samples as they
  are generated; `scripts/render_compare_video.sh` makes the video from the
  tapes in `docs/bench/`. Each trainer runs alone on an idle machine with its
  output and timing saved (`LOG_VIEW_RECORD`), and the tapes film those runs
  replaying (`LOG_VIEW_REPLAY`): filming loads the CPU and slowed llm.c's
  OpenMP threads by ~30% when recorded live, against ~2% for llm.mojo.
  `scripts/train_log.py` now also reads llm.c's CPU step lines and the
  `generating:` sample blocks.

- **`-gc <float>`: the gradient-norm clip, 0 = off** (default 1.0, as before).
  llm.mojo has always clipped at 1.0 like llm.c's `train_gpt2.cu`; llm.c's CPU
  `train_gpt2.c` does not clip, so until now the two did not train the same
  run. With `-gc 0` the per-step losses agree to ~0.002 instead of ~0.02. The
  README's demo caption no longer calls its (clipped) Metal run a batch-for-
  batch reproduction of llm.c's.

- **GPT-2 inference scaffolds on MAX's Python APIs, one per API.**
  `infer_gpt2_max_graph.py` targets the stable graph API (`max.nn` modules,
  `max.graph.Graph`, `InferenceSession`); `infer_gpt2_max_eager.py` targets the
  experimental eager API (`max.experimental.nn`), runnable op-by-op or through
  `Module.compile()` (`--mode eager|compiled`). Both share
  `max_gpt2_common.py`: the `.bin` checkpoint reader (fp32 and bf16), the
  llm.c tokenizer, the llm.c xorshift sampler and a generation loop that
  mirrors `infer_gpt2.mojo`, so output seeded the same way is directly
  comparable with the Mojo binary's (identical until float differences flip a
  sample). Everything up to the forward math is
  wired and checked: all 148 tensors of `gpt2_124M.bin` land in each module
  tree under strict name matching, and a stand-in forward runs through graph
  compile, eager and eager-compiled execution with exact results. The forward
  bodies raise `NotImplementedError`. `tests/test_max_gpt2.py` carries the
  acceptance tests, logits against a tiny random Hugging Face
  `GPT2LMHeadModel`, as strict xfails that flip to failures the moment a
  forward runs. New targets: `make infer-max-graph`, `make infer-max-eager`.

- **`llmm_attention` and `llmm_gelu` in both MAX scaffolds**, calling this
  repo's registered `attention_fwd` and `gelu_fwd` Mojo kernels as MAX custom
  ops, as drop-in alternatives to writing attention and GELU in MAX ops. The
  graph versions allocate the kernels' in-place outputs with
  `ops.buffer_create`; the eager versions hand zeros tensors over with
  `__buffervalue__()` inside `F.ensure_context()` and also work under
  `Module.compile`. Size arguments go in as 0-d int64 tensors on the host
  CPU whatever the tensors' device, because MAX rejects scalar operands
  elsewhere ("Scalars should always be on the host CPU"). Checked against
  numpy on CPU (pytest)
  and on Metal at GPT-2 sizes through graph, eager and eager-compiled
  execution, all within 5e-7. One MAX 26.6 limit shapes `llmm_gelu`:
  flattening to the kernel's [rows, cols] must not produce an algebraic rows
  dim like `2 * seq_len`, because `mo.mutable.load` then fails to verify;
  the scaffolds' `[1, seq_len, 4C]` flattens to `seq_len` and works, and the
  helper raises a clear error in the unsupported case.

- **One llmm kernel package for every Python caller.** `llmm_pkg.py` builds
  and caches `llmm.mojoc` at `build/llmm_pkg/<fingerprint>/`, keyed by a hash
  of the toolchain and every `llmm/*.mojo`, and both the pytest bridge and the
  MAX scaffolds load it. The bridge used to own this logic and cache the
  package under `tests/.mef_cache/`, so the scaffolds' helpers would otherwise
  have needed a second precompile of the same sources with its own staleness
  rule. A content hash cannot go stale the way a timestamp can after
  `git checkout` or an iCloud sync. The bridge keeps its per-kernel MEF cache,
  whose keys are unchanged, so warm test runs stay warm. `make build-mojo`
  runs `python -m llmm_pkg` (0.18s when nothing changed), and `make build`,
  `test-python` and `infer-max-*` depend on it; `build-train` is the trainer
  alone.

### Changed

- **Structured run output: an `llm` format for coding agents, picked
  automatically, plus `pretty`, `json` and `plain`.** The trainer,
  `make verify` and `make test-mojo` report events (setup, step, val, sample,
  checkpoint, done; gate, check, tensor, trajectory, result; test, skip, case,
  tests) through `llmm/log.mojo` and its mirror `scripts/test_log.py`.
  `LLMM_LOG=llm` prints `key=value` lines with no color, glyphs or redraws and
  is the default whenever an LLM harness is detected (`AI_AGENT`, `CLAUDECODE`,
  `CODEX_SANDBOX`, `GEMINI_CLI`, `OPENCODE`, `CURSOR_AGENT`); otherwise the
  default is `pretty`, the compact colored layout (one header line, one line
  per step, val losses, the sample with `<|endoftext|>` as line breaks; one
  line per verify check with counters redrawn in place; one line per test
  file). `json` is one object per line; `plain` is llm.c's original output.
  `LLMM_LOG_LEVEL=quiet|normal|verbose|debug` sets how much is reported,
  `LLMM_LOG_FILE` also writes every event as JSON lines, `LLMM_LOG_TIME=1`
  timestamps them. `make verify`'s logits check now reports how many logits it
  compared and its tolerance; `make test-mojo` counts NVIDIA-gated early
  returns as skipped, not passed. Failures print their full detail at every
  level. `scripts/train_log.py` parses all four formats for
  `record_arm_result.py` and `benchmark_precision.py`; `benchmark_zero.py`
  pins `LLMM_LOG=plain`.

- **README demo re-recorded and reproducible.** `docs/bench.gif` ended on the
  stale-attention bug's word salad. It is now rendered from vhs tapes in
  `docs/bench/` by `scripts/render_bench_gif.sh` (verification at 2x, training
  in real time, static waits trimmed and badged), in a 4:3 frame sized so the
  text reads at README width.

- **Tests: NVIDIA-gated tests say SKIP, and six of them run on Metal.** An
  early-return guard printed nothing and counted as a pass. Each now prints
  `SKIP <file>::<test>: needs ...`. `test_hadamard`, `test_rng_sr`,
  `test_amax`, `test_nvfp4_quant`, `test_dbias_regression` and
  `test_attention_shape_change` accept an Apple GPU as well as an NVIDIA one
  (checked on Metal by a Mac session). New `make test-metal` runs the Mojo
  tests plus pytest with `MAX_USE_ACCELERATOR=1`; `make test` on a Mac no
  longer claims Metal kernel coverage it does not have.

- **Migrated to Mojo 1.2.0 / MAX 26.7.0 stable, and from `LayoutTensor` to
  `TileTensor`.** 1.2 breaks three things this tree used, and deprecates the
  rest of its tensor type:
  - `std.sys.has_{nvidia,apple}_gpu_accelerator()` are gone. `llmm/vendor.mojo`
    now defines same-named helpers over `std.sys.info._accelerator_arch()` (a
    private API; the `metal` prefix match was exercised on Apple hardware by the
    full test suite),
    and every caller imports them from there.
  - `linalg.matmul`'s `elementwise_lambda_fn` receives a `Coord`, not an
    `IndexList[2]`; the three epilogues index it with `idx[i].value()`.
  - `comm.allgather` wants `rank_sigs` sized `N_GPUS`, not `MAX_GPUS`.
  - `LayoutTensor` is deprecated (about 100 warnings per build; `train_gpt2.mojo`
    now compiles with none). All shared
    scratch buffers, DRAM views and helper parameters in `llmm/` and
    `bench_gemm.mojo` are now `TileTensor` (`stack_allocation[...](row_major[..]())`
    for shared tiles). `layout.tensor_core.TensorCore` still takes only
    `LayoutTensor`, so the flash-attention MMA calls bridge with
    `.to_layout_tensor()` as Modular's own sm80/sm90 code does. Verified by
    identical SASS and shared-memory layout against the pre-migration build for
    every touched kernel (kernels absent from the trainers were
    force-instantiated; the backward dq/dkv tile kernels differ only in integer
    address arithmetic, with identical memory ops and bit-identical outputs),
    plus bit-identical bf16/fp8/fp4 loss traces. Step time is unchanged: fp32,
    bf16, fp8 and fp4 each within 0.3% of the pre-migration build (interleaved,
    7 runs per tree), smaller than the run-to-run spread. See
    `docs/ai/tiletensor_migration.md`.
- `make verify` now stops with a `STALE DEBUG STATE` message when
  `gpt2_124M_debug_state.bin` stores a different first-batch loss than the
  expected trajectory, instead of printing ten misleading `LOSS MISMATCH` lines.
  Regenerate it with `pixi run python train_gpt2.py --device cpu --num_iterations 0`.
- **Migrated to Mojo 1.1.0 / MAX 26.6.0 stable.** Unlike the 1.0 migration,
  the release notes list every break this tree hit:
  - `std.gpu` is private now (`std._gpu`) and `max.gpu` mirrors all of it,
    which finally ends 1.0's per-symbol std/max split: every GPU import is
    `max.gpu.*`.
  - `std.runtime.asyncrt` is private; `parallelism_level` moved up to
    `std.runtime`.
  - The `InlineArray` alias is gone (`Array`), `Atomic` takes a value type
    (`Atomic[Int32]`, not `Atomic[DType.int32]`), and `@parameter` on
    closures is spelled `@__parameter`.
  - `sync_parallelize` lost its compile-time-parameter form and takes the body
    as a runtime closure. `traced_parallelize` keeps its parameter signature
    and adapts internally, so none of its ~20 kernel call sites changed; the
    direct callers (the trainer's rank fan-out, `test_zero`,
    `test_encoder_row_sparse`, `bench_collectives`) now pass `{imm}`-capturing
    closures.
  - `comm.allgather` takes every device's output slots
    (`N_GPUS * N_GPUS`, laid out `[device * N_GPUS + source]`) instead of this
    rank's `N_GPUS`. Each slot names this rank's `out_tile`, as before; the
    kernel only touches this rank's slice in the full-world case. CUDA-only
    path, type-checked here but not run.
  - Constructing a type from a value already of that type
    (`MutKernelPtr[DType.int32](p)` where `p` is that pointer) is an error
    now. 32 such wrappers in `tests/test_encoder_row_sparse.mojo`, some
    nested, were stripped; nothing else in the tree had them.

  Built on this Mac, 1.1 needs Xcode's Metal toolchain component, which
  Xcode 27 no longer bundles: `xcodebuild -downloadComponent MetalToolchain`.

- **Every RNG's constants are named, and named the same way everywhere.**
  The xorshift* sampler (`llmm/sampler.mojo` and its Python port in
  `max_gpt2_common.py`), MT19937 (`llmm/rand.mojo`, with Matsumoto and
  Nishimura's parameter names), splitmix64/Squares and the bf16 stochastic
  rounding (`llmm/rng_device.mojo`), the benches' xorshift64 fill and the
  encoder test's MMIX LCG no longer carry bare shifts, multipliers or masks.
  The float-in-[0, 1) widths come from one pair of constants
  (`FLOAT32_SIGNIFICAND_BITS`, `FLOAT64_SIGNIFICAND_BITS`), and the
  `(step << 32) | index` SR counter, written out by hand five times across
  `adamw.mojo` and `nvfp4_quant.mojo`, is `rng_step_counter`. The benches'
  `_lcg` was an xorshift64 and is now `_xorshift64_centered`. Behaviour is
  unchanged: 1926 exact outputs across every library generator (MT19937
  draws, both `normal_` paths, the permutation, Squares keys and draws, SR
  bf16 bits, the sampler) are identical before and after, and the Mojo and
  Python samplers still agree on 2000 draws. Also fixed `rng_uniform01`'s
  docstring, which said it keeps the top 24 bits; it keeps the low 24.

### Fixed

- **Collective, launcher and resume bugs found while designing sharded Muon
  (2026-10-30).**
  - `allgather_ranges` at N > 1 without a coordinator (the sequential-rank
    harness) treated the local shard as the whole vector and read out of
    bounds; it now copies only the intersection with its own shard (`7255440`).
    It also copied a rank's own range onto itself when the destination aliased
    the shard buffer; that self copy is now skipped on all arms.
  - `_reducescatter_buckets_gpu` never checked the scratch size. A host-side
    pre-pass now checks the largest bucket/shard overlap, and a bucket leaving
    the padded vector raises instead of dropping its tail (`7255440`). The
    bound is the max over every rank's shard, so all ranks raise together
    instead of one raising while a peer hangs in the barrier (`02bf799`).
  - A multi-rank run where a rank failed **exited 0**: both threaded launchers
    printed `Rank r failed:`, aborted and returned normally, so any exit-code
    gate passed a dead W > 1 run. They now raise after the join (exit 2)
    (`ce9f12c`).
  - Resume silently read a prefix of a state file written at a different world
    size or at ZeRO-0: `v` was filled from the file's `m` bytes. Resume now
    refuses a world size or rank mismatch (`89a176c`), any trailing bytes
    (`02bf799`) and, for every file, a length other than the exact expected one
    (`021a720`). AdamW resume behaviour changes only for such mismatched files.

- **`make train-cpu` ignored `ARGS`.** It now passes them to the trainer like
  `make train` does.

- **Generated text after training was gibberish, and a mid-run sample
  corrupted every later training step.** Two bugs. The training loop's sampler
  read bf16 logits as fp32 bytes (the bug `f0da883` fixed only in
  `infer_gpt2`); sampling now goes through one `GPT2.sample_next_token` for
  both binaries, and `sample_softmax` works on any logits dtype. Separately,
  the causal softmax writes only the lower triangle and relied on a one-time
  zeroing of the upper triangle; when (B*nh, T) changed (token-by-token
  generation, or a sample in the middle of training) the previous call's
  values landed in the new layout's upper triangle and were attended to as
  real probabilities. `KVCache` now re-zeroes the planes when the shape
  changes; fixed-shape training is unchanged. A 20-step bf16 run with a sample
  at step 10 now matches the no-sample run. Fixed-shape training never hit
  this, so the FineWeb 124M run was unaffected; samples quoted in older docs
  may come from the buggy paths. Regression tests:
  `tests/test_attention_shape_change.mojo`, a sampler test, and an
  HF-reference generation test. Details:
  `docs/ai/attention_stale_upper_triangle_generation_bug.md`.

- **`test_zero` hung intermittently (about 6% of runs under load).**
  `CpuBarrier.wait` spun with `sched_yield` on an AsyncRT worker thread, which
  stranded a peer rank's wakeup on that worker's private task list. The
  waiting rank now pumps the runtime through the public `DeviceContext`
  API, and the barrier takes an optional timeout so a future runtime change
  fails the regression test in about 60 s instead of hanging. The disabled
  row-sparse divergent-token test hung for the same reason and is enabled
  again. Details: `docs/ai/test_zero_hang.md`.

- **`make verify-cpu`'s intermittent wrong values have a regression test.**
  The cause was the dL/dloss seed race fixed in `25fff32`; nothing guarded it.
  `tests/test_cpu_queue_ordering.mojo` stalls the CPU queue (a test-only
  `GPT2.debug_stall_cpu_queue` hook) so a missing `ctx.synchronize()` fails
  every time instead of one run in thousands. Details:
  `docs/ai/verify_cpu_wrong_values_flake.md`.

- **`make check`, and with it the pre-push hook, passes on Apple Silicon.**
  `compile-rest` built `calibrate_fp8_scales.mojo` everywhere, but its fp8
  backward reaches `lowp_gemm_devscale`, whose only body is cuBLASLt
  (`comptime assert HAS_CUBLAS`), so every push from a Mac failed the hook;
  the same failure reproduced on Mojo 1.0.0. The Makefile now defines
  `HAS_NVIDIA_GPU` once (an NVIDIA GPU that answers `nvidia-smi` within 2s,
  the condition Mojo's `has_nvidia_gpu_accelerator()` resolves on the build
  host), compiles calibrate only where it is 1 and prints a skip notice
  elsewhere. `make test` uses the same variable instead of its own inline
  probe. Forcing `HAS_NVIDIA_GPU=1` on a Mac reproduces the old failure, so
  the gate, not a weakened check, is what changed.

- **`make verify` is green again, CPU and Metal.** The loss-trajectory check
  failed every step by 0.02-0.3 on this Mac, and identically on Mojo 1.0.0,
  while logits, the step-0 loss and all 16 gradient tensors passed. Two
  reference-side problems, neither in the trainer:
  - `train_gpt2.py`'s `LayerNorm` used `torch.var_mean`'s default unbiased
    (N-1) variance, not GPT-2's population variance. It moved PyTorch's loss
    ~2e-3 off llm.c and llmm, and since `scripts/gen_expected_losses.py`
    checks itself against a debug state written by that same model, nothing
    caught it. Now `unbiased=False`; on llm.c's batch the regenerated state
    stores 5.2699823 against llm.c's own 5.2700086.
  - This Mac's `gpt2_124M_debug_state.bin` came from an older
    `train_gpt2.py` data path with a different first batch (stored loss
    5.354448) than the one the expected-loss list was generated on
    (5.2678394, the same batch under the N-1 LayerNorm). Regenerated with
    `train_gpt2.py --device cpu --num_iterations 0`, which rewrote the four
    model `.bin` files byte-identically, and the list regenerated from
    `gen_expected_losses.py` (self-check drift 0). CPU and Metal now match it
    to within 3e-4 per step. The data file is not in git, so other machines
    need the same regeneration.


## [Unreleased] - 2026-08-11

### Added

- **`make compile-rest`, closing a gate hole that hid a toolchain break.** Mojo
  1.0 removed `fn`, and the tree's last `fn` survived a full green gate inside
  `bench_gemm_vocab_tiles.mojo` because nothing compiled that file: `check`
  builds train_gpt2 and profile_gpt2, `test-mojo` builds `tests/test_*.mojo`,
  and between them the benches, the calibration tool, the gradient dumper, the
  inference binary and the reference checker were compiled by NOTHING. The new
  target compiles all seven (calibrate needs `-D LLMM_PRECISION=fp8` for its
  `comptime assert`) and is wired into `check`. Verified against the bug it
  exists for: re-introducing the `fn` makes it exit non-zero.
  `tests/probe_fp8/` is deliberately excluded, since several of those probes
  record what the toolchain *could not* do and do not compile on purpose.

### Changed

- **Migrated to Mojo 1.0.0 stable.** `pixi.toml` now tracks the `max` channel
  (`mojo = "1.0.0.*"`) instead of `max-nightly`/`1.0.0b3.*`; nightly has already
  moved on to `1.1.0.dev*`, and a language that has committed to stability is no
  longer worth chasing daily. Three breaking changes had to be worked through,
  none of which the deprecation warnings covered:
  - **Accelerator APIs moved from `std` to a new `max` Mojo package**, but
    per-symbol rather than per-module, so the split has to be memorised rather
    than pattern-matched: `DeviceContext`/`DeviceBuffer`/`HostBuffer`/
    `DeviceAttribute`, `barrier`, `AddressSpace`, `primitives.block` and
    `sync_parallelize` moved to `max.*`, while `block_idx`/`block_dim`/
    `grid_dim`/`thread_idx`/`WARP_SIZE`, `primitives.warp`, `intrinsics`,
    `gpu.host.info` and `vectorize` stayed in `std.*`. 52 files.
  - **`Int`/`UInt` no longer conform to `DevicePassable`**, so no GPU kernel may
    take one. Marshalling keys off the *argument* type, not the parameter type,
    so both sides move: 61 kernels across 19 files widened 142 parameters to
    `Int64`/`UInt64` and restore the `Int` local in one line
    (`var n = Int(n_arg)`), leaving every kernel body's 64-bit index arithmetic
    byte-for-byte unchanged, and 88 of the tree's 102 `enqueue_function` sites
    wrap the matching positional argument. There is no implicit
    `Int`<->`Int64` conversion, which is why the parameter type alone could not
    change, since the mixed arithmetic in the bodies would not compile.
  - **`InlineArray` lost `ImplicitlyCopyable`**, so `ZeroContext.get_rank_sigs_any`
    returns by transfer (`^`) rather than by implicit copy.
- **Deprecation warnings cleared: 1803 -> 0.** `UnsafePointer` -> `Pointer`,
  `load`/`store`/`bitcast`/`free` -> `unsafe_*`, positional `ptr[i]` ->
  `ptr[unsafe_offset=i]`, pointer `+`/`-`/`+=` -> `unsafe_offset`, and
  `__del__` -> `__deinit__`. Driven by
  the compiler's `file:line:col` diagnostics rather than regex, since `p + i`
  and `a + b` are textually identical and only the compiler knows which is a
  pointer. Note that warnings are emitted per *instantiation*, so a census must
  cover `build-mojo` (which compiles the whole `llmm` package through the MAX
  bridge) and not just `build` plus the test files: ~115 sites in
  `layernorm`/`matmul`/`attention`/`gelu` live in functions no single binary
  instantiates. Also fixed the tree's last `fn` (removed in 1.0) in
  `bench_gemm_vocab_tiles.mojo`; `make compile-rest` above now covers it.
  The implicit-walrus sites are hoisted (`var cached = ...` then `if cached:`)
  rather than annotated: the compiler's suggested `if var gp := ...` SIGSEGVs
  the MAX compiler whenever a custom op is built against those modules, which
  took out the whole `test-python-cuda` suite at
  `test_attention_equivalence.py` while `make build`, `make lint` and every
  mojo test file stayed green. The `alloc` sites all route through one
  `heap_alloc` wrapper in `llmm/memory.mojo` calling `unsafe_alloc`, which
  lives in the `std.memory.alloc` MODULE rather than the `std.memory` package
  that re-exports `alloc`. That import path is the whole reason it looked
  absent. The wrapper is now the entire migration surface for adopting the
  `Layout`/`Allocation` ownership model later.
- **`uv` updated 0.11.28 -> 0.12.3.** The `uvx ruff@0.15.2` pin in `lint-python`
  is deliberately left alone: it exists because unpinned ruff releases have
  dirtied the whole tree mid-merge (0.16.0 did), and 0.16.2 is now current.

### Fixed

- **CPU custom ops SIGSEGV'd on AVX-512 by asserting an alignment they do not
  have.** `test_adamw_equivalence`, `test_fused_classifier_equivalence` and
  `test_softmax_equivalence` segfaulted on Linux x86-64 while the same suite
  passed on macOS/arm64. Captured under gdb, the faulting instruction is
  `vmovaps -0xc0(%rbp,%r15,1),%zmm4`: the alignment-REQUIRED move into a
  512-bit register, against a stack temporary, which needs 64-byte alignment.
  The kernels pass `alignment=align_of[SIMD[dtype, width]]()` to their loads,
  justified by a comment about "128-bit" loads written when `width` was 4.
  `width` is `simd_width_of[dtype]()`, which resolves against the HOST: 16
  bytes on NEON, 64 on AVX-512. The cited proof (`idx = global_tid*width`) is
  GPU addressing anyway; the CPU path arrives via `vectorize` over
  chunk-relative offsets. Alignment is now asserted only behind a comptime
  `aligned` flag the caller opts into, matching `_softmax_dot` and
  `_encoder_fwd_vector_slice`, which already did exactly this.
  `fused_classifier` needed no change of its own: it crashed through the shared
  `_softmax_comp_max`. 53 previously-segfaulting tests now pass on the CPU
  path. NOT the upstream MAX crash in
  `max_cpu_custom_op_crash_2026-07-24.md`, which is a call through a null
  pointer; ruled that out along with stale MEF caches, the 1.0 pointer
  rewrites, thread count, and xdist worker count, each by experiment. Full
  evidence: docs/ai/cpu_avx512_vmovaps_alignment_crash.md.

- **`wte_backward_cpu` left `dwte` zero on CPU targets where `WARP_SIZE` is not
  GPU warp geometry** (reported in
  [PR #3](https://github.com/ulmentflam/llm.mojo/pull/3), hit on Apple Silicon /
  macOS). Bucket metadata is emitted against `WTE_C_PER_WARP` (128), and the
  test's reference builder hardcodes the same 128, but the CPU consumer
  re-derived the span as `WARP_SIZE * simd_width_of[dtype]()`. The GPU kernel
  uses that same expression correctly, but only because on a GPU target it
  evaluates to exactly `32 * WTE_BWD_SIMD_WIDTH == 128`; the CPU path inherited
  the expression without the property that makes it true. Wrong on every
  platform, but only wrong in *result* when the stride comes out smaller: on
  x86-64 it is 32 * 16 = 512, which still tiles `[0, channels)` exactly once and
  merely leaves one bucket doing all the work, while a stride of 0 writes
  nothing at all. Two gaps hid it: `make test` on a GPU box runs
  `test-python-cuda` and never touches the CPU custom-op path, and every encoder
  case had `channels <= 128`, so `channel_group` was always 0 and any wrong
  stride cancelled at `c_base == 0`. Adds a `channels=256` case for the
  multi-group path, which passes on x86 either way and is honest coverage rather
  than a regression test here. Full analysis:
  docs/ai/wte_backward_cpu_channel_span_bug.md.

### Removed

- **71 unused imports across 38 files**, exposed once the `UnsafePointer` ->
  `Pointer` rename left the old spellings imported but unreferenced.
  `llmm/__init__.mojo` is untouched: it is a pure re-export surface, so every
  import there is "unused" by construction and dropping them would delete the
  package's public API.

## [Unreleased] - 2026-07-24

### Added

- **`zero/` baseline ZeRO configs + `make train-zero`.** DeepSpeed-style root
  config directory: `zero/zero1.json`/`zero2.json`/`zero3.json` bundle
  world size, ZeRO stage, precision, and trainer flags (schema in
  `zero/README.md`); `make train-zero ZERO_CONFIG=zero/zeroN.json` (driving
  `scripts/train_zero.py`) does the build + run pair in one step. `make train`
  now forwards `ARGS` like the other train targets.

### Changed

- **Benchmark JSONs moved out of the repo root.** The eight `bench_zero_*.json`
  results now live in `zero/bench/`; `make benchmark-zero` writes there by
  default (`BENCH_ZERO_OUT`), `scripts/benchmark_zero.py` creates the directory
  and its docs/defaults follow. Comment pass alongside: provenance/campaign
  narrative trimmed to the timeless constraints per the AGENTS.md comment rule.

### Fixed

- **bf16 bias gradients were silently always zero (scratch overrun in the fused
  dbias kernel).** `matmul_bias_bwd` sized its row-block count from
  `simd_width_of[dtype]()`, which resolves against the **host** target — 32 for
  bf16 on an AVX-512 box, not the 8 every nearby comment assumed. That made
  `FUSED_ROW_BLOCKS` 512 instead of 128, so `_dbias_fused_gpu` stored up to
  1,572,864 fp32 partials into a `DBIAS_SCRATCH` capped at 1,048,576. The
  overrun landed on `DBIAS_COUNTERS`, which begins at exactly `scratch_end + 0`
  bytes, corrupting the arrival counters so no block ever satisfied
  `arrived == row_blocks - 1` and `d_bias` was never written — no error, no
  NaN. In a real bf16 `train_gpt2` run at `-b 4 -t 1024`, all four bias
  gradients were identically zero on every step; fp32 was unaffected (width 16
  fits), and the `B=4, T=64` reference batch masked it because the
  out-of-bounds stores were all zeros at that row count. Fixed by deriving
  `DBIAS_SCRATCH_CAP` from the quantities that actually size the launch and
  refusing to launch if the requirement exceeds it; the arrival test is now a
  residue rather than an equality (exactly one block finalizes regardless of
  the counter's starting value), the counter self-reset moved above the
  `col >= out_channels` early-return so no exit path can skip it, and a missing
  `barrier()` between the scratch stores and the arrival signal was added.
  `tests/test_matmul_bwd_fp4.mojo` compared its two arms only for bit-identity,
  so it passed by comparing `0 == 0`; it now reduces `d_output` on the host and
  requires `d_bias` to be non-zero and to match. Full evidence:
  docs/ai/dbias_scratch_overrun_silent_zero_bug.md.

- **CPU pytest suite segfaults root-caused to an upstream MAX runtime bug.**
  On Linux, a MAX custom-op execute on CPU calls a NULL function pointer on
  every runtime worker thread whenever another MAX/AsyncRT process (a trainer)
  is active on the box; quiet-box runs pass. Full evidence and repro:
  docs/ai/max_cpu_custom_op_crash_2026-07-24.md. In-repo hardening: the MEF
  cache now exports only after a model's first successful execute (a crashing
  compile can no longer poison the cache), and `make test-python` warns when a
  trainer is running and retries failures twice (`--last-failed`) to absorb
  one-off flakes. Test parallelism (`-n auto`) is unchanged.

## [Unreleased] - 2026-07-23

### Fixed

- **fp8 multi-rank NaN: root-caused to an upstream launch-machinery race; mitigations
  shipped** — d36 fp8 at world_size>1 corrupted exactly one deeply-queued backward
  launch per victim rank (proj wgrad, pref. layer 27). App layer exonerated across
  three adversarially-reviewed agent-fleet rounds; only per-launch synchronization
  cures it (`CUDA_LAUNCH_BLOCKING=1` or `MODULAR_DEBUG=device-sync-mode`, ~4%),
  now required by the fp8 multi-rank launchers. fp8 backward per-call device
  allocations replaced with persistent per-(site) buffers (hardening + less churn);
  diagnostic comptime flags and per-rank/per-tensor NaN probes kept in-tree as the
  upstream reproducer kit. Full evidence: docs/ai/fp8_nan_hunt_*_2026-07-22.md and
  low_precision_gotchas.md G4. MFU table: added NVIDIA RTX PRO 6000 Blackwell Max-Q
  (bf16 438.9 / tf32 219.4 TFLOPS dense) — MFU now reports on workstation-max.

## [Unreleased] - 2026-07-13

### Fixed

- **Metal: T=1024 training-step regression from the batched attention scoreout.**
  The batched single-launch QKᵀ kernel wired into `_attention_bmm_scoreout` on
  2026-07-11 was gated only by `hd == 64 and T % 32 == 0`, so it also took over
  the full training sequence length T=1024. That kernel is a plain tiled SIMD
  GEMM and only wins while QKᵀ is dispatch-bound at short T; at T=1024 QKᵀ is
  compute-bound, where the per-head `linalg.matmul` path reaches far more of peak.
  The unconditional wire-in silently slowed the T=1024 step (M4 Max, B=4): bf16
  from ~499 to ~717 ms, fp32 from ~652 to ~881 ms, while PyTorch MPS was
  unchanged. Fix: gate the batched path to `T <= SCOREOUT_MAX_T` (256), so T=64
  keeps the batched win (164 vs 261 ms/step) and T=1024 takes the per-head
  fallback (502 vs 718 ms/step). The three gate constants (`SCOREOUT_HEAD_DIM`,
  `SCOREOUT_T_MULTIPLE`, `SCOREOUT_MAX_T`) are now named comptime values. Gated by
  the attention-equivalence battery (`tests/test_attention_equivalence.py`, 32
  cases).

### Performance

- **Apple Silicon (Metal) benchmark refreshed on an M4 Max (2026-07-13).** New
  six-arm figures at T=1024 and T=64 (llm.mojo fp32/bf16, PyTorch MPS fp32/bf16,
  MLX fp32/bf16). llm.mojo stays faster than PyTorch MPS at both lengths (bf16
  1.71x, fp32 1.25x at T=1024), but MLX leads on this machine at both lengths.
  The gap is the matmul: MAX's Metal `linalg.matmul` runs bf16 at only ~1.1x its
  own fp32 rate (no bf16 tensor cores), while MLX's steel_gemm gets ~2x, and a
  hand-written tensor-core GEMM does not compile on Metal in the pinned 1.0.0b3
  nightly (`TensorCore.store_d`). See `README.md` and `bench_gemm.mojo`.

## [Unreleased] - 2026-07-11

### Performance

- **Apple Silicon (Metal): bf16 training step −29%, now beats MLX bf16.** A
  profiling campaign on an M4 found the causal-attention QKᵀ path
  (`_attention_bmm_scoreout`) was issuing **BH=48 serial `linalg.matmul` launches
  per call** (one per head) on Metal — pure kernel-dispatch overhead that, at the
  benchmark's short T=64, made attention **53% of per-layer forward / 41% of
  per-layer backward**. A single-launch batched Metal kernel for this GEMM
  (`_attn_batched_scoreout_gpu`/`_launch_batched_scoreout`) already existed in
  `llmm/attention.mojo` but was dead code; wiring it into `_attention_bmm_scoreout`
  (gated `HAS_METAL and dtype == out_dtype`, with an `hd == 64 and T % 32 == 0`
  fast-path guard falling back to the per-head path for other shapes) cuts
  attention forward/backward ~−58%/−54% and the full bf16 step **~269 → ~190 ms**
  (same-window A/B). This moves llm.mojo bf16 from behind MLX bf16 (215.6 ms) to
  ahead of it; fp32 improves too (the batched path is not bf16-gated). The CUDA
  path is unchanged. Gated by the full `make test` battery (233 pytest + `test_gpt2`
  end-to-end equivalence, exercising the batched path at bf16 and fp32). See
  `docs/ai/metal_beat_mlx_campaign_2026-07-11.md`.
- **Metal: per-step allocation removed from grad-norm.** `calculate_grad_norm()`
  called `enqueue_create_buffer` + `enqueue_create_host_buffer` fresh every
  training step even though the reduction grid size is a runtime constant;
  persistent `grad_norm_out_buf`/`grad_norm_host_buf` fields (sized once in
  `allocate_optimizer_moments`) trim the update phase ~−3 ms. Optimizer math is
  bit-for-bit unchanged.
- **Metal bf16 GEMM lever documented as closed (no code change).** Confirmed via
  micro-benchmark + empirical `TensorCore` probes that a faster bf16 Metal GEMM is
  not expressible through Mojo's current Metal surface (`mma`/`store_d`
  unsupported; hand-tiled SIMD is 3–6× slower; bf16 `linalg.matmul` already ≈ its
  own fp32 via an internal simdgroup path inside MAX). Artifact: `bench_gemm.mojo`.

## [Unreleased] - 2026-07-10

### Added

- **FP8 mixed-precision training (Chunks A-G, `goal2/fp8-training`)** — GPT-2 124M now
  trains end-to-end with the four per-block linear GEMMs (QKV/attn-proj/MLP fc/MLP
  proj, forward + backward) in FP8 (E4M3 forward operands, E5M2 backward gradient
  operand, delayed per-tensor scaling with a 16-step amax history), while storage,
  LayerNorm, softmax, attention core, GELU, the LM head, and the AdamW optimizer stay
  bf16/fp32 exactly as in the existing mixed-precision build (`make build-fp8`).
  End-to-end verification (`docs/ai/fp8_training_design.md` Chunk F): the recalibrated
  148-tensor gradient gate (`make verify-fp8-grads`) passes (per-tensor cosine floor
  >0.93, relL2 envelope median 0.174/max 0.462 within the calibrated compounding
  bounds, zero depth-monotonicity violations, no NaN/Inf); two identical fp8 runs are
  bitwise-identical step-for-step (no scale/amax race); a 50-step fp8-vs-bf16 loss
  trajectory tracks within 0.6% median / 1.8% max relative delta with no drift. FP8 is
  currently **~36% slower** than bf16 at B=4,T=1024 on NVIDIA GB10 (quantize/amax
  kernel-launch overhead outweighs the small-batch GEMM saving at this scale) — a
  correct, gated, but not-yet-faster milestone; see
  `docs/ai/ai_assisted_optimizations_and_benchmarks.md` for the full gate results and
  perf breakdown, and `docs/ai/low_precision_gotchas.md` for implementation gotchas.

- **NVFP4 mixed-precision training (Chunks T1/T2a/T2b, `goal3b/fp4-training`)** — the
  MLP fc/fc_proj GEMMs of GPT-2 124M's middle transformer blocks (layers
  `[LLMM_FP4_FIRST, LLMM_FP4_LAST)`, default `[2, num_layer-2)`) now run in NVFP4
  (e2m1 data, two-level e4m3-block + fp32-tensor scaling) forward AND backward
  (`make build-fp4`), with the full recipe from `docs/ai/fp4_training_recipes_
  research.md`: RNE forward, stochastic rounding on the backward gradient operand,
  a Random Hadamard Transform on the weight-gradient GEMM (default on, `-D
  LLMM_FP4_NO_RHT=1` ablates it off), 2D 16x16 weight / 1D 1x16 activation-gradient
  block scaling. Everything else (qkv/attn-proj, attention, LayerNorm, GELU, the LM
  head, and the fp32 AdamW optimizer) stays bf16/fp32, unchanged. Closeout
  verification (`docs/ai/ai_assisted_optimizations_and_benchmarks.md`'s 2026-07-10
  FP4-closeout entry): two fp4 10-step runs against an exercised binary are
  bitwise-identical; a 50-step fp4-vs-bf16 loss envelope tracks within 0.89% median
  / 2.11% max relative delta with no drift; fp4 is currently **~36.5% slower** than
  bf16 at B=4,T=1024 on NVIDIA GB10 (the e2m1 GEMMs themselves are ~13% faster than
  bf16's, but a new quantize/amax/RHT-prep kernel family — 33% of total fp4 GPU
  time, split roughly evenly between NVFP4 quantization and the Wgrad RHT's
  transpose+Hadamard prep — outweighs that gain), matching fp8's "correct, gated,
  but not-yet-faster" milestone shape. A confirmed (3.2x, timing-comparison-based)
  strided-read coalescing pathology in `nvfp4_quantize_transpose` is documented and
  deferred (its packed-nibble/block-scale output makes a tile rewrite non-trivial,
  unlike fp8's analogous fix); a second, more mechanical instance in the RHT
  prep's naive transpose kernel had a ready fix implemented and fully gated, but
  was reverted after surfacing an unrelated, pre-existing, non-fp4-specific
  bit-stability fragility on a freshly-rebuilt binary's first invocation (root-
  caused as orthogonal to the fix itself, but left unshipped pending a follow-up
  session with `compute-sanitizer` available) — see
  `docs/ai/low_precision_gotchas.md` F1-F8 for the full gotcha trail.

## [Unreleased] - 2026-07-03

### Fixed

- **Training-correctness campaign: three target-independent backward-pass bugs** — A
  25-step fresh-data training run exposed rising validation loss, revealing that the
  original `test_gpt2` gradient checks (flat absolute tolerance 2.0) were vacuous for
  near-zero parameters and the 10-step loss trajectory was computed but never asserted.
  Three bugs were found and fixed, all predating the Metal port and affecting CUDA,
  GB10, and CPU equally:

  1. **Residual-skip gradient never seeded** (`llmm/layernorm.mojo:2122`,
     `train_gpt2.mojo:2304, 2424, 2440`) — `layernorm_fused_residual_bwd` only
     accumulates `+= LN_dinp`; the incoming residual-stream skip gradient
     `d(inp1+inp2)` was never pre-added. Result: block gradients decayed geometrically
     with depth (wpe grad ~10⁶× too small). Fixed by `residual_grad_broadcast`, called
     at three seed points in `backward()`.

  2. **GELU gradient fused into the FC matmul backward instead of PROJ**
     (`train_gpt2.mojo:2257, 2277`) — `use_gelu=True` was passed to the FC backward
     (below the GELU boundary) and `use_gelu=False` to the PROJ backward (which crosses
     it). The 4C-wide `fch` tensor was indexed with C-wide stride, corrupting `d_ln_2`
     (maxdiff 15.76 vs reference). Fixed by swapping `use_gelu` between the two MLP
     matmul backward calls.

  3. **Layer-0 LN1 backward passed the normed output instead of the pre-norm input**
     (`train_gpt2.mojo:2408–2410`) — `layernorm_bwd` needs the pre-norm input to form
     `xhat` and compute `dgamma`. Layer 0 passed `l_ln_1` (the normed output) instead
     of `acts.encoded` (the encoder output, the true LN1 input). `dgamma` was wrong;
     `dbeta` was unaffected. Fixed by passing `self.acts.encoded`.

- **Metal recompute-QKᵀ attention backward disabled** (`train_gpt2.mojo:1769, 2352`)
  — The Metal backward path that recomputed `QKᵀ` instead of reading stored softmax
  probs was found to amplify gradients ~1.4× per layer (compounding to ~460× error at
  the bottom layer in 12-layer GPT-2). Store-P re-enabled unconditionally for all
  targets pending a corrected recompute implementation (perf follow-up).

### Changed

- **`test_gpt2` hardened** (`test_gpt2.mojo`) — Mixed atol (0.01) + rtol (0.05 ×
  `ref_maxabs`) tolerance replaces flat absolute 2.0; L2 norm ratio guard (3×) catches
  dead gradients whose element-wise maxdiff is coincidentally small; 10-step loss
  trajectory now asserted at every step with tolerance 0.01 (matching llm.c). Expected
  losses fixture regenerated by
  `~/Workspace/scripts/llmm-metal-probes/gen_expected_losses.py` — the old fixture used
  β₂ 0.95 and weight_decay 0, not matching the test loop's actual update rule (β₂
  0.999, weight_decay 0.01).

### Performance

- **Official Metal benchmark post-correctness (2026-07-03 01:51, B=4, T=1024, M4 Max,
  cold GPU, 30s inter-arm cooldowns):**
  - llm.mojo fp32: **737.74 ms / 5552 tok/s**
  - llm.mojo bf16: **587.81 ms / 6968 tok/s** (fastest config)
  - PyTorch MPS fp32: 816.32 ms / 5018 tok/s
  - PyTorch MPS bf16: 845.67 ms / 4843 tok/s

  llm.mojo (Metal) beats PyTorch MPS on both precisions: **+10.6% faster in fp32,
  +30.6% faster in bf16**. bf16 is now the fastest Metal config (previously it
  appeared slower due to the broken recompute backward path; store-P re-enabled fixes
  this).

- **Metal kernel-optimization wave** (post-correctness): vectorized `bias_gelu`
  (2D-grid SIMD, 30 → 320-770 GB/s effective, −40 ms/step in both precisions) and
  a transposed-A register-tiled GEMM for the attention backward (eliminates 4
  rectangular transposes + 2 generic kvgrad kernels per layer, −51 ms/step bf16).
  Layernorm was investigated and confirmed structurally at its floor (five
  approaches measured and reverted). Final official 4-arm benchmark
  (B=4 T=1024, cold GPU, 30 s inter-arm cooldowns, 2026-07-03 10:48):
  - llm.mojo fp32: **652.06 ms / 6282 tok/s** (27% faster than PyTorch MPS fp32)
  - llm.mojo bf16: **498.92 ms / 8210 tok/s** (1.72× PyTorch MPS bf16; 7.3× the
    initial Metal port's 3627 ms)
  - PyTorch MPS fp32 / bf16: 830.27 / 857.26 ms

  The benchmark chart layout was also fixed (footer and legend now participate in
  constrained layout; no more overlapping text).
  Figure: `figures/benchmark_metal_b4_t1024_2026-07-03_1048_Apple-M4-Max_Mac-M4-Max.png`.

---

## [Unreleased] - 2026-07-01

### Fixed

- **CUDA forward regression from the Metal-support commit** (2026-07-02) — `f37cbd7`
  unconditionally de-fused the per-layer bias(+GELU) from the cuBLASLt GEMM epilogue
  for all targets (a workaround Metal needs), costing CUDA ~4 ms/step of forward and
  shifting bf16 numerics (step-0 loss 8.791504 → 8.792923), and leaving the
  gradient-checkpointing rematerialization on the old fused path. Fixed by moving the
  fused-vs-split decision into the kernel layer (`matmul_fwd` in `llmm/matmul.mojo`:
  fused epilogue on `HAS_CUBLAS`, split GEMM + `bias_gelu_fwd` elsewhere) and reverting
  the `train_gpt2.mojo` call sites to single un-branched calls (byte-identical to
  pre-Metal). CUDA losses bit-identical to the parity reference again, forward back to
  ~44–46 ms; portable, recompute (`LLMM_RECOMPUTE=1`), and CPU paths all verify green
  (CPU also regained its fused epilogue: ~105 vs ~170 ms/step). The regression was
  initially masked by a stale benchmark binary — validation now requires a
  freshness-checked build (see docs/ai/ai_assisted_optimizations_and_benchmarks.md).

### Performance

- **Merge kernel: coalesced-write + 8-wide vectorization** (2026-07-02) — Flipped `merge_fwd_gpu`'s thread→element mapping from head-layout-indexed (coalesced read, strided write) to token-layout-indexed with width=8 (coalesced 16-byte read *and* write from the same thread), landing as a new `merge_fwd_gpu_coalesced` kernel with host-side dispatch (`head_dim % 8 == 0`) alongside the always-correct width=1 fallback. ~14% faster in isolation (61.5 → 52.9 µs/call), bit-identical output. Found via a 4-agent parallel investigation (one real win, three rigorous dead ends — see the doc for all four). Gates: `make verify-gpu` green, full `make test` 235/235 including the odd-head_dim equivalence fixture.

- **GPU kernel alignment sweep** — Applied explicit `alignment=align_of[SIMD[dtype,width]]()` across backward-pass kernels (layernorm, attention, softmax, gelu, encoder) to match llm.c memory patterns. Win: ~1.5 ms per step (kernel-level measurement). All 16 gradient tensors verified.

- **Selective gradient zeroing** — Removed unnecessary 17.5 ms/step memset of the 3.29 GB `grad_acts_buf`. Replaced wholesale-fill with targeted 308 MB fills of accumulators only ({encoded, attn_proj, residual_2, fc_proj, residual_3}), exploiting the fused-residual-backward dataflow. Validated by fp32 equivalence checks, bf16 bit-identical loss trajectories, and poison-test (sentinel-fill) verification.

- **Layernorm backward broadcast fusion** — Fused the residual-gradient broadcast (`d_inp1 += dval; d_inp2 += dval`) into a single GPU kernel, eliminating the separate 2.4 ms broadcast sweep. Dataflow verified by enumerating all post-broadcast access sites (all writes, no consumption). Gates: fp32 verify, bf16 bit-identical trajectories.

- **Dead gradient-activation allocations removed** — Pruned `fused_classifier` and `logits` gradients never dereferenced on GPU (both cuBLAS and portable paths). Freed 1.9 GB from `grad_acts_buf` (3.29 GB → 1.37 GB), reducing footprint pressure on shared/unified-memory GPUs.

- **Profile-harness fairness fix** — `profile_gpt2.mojo` now runs `calculate_grad_norm` and gradient-scaled updates in the measurement loop, matching train_gpt2.mojo and llm.c behavior. Honest baseline: ~150.5 ms → **134.7 ms (parity with llm.c)**.

### Headline

- **🎯 Step-time parity reached with llm.c** — llm.mojo bf16 (B=4, T=1024, NVIDIA GB10) now matches llm.c step-for-step: **134.6 ms (mojo) vs 134.7 ms (llm.c)**, equal in quiet-window interleaved A/B testing. Cumulative optimization: fp32 baseline (2612 ms, June 30) → bf16 parity (134.7 ms, July 1) = **~19.4× speedup**. Full training-fidelity constraints maintained: fp32 optimizer state, bf16 loss bit-stability, and working non-CUDA GPU fallback (`LLMM_FORCE_PORTABLE_GPU`).

- **Ahead of llm.c, 3 repeated runs (2026-07-02)** — after the merge kernel fix, on a quiet GPU: llm.mojo **135.15–136.10 ms** vs llm.c **136.49–140.46 ms**, consistently at or ahead across all three, with tighter variance (std 0.9–1.1 vs 1.1–4.9).

### Changed

- **Non-CUDA GPU compatibility** — Introduced `HAS_CUBLAS` and `LLMM_FORCE_PORTABLE_GPU` flag to maintain vendor-neutral GPU paths. cuBLAS fast paths (classifier, linear GEMMs) now fall back to MAX `linalg.matmul` on non-NVIDIA; attention falls back to pure-Mojo flash algorithm. Portable mode tested and green (e.g., 5.3557653 loss = within noise).

- **Test fix** — Updated `tests/test_zero_equivalence.mojo` to reflect gradient allocation changes and selective-zeroing behavior.

### Technical Details

- Session entries ㉘–㉝ in `docs/ai/ai_assisted_optimizations_and_benchmarks.md` document the full campaign: root-cause profiling, A/B measurements, dead-end hypotheses, and the unified-memory pressure diagnosis that explained the earlier 1.36× GEMM slowdown.
- The 2026-07-02 sections (softmax re-investigation + four-agent parallel investigation) document the merge kernel win above plus three dead ends with mechanism: cuBLASLt workspace-size tuning (already matched llm.c, no effect at any budget), softmax fast-exp/cache-eviction hints (statistical ties under locked-clock ncu), and layernorm dgamma/dbeta fusion + the entire async-copy/latency-hiding lever family (GB10's memory-bound kernels proven bandwidth-bound, not latency-bound). Scratch prototypes for all four kept in-tree with RESULT-header summaries.

---

## [0.1.0] - 2026-06-30

### Added

- Initial Mojo port of Karpathy's llm.c (GPT-2 124M training).
- Full transformer training loop: forward pass, backpropagation, and AdamW optimizer.
- GPU kernel implementations: matmul, attention (flash algorithm), softmax, cross-entropy, layer normalization, GELU, embeddings.
- CPU equivalence tests for all major operations.
- Distributed data loading with sharding support.
- Mixed-precision training scaffolding (fp32/bf16 storage dtypes; bf16 mixed
  precision reached full parity 2026-07-01, see the `[Unreleased] - 2026-07-01`
  entry below — fp8 was not yet functional at this 0.1.0 tag, and fp16 was never
  implemented as a distinct dtype; see the `[Unreleased] - 2026-07-10` entry above
  for FP8's actual functional/gated debut).
- Model checkpointing and weight export.
- Benchmark harness for profiling against llm.c and PyTorch.
- Support for both CUDA and portable GPU execution paths.
- Gradient checkpointing and zero-redundancy optimizer (ZeRO) stages 1–3.

### Performance Notes

- Achieved stable training with bf16 loss trajectories matching PyTorch reference.
- Initial performance baseline: ~2612 ms/step (fp32) on NVIDIA GB10.
- GPU profile harness with per-kernel breakdown via nvidia-smi and ncu metrics.

### Documentation

- Comprehensive profiling and optimization guide in `docs/ai/ai_assisted_optimizations_and_benchmarks.md`.
- README with setup, data preparation, and training instructions.
- AI use statement documenting AI agent roles in the optimization campaign.

---

## Historical Summary (2026-05-31 to 2026-06-30)

### June 2026 Kernel Development

- **Transformer architecture**: embeddings (wte, wpe), causal self-attention with KV-cache, residual blocks, layer norm, MLP (with GELU activation).
- **Backpropagation**: full gradient flow for all operations, including fused-residual backward, attention softmax backward, cross-entropy gradient.
- **Optimizer**: AdamW with weight decay scheduling, learning rate warmup, and gradient clipping.
- **Data pipeline**: distributed data loader with per-rank sharding, support for .bin format (Karpathy's format).

### Beta Compatibility

- Migrated codebase to Mojo 1.0.0b3 during development.
- Fixed syntax and import changes in new beta version.

### Early Profiling and Testing

- Initial bf16 mixed-precision support (June 30).
- Gradient accumulation and distributed data parallel (DDP) scaffolding.
- Per-operation equivalence tests against PyTorch reference.

---

*For details on the optimization campaign (entries ㉘–㉝ and parity diagnosis), see `docs/ai/ai_assisted_optimizations_and_benchmarks.md`.*
