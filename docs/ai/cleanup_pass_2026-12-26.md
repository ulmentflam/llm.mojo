# Repo-wide cleanup pass, 2026-12-26

A cleanup of the whole repository after the Mojo 1.3 move and the structured-kernel work: Python, `llmm/`, the root Mojo programs, the Makefile and scripts, and the docs. The rule for the pass was that nothing may change training numerics, CLI behaviour, log output or generated GPU kernel code without the owner deciding it. Findings that would were brought to the owner first; the ones approved are in the follow-up section.

## Method

1. Five read-only audits ran in parallel, one per area (Python, build system, root Mojo programs, `llmm/`, docs). Each returned findings with file and line.
2. Findings were applied one area at a time in a single working tree. `llmm/` and the root programs were each applied by one agent that built and tested as it went; the rest was applied directly.
3. Every claim an agent made was rechecked before commit by rerunning the gates on the final tree.

## What changed

### `llmm/` (commit `8e49452`)

- **Deprecations.** The Mojo 1.3 renames (`.ptr` to `.unsafe_ptr()`, address-space names and others) are applied throughout. A trainer compile printed 168 deprecation warnings from `llmm/` per config and now prints none. The 144 closure-capture lifetime warnings are untouched.
- **Unused imports.** 45 removed.
- **Dead code**, each with no caller in the repo: `rebind_immut_mem`, `as_immut_kernel`, `sampler.random_permutation`, `adamw_update_cpu_seq` and the `parallel` switch that selected it, `decode_fp8`, `DEFAULT_STAGES`, `USE_MBAR`, the `HalTarget` constants `NAME`, `MAX_SMEM_BYTES`, `HAS_MBARRIER` and `HAS_RELEASE_ACQUIRE`, and several unread parameters and fields.
- **Hardening.**
  - `EvalDataLoader` zero-fills its buffers. `heap_alloc` memory is uninitialised and `_next_example` writes only context and completion positions, so padding and the unfilled rows of a partial last batch reached the forward pass as garbage token ids. The mask already kept them out of the loss.
  - The fused LayerNorm forward raises above `LN_FUSED_CHANNELS_CAP` (2048), the size of its shared-memory row. The backward already checked.
  - `-D LLMM_FP8_GEMM_MUTEX` with `-D LLMM_FP8_BWD_MUTEX` is a compile error. `matmul_bwd_lowp` holds the non-reentrant lock across calls that spin on the same cell, so that build deadlocked on its first backward.
  - `SR_SEED` and `SR_MASTER_ENABLED` are defined once in `rng_device.mojo`. Three modules each re-read the `-D` flag with their own copy of the default.
  - The WTE backward's bucket and SIMD literals are named constants tied to the kernel width by a `comptime assert`.
- **Comments.** False statements corrected (the softmax alignment hint, the fused-classifier scalar loop, the E2M1 tie direction) and agent or process references replaced by the technical reason.

### Root Mojo programs

- Unused constants, locals and imports removed from `train_gpt2.mojo`, `infer_gpt2.mojo`, `test_init_gpt2.mojo` and four benches. A second block in `GPT2.__init__` that reassigned 12 fields to the values they already had is gone, as is the second of two back-to-back synchronizes in `_grad_sumsq`.
- **Unreachable reduce-scatter branch.** The tail of the multi-rank backward chose between `allreduce` and `reducescatter_inplace` on `zero_stage <= 1`. ZeRO-2/3 return earlier in the same function (`bucketing`), so the second arm never ran. It is removed and the comments that described it corrected. `calculate_grad_norm` had the same dead assignment.
- `bench_hal_vs_cublas.mojo`: 20 deprecation warnings cleared. The root programs now compile with no warnings of their own.
- The `-D` flag registry at the top of `train_gpt2.mojo` lists every flag the file reads (seven were missing) and no longer says the untied head is idle.
- Track IDs and history narration removed from comments; gotchas and measured numbers kept.

### Python (commits `4a7a272`, `907e241`, `1309353`)

- `train_gpt2.py`: the synchronize before the step timer and the peak-memory reset compared `device == "cuda"`, which is false under DDP and for `--device cuda:0`; the DDP train loss was reduced with SUM and printed `world_size` times the mean; "Average of last 20 timings" printed seconds labelled ms; `--dtype float8` passed the argument check and then raised `KeyError`.
- `data/utils.py`: token and eval files are written atomically.
- `scripts/`: dead code, three copies of `_slug`, and 13 `noqa` directives that suppressed nothing.

### Makefile and scripts

- A binary rebuilds when `WORLD_SIZE` or `MOJO_DEFINES` differ from the flags it was last built with. Each binary depends on `build/<name>.flags`, rewritten only on a change. Before this, `make build WORLD_SIZE=2` after a `WORLD_SIZE=1` build reported "up to date". A dry run cannot do the comparison, so `make -n` and `make -q` always report these binaries as out of date.
- The dump, calibrate and trace builds honour `MOJO_DEFINES`.
- `make smoke` ran its two Mojo tests with `mojo run`, which never finishes on `tests/test_zero.mojo`. It now goes through `test-mojo` with `TEST_MOJO_FILES`.
- `test-python`'s `pgrep` matched its own shell, so the warning printed every run. `benchmark-collectives` could not fail and truncated its tracked JSON on a crash. The starter-pack download was not atomic. `build-llmc-gpu` did not build the fp32 llm.c binary `benchmark-gpu` runs.
- `make lint` and `make format-mojo` cover the root `*.mojo` programs; four benches were reformatted.

### Docs

`docs/ai/README.md` indexes every doc; 11 superseded plans carry a status banner; 20 docs gained the AI use statement or its heading; README corrections (`make verify` where `make test` was written, a repository layout table, a note that the benchmark table predates flash attention); CHANGELOG entries for the work since 2026-12-21.

## Verification

All on GB10 with another tenant on the GPU, so correctness only; no timing was compared.

| Check | Result |
|---|---|
| Kernel PTX before/after, `mojo build --emit asm`, comments and `.loc` stripped, mangled names normalised | fp32 56, bf16 56, fp8 67, fp4 68 kernels, 0 mismatches, after the `llmm/` pass and again after the root-program pass. Only `encoder_fwd_gpu`'s mangled name changed (a comptime parameter was removed). |
| Same comparison at `WORLD_SIZE=2`, fp32, for the reduce-scatter removal | 56 kernels, 0 mismatches |
| `make lint` | pass |
| `make check` | pass |
| `make build-bf16 build-fp8 build-fp4` | pass |
| `make test-mojo` | `tests result=pass files=47 passed=419 skipped=1 failed=0` |
| `make verify` | `result gate=cpu status=pass`, `result gate=gpu status=pass` |
| `make test-python` | 451 passed, 10 skipped, 3 xfailed |
| Flags stamp: `make build-train WORLD_SIZE=2`, repeat, `make build-train`, repeat | builds 1, 0, 1, 0 |
| `make test-mojo TEST_MOJO_FILES="tests/test_zero_equivalence.mojo tests/test_zero.mojo"` | `tests result=pass files=2` |

Not exercised: a multi-rank training run (one GPU visible, so the reduce-scatter removal rests on reading the conditions plus the `WORLD_SIZE=2` kernel comparison); a DDP run of `train_gpt2.py`; `make smoke`, `make benchmark-collectives` and `scripts/sweep_muon.sh` end to end; `make verify-init`.

## Follow-up: behaviour changes the owner approved

The first version of this document listed these as open. They were applied afterwards, each in its own commit.

- **`-k linear` follows llm.c.** The schedule computed `min_lr + r * (lr - min_lr)`: after warmup it dropped straight to `lr * final_frac` and climbed back to `lr`. It is now `lr - r * (lr - min_lr)`. The final fraction `-q` sets the direction, so both are available without a new flag: below 1 decays, above 1 rises to `lr * q`, 1.0 is flat. The default `-q 1.0` was flat under both forms, which is why no run showed the bug.
- **`-z` and `-g` are validated.** `-z` outside 0..3 is refused (a negative value at `WORLD_SIZE > 1` ran a ZeRO-2-shaped update with no allgather). With sampling on, `-g` must satisfy `1 <= genT <= -t + 1`: `-g 0` wrote into a zero-length buffer.
- **AdamW stochastic rounding draws by flat parameter index.** Under `-D LLMM_SR_MASTER=1` the counter was the element index relative to the pointer passed to each `adamw_update` call. The trainer updates the vector as many offset slices (the untied-head split, the Muon hybrid ranges, each rank's ZeRO shard), so element i of every slice, and of every rank, drew the same random bits. `adamw_update` takes an `sr_offset`, as `muon_update` already did, and every call site passes the slice's flat start. The extra kernel argument exists only in SR builds, so default-build PTX is unchanged.
- **SR refuses models above 2^32 parameters.** `rng_step_counter` packs `step << 32 | index`; past 2^32 the index spills into the step bits. `gpt3:c4096` (6.7B) and larger now raise at model construction in an SR build.
- **README evaluation paragraph** says which run each number belongs to: 29.53% is the single-GB10 run, and the Hub repo's current `model.safetensors` is the 7-GPU re-train at 29.97%.
- **llm.c benchmark hook is tracked.** The `LLMC_B`/`LLMC_T` change lived only as an uncommitted edit in the submodule working tree. It is now `third_party/llmc_benchmark_bt.patch`, applied by `make build-llmc-cpu` when absent.
- **`tests/compare_grad_dumps.py` exits 2 when the two dumps hold different tensor sets**, as its docstring said. It only warned, so a tensor missing from one side passed by omission.

Verification of the follow-up, same box and caveats as above:

| Check | Result |
|---|---|
| `tests/test_scheduler.mojo` (curve pinned to the llm.c formula, three directions) | 12 passed |
| `-z -1`, `-z 4`, `-g 0`, `-g 2000 -t 64` on the rebuilt trainer | message and usage error |
| New SR tests in `tests/test_rng_sr.mojo`, built with `-D LLMM_SR_MASTER=1`: one call equals two slices bit for bit; distinct offsets round differently | 16 passed. With the kernel made to ignore `sr_offset`, 3 fail (1985 of 10003 params differ) |
| Default-build PTX before/after the SR change | fp32 56, bf16 56, fp8 67, fp4 68 kernels, byte-identical |
| SR trainer builds: default, `WORLD_SIZE=2`, `-D LLMM_UNTIED_HEAD=1` | compile |
| SR trainer, 20 steps, `-opt adamw` and `-opt muon` | loss falls (11.02 to 8.52 and 8.90) |
| SR trainer with `-e gpt3:c4096` | refused with the 2^32 message |
| `make lint`, `check`, `test-mojo` (423 passed, 2 skipped), `verify` (cpu, gpu) | pass |
| `make verify-fp8-grads` | FAIL on criteria (a)-(c), as before this pass (`mojo_1_3_migration.md` records it red on `main`); the 148 tensor names match on both sides, so the stricter comparer does not change its verdict |

Not exercised: any multi-rank SR run (one GPU), so the per-rank offsets are checked by reading and by the two-rank compile; `make build-llmc-cpu` applying the patch to a clean submodule (the patch was checked with `git apply --check` against the submodule's committed file).

## Still open

- **`DataLoader._load_shard` swallows header errors.**
- **`ShardedParameter`** is used only by tests and its GPU branch for two or more ranks is broken.
- **HellaSwag `-s test`** cannot work: labels are stored as uint16 and the test split's are -1.
- **`scripts/benchmark_zero.py`** parses trainer output with regexes instead of `scripts/train_log.py`.
- **`make verify-fp8-grads`** is red, as it was before this pass.
- Structural refactors judged too large for a cleanup: the precision-dispatch ladders in the trainer and `infer_gpt2.mojo`, splitting `update()`, the 20 near-identical `mojo build` rules, moving `bench_*.mojo` into a directory, and the checkpoint header layout redeclared in about ten Python files.
- Housekeeping: `make help` omits 27 targets; `make clean` leaves most binaries and the `.flags` stamps; three finished one-off scripts and 29 unreferenced figures are still tracked; `requests`, `tqdm`, `huggingface_hub` and `safetensors` are imported but only installed transitively.

## AI use statement

Written with AI assistance (Claude Code, Fable 5.2 agent), directed by Evan Owen.
