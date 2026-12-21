# Mojo 1.3.0 / MAX 26.8 + structured kernels: migration plan

Plan for moving `llm.mojo` from Mojo 1.2.0 / MAX 26.7 to **Mojo 1.3.0 / MAX
26.8** (both released 2026-12-17), bringing the MAX Python code to the current
API, and moving the GPU kernels to Modular's structured-kernel architecture,
shared across the hardware we support. **1.3 is the priority**: Swarm A (code) and B (verify)
land it, and the structured-kernel swarm (C) builds on the green 1.3 tree. 1.3
is a big change (section 1), and a rewrite on that scale is the natural point
to restructure the kernels, so both are in one plan. They are sequenced, not
interleaved. The work runs as swarms of six subagents in separate worktrees,
with a coordinator merging between swarms.

Status: **plan, not started** beyond the Phase 0 seed listed below (uncommitted
on branch `mojo-1.3`).

## 1. Why this is a migration, not a pin bump

The first `make check` on 1.3 failed `typecheck` (38 pyrefly errors from the
MAX Python reorganisation). With that fixed, `mojo precompile llmm` reported
~250 errors across 29 of the 40 package files before stopping. The compiler
never reached `train_gpt2.mojo`, the 36 test files or the benches. In total
there are 96 Mojo files and 64k lines. The breakage, by category:

| Change in 1.3 / 26.8 | First-pass errors | Fix |
| --- | --- | --- |
| `capturing` effect removed | 56 | drop it from outer `def`s; inner closures declare a capture list |
| `@__parameter` / `@__copy_capture` closures removed | 30 (+93 "could not infer capture convention") | `def f(i: Int) {imm}:`; pass the closure as a value: `sync_parallelize(f, n)` |
| `FileHandle` no longer implicitly copyable | 28 | `^` transfers, `Optional[FileHandle]`, `f^.close()` |
| `layout.tile_layout` removed | 7 | `row_major` is now in `layout.layout` |
| `UnsafePointer` removed | 3 (import sites) | `Pointer`; `load`/`store`/`free`/`bitcast` become `unsafe_*` |
| cuBLAS bindings trimmed: `cublasGemmStridedBatchedEx`, `cublasLtMatrixLayoutSetAttribute`, `LayoutAttribute` gone; `max.gpu.host._nvidia_cuda` gone | 6 | own FFI over `external_call`, or MAX `linalg` batched matmul |
| `IndexList` → `Coord` in more signatures; interior-origin aliasing check | 5 | per site |
| `alloc[T](n)` returns an owning `Allocation` | (all routed through `llmm/memory.mojo` `heap_alloc`) | fix the wrapper once (`unsafe_alloc`) |
| `max.experimental.*` graduated to `max.nn` / `max.tensor` / `max.functional`; graph-API layers moved to `max.nn.legacy` (removal in MAX 27.1) | 38 (pyrefly) | done in Phase 0; port the graph scaffold off `legacy` in Swarm B |

Renames that will surface once the closure layer compiles: `MIN_FINITE` →
`min_finite`, `Int.MAX` → `Int.max`, `AddressSpace.SHARED` → `.shared` (66
sites), `Optional.Some/None` → `.some/.none`, `memmove` → `unsafe_memmove`.

**Silent behaviour changes.** These compile but compute something different,
so they need an audit, not the compiler:

- `String.find`/`rfind` return `Optional[Int]`, so `s.find(x) == -1` is
  always false.
- Float `!=` is true when either operand is NaN. This matters for the NaN
  guards.
- `SIMD.cast` wraps on overflow, where it used to saturate or trap.
- `ord()` raises on empty or multi-codepoint input.
- Negative integral powers abort.
- `splitlines()` no longer splits on tab.

Positional pointer `p[i]` is deprecated (warning only, `p[unsafe_offset=i]`).
It is not required for 1.3; it is cleaned up in Swarm C, where those kernels
are rewritten anyway.

### Idioms established by probe (Phase 0)

```mojo
# CPU worker closure, was @__parameter def _worker(w: Int):
def _worker(w: Int) {imm}:          # {imm} = capture by immutable ref; a write
    ...                             # to a captured var is a compile error
sync_parallelize(_worker, n)        # closure is a runtime value now
traced_parallelize["label"](_worker, n)   # llmm/profiler.mojo, same shape
vectorize[width, unroll_factor=U](count, _simd)   # unchanged
# capture lists: {imm} {var} {var x} {mut x} {var^};  `read` was removed (use imm)
```

Default for former `@__parameter` workers is `{imm}`. The old capture was by
reference, so immutable-reference capture reads the same values, and any write
to a captured scalar fails to compile instead of silently landing in a copy
(`{var}` would allow that silent write).

## 2. Hardware we support, and what "structured kernels" can mean here

| Target | Arch | Used for |
| --- | --- | --- |
| NVIDIA GB10 (DGX Spark) | sm_121 | primary dev box, headline runs |
| RTX PRO 6000 Blackwell (x1..7) | sm_120 | ZeRO multi-GPU, precision runs |
| Apple M4 Max | Metal | Metal port, benchmark vs MPS/MLX |
| CPU (aarch64, x86 AVX-512) | — | `verify-cpu`, reference |

Modular's structured kernels (from the `modular` repo; the installed toolchain
ships them precompiled as `lib/mojo/structured_kernels.mojoc`) are the
matmul-family framework for
**SM100 (tcgen05 / TMEM / CLC) and AMD MFMA**: warp-role kernels, TMEM
pipelines, block-scaled tile storage. **None of our targets has tcgen05 or
TMEM** (sm_120/121 are consumer Blackwell; Metal and CPU have neither). Adopting
its SM100 kernels wholesale would add code that runs on no machine we own.

The parts that do apply, and are the basis for reuse across hardware:

- `layout.tensor_core.TensorCore`: now **TileTensor-native** (`load_a`,
  `load_b`, `mma_op`, `store_d` take `TileTensor`). This closes the 1.2 open
  item: the `.to_layout_tensor()` bridge in flash attention can go.
- `layout.tile_io`: `copy_dram_to_sram[_async]`, `copy_sram_to_local`, and the
  other TileTensor copiers.
- `structured_kernels.pipeline`: `ProducerConsumerPipeline` over a
  `PipelineBackend` trait (`NvidiaMbarBackend` works on sm_90+, including
  sm_120/121; there is no Metal backend).
- `structured_kernels.trace_buf`: zero-overhead per-CTA trace buffer, for
  `llmm/profiler.mojo`.

**Recommendation.** Build our own thin hardware layer, `llmm/hal/`, out of those
primitives. Write each kernel once as a recipe that is parametric over a
backend, and choose the backend at compile time:

```
llmm/hal/
  tile_io.mojo     TileIO trait: DRAM<->SMEM<->reg copies
                   (NVIDIA: tile_io async + cp.async; Metal: sync copies; CPU: SIMD loads)
  mma.mojo         Mma trait: NVIDIA TensorCore (mma.sync, sm_80+ shapes valid on 120/121),
                   Metal simdgroup matrix, CPU SIMD fallback
  pipeline.mojo    Pipeline trait: NvidiaMbarBackend on sm_90+; barrier-only fallback on Metal
  reduce.mojo      block/warp reductions (already duplicated in ~8 kernel files)
  launch.mojo      grid/block heuristics + dispatch (folds llmm/vendor.mojo)
```

Kernels (flash attention fwd/bwd, the attention batched GEMMs, rowwise
LN/softmax/encoder, the lowp/nvfp4 GEMM paths) then stop carrying their own
`comptime if vendor == ...` forks. Adding a backend, for example AMD (which
`structured_kernels` already covers) or a real SM100 box, becomes one file in
`hal/`, not a sweep of every kernel.

**Sequencing.** Do the structured-kernel move **after** 1.3 is green, as its
own swarm. If the toolchain and the kernel architecture change in the same
merge, a regression cannot be attributed to either one. This mirrors 1.2, where
the bump (`c17e37a`) landed before the TileTensor migration.

## 3. Execution model

- **Coordinator** (this session, Opus): owns `mojo-1.3`, writes the shared
  shims, merges, runs the gates, and resolves cross-file conflicts.
- **Swarms of six**: each agent has its own `git worktree` under
  `../llm.mojo-wt/m13-<id>` and owns a disjoint set of files. Agents commit
  locally and never push or merge (AGENTS.md). Code is written by Sonnet and
  verified by Opus, under the existing 256K handoff / 512K hard-stop context
  caps.
- **Disjoint file ownership** makes merges mechanical. An agent that needs a
  change in a file it does not own sends a request to the coordinator instead
  of editing that file.
- **Partial builds.** `llmm` is one package, so until everyone's files compile,
  an agent's precompile also shows other agents' errors. Each agent therefore
  filters `mojo precompile llmm` output to the files it owns. The coordinator
  merges green agents continuously into `mojo-1.3-int`, so the shared error
  count only goes down.
- **Shared resources.** There is one GB10 GPU, and a 10 GB `stratum` process
  is currently resident on it. GPU tests go through the existing GPU-slot queue
  script; builds go through the build-slot script, at most 3 concurrent
  precompiles. GPU tests use `tests/_gpu_test_common.mojo`'s shared context,
  because a second `DeviceContext` deadlocks. Wall-clock timings use
  `/usr/bin/time`, not the TestSuite timers.
- **Trust but rebuild.** Before merging any agent's load-bearing claim, the
  coordinator rebuilds and reruns it, and checks binary mtime against source.

### Baseline capture (before any swarm)

Once the bump lands, the 1.2 toolchain is gone from the main env. So first make
a `main` worktree with **its own** `.pixi` env (Mojo 1.2) and record:

- `make verify-*` outputs
- `make test-mojo` per-file verdicts
- a 74-step tinyshakespeare loss trajectory (fp32/bf16)
- per-kernel `profile-ncu` table
- SASS for the hot kernels

Every later gate compares against these.

## 4. Phases and swarms

### Phase 0: foundation (coordinator, serial). Seed already on `mojo-1.3`.

Done (uncommitted):

- pins bumped to `mojo 1.3.0.*` / `max 26.8.*`; lock re-solved; both envs
  provisioned
- MAX Python renames: `infer_gpt2_max_eager.py` → `max.nn` / `max.tensor` /
  `max.functional`; `infer_gpt2_max_graph.py` → `max.nn.legacy`;
  `tests/test_max_gpt2.py`. `make lint` + `typecheck` pass.
- scripted closure rewrite on 18 files: `@__parameter` → `{imm}`;
  `traced_parallelize[label, fn](n)` → `[label](fn, n)`; `capturing` dropped.
  Three matmul epilogues were left for A2.

Remaining:

1. `llmm/profiler.mojo` `traced_parallelize`: take `work_fn` as a runtime
   argument.
2. `llmm/memory.mojo` `heap_alloc` → `unsafe_alloc`; `UnsafePointer` aliases →
   `Pointer`.
3. `llmm/vendor.mojo`: any removed `std.sys` queries.
4. Commit Phase 0 as its own commit.
5. Write the idiom cheat-sheet (section 1) into the agents' brief.
6. Create 6 worktrees + `mojo-1.3-int`; capture the baseline (above).

### Swarm A: the whole tree compiles and runs on 1.3 (6 agents)

Revised after Phase 0. With the closure rewrite and shims in, `mojo precompile
llmm` is down to 62 errors, but that is only the parse/type-check pass. The
package precompiles generically, so kernels are not instantiated until
`train_gpt2.mojo` or a test builds them, and that is where the second wave of
errors appears. So each agent owns a kernel family **plus its tests and
consumers**, across the whole tree, and its exit criterion covers instantiation,
not just precompile.

| Agent | Owns (llmm/) | Owns (tests, tools) |
| --- | --- | --- |
| A1 attention | `attention`, `qk_norm`, `rotary`, `head_layout`, `split`, `merge` | `test_attention_shape_change`, `test_qk_rotary_fused`, `test_rotary` |
| A2 matmul | `matmul`, new `cublas_ext` (FFI for the cuBLAS / cuBLASLt entry points MAX dropped, also used by A1's batched GEMM) | `test_lm_head_vocab_tiling`, `test_dbias_regression`, `bench_gemm.mojo`, `bench_gemm_vocab_tiles.mojo` |
| A3 low precision | `lowp`, `nvfp4_quant`, `amax`, `hadamard`, `rng_device`, `rand` | `test_lowp_*`, `test_matmul_fwd_lowp`, `test_matmul_fwd_fp4`, `test_matmul_bwd_fp4`, `test_nvfp4_quant`, `test_amax`, `test_hadamard`, `test_rng_sr`, `_lowp_test_common`, `_rng_sr_gpu_kernels`, `tests/probe_fp8/*`, `calibrate_fp8_scales.mojo` |
| A4 rowwise | `layernorm`, `encoder`, `fused_classifier`, `softmax`, `crossentropy`, `gelu` | `test_encoder_row_sparse`, `test_chunked_cross_entropy`, `test_untied_head` |
| A5 optimizer / distributed | `zero`, `muon`, `adamw`, `global_norm`, `qk_clip`, `mfu`, `scheduler` | `test_zero*`, `test_muon`, `test_qk_clip`, `test_adamw`, `test_adam_lr_mult`, `test_scheduler`, `bench_collectives.mojo` |
| A6 host + trainer | `checkpointing`, `safetensors`, `dataloader`, `eval_dataloader`, `tokenizer`, `sampler`, `hf_download`, `io`, `log`, `term` | `train_gpt2.mojo`, `test_gpt2.mojo`, `test_init_gpt2.mojo`, `infer_gpt2.mojo`, `profile_gpt2.mojo`, `dump_grads_gpt2.mojo`, `test_checkpointing`, `test_dataloader`, `test_sampler`, `test_tokenizer`, `test_cpu_queue_ordering`, `_tokenizer_bridge` |
| coordinator | `memory`, `profiler`, `vendor`, `__init__` | `tests/_gpu_test_common.mojo`, Makefile, MAX Python (port `infer_gpt2_max_graph.py` off `max.nn.legacy`; runtime-check `tests/kernels/*.py` and `tests/_max_bridge.py`), silent-semantics audit (findings routed to owners) |

Agents merge `mojo-1.3` into their branch whenever the coordinator announces a
merge, so instantiation errors in their files surface as the other files go
green. The coordinator merges each agent's commits into `mojo-1.3` continuously.
File ownership is disjoint, so these merges are mechanical.

Per-agent exit criterion: no errors located in owned files when building:

- `mojo precompile llmm`
- `train_gpt2.mojo` with: none; `-D LLMM_BF16`; `-D LLMM_PRECISION=fp8`;
  `-D LLMM_PRECISION=fp4`; `-D LLMM_ROTARY=1 -D LLMM_QK_NORM=1`;
  `-D WORLD_SIZE=2`
- every owned test and tool

Owned CPU tests pass; owned GPU tests pass via the GPU slot. Pure API
migration: no behaviour change. Deprecation warnings (positional `p[i]`,
`ImmutAnyOrigin`, AnyOrigin captures) are recorded, not fixed (Swarm C).

### Swarm B: verification (6 Opus agents, pipelined behind A)

As each A agent finishes, an Opus verifier takes its branch and:

- reviews the diff for behaviour changes, especially capture conventions,
  `FileHandle` ownership and anything replacing a removed API
- rebuilds from clean (checking binary mtime)
- reruns the owned tests and the six train builds

Findings go back to a fresh A generation; the branch merges only on a pass.

**Gate G1** (coordinator, on GB10, one GPU-slot window each):

- `make check` and `make lint`
- `make test-mojo`: `tests result=pass`, with the same per-file set as the
  baseline
- `verify-cpu`, `verify-gpu`, `verify-gpu-tf32`: loss trajectory within the
  baseline's ~1e-4
- bf16/fp8/fp4 builds plus their verify gates; `verify-fp8-grads`
- 74-step tinyshakespeare train converges to the baseline val
- `make test` (pytest, including `test_max_gpt2.py`)
- `profile-ncu`: each kernel within noise of the baseline (interleaved runs,
  `nvidia-smi` checked first)
- SASS diff on the hot kernels: any change is explained, or it blocks the gate
- RTX PRO 6000 box: `WORLD_SIZE=4` ZeRO 1/2/3 smoke
- Metal: handed to a Mac session with this doc (`make test` on Metal)

**Land 1.3 on `main` after G1.** The README, CHANGELOG and
`docs/ai/mojo_1_3_migration.md` ship in the same merge.

### Swarm C: structured kernels on `llmm/hal/` (after G1; 1 + 5 agents)

| Agent | Owns |
| --- | --- |
| C0 (first, then reviews) | `llmm/hal/` traits + NVIDIA / Metal / CPU backends (section 2), with unit tests per backend. Other agents start after C0's interfaces are frozen (stub-contract protocol, as in the Muon campaign). |
| C1 | flash attention fwd/bwd on `hal.Mma` + `hal.TileIO` (drops `.to_layout_tensor()`); decide whether `USE_FLASH_FWD` can turn on |
| C2 | attention batched GEMMs on `hal` (retires the cuBLAS strided-batched FFI shim from A1 if it matches cuBLAS within 5%) |
| C3 | rowwise family: layernorm, softmax, encoder, fused_classifier, crossentropy on `hal.reduce` / `hal.launch` |
| C4 | lowp / nvfp4 GEMM paths and their epilogues on `hal.Mma` (block-scaled tile storage patterned on `structured_kernels.pipeline_storage`) |
| C5 | profiler on `structured_kernels.trace_buf`; the `p[i]` → `p[unsafe_offset=i]` sweep on the files no other C agent rewrites; removing the now-dead `comptime if vendor` forks |

**Gate G2:** G1 again, plus a per-kernel no-regression rule:

- GB10 and sm_120: within 2% (interleaved, same window)
- Metal: on a Mac session
- CPU: `verify-cpu`
- the README headline numbers re-measured

Any kernel that regresses keeps its old implementation behind the backend
switch until it is fixed. A kernel is never forced across.

## 5. Risks

- **cuBLAS FFI shim.** The bindings MAX dropped may be dropped on purpose. If
  a hand-written `external_call` to `libcublas` is unstable, A1/A2 fall back to
  `linalg` batched matmul and accept the measured cost.
- **Closure capture semantics.** `{imm}` everywhere is safe. A site that truly
  needs `{mut x}` is a data race in a parallel worker and gets flagged, not
  silently converted.
- **GPU contention.** A resident tenant skews timings: the unified-memory
  footprint effect measured at ~1.3x on GB10. Perf gates run interleaved in
  one window, after an `nvidia-smi` check.
- **`third_party/llm.c`** carries local, uncommitted patches (B/T env hook,
  `cudaMemAdvise` fix) from June 2026. They are unrelated to this work and
  must not be lost by any worktree operation.
- **Cost.** About 13 Sonnet coder + 13 Opus verifier runs for Swarms A and B,
  and 6 + 6 for C, each up to the 256K handoff cap.

## AI use statement

Written with AI assistance (Claude Code, Opus 5.5), directed by Evan Owen. The
error inventory, the 1.3 idioms (`{imm}` capture, runtime closure arguments to
`sync_parallelize`, `unsafe_load`/`unsafe_store`, `read` → `imm`) and the
contents of the installed toolchain's `structured_kernels`, `layout`,
`_cublas` and MAX Python packages were established by compiling probes and dumping `mojo doc` JSON on
the installed toolchain. The Mojo 1.3.0 release notes
(mojolang.org/releases/v1.3.0) were used for renames and silent behaviour
changes.
