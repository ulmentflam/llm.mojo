# Source roots only — never `find .` (crawls .pixi and hangs on iCloud).
# Every root-level program (trainer, tools, benches) plus the library and tests.
MOJO_PATHS := $(wildcard *.mojo) llmm tests
PYTHON_PATHS := train_gpt2.py profile_gpt2.py llmm_pkg.py max_gpt2_common.py infer_gpt2_max_graph.py \
                infer_gpt2_max_eager.py scripts tests data
LATEX_SOURCES := docs/backprop.tex
 
# Auto-detect python library for Mojo standard library python interop.
# Keep this a repo-relative path — absolute iCloud paths contain spaces and
# break Mojo's libpython discovery if MOJO_PYTHON_LIBRARY is unset at runtime.
MOJO_PYTHON_LIBRARY ?= $(shell scripts/_find_libpython.sh . 2>/dev/null)
export MOJO_PYTHON_LIBRARY

TRAIN_MOJO_SRC := train_gpt2.mojo
TRAIN_BIN := build/train_gpt2
TRAIN_RUNNER := scripts/run_train_gpt2.sh
# macOS only: build for the Metal 4 deployment target of this chip
# (apple-m<N>-metal4). Release/acquire atomics (hal CounterPipeline) are
# rejected on plain metal:N, and relaxed atomics are wrong on Apple (verified
# by the tests/mac probes). Empty on Linux, so NVIDIA/CPU builds are unchanged.
METAL4_CHIP := $(shell [ "$$(uname -s)" = Darwin ] && sysctl -n machdep.cpu.brand_string 2>/dev/null | sed -n 's/^Apple M\([0-9][0-9]*\).*/\1/p')
MOJO_TARGET_FLAGS := $(if $(METAL4_CHIP), --target-accelerator apple-m$(METAL4_CHIP)-metal4,)
MOJO_INCLUDES := -I .$(MOJO_TARGET_FLAGS)
# Link libm explicitly: from-scratch weight init (llmm/rand.mojo) draws Gaussian
# noise via sinf/cosf, which the backend fuses into sincosf — a libm symbol that
# the AOT linker otherwise reports as "DSO missing from command line".
MOJO_LINK_FLAGS := -Xlinker -lm
# Extra comptime defines for the train/profile builds, e.g. MOJO_DEFINES="-D LLMM_INIT_SEED=1".
# Binaries are rebuilt only when sources change, so rm the binary when changing this.
MOJO_DEFINES ?=
LLMM_SOURCES := $(shell find llmm -name '*.mojo' 2>/dev/null)
WORLD_SIZE ?= 1

# Inference-only: load a checkpoint and run autoregressive B=1 generation.
# No backward/optimizer/training-dataloader — a fast iteration loop for the
# generation code path alone (encoder/attention/matmul/sampling), separate
# from the training binary.
INFER_MOJO_SRC := infer_gpt2.mojo
INFER_BIN := build/infer_gpt2
INFER_BIN_BF16 := build/infer_gpt2_bf16
INFER_BIN_NOTF32 := build/infer_gpt2_notf32
INFER_BIN_FP8 := build/infer_gpt2_fp8

# Profiling: a single forward/backward/update step on synthetic data, built as
# its own binary so external profilers (ncu/nsys) and the Perfetto tracer can
# target it without the full training loop.
PROFILE_MOJO_SRC := profile_gpt2.mojo
PROFILE_BIN := build/profile_gpt2
# bf16 mixed-precision build of the same harness (-D LLMM_BF16=1). GPU-only:
# CPU training is fp32 by policy. Used as the llm.mojo bf16 bar in the GPU
# benchmark.
PROFILE_BIN_BF16 := build/profile_gpt2_bf16
# fp8 build (-D LLMM_PRECISION=fp8, docs/ai/fp8_training_design.md). GPU-only,
# same policy as bf16. Full fp8 mixed-precision training: e4m3/e5m2 transient
# GEMM operands via cuBLASLt, delayed scaling, fp32 masters (chunks A-G +
# quant-opt all landed; gate: make verify-fp8-grads).
PROFILE_BIN_FP8 := build/profile_gpt2_fp8
# fp4 (NVFP4) build (-D LLMM_PRECISION=fp4, docs/ai/fp4_training_recipes_
# research.md). GPU-only, same policy as bf16/fp8. See build-fp4 below for
# what's fp4 vs bf16 in this build (MLP fc/fc_proj of the middle blocks).
PROFILE_BIN_FP4 := build/profile_gpt2_fp4
# Separate binary built with -D LLMM_TRACE=1 so the per-thread kernel
# instrumentation is compiled in. The default PROFILE_BIN omits it, so its
# kernels are byte-for-byte the training build (zero tracing overhead) — that is
# the binary used for the throughput numbers.
PROFILE_TRACE_BIN := build/profile_gpt2_trace
PROFILE_RUNNER := scripts/run_profile_gpt2.sh
PROFILE_SCRIPT := profile_gpt2.py
PROFILE_TARGET ?= gpu
# Shared profiling config so llm.mojo and llm.c profile the SAME problem by
# default — an apples-to-apples comparison. The llm.c profile binaries run the
# full 12-layer GPT-2 124M at B=4, T=64, one step; the mojo harness defaults
# (T=1024, 1 layer) would otherwise diverge, so we pin it to match here and feed
# the same B/T into the llm.c argument lists below. Override on the command line,
# e.g. `make profile-ncu PROFILE_T=256 PROFILE_LAYERS=1`.
PROFILE_B ?= 4
PROFILE_T ?= 64
PROFILE_LAYERS ?= 12
PROFILE_STEPS ?= 1
# Env prefix that pins the mojo harness to the shared config (the binary reads
# these LLMM_PROFILE_* vars). ncu/nsys launch the binary with the inherited
# environment, so prefixing the recipe command is enough to reach it.
PROFILE_ENV := LLMM_PROFILE_B=$(PROFILE_B) LLMM_PROFILE_T=$(PROFILE_T) \
	LLMM_PROFILE_LAYERS=$(PROFILE_LAYERS) LLMM_PROFILE_STEPS=$(PROFILE_STEPS)
# Suffix the Perfetto trace with the target (…gpu./…cpu.) so the GPU and CPU
# runs write distinct files instead of clobbering each other. Recursive `=`
# (not `:=`) so it re-expands with any per-target PROFILE_TARGET override.
PROFILE_TRACE = $(PROFILE_BIN).$(PROFILE_TARGET).perfetto-trace.json
# Per-thread CPU trace: every sync_parallelize worker (traced_parallelize) emits
# a span tagged with its OS thread id, so the ~20 CPU worker threads show on
# their own lanes in the Perfetto UI. Written directly by the binary (no nsys,
# no MAX profiler), so it works on macOS and Linux alike.
PROFILE_THREAD_TRACE = $(PROFILE_BIN).$(PROFILE_TARGET).threads.perfetto-trace.json
# nsys report is likewise target-suffixed. nsys' --sample=process-tree +
# --trace=osrt capture every OS worker thread (the ~20 sync_parallelize workers
# the kernels fan out to), which is how the per-thread CPU timeline is surfaced
# — our in-process Perfetto tracer only sees the harness-level phases, not the
# threads spawned inside the kernels. PROFILE_NSYS_ENV/FLAGS are overridden per
# target: gpu needs the cuda pixi env and cuda trace; cpu needs neither.
# Binary that profile-ncu / profile-nsys capture. Defaults to the bf16 build —
# bf16 is the precision we ship and profile by default. The profile-fp32-*
# variants override it to the fp32 build, and the CPU nsys target overrides it
# to the fp32 build too (bf16 is GPU-only). Recursive (`=`) so per-target
# overrides re-expand. Output filenames derive from it, so each precision/target
# writes its own report.
PROFILE_PROF_BIN = $(PROFILE_BIN_BF16)
PROFILE_NSYS_REP = $(PROFILE_PROF_BIN).$(PROFILE_TARGET).nsys-rep
PROFILE_NSYS_ENV := -e cuda
PROFILE_NSYS_FLAGS := --force-overwrite true --trace=cuda,osrt,nvtx --sample=process-tree

# Comparative benchmark against Karpathy's llm.c (git submodule). CPU and GPU are
# separated so the CPU path builds/runs with no CUDA toolchain (e.g. on macOS).
LLMC_DIR := third_party/llm.c
LLMC_CPU_BIN := $(LLMC_DIR)/train_gpt2
# bf16 and fp32 CUDA builds. (No trailing comments on these lines: make keeps
# the spaces before a `#` as part of the value.)
LLMC_GPU_BIN := $(LLMC_DIR)/train_gpt2cu
LLMC_FP32_GPU_BIN := $(LLMC_DIR)/train_gpt2fp32cu
BENCH_SCRIPT := scripts/benchmark_train.py
# Benchmark hyperparameters, fed to every config (Mojo, llm.c CPU+CUDA, PyTorch)
# so the bars stay apples-to-apples. Override on the command line, e.g.
# `make benchmark-gpu BENCH_B=4 BENCH_T=1024`. Defaults match the historical
# B=4, T=64 reference config. T must be <= 1024 (GPT-2's max).
BENCH_B ?= 4
BENCH_T ?= 64
BENCH_CPU_STEPS ?= 40
BENCH_GPU_STEPS ?= 40
# Metal fp32 at B=4 T=1024 is ~6.5 s/step; default to 10 measured steps so the
# full run is ~70 s of GPU time (manageable for a local Mac). Override with
# BENCH_METAL_STEPS=N on the command line.
BENCH_METAL_STEPS ?= 10
# Seconds to sleep between Metal benchmark arms so each arm starts comparably cool
# (M4 Max hits the thermal throttle cliff at ~8 s of sustained load — P16).
# Set to 0 to skip cooldown (useful for quick dev runs with small BENCH_METAL_STEPS).
BENCH_COOLDOWN_S ?= 30
BENCH_ARGS := --batch-size $(BENCH_B) --seq-len $(BENCH_T)
HAVE_NVCC := $(shell command -v nvcc 2>/dev/null)
# Detect Apple Silicon so make benchmark auto-selects the Metal path.
IS_APPLE_SILICON := $(shell [ "$$(uname -s)" = "Darwin" ] && [ "$$(uname -m)" = "arm64" ] && echo 1 || echo 0)
# 1 when this host has an NVIDIA GPU. Mojo resolves has_nvidia_gpu_accelerator(),
# and with it llmm/vendor.mojo's HAS_CUBLAS, from the build host, so cuBLAS-only
# code compiles only where this is 1. Detection must not depend on a responsive
# bare nvidia-smi: under GPU load `timeout 2 nvidia-smi` can time out, and
# compile-rest would then silently skip the NVIDIA-only builds while `make
# check` went green. So a populated /proc/driver/nvidia/gpus (driver bound to a
# GPU, no userspace call) counts as a GPU, else `nvidia-smi -L` (enumeration
# only) with a 30s timeout. A GPU that is present but slow is therefore still
# built for, and a real failure is loud instead of a skip.
HAS_NVIDIA_GPU := $(shell \
  if [ -n "$$(ls /proc/driver/nvidia/gpus 2>/dev/null)" ]; then echo 1; \
  elif command -v nvidia-smi >/dev/null 2>&1 && timeout 30 nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then echo 1; \
  else echo 0; fi)

SHELL := /bin/bash
# A recipe that fails partway (an interrupted download, a build killed mid-link)
# must not leave a file that the next `make` treats as up to date.
.DELETE_ON_ERROR:

# Every pixi call in this Makefile goes through $(PIXI) so -q is applied
# globally. pixi 0.72.2 prints a deprecated-[system-requirements] warning box on
# each invocation; its suggested replacement (virtual packages inline in the
# `platforms` array) parses but is rejected by 0.72.2's resolver ("expected a
# string, found table"), so the manifest cannot migrate until a newer pixi
# ships. -q hides pixi's own WARN output (the deprecation box) while passing
# subprocess stdout/stderr and real errors through untouched. Run
# `make PIXI=pixi <target>` to see the warnings again.
PIXI ?= pixi -q

# Pixi env auto-reprovision. mise upgrades the pixi binary in place (0.70.2 ->
# 0.72.2 here), which leaves .pixi/envs/* provisioned by the old pixi; the next
# on-the-fly `pixi run` reinstall can then flake with "no platform supported by
# it matches the current system". A plain `pixi install` reprovisions cleanly,
# so the pixi-using quality gates take this version-stamped sentinel as an
# order-only prerequisite: the stamp path embeds the pixi version, so a bump
# invalidates it and forces exactly one reinstall; in steady state it is a
# no-op file test. `make install` stays the explicit manual reprovision.
PIXI_VERSION := $(shell pixi --version 2>/dev/null | awk '{print $$2}')
PIXI_STAMP := .pixi/.provisioned-$(PIXI_VERSION)

$(PIXI_STAMP):
	@mkdir -p .pixi
	$(PIXI) install
	@if [ -d .pixi/envs/cuda ]; then $(PIXI) install -e cuda; fi
	@rm -f .pixi/.provisioned-*
	@touch $@

.PHONY: help mac-probes install install-cuda install-with-data install-cuda-with-data install-hooks data update lint lint-python lint-mojo lint-c lint-cuda lint-latex \
        format format-python format-mojo format-c format-cuda format-latex \
        verify-untied-cpu verify-untied-gpu check-untied-idle check-untied-head check-untie-at \
        typecheck check compile-rest clean figures figure-precision figure-muon figure-adoption figure-adoption-collect figure-adoption-seeds figure-adoption-seeds-collect figure-adoption-headline build         build-mojo build-train build-bf16 build-fp8 build-fp4 train train-cpu train-metal train-bf16 train-fp8 train-fp4 train-zero \
        train-gpt2-124m train-gpt2-124m-fp32 train-gpt2-124m-bf16 train-gpt2-124m-fp8 train-gpt2-124m-fp4 \
        build-profile build-profile-bf16 build-profile-fp8 build-profile-fp8-static build-profile-fp4 profile profile-trace profile-cpu profile-threads-cpu profile-ncu \
        profile-nsys profile-nsys-cpu profile-fp32-ncu profile-fp32-nsys \
        profile-metal \
        build-infer build-infer-bf16 build-infer-notf32 build-infer-fp8 build-infer-untied infer-untied verify-untied-dump infer-max-graph infer-max-eager data-hellaswag eval eval-cpu benchmark-eval \
        verify-fp8-grads verify-fp8-static-grads verify-fp8-grads-selftest calibrate-fp8-scales \
        build-llmc build-llmc-cpu build-llmc-gpu benchmark benchmark-cpu benchmark-gpu benchmark-metal benchmark-zero \
        figure-blindness figure-breakeven figures-wte benchmark-vocab-tiles \
        benchmark-collectives \
        stage-llmc profile-llmc-ncu profile-llmc-nsys \
        profile-llmc-fp32-ncu profile-llmc-fp32-nsys \
        test test-cpu test-cuda test-python test-python-cuda test-python-metal test-metal test-mojo test-fixtures rotary-reference smoke gate \
        compare-llmc-cpu compare-llmm-cpu \
        verify verify-cpu verify-gpu verify-gpu-tf32 verify-gpu-qknorm-scale verify-init \
        docs docs-clean

.DEFAULT_GOAL := help

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "Setup:"
	@echo "  install               Quick setup: pixi deps + git hooks (no dataset/weights)"
	@echo "  install-cuda          Same as install, with CUDA/GPU-enabled pixi dependencies"
	@echo "  install-with-data     install + dataset/weights (needed for train/verify/benchmark)"
	@echo "  install-cuda-with-data  install-cuda + dataset/weights"
	@echo "  data                  Download the Tiny Shakespeare dataset + GPT-2 124M starter weights"
	@echo "                        (idempotent — skips files already present; ~1.5 GB total)"
	@echo "  install-hooks         Install git pre-commit/pre-push hooks (make lint / make check)"
	@echo "  update                Update pixi dependencies and refresh pixi.lock"
	@echo "  NOTE: after a pixi/toolchain upgrade, 'make install' reprovisions the env"
	@echo "        (build/lint/check self-heal a stale env automatically)."
	@echo ""
	@echo "Quality gates:"
	@echo "  check         Run lint (incl. typecheck), build-mojo, build train_gpt2, build-profile, compile-rest"
	@echo "  compile-rest  Compile-only pass over the benches/tools no other target builds"
	@echo "  figures       Regenerate every data-derived figure (no GPU needed; see Makefile)"
	@echo "  build         Compile train_gpt2.mojo to build/train_gpt2, and build-mojo"
	@echo "  build-train   Compile train_gpt2.mojo only"
	@echo "  train         Build and run build/train_gpt2 (sets MOJO_PYTHON_LIBRARY)"
	@echo "                Multi-GPU: build with WORLD_SIZE=N (one rank/GPU, compile-time)"
	@echo "                and pick a ZeRO stage at runtime with -z 0|1|2|3 (or ZERO_STAGE=)"
	@echo "  train-zero    Multi-GPU ZeRO run from a config (ZERO_CONFIG=zero/zero2.json;"
	@echo "                baseline stage 1/2/3 configs in zero/, schema in zero/README.md)"
	@echo "  train-cpu     Build and run build/train_gpt2 on CPU (LLMM_USE_CPU=1)"
	@echo "  train-metal   Build (WORLD_SIZE=1) and run on Apple Metal GPU (experimental)"
	@echo "  build-bf16    Compile train_gpt2.mojo (-D LLMM_BF16) to build/train_gpt2_bf16"
	@echo "                MOJO_DEFINES=\"-D LLMM_INIT_SEED=1\" adds extra -D flags to train/profile builds"
	@echo "  train-bf16    Build and run build/train_gpt2_bf16 (ARGS=\"...\" for training flags)"
	@echo "  build-fp8     Compile train_gpt2.mojo (-D LLMM_PRECISION=fp8) to build/train_gpt2_fp8"
	@echo "                (full fp8 mixed-precision training: e4m3 fwd / e5m2 grads via"
	@echo "                 cuBLASLt, delayed scaling, fp32 masters; gate: verify-fp8-grads)"
	@echo "  train-fp8     Build and run build/train_gpt2_fp8 (ARGS=\"...\" for training flags)"
	@echo "  build-fp4     Compile train_gpt2.mojo (-D LLMM_PRECISION=fp4) to build/train_gpt2_fp4"
	@echo "                (full NVFP4 recipe on the MLP fc/fc_proj GEMMs of middle blocks:"
	@echo "                 e2m1 block-scaled fwd+bwd, stochastic-rounded grads, RHT wgrad"
	@echo "                 [-D LLMM_FP4_NO_RHT=1 to ablate]; qkv/attn_proj/attention/LN/"
	@echo "                 embeddings/head stay bf16 — docs/ai/fp4_training_recipes_research.md)"
	@echo "  train-fp4     Build and run build/train_gpt2_fp4 (ARGS=\"...\" for training flags)"
	@echo "  train-gpt2-124m[-fp32|-bf16|-fp8|-fp4]"
	@echo "                Checkpoint-init training from the released GPT-2 124M weights"
	@echo "                (bare target = bf16). STEPS=N (default 10), ARGS=\"...\" pass-through"
	@echo ""
	@echo "Profiling:"
	@echo "  build-profile Compile profile_gpt2.mojo to build/profile_gpt2"
	@echo "  build-profile-bf16  Compile the bf16 (-D LLMM_BF16) harness, build/profile_gpt2_bf16"
	@echo "  build-profile-fp8   Compile the fp8 (-D LLMM_PRECISION=fp8) harness, build/profile_gpt2_fp8"
	@echo "  build-profile-fp4   Compile the fp4 (-D LLMM_PRECISION=fp4) harness, build/profile_gpt2_fp4"
	@echo "  profile       Run one step and emit a Perfetto trace (alias: profile-trace)"
	@echo "  profile-trace Write build/profile_gpt2.<target>.perfetto-trace.json (ui.perfetto.dev)"
	@echo "  profile-metal Run one step on the Metal GPU and emit a Perfetto trace (Apple Silicon)"
	@echo "  profile-cpu   Run the profile on CPU and emit a Perfetto trace"
	@echo "  profile-threads-cpu  CPU per-thread Perfetto trace (all worker threads)"
	@echo "  profile-ncu   Profile Mojo bf16 GPU kernels with ncu (NVIDIA only)"
	@echo "  profile-nsys  Capture a GPU nsys timeline of Mojo bf16 kernels (NVIDIA only)"
	@echo "  profile-fp32-ncu   Same ncu table for the fp32 build (NVIDIA only)"
	@echo "  profile-fp32-nsys  fp32 GPU nsys timeline (NVIDIA only)"
	@echo "  profile-nsys-cpu  Capture a CPU nsys timeline showing all worker threads"
	@echo "  NOTE: profile-ncu / profile-nsys / profile-llmc-* require NVIDIA Nsight tools"
	@echo "        and are not available on Apple Silicon (darwin)."
	@echo ""
	@echo "Inference & eval:"
	@echo "  build-infer      Compile infer_gpt2.mojo to build/infer_gpt2 (fp32/CPU-capable)"
	@echo "  build-infer-bf16 Compile the bf16 (-D LLMM_BF16) inference binary, build/infer_gpt2_bf16"
	@echo "  build-infer-notf32 Compile the strict-fp32 (-D LLMM_NO_TF32) inference binary, build/infer_gpt2_notf32 (15-token HF pin in the generation smoke test)"
	@echo "  build-infer-fp8  Compile the fp8 (-D LLMM_PRECISION=fp8) inference binary, build/infer_gpt2_fp8"
	@echo "  infer-max-graph  GPT-2 generation on MAX's graph API (infer_gpt2_max_graph.py;"
	@echo "                   ARGS=\"--device gpu -n 128 --prompt ...\" pass-through)"
	@echo "  infer-max-eager  GPT-2 generation on MAX's eager API (infer_gpt2_max_eager.py;"
	@echo "                   ARGS=\"--mode eager|compiled ...\" pass-through)"
	@echo "  verify-fp8-grads fp8 gradient gate: dump 148 param-grad tensors on the debug-state"
	@echo "                   batch and compare fp8 vs fp8-forward-only (backward sites, tight)"
	@echo "                   and fp8 vs bf16 (bulk statistics). GPU-only."
	@echo "  verify-fp8-static-grads  Same gate for -D LLMM_FP8_STATIC_SCALES=1, at the"
	@echo "                   shape the static table is calibrated for (B=4, T=1024)"
	@echo "  verify-fp8-grads-selftest  Inject fp8 scale faults and require the gate to fail"
	@echo "  data-hellaswag   Download + tokenize the HellaSwag val split (data/hellaswag.py)"
	@echo "  eval             Build (bf16) + score CHECKPOINT on HellaSwag (default"
	@echo "                   CHECKPOINT=log124M/model_19552.bin; override on the command line,"
	@echo "                   e.g. make eval CHECKPOINT=log124M/model_5000.bin EVAL_B=32)"
	@echo "  eval-cpu         Same as eval, but the fp32 inference binary forced onto the CPU"
	@echo "                   (LLMM_INFER_TARGET=cpu, even on a host with a GPU; slow)"
	@echo "  benchmark-eval   Score + render the llm.mojo-vs-llm.c HellaSwag comparison"
	@echo "                   chart into figures/ (make eval + Wilson CI + plot)"
	@echo ""
	@echo "Benchmark (vs llm.c submodule on NVIDIA; vs PyTorch MPS on Apple Silicon):"
	@echo "  build-llmc    Build llm.c CPU (train_gpt2) + CUDA (train_gpt2cu, if nvcc)"
	@echo "  build-llmc-cpu  Build only the llm.c CPU reference (portable, macOS-ok)"
	@echo "  build-llmc-gpu  Build only the llm.c CUDA reference (needs nvcc)"
	@echo "  benchmark     Histogram of train-loop time (auto: Metal on Apple, NVIDIA GPU on Linux)"
	@echo "  benchmark-cpu Only the CPU comparison (no CUDA / Metal needed)"
	@echo "  compare-llmc-cpu / compare-llmm-cpu  llm.c's CPU run / the same run in llm.mojo,"
	@echo "                shown alike (scripts/render_compare_video.sh films the two)"
	@echo "  benchmark-gpu Only the NVIDIA GPU comparison"
	@echo "  benchmark-metal  Apple Silicon Metal GPU: llm.mojo vs PyTorch MPS vs MLX (fp32+bf16)"
	@echo "                   (4 arms in one graph, mirroring benchmark-gpu's fp32+bf16 layout)"
	@echo "  benchmark-zero   ZeRO stages 0-3 at BENCH_ZERO_WORLD GPUs (default 8): per-stage"
	@echo "                   memory + step time, fp32 vs bf16, JSON into zero/bench/, chart into figures/"
	@echo "  figure-muon      Muon vs AdamW val-loss figure (600/2000 steps + lr sweep), no GPU"
	@echo "  figure-adoption  modded-nanogpt adoption figure + report tables from docs/ai/data/adoption_*.jsonl, no GPU"
	@echo "  figure-adoption-seeds  three-seed combined-recipe confirmation figure + table (no GPU); -collect copies finished logs first"
	@echo "  figure-adoption-headline  headline-run figure (tokens to val 3.28 vs AdamW) + table (no GPU)"
	@echo "  figure-adoption-collect  copy finished ranking logs from the item worktrees into docs/ai/data (run first)"
	@echo "  figures-wte      tied-wte campaign figures (no GPU, renders committed data):"
	@echo "                   figure-blindness  exact accounting vs nvidia-smi on the 256 MiB commit grid"
	@echo "                   figure-breakeven  vocab-parallel communication crossover (modelled)"
	@echo "  benchmark-collectives  Time the ZeRO staged-copy collectives (allreduce/allgather/"
	@echo "                   reducescatter) in isolation over a buffer-size sweep. Needs"
	@echo "                   BENCH_COLL_WORLD GPUs (default 2); pin them with CUDA_VISIBLE_DEVICES."
	@echo "                   llm.c has no Metal port — baseline is PyTorch MPS"
	@echo "                   (hyperparams: BENCH_B, BENCH_T, BENCH_METAL_STEPS, BENCH_COOLDOWN_S)"
	@echo "  profile-llmc-ncu  Profile llm.c bf16 CUDA kernels with ncu (NVIDIA only)"
	@echo "  profile-llmc-nsys Capture an nsys timeline of llm.c bf16 CUDA kernels (NVIDIA only)"
	@echo "  profile-llmc-fp32-ncu   Profile llm.c fp32 CUDA kernels with ncu (NVIDIA only)"
	@echo "  profile-llmc-fp32-nsys  nsys timeline of llm.c fp32 CUDA kernels (NVIDIA only)"
	@echo "  lint          Lint Python, Mojo, C, CUDA, LaTeX sources, and typecheck"
	@echo "  lint-python   Lint Python sources with ruff"
	@echo "  lint-mojo     Lint Mojo sources with mojo format --check"
	@echo "  lint-c        Lint C sources with clang-format and clang-tidy"
	@echo "  lint-cuda     Lint CUDA sources with clang-format and clang-tidy"
	@echo "  lint-latex    Lint LaTeX sources with latexindent (check only)"
	@echo "  typecheck     Type-check Python sources with pyrefly"
	@echo "  build-mojo    Precompile llmm.mojoc (tests + MAX scaffolds); surfaces Mojo warnings"
	@echo ""
	@echo "Formatting:"
	@echo "  format        Format Python, Mojo, C, CUDA, and LaTeX sources"
	@echo "  format-python Format Python sources with ruff"
	@echo "  format-mojo   Format Mojo sources with mojo format"
	@echo "  format-c      Format C sources with clang-format"
	@echo "  format-cuda   Format CUDA sources with clang-format"
	@echo "  format-latex  Format LaTeX sources with latexindent"
	@echo ""
	@echo "Testing:"
	@echo "  test          Run Mojo + Python test suites"
	@echo "  test-mojo     Run pure-Mojo unit tests with mojo test"
	@echo ""
	@echo "Output (trainer, verify, test-mojo): LLMM_LOG=llm|pretty|json|plain (llm under"
	@echo "  an LLM harness, else pretty); LLMM_LOG_LEVEL=quiet|normal|verbose|debug;"
	@echo "  LLMM_LOG_FILE=path also writes JSON lines; LLMM_LOG_TIME=1 adds timestamps"
	@echo "  test-python   Run pytest equivalence + property tests"
	@echo "  test-python-cuda Run GPU/accelerator pytest equivalence + property tests"
	@echo "  test-metal       Apple Silicon: Mojo tests + pytest on the Metal GPU (MAX_USE_ACCELERATOR=1)"
	@echo "  test-fixtures Regenerate tests/fixtures/*.npz from PyTorch reference"
	@echo "  verify        Verify both CPU and GPU versions against reference state"
	@echo "  verify-init   From-scratch d12 init vs PyTorch reference (ZERO_INIT_PROJ=0|1|2)"
	@echo "  verify-cpu    Verify CPU version against reference state"
	@echo "  verify-gpu    Verify GPU version against reference state (true fp32, TF32 off)"
	@echo "  verify-gpu-qknorm-scale  QK-norm + attn_scale 0.5 gate (catches a backward that drops q_mul)"
	@echo "  verify-gpu-tf32  Same gate for the default TF32-on fp32 path (TF32-calibrated loss tol)"
	@echo ""
	@echo "Documents:"
	@echo "  docs          Build docs/backprop.pdf with latexmk"
	@echo "  docs-clean    Remove LaTeX build artifacts (keeps the PDF)"
	@echo ""
	@echo "Housekeeping:"
	@echo "  help          Show this help message"
	@echo "  clean         Remove cache directories"

# `install`/`install-cuda` are the quick path: pixi deps + git hooks only, no
# network-heavy dataset/weights download. Use `install-with-data`/
# `install-cuda-with-data` for that (needed before `make train`/`make verify`/
# `make benchmark*` will work) — or run `make data` standalone at any point.
install:
	$(PIXI) install
	@$(MAKE) install-hooks

install-cuda:
	$(PIXI) install -e cuda
	@$(MAKE) install-hooks

install-with-data: install
	@$(MAKE) data

install-cuda-with-data: install-cuda
	@$(MAKE) data

update:
	$(PIXI) update

# ---------------------------------------------------------------------------
# Dataset + starter-weights download. One-time (~1.5 GB); each file is a real
# Make target so already-downloaded files are skipped on re-run. Needed before
# `make train`, `make verify`, or `make benchmark*` will work.
# ---------------------------------------------------------------------------
STARTER_PACK_URL := https://huggingface.co/datasets/karpathy/llmc-starter-pack/resolve/main
STARTER_PACK_FILES := gpt2_tokenizer.bin gpt2_124M.bin gpt2_124M_bf16.bin gpt2_124M_debug_state.bin

data: data/.tinyshakespeare/tiny_shakespeare_train.bin $(STARTER_PACK_FILES)
	@echo "Data ready: tokenized Tiny Shakespeare + GPT-2 124M starter weights."

data/.tinyshakespeare/tiny_shakespeare_train.bin:
	$(PIXI) run python data/tinyshakespeare.py

$(STARTER_PACK_FILES):
	curl -fL -o $@.part "$(STARTER_PACK_URL)/$@?download=true"
	mv $@.part $@

# Writes git hook shims (respecting core.hooksPath, whatever it's set to) that
# run `pixi -q run pre-commit run --hook-stage ...` per .pre-commit-config.yaml.
# pre-commit is a pixi dependency (installed by `make install`), so the shims do
# not need it on the global PATH; only `pixi` (mise-managed) must be found. The
# shims are written unconditionally; if the env is not built yet a note points
# at `make install`.
install-hooks:
	@hooks_dir=$$(git rev-parse --git-path hooks); \
	mkdir -p "$$hooks_dir"; \
	printf '#!/usr/bin/env bash\nexec pixi -q run pre-commit run --hook-stage pre-commit\n' > "$$hooks_dir/pre-commit"; \
	chmod +x "$$hooks_dir/pre-commit"; \
	printf '#!/usr/bin/env bash\nexec pixi -q run pre-commit run --hook-stage pre-push\n' > "$$hooks_dir/pre-push"; \
	chmod +x "$$hooks_dir/pre-push"; \
	echo "Installed git hooks: pre-commit -> make lint, pre-push -> make check (via pixi run pre-commit)"; \
	if ! pixi -q run pre-commit --version >/dev/null 2>&1; then \
		echo "  note: pre-commit is not in the pixi env yet — run 'make install' (or 'pixi install')."; \
	fi

check: lint build-mojo build build-profile compile-rest

# Every first-party .mojo entrypoint that nothing else in the gate compiles.
#
# This exists because Mojo 1.0 removed `fn`, and the tree's last `fn` sat
# undetected in bench_gemm_vocab_tiles.mojo through a full green gate: `check`
# builds train_gpt2 and profile_gpt2, `test-mojo` builds tests/test_*.mojo, and
# between them the benches, the calibration tool, the gradient dumper, the
# inference binary and the reference checker are compiled by NOTHING. A
# toolchain break in any of them is invisible until someone runs that tool by
# hand, which for a bench is typically months later.
#
# Compile-only (-o /dev/null): these have no tests, and the point is to prove
# they still build. calibrate_fp8_scales.mojo is listed separately because it
# `comptime assert`s its precision and cannot build without the fp8 define.
# Its fp8 backward also reaches lowp_gemm_devscale, whose only body is cuBLASLt
# (`comptime assert HAS_CUBLAS`), so it builds only on NVIDIA hosts; elsewhere
# compile-rest skips it with a notice instead of failing `make check`, and with
# it the pre-push hook, on every Apple Silicon push.
#
# tests/probe_fp8/ is deliberately NOT covered: those are investigation
# artifacts recording what the toolchain could not do at the time (see their
# RESULTS.md), and probe1_dtype / probe3_max_gemm_fp8 / probe4*_cublaslt_* do
# not compile ON PURPOSE. Gating on them would mean a red board by design.
COMPILE_ONLY_MOJO := bench_collectives.mojo bench_gemm.mojo \
                     bench_gemm_vocab_tiles.mojo dump_grads_gpt2.mojo \
                     infer_gpt2.mojo test_gpt2.mojo \
                     bench_attn_gemm.mojo bench_attn_portable.mojo \
                     bench_rowwise.mojo bench_norm_muon.mojo
# NVIDIA-only: bench_attn_flash forces BR=BC=64 flash tiles whose SMEM assert
# fails on Metal (the trainer never routes flash there), and bench_hal_vs_cublas
# uses sm_80+ mma shapes and cuBLASLt. Both build for the native NVIDIA target.
# bench_attn_flash also builds with -D LLMM_GEMM_ATTENTION=1 (its GEMM-baseline
# arm must not be rerouted to flash; a comptime assert enforces it).
COMPILE_ONLY_MOJO_NVIDIA := bench_attn_flash.mojo bench_hal_vs_cublas.mojo

compile-rest: | $(PIXI_STAMP)
	@fail=0; \
	for f in $(COMPILE_ONLY_MOJO); do \
		echo "==> compile-only: $$f"; \
		$(PIXI) run mojo build $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) \
			-o /dev/null "$$f" || fail=1; \
	done; \
	if [ "$(HAS_NVIDIA_GPU)" = 1 ]; then \
		for f in $(COMPILE_ONLY_MOJO_NVIDIA); do \
			echo "==> compile-only: $$f"; \
			flags=""; \
			[ "$$f" = bench_attn_flash.mojo ] && flags="-D LLMM_GEMM_ATTENTION=1"; \
			$(PIXI) run mojo build $$flags $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) \
				-o /dev/null "$$f" || fail=1; \
		done; \
		echo "==> compile-only: calibrate_fp8_scales.mojo (-D LLMM_PRECISION=fp8)"; \
		$(PIXI) run mojo build -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) \
			$(MOJO_LINK_FLAGS) -o /dev/null calibrate_fp8_scales.mojo || fail=1; \
	else \
		echo "==> skip: calibrate_fp8_scales.mojo needs cuBLAS (no NVIDIA GPU on this host)"; \
	fi; \
	exit $$fail

# Compiles the GPT-2 training binary. MOJO_PYTHON_LIBRARY must be set because
# DataLoader uses Python glob; pixi run supplies the Modular std/toolchain env.
build build-train: $(TRAIN_BIN)
# `make build` also builds the kernel package, so one command readies the
# trainer, the tests and the MAX scaffolds. build-train builds the trainer
# alone.
build: build-mojo

# Comptime flags are baked into a binary, but make only compares file times:
# without this, `make build WORLD_SIZE=2` after a WORLD_SIZE=1 build (or a
# changed MOJO_DEFINES) reports "up to date" and the run silently uses the old
# flags. Each binary depends on <binary>.flags, which is rewritten only when
# the flags differ from the ones it was last built with. A binary that has no
# stamp yet rebuilds once. A dry run cannot do the comparison, so `make -n` and
# `make -q` always report these binaries as out of date.
MOJO_FLAGS_SIG = WORLD_SIZE=$(WORLD_SIZE) MOJO_DEFINES=$(MOJO_DEFINES)
build/%.flags: FORCE
	@mkdir -p $(@D); \
	printf '%s\n' '$(MOJO_FLAGS_SIG)' | cmp -s - $@ || printf '%s\n' '$(MOJO_FLAGS_SIG)' > $@
FORCE:

$(TRAIN_BIN): $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(TRAIN_BIN).flags | $(PIXI_STAMP)
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(TRAIN_BIN) $(TRAIN_MOJO_SRC)

# bf16 mixed-precision training binary (GPU-only — see the bf16-build-needs-
# gpu-only-dispatch guard in train_gpt2.mojo). All training flags are passed
# through scripts/run_train_gpt2_bf16.sh; there are no baked-in hyperparameters.
TRAIN_BIN_BF16 := build/train_gpt2_bf16
TRAIN_RUNNER_BF16 := scripts/run_train_gpt2_bf16.sh

build-bf16: $(TRAIN_BIN_BF16)

$(TRAIN_BIN_BF16): $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(TRAIN_BIN_BF16).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_BF16=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(TRAIN_BIN_BF16) $(TRAIN_MOJO_SRC)

# fp8 mixed-precision training binary (GPU-only, same policy as bf16 — see the
# bf16-build-needs-gpu-only-dispatch guard in train_gpt2.mojo, which also
# gates fp8/fp4 off the CPU target). -D LLMM_PRECISION=fp8 keeps bf16 storage
# and routes the GEMM operands through fp8 (docs/ai/fp8_training_design.md).
# Reuses the bf16 runner script (BIN= override) — no run-specific
# hyperparameters live in the Makefile.
TRAIN_BIN_FP8 := build/train_gpt2_fp8

build-fp8: $(TRAIN_BIN_FP8)

$(TRAIN_BIN_FP8): $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(TRAIN_BIN_FP8).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(TRAIN_BIN_FP8) $(TRAIN_MOJO_SRC)

# fp4 (NVFP4) mixed-precision training binary (GPU-only, same policy as
# bf16/fp8 above). docs/ai/fp4_training_recipes_research.md: -D
# LLMM_PRECISION=fp4 quantizes the MLP fc/fc_proj GEMMs of middle
# transformer blocks (LLMM_FP4_FIRST/LLMM_FP4_LAST-bounded, default [2,
# num_layer-2)) to NVFP4 forward; qkv/attn_proj/attention/LN/embeddings/
# head and every backward GEMM stay bf16 (fp4 backward is a later chunk).
# Reuses the bf16 runner script (BIN= override) — no run-specific
# hyperparameters live in the Makefile.
TRAIN_BIN_FP4 := build/train_gpt2_fp4

build-fp4: $(TRAIN_BIN_FP4)

$(TRAIN_BIN_FP4): $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(TRAIN_BIN_FP4).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp4 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(TRAIN_BIN_FP4) $(TRAIN_MOJO_SRC)

train: $(TRAIN_BIN) $(TRAIN_RUNNER)
	@$(TRAIN_RUNNER) $(ARGS)

train-cpu: $(TRAIN_BIN) $(TRAIN_RUNNER)
	@LLMM_USE_CPU=1 $(TRAIN_RUNNER) $(ARGS)

# Pass training flags via ARGS, e.g. `make train-bf16 ARGS="-i ... -j ... -e d12 ..."`
train-bf16: $(TRAIN_BIN_BF16) $(TRAIN_RUNNER_BF16)
	@$(TRAIN_RUNNER_BF16) $(ARGS)

# Multi-GPU ZeRO run from a config: builds at the config's WORLD_SIZE, then
# runs the config's precision/stage/flags. Baseline stage 1/2/3 configs live
# in zero/ (schema: zero/README.md). Extra flags via ARGS override the config.
ZERO_CONFIG ?= zero/zero2.json
train-zero:
	$(PIXI) run python scripts/train_zero.py --config $(ZERO_CONFIG) -- $(ARGS)

# fp8 build shares the bf16 runner script (it carries no bf16-specific
# hyperparameters, just libpython + binary-path wiring) via the BIN= override.
train-fp8: $(TRAIN_BIN_FP8) $(TRAIN_RUNNER_BF16)
	@BIN=$(TRAIN_BIN_FP8) $(TRAIN_RUNNER_BF16) $(ARGS)

# fp4 build shares the bf16 runner script too (BIN= override), same rationale
# as train-fp8 above.
train-fp4: $(TRAIN_BIN_FP4) $(TRAIN_RUNNER_BF16)
	@BIN=$(TRAIN_BIN_FP4) $(TRAIN_RUNNER_BF16) $(ARGS)

# GPT-2 124M checkpoint-init training: start from the released GPT-2 124M
# weights (starter-pack .bin files, see `make data`) instead of a random d12
# init — the standard invocation the precision gates use.
# STEPS and extra flags are overridable: `make train-gpt2-124m STEPS=50
# ARGS="-o log124M"`. bf16 is the recommended GPU precision (see README
# benchmarks); fp8/fp4 are numerics/research configs. Inference binaries have
# no low-precision wiring yet, so there is deliberately no build-infer-fp4.
GPT2_124M_CKPT_FP32 := gpt2_124M.bin
GPT2_124M_CKPT_LOWP := gpt2_124M_bf16.bin
STEPS ?= 10

train-gpt2-124m: train-gpt2-124m-bf16

train-gpt2-124m-fp32: $(TRAIN_BIN) $(TRAIN_RUNNER)
	@$(TRAIN_RUNNER) -e $(GPT2_124M_CKPT_FP32) -x $(STEPS) $(ARGS)

train-gpt2-124m-bf16: $(TRAIN_BIN_BF16) $(TRAIN_RUNNER_BF16)
	@$(TRAIN_RUNNER_BF16) -e $(GPT2_124M_CKPT_LOWP) -x $(STEPS) $(ARGS)

train-gpt2-124m-fp8: $(TRAIN_BIN_FP8) $(TRAIN_RUNNER_BF16)
	@BIN=$(TRAIN_BIN_FP8) $(TRAIN_RUNNER_BF16) -e $(GPT2_124M_CKPT_LOWP) -x $(STEPS) $(ARGS)

train-gpt2-124m-fp4: $(TRAIN_BIN_FP4) $(TRAIN_RUNNER_BF16)
	@BIN=$(TRAIN_BIN_FP4) $(TRAIN_RUNNER_BF16) -e $(GPT2_124M_CKPT_LOWP) -x $(STEPS) $(ARGS)

# Metal (Apple GPU) training: force WORLD_SIZE=1 because multi-GPU collectives
# are NVIDIA-only. Metal is the default device on Apple Silicon (no extra flags
# needed); this target just pins the world size and makes intent explicit.
train-metal: WORLD_SIZE := 1
train-metal: $(TRAIN_BIN) $(TRAIN_RUNNER)
	@$(TRAIN_RUNNER)

# Compiles the single-step profiling harness. Depends on train_gpt2.mojo because
# it imports GPT2 from it (the llm.mojo analogue of profile_gpt2.cu #include'ing
# train_gpt2.cu).
build-profile: $(PROFILE_BIN)

$(PROFILE_BIN): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_BIN).flags | $(PIXI_STAMP)
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_BIN) $(PROFILE_MOJO_SRC)

# bf16 mixed-precision build of the harness (params/acts/grads bf16, fp32 master
# weights + optimizer moments). GPU-only by policy; see profile_gpt2.mojo.
build-profile-bf16: $(PROFILE_BIN_BF16)

$(PROFILE_BIN_BF16): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_BIN_BF16).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_BF16=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_BIN_BF16) $(PROFILE_MOJO_SRC)

# fp8 build of the profiling harness (see build-fp8 above).
build-profile-fp8: $(PROFILE_BIN_FP8)

$(PROFILE_BIN_FP8): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_BIN_FP8).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_BIN_FP8) $(PROFILE_MOJO_SRC)

# A1 static-scales profiling harness (docs/ai/speedrun_techniques_
# research.md A1) -- same binary shape as PROFILE_BIN_FP8, `-D
# LLMM_FP8_STATIC_SCALES=1` added. Used for the ncu launch-count/family
# comparison (`make profile-ncu PROFILE_PROF_BIN=$(PROFILE_BIN_FP8_STATIC)`).
PROFILE_BIN_FP8_STATIC := build/profile_gpt2_fp8_static

build-profile-fp8-static: $(PROFILE_BIN_FP8_STATIC)

$(PROFILE_BIN_FP8_STATIC): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_BIN_FP8_STATIC).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 -D LLMM_FP8_STATIC_SCALES=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_BIN_FP8_STATIC) $(PROFILE_MOJO_SRC)

# fp4 build of the profiling harness (see build-fp4 above).
build-profile-fp4: $(PROFILE_BIN_FP4)

$(PROFILE_BIN_FP4): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_BIN_FP4).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp4 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_BIN_FP4) $(PROFILE_MOJO_SRC)

build-infer: $(INFER_BIN)

$(INFER_BIN): $(INFER_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(INFER_BIN).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(INFER_BIN) $(INFER_MOJO_SRC)

build-infer-notf32: $(INFER_BIN_NOTF32)

$(INFER_BIN_NOTF32): $(INFER_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(INFER_BIN_NOTF32).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_NO_TF32=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(INFER_BIN_NOTF32) $(INFER_MOJO_SRC)

build-infer-bf16: $(INFER_BIN_BF16)

$(INFER_BIN_BF16): $(INFER_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(INFER_BIN_BF16).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_BF16=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(INFER_BIN_BF16) $(INFER_MOJO_SRC)

# Untied-head (W9) bf16 inference binary. A separate output name because make
# does not rebuild on a flag change: build/infer_gpt2_bf16 stays the tied build.
# Generate from an untied (version 13/15) checkpoint, e.g.
#   make infer-untied CHECKPOINT=gpt2_124M_untied_bf16.bin ARGS=16
INFER_BIN_UNTIED := build/infer_gpt2_bf16_untied

build-infer-untied: $(INFER_BIN_UNTIED)

$(INFER_BIN_UNTIED): $(INFER_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(INFER_BIN_UNTIED).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_BF16=1 -D LLMM_UNTIED_HEAD=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(INFER_BIN_UNTIED) $(INFER_MOJO_SRC)

infer-untied: $(INFER_BIN_UNTIED)
	./$(INFER_BIN_UNTIED) $(CHECKPOINT) $(ARGS)

# GPT-2 inference on MAX's Python APIs: the graph API (max.nn.legacy +
# max.graph) and the eager API (max.nn + max.tensor), sharing
# max_gpt2_common.py. They depend on build-mojo because their llmm_attention /
# llmm_gelu helpers load the kernel package. tests/test_max_gpt2.py holds their
# acceptance tests against a Hugging Face GPT-2 reference.
infer-max-graph: build-mojo
	$(PIXI) run python infer_gpt2_max_graph.py $(ARGS)

infer-max-eager: build-mojo
	$(PIXI) run python infer_gpt2_max_eager.py $(ARGS)

# fp8 build of the inference binary (see build-fp8 above). FP8/FP4 load the bf16 checkpoint (storage stays bf16).
build-infer-fp8: $(INFER_BIN_FP8)

$(INFER_BIN_FP8): $(INFER_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(INFER_BIN_FP8).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(INFER_BIN_FP8) $(INFER_MOJO_SRC)

# fp8 gradient gate (docs/ai/fp8_grad_gate_batch_dependence.md): dump all 148
# param-gradient tensors after one fwd+bwd step, then make TWO comparisons
# with tests/compare_grad_dumps.py, because no single one is both tight and
# stable:
#   backward   fp8 vs the same build with -D LLMM_FP8_FWD_ONLY=1. Identical
#              forward in both arms, so the difference is the four backward
#              fp8 GEMM sites and nothing else. Tight per-tensor envelope.
#   reference  fp8 vs bf16. The fp8 forward computes a slightly different
#              function; for small cancellation-heavy tensors (LayerNorm
#              gamma) the gap depends on the batch (worst per-tensor cosine
#              0.675..0.938 over nine 256-token batches, same code), so only
#              bulk statistics (median, p10/p90) are gated.
# Both must pass. `make verify-fp8-grads-selftest` then checks the gate still
# FAILS on injected scale faults.
DUMP_MOJO_SRC := dump_grads_gpt2.mojo
DUMP_BIN_BF16 := build/dump_grads_gpt2_bf16
DUMP_BIN_FP8 := build/dump_grads_gpt2_fp8
DUMP_BIN_FP8_FWDONLY := build/dump_grads_gpt2_fp8_fwdonly
GRAD_DUMP_DIR_BF16 := build/grad_dump_bf16
GRAD_DUMP_DIR_FP8 := build/grad_dump_fp8
GRAD_DUMP_DIR_FP8_FWDONLY := build/grad_dump_fp8_fwdonly
GRAD_COMPARE := $(PIXI) run -e cuda python3 tests/compare_grad_dumps.py

$(DUMP_BIN_BF16): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_BF16).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_BF16=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_BF16) $(DUMP_MOJO_SRC)

$(DUMP_BIN_FP8): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_FP8).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_FP8) $(DUMP_MOJO_SRC)

$(DUMP_BIN_FP8_FWDONLY): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_FP8_FWDONLY).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 -D LLMM_FP8_FWD_ONLY=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_FP8_FWDONLY) $(DUMP_MOJO_SRC)

# GPU-only (the dump binaries require an accelerator); run under the shared
# GPU lock in contended environments: `flock -w 10800 /tmp/llmm-gpu.lock -c
# 'make verify-fp8-grads'`. Runs on the debug state's B=4, T=64 batch; each
# dump prints a `batch:` line with a token checksum, because the state is an
# untracked file and the reference comparison's tail depends on its tokens.
verify-fp8-grads: $(DUMP_BIN_BF16) $(DUMP_BIN_FP8) $(DUMP_BIN_FP8_FWDONLY)
	@mkdir -p $(GRAD_DUMP_DIR_BF16) $(GRAD_DUMP_DIR_FP8) $(GRAD_DUMP_DIR_FP8_FWDONLY)
	./$(DUMP_BIN_BF16) $(GRAD_DUMP_DIR_BF16)
	./$(DUMP_BIN_FP8) $(GRAD_DUMP_DIR_FP8)
	./$(DUMP_BIN_FP8_FWDONLY) $(GRAD_DUMP_DIR_FP8_FWDONLY)
	@rc=0; \
	$(GRAD_COMPARE) $(GRAD_DUMP_DIR_FP8) $(GRAD_DUMP_DIR_FP8_FWDONLY) --criteria backward --gate fp8-grads-backward || rc=1; \
	$(GRAD_COMPARE) $(GRAD_DUMP_DIR_FP8) $(GRAD_DUMP_DIR_BF16) --criteria reference --gate fp8-grads-reference || rc=1; \
	exit $$rc

# Same tool with -D LLMM_UNTIED_HEAD=1: checks the 17th tensor `lm_head` is
# dumped and (while the head is idle, slice S1) all zero, plus wte nonzero.
DUMP_BIN_UNTIED := build/dump_grads_gpt2_untied
GRAD_DUMP_DIR_UNTIED := build/grad_dump_untied

$(DUMP_BIN_UNTIED): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_UNTIED).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_NO_TF32=1 -D LLMM_UNTIED_HEAD=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_UNTIED) $(DUMP_MOJO_SRC)

verify-untied-dump: $(DUMP_BIN_UNTIED)
	@mkdir -p $(GRAD_DUMP_DIR_UNTIED)
	./$(DUMP_BIN_UNTIED) $(GRAD_DUMP_DIR_UNTIED)
	python3 -I scripts/check_dump_lm_head.py $(GRAD_DUMP_DIR_UNTIED)

# Static-scales variant of the same gate (-D LLMM_FP8_STATIC_SCALES=1). It
# runs at B=4, T=1024 on real tinyshakespeare text, NOT on the debug batch:
# the static table is calibrated at that shape, and the loss is a mean over
# B*T tokens, so at B*T=256 every backward operand is 16x larger than
# calibrated against a 2x safety margin. The doutput operands saturate and
# the backward comparison's worst per-tensor cosine falls to 0.59..0.97
# depending on the batch (0.962..0.989 at the calibrated shape).
DUMP_BIN_FP8_STATIC := build/dump_grads_gpt2_fp8_static
DUMP_BIN_FP8_STATIC_FWDONLY := build/dump_grads_gpt2_fp8_static_fwdonly
GRAD_DUMP_DIR_FP8_STATIC := build/grad_dump_fp8_static
GRAD_DUMP_DIR_FP8_STATIC_FWDONLY := build/grad_dump_fp8_static_fwdonly
GRAD_DUMP_DIR_BF16_T1024 := build/grad_dump_bf16_t1024
STATIC_GATE_SHARD := data/.tinyshakespeare/tiny_shakespeare_val.bin
STATIC_GATE_ARGS := 1024 4 $(STATIC_GATE_SHARD)

$(DUMP_BIN_FP8_STATIC): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_FP8_STATIC).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 -D LLMM_FP8_STATIC_SCALES=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_FP8_STATIC) $(DUMP_MOJO_SRC)

$(DUMP_BIN_FP8_STATIC_FWDONLY): $(DUMP_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(DUMP_BIN_FP8_STATIC_FWDONLY).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 -D LLMM_FP8_STATIC_SCALES=1 -D LLMM_FP8_FWD_ONLY=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(DUMP_BIN_FP8_STATIC_FWDONLY) $(DUMP_MOJO_SRC)

# The tokenizer script writes the train and val shards together.
$(STATIC_GATE_SHARD): data/.tinyshakespeare/tiny_shakespeare_train.bin

verify-fp8-static-grads: $(DUMP_BIN_BF16) $(DUMP_BIN_FP8_STATIC) $(DUMP_BIN_FP8_STATIC_FWDONLY) $(STATIC_GATE_SHARD)
	@mkdir -p $(GRAD_DUMP_DIR_BF16_T1024) $(GRAD_DUMP_DIR_FP8_STATIC) $(GRAD_DUMP_DIR_FP8_STATIC_FWDONLY)
	./$(DUMP_BIN_BF16) $(GRAD_DUMP_DIR_BF16_T1024) $(STATIC_GATE_ARGS)
	./$(DUMP_BIN_FP8_STATIC) $(GRAD_DUMP_DIR_FP8_STATIC) $(STATIC_GATE_ARGS)
	./$(DUMP_BIN_FP8_STATIC_FWDONLY) $(GRAD_DUMP_DIR_FP8_STATIC_FWDONLY) $(STATIC_GATE_ARGS)
	@rc=0; \
	$(GRAD_COMPARE) $(GRAD_DUMP_DIR_FP8_STATIC) $(GRAD_DUMP_DIR_FP8_STATIC_FWDONLY) --criteria backward --gate fp8-static-grads-backward || rc=1; \
	$(GRAD_COMPARE) $(GRAD_DUMP_DIR_FP8_STATIC) $(GRAD_DUMP_DIR_BF16_T1024) --criteria reference --gate fp8-static-grads-reference || rc=1; \
	exit $$rc

# Gate-of-the-gate: corrupt one fp8 operand scale (LLMM_DUMP_FAULT, see
# dump_grads_gpt2.mojo's inject_scale_fault) and require the comparer to exit
# 1. A gate that has never been seen to fail proves nothing by passing: the
# single-comparison version of this gate could not see any of the backward
# faults below. Each line is `<arm> <criteria> <fault>`; arm `dyn` runs the
# default build on the debug batch, `static` the static-scale build at its
# calibrated shape. Faults, from mildest caught to gross:
#   qkv:input:5:2      wgrad's input operand clipped at amax/2 (one tensor)
#   fc:weight:3:16     dgrad's weight operand clipped at amax/16
#   proj:input:6:16    wgrad's input operand clipped at amax/16
#   qkv:doutput:2:256  the gradient operand itself clipped (static only: a
#                      dynamic build recomputes doutput scales in backward)
#   qkv:input:5:16     static: a forward activation clipped; the one forward
#                      saturation here large enough for the bulk statistics
#   *:2:mismatch       operand dequantized by the wrong factor (2x magnitude)
# Static constants carry 2x or more of headroom, so the same factor is a
# milder fault there: 16x on a static doutput scale still passes.
# Not caught, by measurement: a weight scale 2-4x too large (clips a handful
# of outlier weights, inside healthy noise) and any scale up to 16x too small
# (fp8 is floating point; a few binades of headroom cost nothing).
GRAD_SELFTEST_DIR := build/grad_dump_selftest
GRAD_SELFTEST_FAULTS := \
	dyn:backward:qkv:input:5:2 \
	dyn:backward:fc:weight:3:16 \
	dyn:backward:proj:input:6:16 \
	dyn:backward:fc:weight:3:2:mismatch \
	dyn:reference:fc:weight:3:2:mismatch \
	static:backward:qkv:doutput:2:256 \
	static:backward:fc:weight:3:64 \
	static:backward:attn_proj:doutput:4:2:mismatch \
	static:reference:qkv:input:5:16 \
	static:reference:fc:input:7:2:mismatch

verify-fp8-grads-selftest: $(DUMP_BIN_BF16) $(DUMP_BIN_FP8) $(DUMP_BIN_FP8_FWDONLY) $(DUMP_BIN_FP8_STATIC) $(DUMP_BIN_FP8_STATIC_FWDONLY) $(STATIC_GATE_SHARD)
	@mkdir -p $(GRAD_SELFTEST_DIR) $(GRAD_DUMP_DIR_BF16) $(GRAD_DUMP_DIR_BF16_T1024)
	./$(DUMP_BIN_BF16) $(GRAD_DUMP_DIR_BF16) > /dev/null
	./$(DUMP_BIN_BF16) $(GRAD_DUMP_DIR_BF16_T1024) $(STATIC_GATE_ARGS) > /dev/null
	@bad=0; n=0; \
	for spec in $(GRAD_SELFTEST_FAULTS); do \
		arm=$${spec%%:*}; rest=$${spec#*:}; crit=$${rest%%:*}; fault=$${rest#*:}; \
		if [ $$arm = dyn ]; then full=$(DUMP_BIN_FP8); fo=$(DUMP_BIN_FP8_FWDONLY); bf=$(GRAD_DUMP_DIR_BF16); args=""; \
		else full=$(DUMP_BIN_FP8_STATIC); fo=$(DUMP_BIN_FP8_STATIC_FWDONLY); bf=$(GRAD_DUMP_DIR_BF16_T1024); args="$(STATIC_GATE_ARGS)"; fi; \
		LLMM_DUMP_FAULT=$$fault ./$$full $(GRAD_SELFTEST_DIR)/test $$args > $(GRAD_SELFTEST_DIR)/test.log 2>&1 || { echo "selftest fault=$$fault status=error (dump failed, see $(GRAD_SELFTEST_DIR)/test.log)"; bad=1; continue; }; \
		if [ $$crit = backward ]; then \
			LLMM_DUMP_FAULT=$$fault ./$$fo $(GRAD_SELFTEST_DIR)/ref $$args > $(GRAD_SELFTEST_DIR)/ref.log 2>&1 || { echo "selftest fault=$$fault status=error (dump failed, see $(GRAD_SELFTEST_DIR)/ref.log)"; bad=1; continue; }; \
			ref=$(GRAD_SELFTEST_DIR)/ref; \
		else ref=$$bf; fi; \
		$(GRAD_COMPARE) $(GRAD_SELFTEST_DIR)/test $$ref --criteria $$crit --gate selftest > $(GRAD_SELFTEST_DIR)/compare.log 2>&1; rc=$$?; \
		n=$$((n+1)); \
		if [ $$rc -eq 1 ]; then echo "selftest arm=$$arm criteria=$$crit fault=$$fault status=caught failed_criteria=$$(grep -c '^(.*: FAIL' $(GRAD_SELFTEST_DIR)/compare.log)"; \
		else echo "selftest arm=$$arm criteria=$$crit fault=$$fault status=MISSED (comparer exit $$rc)"; bad=1; fi; \
	done; \
	if [ $$bad -eq 0 ]; then echo "result gate=fp8-grads-selftest status=pass faults=$$n"; \
	else echo "result gate=fp8-grads-selftest status=fail faults=$$n"; exit 1; fi

# A1 calibration tool (docs/ai/speedrun_techniques_research.md A1): runs N
# fp8 training steps with the existing dynamic delayed-scaling path and
# prints each site-role's converged AmaxState.scale, plus a paste-ready
# Mojo comptime table (one host readback at the very end — see the tool's
# own docstring). `ARGS="<checkpoint_or_descriptor> <steps> <B> <T>
# <safety_factor>"` overrides the defaults (gpt2_124M_bf16.bin, 20, 4, 1024,
# 2.0) -- e.g. `make calibrate-fp8-scales ARGS="d36 20 4 1024 2.0"` for a
# from-scratch d36 (774M) calibration run.
CALIBRATE_MOJO_SRC := calibrate_fp8_scales.mojo
CALIBRATE_BIN_FP8 := build/calibrate_fp8_scales_fp8

$(CALIBRATE_BIN_FP8): $(CALIBRATE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(CALIBRATE_BIN_FP8).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_PRECISION=fp8 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(CALIBRATE_BIN_FP8) $(CALIBRATE_MOJO_SRC)

calibrate-fp8-scales: $(CALIBRATE_BIN_FP8)
	./$(CALIBRATE_BIN_FP8) $(ARGS)

# HellaSwag eval: `make eval` builds the bf16 inference binary, ensures the
# eval data is tokenized (see data/hellaswag.py), and scores a checkpoint.
# Override on the command line, e.g. `make eval CHECKPOINT=log124M/model_5000.bin`.
CHECKPOINT ?= log124M/model_19552.bin
EVAL_BIN := data/.hellaswag/hellaswag_val.bin

# EVAL_B DOES NOT SCALE. The default suits GPT-2 124M; a d36/C=1280 774M
# checkpoint at EVAL_B=64 asks for ~87.6 GB of activations and dies with
# CUDA_ERROR_OUT_OF_MEMORY on a 96 GB card. EVAL_B=16 also fails. Measured
# working value for 774M on this box: **EVAL_B=4** (scored 3741/10042).
#
#   make eval CHECKPOINT=<774M ckpt> EVAL_B=4
#
# Batch size does not change the score -- HellaSwag accuracy is per-example
# and deterministic -- so the only cost of a smaller batch is wall clock.
# Keep it a multiple of 4: the loader packs the 4 candidate completions of
# each example into the batch.
#
# The ceiling is lower than pure inference implies because the inference path
# still allocates activation GRADIENTS it never uses (1.7e9 elements even at
# EVAL_B=4). Worth removing; until then, size EVAL_B against that.
EVAL_B ?= 64
EVAL_T ?= 512

data-hellaswag: $(EVAL_BIN)

$(EVAL_BIN):
	$(PIXI) run python data/hellaswag.py

eval: build-infer-bf16 $(EVAL_BIN)
	./$(INFER_BIN_BF16) --eval $(CHECKPOINT) $(EVAL_BIN) $(EVAL_B) $(EVAL_T)

eval-cpu: build-infer $(EVAL_BIN)
	LLMM_INFER_TARGET=cpu ./$(INFER_BIN) --eval $(CHECKPOINT) $(EVAL_BIN) $(EVAL_B) $(EVAL_T)

# Runs `make eval`, computes a Wilson CI, and renders the llm.mojo-vs-llm.c
# comparison chart into figures/ (see scripts/benchmark_eval.py's docstring).
benchmark-eval:
	$(PIXI) run python scripts/benchmark_eval.py

# Tracing build: same harness, with the per-thread kernel instrumentation
# compiled in via -D LLMM_TRACE=1.
$(PROFILE_TRACE_BIN): $(PROFILE_MOJO_SRC) $(TRAIN_MOJO_SRC) $(LLMM_SOURCES) $(PROFILE_TRACE_BIN).flags
	@mkdir -p build
	$(PIXI) run mojo build -D WORLD_SIZE=$(WORLD_SIZE) -D LLMM_TRACE=1 $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(MOJO_DEFINES) -o $(PROFILE_TRACE_BIN) $(PROFILE_MOJO_SRC)

# Run one forward/backward/update step and emit a Chrome-trace-format JSON of the
# high-level phases, loadable directly at https://ui.perfetto.dev. Set
# PROFILE_TARGET=cpu to profile the CPU path.
profile profile-trace: $(PROFILE_BIN) $(PROFILE_RUNNER)
	@LLMM_PROFILE_TRACE=$(PROFILE_TRACE) $(PROFILE_RUNNER) $(PROFILE_TARGET)
	@echo "Perfetto trace: $(PROFILE_TRACE) (open at https://ui.perfetto.dev)"

# Same as profile-trace but forces the CPU path (mirrors train-cpu), so the
# trace can be captured on machines without a GPU. The target-specific
# PROFILE_TARGET also redirects PROFILE_TRACE to the …cpu. filename.
profile-cpu: PROFILE_TARGET := cpu
profile-cpu: $(PROFILE_BIN) $(PROFILE_RUNNER)
	@LLMM_PROFILE_TRACE=$(PROFILE_TRACE) $(PROFILE_RUNNER) $(PROFILE_TARGET)
	@echo "Perfetto trace: $(PROFILE_TRACE) (open at https://ui.perfetto.dev)"

# Per-thread CPU trace: shows every sync_parallelize worker on its own OS-thread
# lane in the Perfetto UI. Cross-platform (no nsys). Uses the -D LLMM_TRACE build.
profile-threads-cpu: PROFILE_TARGET := cpu
profile-threads-cpu: $(PROFILE_TRACE_BIN) $(PROFILE_RUNNER)
	@PROFILE_EXE=$(PROFILE_TRACE_BIN) LLMM_THREAD_TRACE=$(PROFILE_THREAD_TRACE) $(PROFILE_RUNNER) $(PROFILE_TARGET)
	@echo "Per-thread Perfetto trace: $(PROFILE_THREAD_TRACE) (open at https://ui.perfetto.dev)"

# Metal GPU Perfetto trace (Apple Silicon). The Mojo profiling harness runs its
# 'gpu' target on Metal automatically — no extra flags needed. This is a thin
# alias for `make profile PROFILE_TARGET=gpu` that makes the intent explicit and
# is discoverable from `make help`. The Perfetto trace is written to
# build/profile_gpt2.gpu.perfetto-trace.json (same path as the Linux GPU trace).
profile-metal: $(PROFILE_BIN) $(PROFILE_RUNNER)
	@LLMM_PROFILE_TRACE=$(PROFILE_TRACE) $(PROFILE_RUNNER) gpu
	@echo "Metal Perfetto trace: $(PROFILE_BIN).gpu.perfetto-trace.json (open at https://ui.perfetto.dev)"

# Per-kernel GPU profile via NVIDIA Nsight Compute (ncu), printed as a table by
# profile_gpt2.py. Defaults to the bf16 build (PROFILE_PROF_BIN); use
# profile-fp32-ncu for the fp32 build. Add `--full` for the heavy metric set,
# `--sudo` if the GPU performance counters need elevated access (DRAM/tensor
# metrics otherwise show as n/a). The raw CSV is saved alongside the binary.
# NOTE: ncu is an NVIDIA-only tool. On Apple Silicon (darwin) this target prints
# a notice and exits cleanly instead of failing.
profile-ncu: $(PROFILE_PROF_BIN) $(PROFILE_SCRIPT)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-ncu requires NVIDIA Nsight Compute (ncu) — not available on Apple Silicon."; \
		echo "  Use 'make profile-metal' for a Perfetto trace on the Metal GPU."; \
	else \
		$(PROFILE_ENV) $(PIXI) run -e cuda python $(PROFILE_SCRIPT) \
			--exe $(PROFILE_PROF_BIN) --target $(PROFILE_TARGET) \
			--output $(PROFILE_PROF_BIN).ncu.csv; \
	fi

# fp32 build of the same per-kernel profile (mirrors profile-llmc-fp32-ncu).
# NOTE: NVIDIA-only. See profile-ncu for the darwin guard note.
profile-fp32-ncu: PROFILE_PROF_BIN := $(PROFILE_BIN)
profile-fp32-ncu: $(PROFILE_BIN) $(PROFILE_SCRIPT)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-fp32-ncu requires NVIDIA ncu — not available on Apple Silicon."; \
		echo "  Use 'make profile-metal' for a Perfetto trace on the Metal GPU."; \
	else \
		$(PROFILE_ENV) $(PIXI) run -e cuda python $(PROFILE_SCRIPT) \
			--exe $(PROFILE_BIN) --target $(PROFILE_TARGET) \
			--output $(PROFILE_BIN).ncu.csv; \
	fi

# Timeline capture via NVIDIA Nsight Systems. The report's thread timeline shows
# every CPU worker thread (the ~20 sync_parallelize workers), which the in-process
# Perfetto tracer cannot see. Open the .nsys-rep in the Nsight Systems UI
# (File > Open). Defaults to the bf16 build; use profile-fp32-nsys for fp32, or
# profile-nsys-cpu for the CPU path.
# NOTE: nsys is an NVIDIA-only tool. On Apple Silicon (darwin) this target prints
# a notice and exits cleanly instead of failing.
profile-nsys: $(PROFILE_PROF_BIN)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-nsys requires NVIDIA Nsight Systems (nsys) — not available on Apple Silicon."; \
		echo "  Use 'make profile-metal' for a Perfetto trace on the Metal GPU."; \
	else \
		$(PROFILE_ENV) $(PIXI) run $(PROFILE_NSYS_ENV) nsys profile $(PROFILE_NSYS_FLAGS) \
			-o $(PROFILE_PROF_BIN).$(PROFILE_TARGET) $(PROFILE_PROF_BIN) $(PROFILE_TARGET); \
		echo "nsys report: $(PROFILE_NSYS_REP) (per-thread CPU timeline in Nsight Systems)"; \
	fi

# fp32 build of the GPU timeline.
# NOTE: NVIDIA-only. See profile-nsys for the darwin guard note.
profile-fp32-nsys: PROFILE_PROF_BIN := $(PROFILE_BIN)
profile-fp32-nsys: $(PROFILE_BIN)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-fp32-nsys requires NVIDIA nsys — not available on Apple Silicon."; \
		echo "  Use 'make profile-metal' for a Perfetto trace on the Metal GPU."; \
	else \
		$(PROFILE_ENV) $(PIXI) run $(PROFILE_NSYS_ENV) nsys profile $(PROFILE_NSYS_FLAGS) \
			-o $(PROFILE_PROF_BIN).$(PROFILE_TARGET) $(PROFILE_PROF_BIN) $(PROFILE_TARGET); \
		echo "nsys report: $(PROFILE_NSYS_REP) (per-thread CPU timeline in Nsight Systems)"; \
	fi

# CPU thread timeline — runs in the default pixi env (no GPU required) and traces
# only OS-runtime + CPU samples, so the ~20 worker threads show on the timeline.
# bf16 is GPU-only, so the CPU path profiles the fp32 build.
profile-nsys-cpu: PROFILE_TARGET := cpu
profile-nsys-cpu: PROFILE_PROF_BIN := $(PROFILE_BIN)
profile-nsys-cpu: PROFILE_NSYS_ENV :=
profile-nsys-cpu: PROFILE_NSYS_FLAGS := --force-overwrite true --trace=osrt --sample=process-tree
profile-nsys-cpu: $(PROFILE_BIN)
	$(PROFILE_ENV) $(PIXI) run $(PROFILE_NSYS_ENV) nsys profile $(PROFILE_NSYS_FLAGS) \
		-o $(PROFILE_PROF_BIN).$(PROFILE_TARGET) $(PROFILE_PROF_BIN) $(PROFILE_TARGET)
	@echo "nsys report: $(PROFILE_NSYS_REP) (per-thread CPU timeline in Nsight Systems)"

# ---------------------------------------------------------------------------
# llm.c comparison (git submodule third_party/llm.c). CPU and GPU split so the
# CPU half needs no CUDA toolchain — it builds and runs on macOS.
# ---------------------------------------------------------------------------

# Ensure the submodule is checked out (no-op once present).
$(LLMC_DIR)/train_gpt2.c:
	git submodule update --init $(LLMC_DIR)

# CPU reference (OpenMP). Portable: builds on Linux and macOS.
# third_party/llmc_benchmark_bt.patch makes the CPU reference read its batch
# size and sequence length from LLMC_B / LLMC_T (upstream hard-codes B=4,
# T=64), which scripts/benchmark_train.py sets so every arm runs the same
# shape. Without it the benchmark would silently time llm.c at 4x64. Applied
# to the working tree only, like the CUDA fix below; the submodule commit is
# upstream's.
build-llmc-cpu: $(LLMC_DIR)/train_gpt2.c
	@if ! grep -q LLMC_B $(LLMC_DIR)/train_gpt2.c; then \
		git -C $(LLMC_DIR) apply ../llmc_benchmark_bt.patch; \
	fi
	$(MAKE) -C $(LLMC_DIR) train_gpt2

# CUDA reference. Skipped with a notice when no nvcc is present (e.g. macOS).
# Builds both precisions: benchmark-gpu and profile-llmc-fp32-* need
# train_gpt2fp32cu, and the benchmark harness drops an arm whose binary is
# missing instead of failing. NO_MULTI_GPU=1 drops the NCCL dependency; the sed makes one CUDA-13 API call
# (cudaMemAdvise, in a dead OOM-fallback path) compile against the newer
# cudaMemLocation signature without touching the committed submodule history.
build-llmc-gpu: $(LLMC_DIR)/train_gpt2.c
ifeq ($(HAVE_NVCC),)
	@echo "nvcc not found — skipping llm.c CUDA build (CPU-only host)."
else
	@if ! grep -q cudaMemLocationTypeHost $(LLMC_DIR)/llmc/cuda_utils.cuh; then \
		sed -i.bak 's/cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId)/cudaMemAdviseSetPreferredLocation, cudaMemLocation{cudaMemLocationTypeHost, 0})/' \
			$(LLMC_DIR)/llmc/cuda_utils.cuh && rm -f $(LLMC_DIR)/llmc/cuda_utils.cuh.bak; \
	fi
	$(MAKE) -C $(LLMC_DIR) train_gpt2cu train_gpt2fp32cu NO_MULTI_GPU=1
endif

# Build both halves (GPU half self-skips without nvcc).
build-llmc: build-llmc-cpu build-llmc-gpu

# Benchmarks: histogram of per-step train-loop time, llm.mojo vs llm.c.
benchmark-cpu: $(PROFILE_BIN) build-llmc-cpu $(BENCH_SCRIPT)
	$(PIXI) run python $(BENCH_SCRIPT) --device cpu $(BENCH_ARGS) \
		--cpu-steps $(BENCH_CPU_STEPS)

# llm.c comparison (docs/bench-vs-llmc.*, rendered by
# scripts/render_compare_video.sh): llm.c's canonical CPU run next to the same
# run in llm.mojo on CPU, at the same thread count. Both go through
# scripts/log_view.py so the two read alike; it computes tok/s the same way for
# both. llm.c's train_gpt2.c hardcodes B=4 T=64, lr 1e-4, 40 steps, a 5-batch
# val every 10 steps, a 64-token sample every 20 and no gradient clipping;
# COMPARE_ARGS asks llm.mojo for the same (-gc 0: its default clips at 1.0,
# like train_gpt2.cu). Losses then agree to ~0.002; the samples still differ,
# since a logit difference far below that flips a sampled token. llm.mojo's CPU kernels use every core, so llm.c gets
# OMP_NUM_THREADS equal to the core count. Both evaluate and sample after the
# same 40 updates; llm.c's loop (step <= 40) then trains one more step it never
# evaluates, so its pane counts 41.
COMPARE_THREADS ?= $(shell sysctl -n hw.ncpu 2>/dev/null || nproc)
COMPARE_ARGS := -x 40 -b 4 -t 64 -l 1e-4 -v 10 -m 5 -s 20 -g 64 -gc 0
LOG_VIEW = $(PIXI) run python scripts/log_view.py --tokens 256 --steps 40

# llm.c's fastest CPU configuration is its OpenMP build (llm.c's Makefile
# needs libomp for it). Its train_gpt2 target is .PHONY, so every
# build-llmc-cpu recompiles; an existing binary is used as is.
compare-llmc-cpu: $(BENCH_SCRIPT)
	@test -x $(LLMC_CPU_BIN) || $(MAKE) build-llmc-cpu
	@# A LOG_VIEW_REPLAY (the video's filming pass) runs nothing, so skip
	@# staging and both panes start replaying alike.
	@test -n "$$LOG_VIEW_REPLAY" \
		|| $(PIXI) run python $(BENCH_SCRIPT) --stage-only --device cpu >/dev/null
	@$(LOG_VIEW) --steps 41 --title llm.c \
		--detail "train_gpt2.c · CPU · $(COMPARE_THREADS) threads" \
		--cwd build/llmc --show "OMP_NUM_THREADS=$(COMPARE_THREADS) ./train_gpt2" \
		-- env OMP_NUM_THREADS=$(COMPARE_THREADS) "$(CURDIR)/$(LLMC_CPU_BIN)"

compare-llmm-cpu: $(TRAIN_BIN) $(TRAIN_RUNNER)
	@LLMM_USE_CPU=1 $(LOG_VIEW) --title llm.mojo \
		--detail "train_gpt2.mojo · CPU · $(COMPARE_THREADS) threads" \
		--show "make train-cpu ARGS='$(COMPARE_ARGS)'" \
		-- $(TRAIN_RUNNER) $(COMPARE_ARGS)

# Runs in the cuda pixi env: the default env's torch has no CUDA, and the
# harness *silently drops* arms whose subprocess fails ("Torch not compiled
# with CUDA enabled" → empty sample list → row omitted), so the default env
# yields a 4-arm table with no error.
benchmark-gpu: $(PROFILE_BIN) $(PROFILE_BIN_BF16) build-llmc-gpu $(BENCH_SCRIPT)
	$(PIXI) run -e cuda python $(BENCH_SCRIPT) --device gpu $(BENCH_ARGS) \
		--gpu-steps $(BENCH_GPU_STEPS)

# ZeRO per-stage benchmark. Builds the WORLD_SIZE-sized fp32 + bf16 training
# binaries, drives scripts/benchmark_zero.py across ZeRO stages with identical
# -b/-t/-d flags so the per-stage memory/throughput numbers are comparable
# (JSON out), then renders the README chart (peak per-GPU memory + mean step
# time, fp32 vs bf16) into a dated, hardware-stamped PNG under figures/.
# Override BENCH_ZERO_* on the command line, e.g.
# `make benchmark-zero BENCH_ZERO_WORLD=8 BENCH_ZERO_STAGES=0,1,2,3`.
BENCH_ZERO_WORLD ?= 8
BENCH_ZERO_STAGES ?= 0,1,2,3
BENCH_ZERO_B ?= 4
BENCH_ZERO_T ?= 64
BENCH_ZERO_STEPS ?= 12
# Per-(precision, stage) wall-clock budget. The default suits the small bench
# shape; production shapes (e.g. BENCH_ZERO_B=32 BENCH_ZERO_T=1024) need far
# more — past runs recorded status="timeout" at 400 s purely from this cap, not
# from a hang. Raise it rather than reading a timeout as a memory result.
BENCH_ZERO_TIMEOUT ?= 400
BENCH_ZERO_OUT ?= zero/bench/bench_zero_world$(BENCH_ZERO_WORLD).json

benchmark-zero:
	$(MAKE) build WORLD_SIZE=$(BENCH_ZERO_WORLD)
	$(MAKE) build-bf16 WORLD_SIZE=$(BENCH_ZERO_WORLD)
	$(PIXI) run python scripts/benchmark_zero.py \
		--world-size $(BENCH_ZERO_WORLD) --stages $(BENCH_ZERO_STAGES) \
		-b $(BENCH_ZERO_B) -t $(BENCH_ZERO_T) --steps $(BENCH_ZERO_STEPS) \
		--timeout $(BENCH_ZERO_TIMEOUT) \
		--fp32-binary $(TRAIN_BIN) --bf16-binary $(TRAIN_BIN_BF16) \
		--output $(BENCH_ZERO_OUT)
	$(PIXI) run python scripts/benchmark_zero.py --plot $(BENCH_ZERO_OUT)

# Campaign figures for the tied-`wte` de-residency work. Both render from
# data already committed in the tree and run nothing on a GPU, so they are
# reproducible on any box and safe to run while the GPUs are busy.
#
#   figure-blindness  exact in-process accounting vs nvidia-smi across ZeRO
#                     stages, on the allocator's 256 MiB commit grid
#                     (measured; source: zero/bench/bench_zero_world2*.json)
#   figure-breakeven  communication volume, vocab-parallel vs today, against
#                     global tokens per micro-step
#                     (modelled; source: docs/ai/data/vocab_parallel_*.json)
#
# Each writes figures/<name>.png plus a sidecar <name>.json at the same stem
# carrying the source data verbatim, per the repo's reproducibility contract.
figure-blindness:
	$(PIXI) run python scripts/figure_zero_blindness.py

figure-breakeven:
	$(PIXI) run python scripts/figure_vocab_breakeven.py

figures-wte: figure-blindness figure-breakeven

# Precision comparison (val loss + HellaSwag), rendered from
# docs/ai/v2_arm_results/*.json, the same records that generate the README
# table, so a figure can never disagree with the table above it.
figure-precision:
	$(PIXI) run python scripts/benchmark_precision.py

# Regenerate every figure that is DERIVED from recorded data. Deterministic and
# safe to run anywhere: no GPU, no benchmark, no quiet box. Re-run after any
# change to the underlying records and commit the .png + .json sidecar together.
#
# The measurement figures are deliberately NOT here, because they are the
# measurements: benchmark_{cpu,gpu,metal}, benchmark-zero, benchmark-vocab-tiles
# and hellaswag_eval only mean anything when produced by their own targets on
# the specific box named in the figure's filename and sidecar. Re-rendering them
# from stale data would silently relabel someone else's hardware as yours.
#
# Idempotence differs by script and it is worth knowing which you are running.
# figure-precision overwrites a date-stamped name, so re-running replaces the
# same file. figure-breakeven stamps HH:MM into its filename, so every run mints
# a NEW png+json pair and leaves the previous one orphaned; delete the old pair
# when you re-render it. figure-blindness rewrites only the `rendered`
# timestamp in its sidecar when the data has not changed, which shows up as
# diff noise worth reverting rather than committing.
# Muon vs AdamW result figure (3 panels), rendered from the committed logs in
# docs/ai/data/muon_*.jsonl and sweeps/muon_*.jsonl; writes a fixed-name PNG
# plus .json sidecar into figures/.
figure-muon:
	$(PIXI) run python scripts/figure_muon.py

# Modded-nanogpt adoption campaign figure (6 panels, light + dark) and the tables
# in docs/ai/modded_nanogpt_adoption_results_2026-10-30.md, rendered from the
# committed docs/ai/data/adoption_*.jsonl. To refresh after more ranking runs
# finish: `make figure-adoption-collect figure-adoption` (collect reads the item
# worktrees' sweeps/; the render never does).
figure-adoption:
	$(PIXI) run python scripts/figure_adoption.py

figure-adoption-collect:
	$(PIXI) run python scripts/figure_adoption.py --collect

# Three-seed confirmation of the combined adoption recipe (6 panels worth of
# runs: base vs combined x seeds 42/1/2, 600 steps): figure + seed table in the
# adoption results doc, from the committed docs/ai/data/adoption_seed_*.jsonl.
# collect copies finished logs from the main checkout (ADOPTION_SEEDS_SRC).
figure-adoption-seeds:
	$(PIXI) run python scripts/figure_adoption_seeds.py

figure-adoption-seeds-collect:
	$(PIXI) run python scripts/figure_adoption_seeds.py --collect

# Headline run (tokens to val 3.28; -x 5700 and -x 3800 Muon runs vs the AdamW
# 524k run): figure + table in the results doc, from committed logs and
# docs/ai/data/adoption_adamw_baseline_val_m20.json. Extracting that JSON from the
# AdamW run's ignored training log is a one-off: scripts/figure_adoption_headline.py --extract-baseline.
figure-adoption-headline:
	$(PIXI) run python scripts/figure_adoption_headline.py

figures: figure-precision figure-muon figure-adoption figure-adoption-seeds figure-adoption-headline figures-wte

# Vocabulary-tiling cost sweep (figure 3). NEEDS A GPU AND A QUIET BOX:
# the collector refuses to run if `make test`/pytest are live or the load
# average is above BENCH_TILES_MAX_LOAD, and it records the box conditions
# before and after so a contended run cannot be published by accident.
# Pin one healthy GPU by UUID first, e.g.
#   export CUDA_VISIBLE_DEVICES=GPU-<uuid>
BENCH_TILES_OUT ?= zero/bench/bench_vocab_tiles.json
BENCH_TILES_MAX_LOAD ?= 6.0

benchmark-vocab-tiles:
	$(PIXI) run -e cuda python scripts/benchmark_vocab_tiles.py --run \
		--output $(BENCH_TILES_OUT) --max-load $(BENCH_TILES_MAX_LOAD)
	$(PIXI) run python scripts/benchmark_vocab_tiles.py \
		--plot $(BENCH_TILES_OUT)
# Isolated timing for the ZeRO collectives themselves, as opposed to
# benchmark-zero (whole training steps) or tests/test_zero.mojo (correctness
# only). Sweeps fp32 buffer sizes and reports per-op min/median wall time and
# per-rank effective bandwidth, so the staged-copy cost is a measured number
# rather than a docstring claim. Pin GPUs by UUID, never by ordinal:
#   make benchmark-collectives BENCH_COLL_WORLD=2 \
#       BENCH_COLL_GPUS=GPU-<uuid0>,GPU-<uuid1>
BENCH_COLL_WORLD ?= 2
BENCH_COLL_BIN := build/bench_collectives
BENCH_COLL_GPUS ?=
BENCH_COLL_OUT ?= zero/bench/bench_collectives_world$(BENCH_COLL_WORLD).json

benchmark-collectives: | $(PIXI_STAMP)
	@mkdir -p build zero/bench
	$(PIXI) run mojo build -D WORLD_SIZE=$(BENCH_COLL_WORLD) $(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) -o $(BENCH_COLL_BIN) bench_collectives.mojo
	@set -eo pipefail; \
	export LLMM_BENCH_GIT_SHA="$$(git rev-parse HEAD 2>/dev/null || echo unknown)"; \
	export LLMM_BENCH_HOST="$$(hostname)"; \
	export LLMM_BENCH_GENERATED="$$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	export LLMM_BENCH_GPU_NAME="$$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"; \
	export LLMM_BENCH_DRIVER="$$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"; \
	export LLMM_BENCH_COTENANCY="$$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr -d ' ' | paste -sd';' -)"; \
	if [ -n "$(BENCH_COLL_GPUS)" ]; then \
		echo "==> CUDA_VISIBLE_DEVICES=$(BENCH_COLL_GPUS) $(BENCH_COLL_BIN)"; \
		CUDA_VISIBLE_DEVICES=$(BENCH_COLL_GPUS) $(BENCH_COLL_BIN) | tee $(BENCH_COLL_OUT).log; \
	else \
		echo "==> $(BENCH_COLL_BIN)  (no BENCH_COLL_GPUS set; using all visible GPUs)"; \
		$(BENCH_COLL_BIN) | tee $(BENCH_COLL_OUT).log; \
	fi
	@grep -o 'BENCH_JSON: .*' $(BENCH_COLL_OUT).log | sed 's/^BENCH_JSON: //' > $(BENCH_COLL_OUT).tmp || true; \
	if [ -s $(BENCH_COLL_OUT).tmp ]; then \
		mv $(BENCH_COLL_OUT).tmp $(BENCH_COLL_OUT); echo "==> wrote $(BENCH_COLL_OUT)"; \
	else \
		rm -f $(BENCH_COLL_OUT).tmp; \
		echo "error: the bench printed no BENCH_JSON line; $(BENCH_COLL_OUT) left untouched" >&2; exit 1; \
	fi

# Apple Silicon Metal GPU benchmark: llm.mojo vs PyTorch MPS vs MLX, fp32+bf16.
# 6 arms in one graph, mirroring how benchmark-gpu combines fp32+bf16 for NVIDIA.
# No llm.c dependency — llm.c has no Metal port; the baselines are PyTorch MPS and
# MLX (Apple's array framework — the osx-arm64 `mlx` dep pixi installs on `pixi
# run`, so no extra setup step). Hyperparams: BENCH_B, BENCH_T, BENCH_METAL_STEPS
# (default 10 due to ~6.5 s/step), BENCH_COOLDOWN_S (default 30 s, M4 Max thermal).
benchmark-metal: $(PROFILE_BIN) $(PROFILE_BIN_BF16) $(BENCH_SCRIPT)
	$(PIXI) run python $(BENCH_SCRIPT) --device metal $(BENCH_ARGS) \
		--metal-steps $(BENCH_METAL_STEPS) --cooldown-s $(BENCH_COOLDOWN_S)

# Auto mode: on Apple Silicon run the Metal benchmark; on NVIDIA run CPU + GPU.
ifeq ($(IS_APPLE_SILICON),1)
benchmark: $(PROFILE_BIN) $(PROFILE_BIN_BF16) $(BENCH_SCRIPT)
	@echo "Apple Silicon detected — running Metal benchmark (llm.c CUDA not available)."
	@echo "  llm.c has no Metal port; baseline is PyTorch MPS."
	@echo "  4 arms: llm.mojo fp32+bf16, PyTorch MPS fp32+bf16."
	$(PIXI) run python $(BENCH_SCRIPT) --device auto $(BENCH_ARGS) \
		--cpu-steps $(BENCH_CPU_STEPS) --metal-steps $(BENCH_METAL_STEPS) \
		--cooldown-s $(BENCH_COOLDOWN_S)
else
benchmark: $(PROFILE_BIN) $(PROFILE_BIN_BF16) build-llmc $(BENCH_SCRIPT)
	$(PIXI) run python $(BENCH_SCRIPT) --device auto $(BENCH_ARGS) \
		--cpu-steps $(BENCH_CPU_STEPS) --gpu-steps $(BENCH_GPU_STEPS)
endif

# One short, deterministic train step of llm.c's CUDA build — the target for
# profiling Karpathy's GPU kernels. Same B/T as our harness (shared PROFILE_B/T)
# for an apples-to-apples comparison; data paths are relative to the staged
# build/llmc cwd. Recursive `=` so PROFILE_B/T overrides flow through.
LLMC_GPU_ARGS = -e gpt2_124M_bf16.bin \
	-i dev/data/tinyshakespeare/tiny_shakespeare_train.bin \
	-j dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
	-b $(PROFILE_B) -t $(PROFILE_T) -x $(PROFILE_STEPS) -v 0 -s 0 -l 0

stage-llmc: $(BENCH_SCRIPT)
	$(PIXI) run python $(BENCH_SCRIPT) --stage-only --device gpu

# Profile Karpathy's CUDA kernels with ncu, through the SAME analysis table as
# our Mojo kernels (profile_gpt2.py categorizes both by kernel name). Compare
# against `make profile-ncu` (our kernels). NVIDIA-only — not available on Apple.
profile-llmc-ncu: build-llmc-gpu stage-llmc $(PROFILE_SCRIPT)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-llmc-ncu requires NVIDIA ncu — not available on Apple Silicon."; \
	else \
		$(PIXI) run -e cuda python $(PROFILE_SCRIPT) \
			--exe $(abspath $(LLMC_GPU_BIN)) \
			--exe-args "$(LLMC_GPU_ARGS)" \
			--cwd build/llmc \
			--output build/profile_llmc.ncu.csv; \
	fi

# nsys timeline of llm.c's CUDA training step. NVIDIA-only — not available on Apple.
profile-llmc-nsys: build-llmc-gpu stage-llmc
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-llmc-nsys requires NVIDIA nsys — not available on Apple Silicon."; \
	else \
		cd build/llmc && $(PIXI) run -e cuda nsys profile --force-overwrite true \
			--trace=cuda,nvtx,osrt -o $(abspath build/profile_llmc) \
			$(abspath $(LLMC_GPU_BIN)) $(LLMC_GPU_ARGS); \
		echo "nsys report: build/profile_llmc.nsys-rep"; \
	fi

# llm.c's *fp32* CUDA build (train_gpt2fp32cu). Unlike the bf16 build it has no
# -e / -x flags: it loads gpt2_124M.bin and runs a full epoch. We point the data
# at the small val bin and cap ncu to one step's worth of kernel launches with
# --launch-count, so the per-kernel table mirrors `make profile-ncu` (our fp32
# GPU kernels) without ncu replaying the whole epoch.
LLMC_FP32_GPU_ARGS = \
	-i dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
	-j dev/data/tinyshakespeare/tiny_shakespeare_val.bin \
	-b $(PROFILE_B) -t $(PROFILE_T) -v 100000 -s 100000
# One 12-layer fwd+bwd+update is a few hundred kernels; 400 covers it and the
# table aggregates by kernel name, so the exact cap is not sensitive.
LLMC_FP32_LAUNCH_COUNT := 400

profile-llmc-fp32-ncu: build-llmc-gpu stage-llmc $(PROFILE_SCRIPT)
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-llmc-fp32-ncu requires NVIDIA ncu — not available on Apple Silicon."; \
	else \
		$(PIXI) run -e cuda python $(PROFILE_SCRIPT) \
			--exe $(abspath $(LLMC_FP32_GPU_BIN)) \
			--exe-args "$(LLMC_FP32_GPU_ARGS)" \
			--launch-count $(LLMC_FP32_LAUNCH_COUNT) \
			--cwd build/llmc \
			--output build/profile_llmc_fp32.ncu.csv; \
	fi

# nsys timeline of llm.c's fp32 CUDA training step. NVIDIA-only — not available on Apple.
profile-llmc-fp32-nsys: build-llmc-gpu stage-llmc
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "SKIPPED: profile-llmc-fp32-nsys requires NVIDIA nsys — not available on Apple Silicon."; \
	else \
		cd build/llmc && $(PIXI) run -e cuda nsys profile --force-overwrite true \
			--trace=cuda,nvtx,osrt -o $(abspath build/profile_llmc_fp32) \
			$(abspath $(LLMC_FP32_GPU_BIN)) $(LLMC_FP32_GPU_ARGS); \
		echo "nsys report: build/profile_llmc_fp32.nsys-rep"; \
	fi

# Builds llmm.mojoc, the one custom-op package every Python caller of the
# kernels loads: the pytest bridge and the MAX scaffolds' llmm_attention /
# llmm_gelu. llmm_pkg.py owns it, at build/llmm_pkg/<source-fingerprint>/.
# The path changes only when a source changes, so with unchanged sources this
# is a no-op and chaining it before build, test-python and infer-max-* costs
# nothing on warm runs.
build-mojo: | $(PIXI_STAMP)
	@if [ -d llmm ]; then \
		$(PIXI) run python -m llmm_pkg; \
	else \
		echo "No llmm package found, skipping mojo build."; \
	fi

# C/CUDA passes (lint-c lint-cuda) dropped from the default flow: the only
# C/CUDA sources are the vendored llm.c submodule (third_party/), built solely
# for profiling and benchmark comparison — we don't lint/format it. Run
# `make lint-c` / `make lint-cuda` directly if first-party C/CUDA is ever added.
lint: lint-python lint-mojo lint-latex typecheck

# ruff is pinned: unpinned uvx pulls the newest release, whose default
# rule/format changes can dirty the whole tree mid-merge (0.16.0 did).
RUFF := uvx ruff@0.15.2

lint-python:
	@$(RUFF) check $(PYTHON_PATHS)
	@$(RUFF) format --check $(PYTHON_PATHS)

lint-mojo: | $(PIXI_STAMP)
	@fail=0; \
	tmpdir=$$(mktemp -d); \
	trap "rm -rf $$tmpdir" EXIT; \
	i=0; \
	while IFS= read -r -d '' f; do \
		i=$$((i+1)); \
		tmp="$$tmpdir/file_$$i.mojo"; \
		cp "$$f" "$$tmp"; \
		$(PIXI) run mojo format -q "$$tmp"; \
		if ! diff -q "$$f" "$$tmp" >/dev/null; then \
			echo "needs formatting: $$f"; \
			fail=1; \
		fi; \
	done < <(find $(MOJO_PATHS) -name '*.mojo' -print0); \
	if [ $$i -eq 0 ]; then \
		echo "No .mojo files found, skipping mojo lint."; \
	else \
		exit $$fail; \
	fi

lint-c:
	@files=$$(find llmm tests docs -name '*.c' -o -name '*.h' 2>/dev/null); \
	if [ -n "$$files" ]; then \
		clang-format --dry-run --Werror $$files; \
		clang-tidy $$files --; \
	else \
		echo "No .c/.h files found, skipping c lint."; \
	fi

lint-cuda:
	@files=$$(find llmm tests docs -name '*.cu' -o -name '*.cuh' 2>/dev/null); \
	if [ -n "$$files" ]; then \
		clang-format --dry-run --Werror $$files; \
		clang-tidy $$files -- -x cuda; \
	else \
		echo "No .cu/.cuh files found, skipping cuda lint."; \
	fi

# latexindent insists on writing logs to cwd, so both latex targets run it
# against a scratch copy and diff/copy back (same trick as lint-mojo).
lint-latex:
	@if ! command -v latexindent >/dev/null 2>&1; then \
		echo "latexindent not installed, skipping latex lint."; \
	elif [ -n "$(LATEX_SOURCES)" ]; then \
		fail=0; \
		tmpdir=$$(mktemp -d); \
		trap "rm -rf $$tmpdir" EXIT; \
		for f in $(LATEX_SOURCES); do \
			latexindent -s -l docs/latexindent.yaml -g "$$tmpdir/indent.log" \
				-o "$$tmpdir/out.tex" "$$f"; \
			if ! diff -q "$$f" "$$tmpdir/out.tex" >/dev/null; then \
				echo "needs formatting: $$f"; \
				fail=1; \
			fi; \
		done; \
		exit $$fail; \
	else \
		echo "No .tex files found, skipping latex lint."; \
	fi

# format-c / format-cuda dropped from the default flow (see the `lint:` note).
format: format-python format-mojo format-latex

format-python:
	@$(RUFF) check --fix $(PYTHON_PATHS)
	@$(RUFF) format $(PYTHON_PATHS)

format-mojo:
	@if find $(MOJO_PATHS) -name '*.mojo' -print -quit 2>/dev/null | grep -q .; then \
		find $(MOJO_PATHS) -name '*.mojo' -print0 | xargs -0 $(PIXI) run mojo format; \
	else \
		echo "No .mojo files found, skipping mojo format."; \
	fi

format-c:
	@files=$$(find llmm tests docs -name '*.c' -o -name '*.h' 2>/dev/null); \
	if [ -n "$$files" ]; then \
		clang-format -i $$files; \
	else \
		echo "No .c/.h files found, skipping c format."; \
	fi

format-cuda:
	@files=$$(find llmm tests docs -name '*.cu' -o -name '*.cuh' 2>/dev/null); \
	if [ -n "$$files" ]; then \
		clang-format -i $$files; \
	else \
		echo "No .cu/.cuh files found, skipping cuda format."; \
	fi

format-latex:
	@if ! command -v latexindent >/dev/null 2>&1; then \
		echo "latexindent not installed, skipping latex format."; \
	elif [ -n "$(LATEX_SOURCES)" ]; then \
		tmpdir=$$(mktemp -d); \
		trap "rm -rf $$tmpdir" EXIT; \
		for f in $(LATEX_SOURCES); do \
			latexindent -s -l docs/latexindent.yaml -g "$$tmpdir/indent.log" \
				-o "$$tmpdir/out.tex" "$$f"; \
			if ! diff -q "$$f" "$$tmpdir/out.tex" >/dev/null; then \
				cp "$$tmpdir/out.tex" "$$f"; \
				echo "formatted: $$f"; \
			fi; \
		done; \
	else \
		echo "No .tex files found, skipping latex format."; \
	fi

typecheck: | $(PIXI_STAMP)
	@$(PIXI) run pyrefly check $(PYTHON_PATHS)

test:
	@if [ "$(HAS_NVIDIA_GPU)" = 1 ]; then \
		echo "GPU detected. Running GPU tests..."; \
		$(MAKE) test-mojo test-python-cuda; \
	elif [ "$(IS_APPLE_SILICON)" = 1 ]; then \
		echo "Apple Silicon detected. Running Mojo tests (NVIDIA-only tests print SKIP) and CPU Python tests. For the Python tests on the Metal GPU run: make test-metal"; \
		$(MAKE) test-mojo test-python; \
	else \
		echo "GPU not detected (or unresponsive). Running CPU tests..."; \
		$(MAKE) test-mojo test-python; \
	fi

test-cpu: test-mojo test-python

test-cuda: test-mojo test-python-cuda

# Per-file cap: test_zero.mojo's multi-GPU collective tests legitimately need
# ~30 min on the 8-GPU box (13/13 passed at 1773s but multi-context teardown
# overran an 1800s cap), so 600s and 1800s were both false failures there.
# Override per invocation with TEST_FILE_TIMEOUT=<seconds>.
TEST_FILE_TIMEOUT ?= 2700

# Which GPUs the multi-rank tests may use. Empty (the default) means "all of
# them", which is right on healthy hardware.
#
# Set it when a box has a card that answers a light probe but wedges under
# real multi-rank load. `tests/test_zero.mojo` maps rank -> device ordinal
# directly, and CUDA renumbers ordinals into whatever CUDA_VISIBLE_DEVICES
# lists, so naming the healthy cards here keeps the collectives tests off the
# bad one. Prefer UUIDs to ordinals: CUDA silently renumbers around a faulted
# GPU, so an ordinal does not name a fixed piece of hardware.
#
# Measured on workstation-max, where GPU 1's GSP firmware crashes under
# multi-rank load (the same card the training launchers exclude by UUID):
# test_zero.mojo runs in 3s across three healthy cards, and times out at the
# 2700s cap when the faulty one is in the set. The failure is a hang, not an
# error, so without this it costs a full 45-minute gate to discover.
#
#   make test TEST_CUDA_VISIBLE_DEVICES=GPU-08f7...,GPU-0fbc...,GPU-8ceb...
TEST_CUDA_VISIBLE_DEVICES ?=
ifneq ($(TEST_CUDA_VISIBLE_DEVICES),)
export CUDA_VISIBLE_DEVICES = $(TEST_CUDA_VISIBLE_DEVICES)
endif

# Build each test to a binary, then run it -- NOT `mojo run`.
#
# `mojo run` on tests/test_zero.mojo does not finish: it opens its three GPU
# contexts and then sits at roughly one spinning core with the GPUs at 0%,
# until the per-file cap kills it at 2700s. The same file built AOT and
# executed passes 14/14 in about 3 seconds. Every other test file was 1-9s
# either way, so this was invisible until a file that hits it appeared.
#
# The binary is executed under `$(PIXI) run` rather than bare: tests that use
# Python interop need the pixi environment at RUNTIME, not just at build time
# -- test_checkpointing.mojo calls Python.import_module("data.utils") and dies
# with "No module named 'numpy'" when run outside it.
#
# `pixi run` alone is still not enough. `mojo run` puts the environment's lib
# directory on the dynamic loader's path; a bare AOT binary does not inherit
# that, so a test that pulls numpy in through Python interop dies at
# `libmkl_intel_lp64.so.3: cannot open shared object file` -- which is how
# test_tokenizer.mojo failed on the first cut of this target, having passed
# under `mojo run` for its whole life. Hence the explicit CONDA_PREFIX/lib
# prepend, taken from pixi's own activation rather than hardcoded.
#
# A compile failure and an assertion failure both fail the suite, but they are
# reported differently: a file that never built is a different problem from a
# file whose test failed, and the old target could not tell you which you had.
# scripts/test_log.py reports each file as one event in the trainer's LLMM_LOG
# format (llm under an LLM harness, pretty otherwise, or json/plain) and counts
# NVIDIA-gated early returns as skipped; a failing file prints its full output.
# LLMM_LOG_LEVEL=verbose lists every test case; LLMM_LOG=plain passes the raw
# TestSuite output through.
# Extra comptime defines for every test build, e.g.
# `make test-mojo TEST_DEFINES="-D LLMM_UNTIED_HEAD=1"` builds the whole suite
# against the untied-LM-head trainer. Defaults to MOJO_DEFINES, so either spelling works
# (TEST_DEFINES wins when both are set); empty by default (command line unchanged).
TEST_DEFINES ?= $(MOJO_DEFINES)

# TEST_MOJO_FILES narrows the run to a subset (`make smoke` does).
TEST_MOJO_FILES ?= $(wildcard tests/test_*.mojo)

test-mojo: | $(PIXI_STAMP)
	@if [ -n "$(strip $(TEST_MOJO_FILES))" ]; then \
		fail=0; \
		bindir=$$(mktemp -d -t llmm-test-bins-XXXXXX); \
		trap 'rm -rf "$$bindir"' EXIT INT TERM; \
		export TEST_TALLY="$$bindir/tally" TEST_RUN_START=$$(date +%s); \
		for f in $(TEST_MOJO_FILES); do \
			export TEST_START=$$(date +%s); \
			bin="$$bindir/$$(basename "$$f" .mojo)"; \
			if ! $(PIXI) run python scripts/test_log.py --build "$$f" -- \
				timeout $(TEST_FILE_TIMEOUT) mojo build \
				$(MOJO_INCLUDES) $(MOJO_LINK_FLAGS) $(TEST_DEFINES) -o "$$bin" "$$f"; then \
				fail=1; \
				continue; \
			fi; \
			if ! $(PIXI) run python scripts/test_log.py "$$f" -- \
				timeout $(TEST_FILE_TIMEOUT) bash -c \
				'export LD_LIBRARY_PATH="$$CONDA_PREFIX/lib:$$LD_LIBRARY_PATH"; exec "$$0"' \
				"$$bin"; then \
				fail=1; \
			fi; \
		done; \
		$(PIXI) run python scripts/test_log.py --summary "$$TEST_TALLY"; \
		exit $$fail; \
	else \
		echo "No mojo tests found, skipping."; \
	fi

# Runs under pytest-xdist (-n auto; the choice and its measurements are in
# tests/conftest.py). Compiled models persist in tests/.mef_cache (see
# tests/_max_bridge.py): warm runs take seconds, and only a kernel-source
# change pays compiles again.
# CPU custom-op execute SIGSEGVs while another MAX process (a trainer) runs on
# the box — upstream bug, see docs/ai/max_cpu_custom_op_crash_2026-07-24.md.
# Warn up front; retry failures twice to absorb one-off flakes on a quiet box.
#
# Collection errors must NEVER be masked. On a cold env parallel workers race
# to compile max/_kv_cache_ops/__mojocache__ and xdist dies at collection
# ("Different tests were collected between gwN and gwM"). A --last-failed retry
# would then re-run only pytest's tiny last-failed set and exit 0 -- ~400 tests
# never ran and the gate was green. So: (1) warm
# the MAX kernel cache serially first; (2) only plain test FAILURES (pytest
# exit 1, no "error" in the summary) are retried; (3) the retry must re-pass at
# least as many tests as are still failing (--last-failed shrinks the set as
# tests pass, so each failed retry lowers the bar to its own failure count),
# and the verdict reports the first run's collected count. Logs: build/test-python/{run1,retry}.log.
test-python: build-mojo
	@if pgrep -f 'build/train_gpt[2]' >/dev/null 2>&1; then \
		echo "WARNING: a train_gpt2 process is running — CPU custom-op tests"; \
		echo "  will segfault until it exits (docs/ai/max_cpu_custom_op_crash_2026-07-24.md)"; \
	fi; \
	$(PIXI) run python -c "import max._kv_cache_ops" || { echo "test-python FAIL: cannot warm MAX kernel cache"; exit 1; }; \
	tmp=build/test-python; mkdir -p $$tmp; \
	{ $(PIXI) run pytest tests/ -v -n auto; echo $$? > $$tmp/rc; } 2>&1 | tee $$tmp/run1.log; \
	rc=$$(cat $$tmp/rc); \
	collected=$$(sed -n 's/.*workers\{0,1\} \[\([0-9]*\) items\{0,1\}\].*/\1/p; s/^collected \([0-9]*\) items.*/\1/p' $$tmp/run1.log | head -1); \
	summary=$$(grep -E '^=+ .*(passed|failed|error).* in [0-9.]+s' $$tmp/run1.log | tail -1); \
	if [ -z "$$collected" ] || [ "$$collected" -eq 0 ]; then \
		echo "test-python FAIL: no tests collected (pytest exit $$rc)"; exit 1; \
	fi; \
	if [ "$$rc" -eq 0 ]; then \
		echo "test-python OK: collected=$$collected :: $$summary"; exit 0; \
	fi; \
	if [ "$$rc" -ne 1 ] || echo "$$summary" | grep -qE '[0-9]+ errors?'; then \
		echo "test-python FAIL: pytest exit $$rc with collection/session errors (collected=$$collected :: $$summary); not retrying"; exit 1; \
	fi; \
	nfail=$$(echo "$$summary" | sed -n 's/.*\b\([0-9]\+\) failed.*/\1/p'); \
	[ -n "$$nfail" ] || { echo "test-python FAIL: exit $$rc but no failure count parsed"; exit 1; }; \
	for i in 1 2; do \
		echo "== test-python retry $$i: re-running the $$nfail failed test(s) of $$collected collected =="; \
		$(PIXI) run pytest tests/ -v -n auto --last-failed --last-failed-no-failures none > $$tmp/retry.log 2>&1; rrc=$$?; \
		tail -3 $$tmp/retry.log; \
		rsum=$$(grep -E '^=+ .*in [0-9.]+s' $$tmp/retry.log | tail -1); \
		rpass=$$(echo "$$rsum" | sed -n 's/.*\b\([0-9]\+\) passed.*/\1/p'); \
		if [ "$$rrc" -eq 0 ] && [ "$${rpass:-0}" -ge "$$nfail" ]; then \
			echo "test-python OK after retry: collected=$$collected, $$nfail flaky failure(s) re-passed (retry: $$rsum)"; exit 0; \
		fi; \
		if { [ "$$rrc" -ne 0 ] && [ "$$rrc" -ne 1 ]; } || echo "$$rsum" | grep -qE '[0-9]+ errors?'; then \
			echo "test-python FAIL: retry $$i exit $$rrc with collection/session errors (retry: $$rsum)"; exit 1; \
		fi; \
		if [ "$$rrc" -eq 1 ]; then \
			rfail=$$(echo "$$rsum" | sed -n 's/.*\b\([0-9]\+\) failed.*/\1/p'); \
			[ -n "$$rfail" ] || { echo "test-python FAIL: retry $$i exit 1 but no failure count parsed"; exit 1; }; \
			nfail=$$rfail; \
		fi; \
	done; \
	echo "test-python FAIL: failures persist after retries (collected=$$collected :: $$summary)"; exit 1

test-python-cuda: build-mojo
	MAX_USE_ACCELERATOR=1 $(PIXI) run -e cuda pytest tests/ -v

# Apple Silicon: the pytest suite on the Metal GPU (default pixi env; there is
# no cuda env on macOS). `make test` only runs it on the CPU.
test-python-metal: build-mojo
	MAX_USE_ACCELERATOR=1 $(PIXI) run pytest tests/ -v

test-metal: test-mojo test-python-metal

# ---------------------------------------------------------------------------
# Fast pre-merge smoke subset — for iteration, NOT a merge gate.
# Rationale, coverage limits, and measured numbers:
#   docs/ai/pre_merge_smoke_subset.md
#
# Targets the LM-head / encoder / ZeRO paths in ~1 min warm, versus ~13 min
# for the full gate (the full `make test` is dominated by test-python-cuda at
# 617s / 248 tests). Measured on workstation-max, warm caches:
#   lint 19s + build-mojo (no-op warm) + mojo ZeRO suites ~11s
#   + pytest subset 8s (126 tests)  =>  ~40s
#
# `build-mojo` is a REAL prerequisite, not a convenience: the pytest bridge
# consumes kernels from tests/.mef_cache keyed by a source fingerprint, so
# skipping it would silently test STALE kernels and hand you a false pass on
# a change you just made to llmm/.
#
# MERGE STILL REQUIRES the full `make format lint check test`. Passing smoke
# is necessary, never sufficient.
# ---------------------------------------------------------------------------
# The full merge gate, serialized box-wide by an flock so only one suite runs
# on the machine at a time. This is a speed measure, not bureaucracy: MAX
# compiles are already multi-threaded, so concurrent suites oversubscribe the
# cores rather than pipeline -- four teams each run ~4x slower, and every
# duration measured on a loaded box is meaningless. Pass/fail survives a loaded
# box; timings do not.
#
# `scripts/llm-mojo-gate.sh status` shows who holds the lock. Note that child
# processes INHERIT the flock file descriptor, so an orphaned `make test` keeps
# holding the lock after the runner that started it has died -- `status` scans
# /proc/*/fd for the processes really holding it instead of trusting the
# recorded PID. Reclaim from an orphan gracefully (kill -INT, wait, -TERM);
# never SIGKILL a multi-rank run, it hangs GPU firmware.
#
# Zero-install equivalent, identical locking without the holder reporting:
#     flock /tmp/llm-mojo-gate.lock make test
#
# Do NOT lock short targeted runs (`make smoke`, one test file, a GEMM sweep).
# A lock that is inconvenient is a lock nobody takes.
GATE_LOCK_RUNNER := scripts/llm-mojo-gate.sh

gate:
	$(GATE_LOCK_RUNNER) run $(MAKE) format lint check test

SMOKE_PYTEST := tests/test_encoder_equivalence.py \
                tests/test_matmul_equivalence.py \
                tests/test_fused_classifier_equivalence.py \
                tests/test_softmax_equivalence.py \
                tests/test_crossentropy_equivalence.py \
                tests/test_global_norm_equivalence.py \
                tests/test_adamw_equivalence.py
SMOKE_MOJO := tests/test_zero_equivalence.mojo tests/test_zero.mojo

smoke: lint build-mojo
	@fail=0; \
	echo "==> smoke mojo: $(SMOKE_MOJO)"; \
	$(MAKE) --no-print-directory test-mojo TEST_MOJO_FILES="$(SMOKE_MOJO)" || fail=1; \
	echo "==> smoke pytest: $(words $(SMOKE_PYTEST)) files (cuda env)"; \
	MAX_USE_ACCELERATOR=1 $(PIXI) run -e cuda pytest $(SMOKE_PYTEST) -q || fail=1; \
	echo ""; \
	echo "-- smoke coverage caveats ------------------------------------------"; \
	if [ -n "$$CUDA_VISIBLE_DEVICES" ]; then \
		ngpu=$$(printf '%s' "$$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .); \
	else \
		ngpu=$$(nvidia-smi --list-gpus 2>/dev/null | wc -l); \
	fi; \
	if [ "$$ngpu" -lt 2 ]; then \
		echo "  !! $$ngpu GPU visible: test_multi_gpu_collectives DID NOT RUN."; \
		echo "     Real GPU allreduce/reducescatter/allgather are UNTESTED."; \
	else \
		echo "  ok $$ngpu GPUs visible: GPU collectives exercised (world size 2)."; \
	fi; \
	echo "  !! No test drives the LM-head matmul at vocab scale (max OC here"; \
	echo "     is 3072; the LM head runs at ~50304). Vocab tiling is NOT"; \
	echo "     covered by this subset — add a case if you changed it."; \
	echo "  !! Encoder cases top out at B=4,T=64,V=256,C=128 — small."; \
	echo "--------------------------------------------------------------------"; \
	exit $$fail

test-fixtures:
	$(PIXI) run python -m tests.reference dump

# PyTorch reference for the -D LLMM_ROTARY=1 build (GPT2_ROTARY=1): writes
# gpt2_124M_rotary_debug_state.bin (same weights, rotary q/k, zero wpe grad;
# the flag-off model/debug-state files are not touched) and prints the 10-step
# loss list for test_gpt2.mojo's `expected_losses_rotary`. Then gate with
#   make verify-gpu MOJO_DEFINES="-D LLMM_ROTARY=1"
rotary-reference:
	GPT2_ROTARY=1 $(PIXI) run python train_gpt2.py --device cpu --num_iterations 0
	GPT2_ROTARY=1 $(PIXI) run python scripts/gen_expected_losses.py

# Run verification of activations, losses, and gradients against gpt2_124M_debug_state.bin.
# We run them as separate processes because initializing both CPU and GPU standard
# DeviceContexts in the same process leads to a MAX multi-context conflict/crash.
verify: verify-cpu verify-gpu

# Untied-LM-head references (docs/ai/untied_lm_head_design_2026-10-30.md):
# test_gpt2.mojo built with -D LLMM_UNTIED_HEAD=1 checks 17 tensors against
# gpt2_124M_untied.bin + gpt2_124M_untied_debug_state.bin, written by
# `GPT2_UNTIED=1 pixi run python train_gpt2.py` (run it in a scratch dir and
# copy the gpt2_124M_untied*.bin files here). Until slice S2 the head is idle
# (the LM head still reads and accumulates into wte), so this gate FAILS by
# design on dwte (= ref dwte + ref dlm_head) and dlm_head (all zero); the other
# 15 tensors and the logits/loss pass. The 10-step loss check alone cannot
# tell tied from untied training (the two reference tables differ by < 0.006,
# under LOSS_STEP_TOL=0.01): only the 17-tensor gradient check discriminates.
# Extra defines for the untied verify builds, e.g.
# `make verify-untied-cpu UNTIED_VERIFY_DEFINES="-D LLMM_LM_HEAD_VOCAB_TILES=1"`.
UNTIED_VERIFY_DEFINES ?=
verify-untied-cpu: | $(PIXI_STAMP)
	$(PIXI) run mojo -D LLMM_UNTIED_HEAD=1 $(UNTIED_VERIFY_DEFINES) test_gpt2.mojo cpu

verify-untied-gpu: | $(PIXI_STAMP)
	$(PIXI) run -e cuda mojo -D LLMM_NO_TF32=1 -D LLMM_UNTIED_HEAD=1 test_gpt2.mojo gpu

# Slice S0 gate: -D LLMM_UNTIED_HEAD=1 with the head idle must reproduce the
# tied build's 3-step CPU run (see scripts/check_untied_idle.py).
check-untied-idle: | $(PIXI_STAMP)
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_tiedchk
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_untiedchk MOJO_DEFINES="-D LLMM_UNTIED_HEAD=1"
	$(PIXI) run python scripts/check_untied_idle.py build/train_gpt2_tiedchk build/train_gpt2_untiedchk

# Slice S2 gate: the untied head trains (differs from wte, nonzero m/v) and
# stays equal to wte with m/v == 0 while idle, from a .bin with weight decay.
check-untied-head: | $(PIXI_STAMP)
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_tiedchk
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_untiedchk MOJO_DEFINES="-D LLMM_UNTIED_HEAD=1"
	$(PIXI) run python scripts/check_untied_head.py build/train_gpt2_tiedchk build/train_gpt2_untiedchk

# Slice S4 gate: -untie_at transition, tied-phase files (head := wte), exact
# resume across the untie point, refusals. S2_UNTIED_BIN = an untied-build
# binary from before S4 (the -untie_at 0 run must equal it bit for bit);
# default `-` compares with this build's own no-flag run.
S2_UNTIED_BIN ?= -
check-untie-at: | $(PIXI_STAMP)
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_tiedchk
	$(MAKE) build-train TRAIN_BIN=build/train_gpt2_untiedchk MOJO_DEFINES="-D LLMM_UNTIED_HEAD=1"
	$(PIXI) run python scripts/check_untie_at.py build/train_gpt2_untiedchk build/train_gpt2_tiedchk $(S2_UNTIED_BIN)

verify-cpu: | $(PIXI_STAMP)
	$(PIXI) run mojo $(MOJO_DEFINES) test_gpt2.mojo cpu

# fp32 GEMMs default to TF32 tensor cores (llmm/vendor.mojo's USE_TF32), which
# is the right choice for training but wrong for a strict-IEEE reference
# check — TF32's 10-bit mantissa drifts the per-step loss up to ~0.01 over
# the 10-step overfit run. llm.c hits the same issue and resolves it the same
# way: its fp32 correctness test (test_gpt2_fp32.cu) explicitly forces
# `enable_tf32 = 0` ("disable TF32 for testing!!!") even though its training
# binary auto-enables TF32 on cc>=8.0. Mirror that here with
# -D LLMM_NO_TF32=1 so this gate keeps checking true IEEE fp32 math at the
# tight LOSS_STEP_TOL=0.01; see verify-gpu-tf32 below for the TF32 path.
verify-gpu: | $(PIXI_STAMP)
	$(PIXI) run -e cuda mojo -D LLMM_NO_TF32=1 $(MOJO_DEFINES) test_gpt2.mojo gpu

# W7: QK-norm at attn_scale 0.5. At head_dim 64 the 0.12 arm has q_mul =
# 0.12*sqrt(64) = 0.96, so a backward that ignores q_mul is only 4% off and
# passes; at 0.5 (q_mul = 4) the same mutant fails 13/16 gradient tensors. Only
# the step-0 loss, the 16 gradient tensors and the first 7 trajectory steps are
# gated (LLMM_TRAJECTORY_STEPS=7): past that the GPU trainer and torch part ways
# for a reason that is not the QK-norm math (logit range attn_scale*head_dim =
# 32, see docs/ai/qk_norm_attn_scale_2026-10-30.md). Fixture, from a scratch dir
# (train_gpt2.py also writes gpt2_124M*.bin there):
#   GPT2_QK_NORM=1 GPT2_ATTN_SCALE=0.5 pixi run python <repo>/train_gpt2.py \
#     --device cpu --num_iterations 0 --input_bin <repo>/data/.tinyshakespeare/tiny_shakespeare_val.bin
#   mv gpt2_124M_qknorm_debug_state.bin <repo>/gpt2_124M_qknorm_s05_debug_state.bin
# and the QK_NORM_S05_LOSSES list is `GPT2_QK_NORM=1 GPT2_ATTN_SCALE=0.5 pixi run
# python scripts/gen_expected_losses.py --state-file <that file>` (comma-joined).
QK_NORM_S05_LOSSES ?= 6.638791561126709,4.982061386108398,4.194921493530273,3.5213422775268555,2.9567794799804688,2.6112208366394043,2.181741237640381,1.7680350542068481,1.4165663719177246,1.0805416107177734
verify-gpu-qknorm-scale: | $(PIXI_STAMP)
	LLMM_DEBUG_STATE=gpt2_124M_qknorm_s05_debug_state.bin LLMM_ATTN_SCALE=0.5 \
	LLMM_EXPECTED_LOSSES=$(QK_NORM_S05_LOSSES) LLMM_TRAJECTORY_STEPS=7 \
	$(PIXI) run -e cuda mojo -D LLMM_NO_TF32=1 -D LLMM_QK_NORM=1 $(MOJO_DEFINES) test_gpt2.mojo gpu

# From-scratch init equivalence (the pretrained-weights gates above never run
# the init code). ZERO_INIT_PROJ selects the residual-projection init on BOTH
# sides: the reference's GPT2_ZERO_INIT_PROJ env and the Mojo build constant
# -D LLMM_ZERO_INIT_PROJ. The reference checkpoint is written into build/ref_init
# (NOT the repo root, whose gpt2_*.bin may be shared symlinks). The reference's
# init generator is seeded 43 (train_gpt2.py GPT.__init__), the trainer's default
# LLMM_INIT_SEED is 42 (llm.c's), so the gate pins 43 on the Mojo side.
ZERO_INIT_PROJ ?= 0
verify-init: | $(PIXI_STAMP)
	@mkdir -p build/ref_init
	cd build/ref_init && GPT2_ZERO_INIT_PROJ=$(ZERO_INIT_PROJ) $(PIXI) run python ../../train_gpt2.py \
		--model d12 --device cpu --num_iterations 0 --input_bin ../../data/.tinyshakespeare/tiny_shakespeare_val.bin > ref.log 2>&1
	$(PIXI) run mojo -D LLMM_ZERO_INIT_PROJ=$(ZERO_INIT_PROJ) -D LLMM_INIT_SEED=43 $(MOJO_DEFINES) test_init_gpt2.mojo build/ref_init/gpt2_d12.bin

# Gates the default (TF32-on) fp32 training path against the same reference.
# The gradient checks run at full strength (TF32 passes them with 30-100x
# margin); only the per-step loss-trajectory tolerance is TF32-calibrated —
# test_gpt2.mojo detects USE_TF32 at comptime and uses LOSS_STEP_TOL=0.02
# (~2x the measured max TF32 drift of 0.0102, no growth trend — see the
# 2026-07-10 entry in docs/ai/ai_assisted_optimizations_and_benchmarks.md).
# A real regression (large deviation or growing trend, e.g. dead gradients
# deviate by O(0.1+) within a few steps) still fails. Not part of
# `make verify`/`make check`, which keep gating on strict IEEE fp32.
verify-gpu-tf32:
	$(PIXI) run -e cuda mojo test_gpt2.mojo gpu

docs:
	latexmk -pdf -quiet -cd docs/backprop.tex

docs-clean:
	latexmk -c -quiet -cd docs/backprop.tex

clean:
	rm -rf .ruff_cache .pyrefly_cache tests/fixtures tests/.mef_cache
	rm -f $(TRAIN_BIN)
	rm -f $(PROFILE_BIN) $(PROFILE_TRACE_BIN) $(PROFILE_BIN).ncu.csv \
		$(PROFILE_BIN).*.perfetto-trace.json \
		$(PROFILE_BIN).*.nsys-rep $(PROFILE_BIN).*.sqlite \
		build/profile_llmc.ncu.csv build/profile_llmc.nsys-rep build/profile_llmc.sqlite
	rm -rf build/llmc
	@# figures/ holds dated, hardware-stamped benchmark PNGs — kept on purpose.

# Apple-Silicon probe pack: builds and runs tests/mac/*.mojo and prints one
# pasteable result block. Run on the Mac; see scripts/mac_probes.sh for knobs.
mac-probes: | $(PIXI_STAMP)
	@PIXI="$(PIXI)" ./scripts/mac_probes.sh
