from std.math import sqrt, ceildiv, isnan, isfinite, nan, exp, log
from std.os import getenv, listdir, makedirs
from std.os.path import isdir, getsize
from std.sys import (
    argv,
    has_accelerator,
    simd_width_of,
)
from std.sys import CompilationTarget
from llmm.vendor import (
    has_apple_gpu_accelerator,
    CPU_CTX_TARGET,
    GPU_CTX_TARGET,
)
from std.sys.info import size_of
from std.time import global_perf_counter_ns
from std.ffi import external_call
from max.algorithm import sync_parallelize
from max.gpu.host.info import is_cpu, is_gpu
from std.sys import get_defined_int, get_defined_string, is_defined
from max.gpu.host import (
    DeviceContext,
    HostBuffer,
    DeviceBuffer,
    DeviceAttribute,
)
from std.memory import unsafe_memcpy

from llmm.io import read_and_copy
from llmm.lowp import (
    FP8_SPEC,
    FP8_STATIC_SCALES,
    fp8_static_scale,
)
from llmm.amax import AmaxState
from llmm.dataloader import DataLoader, resolve_data_files
from llmm.safetensors import (
    SafetensorsFile,
    read_hf_gpt2_config,
    read_hf_arch,
    HfArch,
    HF_MODEL_TYPE_STOCK,
    HF_MODEL_TYPE_LLM_MOJO,
)
from llmm.checkpointing import (
    CheckpointConfig,
    TrainingState,
    ARCH_FLAG_ROTARY,
    ARCH_FLAG_UNTIED,
    ARCH_FLAG_QK_NORM,
    MODEL_FLAGS_SLOT,
    peek_model_header,
    write_model_checkpoint,
    read_model_checkpoint,
    write_state_checkpoint,
    read_state_checkpoint,
    read_state_header,
    CHECKPOINT_HEADER_SIZE,
    make_training_state,
    restore_dataloader_state,
)
from llmm.encoder import (
    encoder_fwd,
    encoder_bwd,
    build_wte_buckets,
    build_token_bitmap,
    build_row_runs,
    bitmap_words,
    ENC_MERGE_GAP_ROWS,
    ENC_ROW_CHUNK_ROWS,
    WTE_BUCKET_IDX_SIZE,
)
from llmm.layernorm import (
    layernorm_fwd,
    layernorm_bwd,
    layernorm_fused_residual_fwd,
    layernorm_fused_residual_bwd,
    residual_grad_broadcast,
)
from llmm.attention import (
    attention_fwd,
    attention_bwd,
    KVCache,
    KVCachePtr,
    hal_flash_skips_att_probs,
)
from llmm.rotary import rotary_table_host
from llmm.qk_clip import (
    qk_clip_apply,
    qk_clip_bias_range,
    qk_clip_matrix,
    qk_head_max_fold,
)
from llmm.gelu import MLP_RELU2
from llmm.matmul import (
    fp8_mutex_preseed,
    matmul_fwd,
    matmul_bwd,
    matmul_lm_head_fwd_tile,
    matmul_lm_head_bwd_tile,
    matmul_fwd_lowp,
    matmul_bwd_lowp,
    matmul_fwd_fp4,
    matmul_bwd_fp4,
)
from llmm.global_norm import (
    global_norm_squared_cpu,
    global_norm_squared_gpu,
    global_norm_aggregate_gpu,
)
from llmm.adamw import adamw_update, AdamWConfig
from llmm.rng_device import SR_MASTER_ENABLED, SR_MAX_PARAMETERS
from llmm.muon import muon_update, muon_momentum_at, MuonConfig, MuonGroup
from llmm.fused_classifier import (
    fused_classifier,
    chunked_ce_pass1,
    chunked_ce_loss,
    chunked_ce_pass2,
)
from llmm.scheduler import LearningRateScheduler
from llmm.sampler import random_f32, sample_softmax
from llmm.rand import MT19937, normal_
from llmm.mfu import estimate_mfu
from llmm.tokenizer import Tokenizer, safe_print
from llmm.term import pad_left, plain_output
from llmm.log import Field, Log, num, text, NORMAL, QUIET, VERBOSE
from llmm.memory import (
    ImmutMemPtr,
    MutMemPtr,
    MutKernelPtr,
    as_immut_kernel_from_mut,
    as_mut_kernel,
    rebind_mut_mem,
    heap_alloc,
    stall_cpu_queue,
)
from llmm.zero import ZeroContext, CpuCoordinator
from llmm.vendor import HAS_METAL


# ===----------------------------------------------------------------------=== #
# Constants and Comptime Variables
# ===----------------------------------------------------------------------=== #


comptime WORLD_SIZE_DEF = get_defined_int["WORLD_SIZE", 1]()

# -D LLMM_LM_HEAD_VOCAB_TILES=<K>: split the tied-`wte` LM head into K vocab
# tiles instead of running it as one GEMM over the whole padded vocabulary.
#
# `wte` is [V_p, C] — 50304*768 = 147 MiB in fp32 at GPT-2 124M — and it is the
# single largest tensor in the model. An untiled LM head touches all of it at
# once, which sets the floor on the ZeRO-2/3 gradient bucket pool (it has to hold
# a whole wte gradient) and on the ZeRO-3 embedding gather window. Tiling the
# vocabulary lets backward reduce-scatter one tile's rows and recycle the pool,
# and lets ZeRO-3 gather one tile's rows at a time.
#
# K=1 is the untiled path (single GEMM, no staging, no extra
# collectives) and is the escape hatch if tiling ever costs more step time than
# the memory is worth. The tile row count is rounded up to a multiple of 128 for
# GEMM friendliness whenever V_p >= 128 (V_p=50304=128*393 divides cleanly), so
# the realized tile count can be lower than K; below 128 rows the tiny-model
# test configs tile at single-row granularity instead.
comptime LM_HEAD_VOCAB_TILES = get_defined_int["LLMM_LM_HEAD_VOCAB_TILES", 8]()

# -D LLMM_LM_HEAD_CHUNKED_CE=1: chunk the cross-entropy so the full
# `(B*T, V_p)` logits activation never exists.
#
# OFF BY DEFAULT, and deliberately so. The vocab tiling above is free — it
# rearranges GEMMs without changing the work. This is not: it trades roughly
# +10% step time (one extra full LM-head forward GEMM, to recompute each logits
# tile in the backward pass) for several GiB of activation memory. That is an
# excellent deal when memory is what caps your batch size and a poor one when it
# is not, so it is the operator's call per run. `LLMM_FP8_STATIC_SCALES` is the
# existing precedent for an opt-in trade of this shape.
#
# What it changes: with the flag off, the LM head writes all V_p columns of
# `acts.logits` and `fused_classifier` overwrites them in place with dlogits
# (6.1 GiB at B=32, T=1024, fp32). With it on, `acts.logits` shrinks to ONE
# vocab tile, `(B*T, tile_rows)`, forward folds each tile into a running per-row
# (max, sum-exp) — the online-softmax recurrence, see llmm/fused_classifier.mojo
# — and backward recomputes each tile and converts it to dlogits in place before
# folding it into that tile's d_weight/d_input GEMMs.
#
# Requires more than one vocab tile to do anything; at K=1 it is a no-op.
comptime LM_HEAD_CHUNKED_CE = (
    get_defined_int["LLMM_LM_HEAD_CHUNKED_CE", 0]() != 0
)

# -D LLMM_Z3_WTE_ONDEMAND=1: under ZeRO-3, stop keeping the whole `wte` resident
# in the per-step embedding gather window and instead gather each LM-head vocab
# tile's rows on demand, right before the tile's GEMM.
#
# This is the other half of the ~150 MiB ZeRO-3 floor, but it is only safe if
# the ENCODER also does not need a fully-resident wte, which would take an
# indexed encoder gather. `encoder_fwd`/`encoder_bwd` index arbitrary vocab
# rows out of `params.wte`, so the default keeps wte resident and the LM head
# simply addresses tiles inside that resident window at no extra cost. Flipping
# this on without such a gather reads garbage embeddings instead of failing
# loudly — do not enable it standalone.
comptime Z3_WTE_ONDEMAND = is_defined["LLMM_Z3_WTE_ONDEMAND"]()

# Untied LM head under ZeRO-3 streaming (LLMM_UNTIED_HEAD=1). The head has one
# consumer, the LM-head GEMM, so by default it is NOT part of the streamed
# embed window: `_lm_head_tile` all-gathers one vocab tile of it into
# `wte_tile_buf` right before each tile GEMM (forward, chunked-CE recompute and
# the backward weight gradient). `wte` stays resident because the encoder still
# indexes arbitrary rows. -D LLMM_Z3_HEAD_RESIDENT=1 keeps the whole head in the
# embed window instead (an escape hatch): bigger window, no per-tile
# collective. Both are no-ops in the tied build.
comptime Z3_HEAD_RESIDENT = is_defined["LLMM_Z3_HEAD_RESIDENT"]()
comptime Z3_HEAD_ONDEMAND = UNTIED_HEAD and not Z3_HEAD_RESIDENT

comptime MUON_OWNERSHIP_VERSION = 1  # state header slot 42: (k*L + l) mod W

# Untied LM head (docs/ai/untied_lm_head_design_2026-10-30.md): -D
# LLMM_UNTIED_HEAD=1 appends a 17th parameter tensor `lm_head` [V_p, C] after
# ln_f_beta. In the tied build (default) `Parameters.lm_head` aliases `wte`, so
# head-addressing code resolves to the same integers the tied build always used.
comptime UNTIED_HEAD = get_defined_int["LLMM_UNTIED_HEAD", 0]() != 0
comptime NUM_PARAMETER_TENSORS = 17 if UNTIED_HEAD else 16
comptime NUM_ACTIVATION_TENSORS = 26


# Parameter/activation/gradient precision. Defaults to fp32; build with
# -D LLMM_PRECISION=bf16|fp8|fp4, or the -D LLMM_BF16=1 back-compat alias for
# bf16, for mixed-precision training. The layernorm/attention statistics stay
# fp32 (StatsDType) and the optimizer keeps fp32 moments + an fp32 master copy
# of the weights (MASTER_DTYPE) — matching llm.c — so the low-precision params
# are only ever a rounded view of the fp32 math.
#
# fp8/fp4 are transient dtypes used only inside the GEMM, never the
# parameter/activation/gradient storage dtype — so STORAGE_DTYPE collapses
# fp8/fp4 onto bfloat16, and USE_BF16 (fp32-master + bf16 storage) is true
# for fp8/fp4 too.


# ===----------------------------------------------------------------------=== #
# Build-flag registry (comptime -D unless marked env). Single source of truth;
# defining files hold the mechanics.
#
# Precision axis
#   LLMM_PRECISION=fp32|bf16|fp8|fp4   default fp32. Master axis (below).
#   LLMM_BF16=1                        alias for LLMM_PRECISION=bf16;
#                                      comptime-error if both set inconsistently.
# FP8 (all inert unless LLMM_PRECISION=fp8)
#   LLMM_FP8_FWD_ONLY=1        keep fp8 forward, force all 4 backward sites bf16.
#   LLMM_FP8_SITE_QKV=0        per-site fp8 off-switch (default 1=on); a site
#   LLMM_FP8_SITE_ATTN_PROJ=0  disabled here is bf16 in BOTH fwd and bwd (the
#   LLMM_FP8_SITE_FC=0         transpose cache + AmaxState scale are only valid
#   LLMM_FP8_SITE_PROJ=0       if that site's forward ran this step).
#   LLMM_FP8_STATIC_SCALES=1   calibrated constant scales; skips (never
#                              instantiates) the amax/update_scale kernels.
#                              Defined in llmm/lowp.mojo.
#   LLMM_FP8_STATIC_D36=1      select the d36 constant table (default d12).
#                              Only meaningful with LLMM_FP8_STATIC_SCALES.
#   LLMM_FP8_FAST_ACCUM=1      cuBLASLt fast accumulation, FORWARD GEMM only;
#                              dgrad/wgrad always precise. llmm/matmul.mojo.
#   LLMM_FP8_STASH_LEGACY=1    forward-written transposed fp8 stash instead of
#                              the default, the backward's
#                              requantize-at-consumption. llmm/matmul.mojo.
# FP4 (all inert unless LLMM_PRECISION=fp4)
#   LLMM_FP4_FIRST=<int>       first N blocks stay bf16 (default 2).
#   LLMM_FP4_LAST=<int>        fp4 range end; default -1 = num_layers-2,
#                              resolved at runtime (_layer_in_fp4_range).
#   LLMM_FP4_NO_RHT=1          ablation: disable the Wgrad random Hadamard
#                              transform. llmm/matmul.mojo.
# Init / activation
#   LLMM_INIT_SEED=<int>       from-scratch weight-init seed, default 42.
#   LLMM_MLP_ACT=gelu|relu2    MLP activation (default gelu). relu2 = relu(x)^2;
#                              forces the unfused (non-cuBLASLt-epilogue) path.
#                              llmm/gelu.mojo, llmm/matmul.mojo.
#   LLMM_ZERO_INIT_PROJ=0|1|2  residual-projection init: 0 GPT-2 scaled normal
#                              (default), 1 zeros, 2 N(0, 0.02*0.1).
# Stochastic rounding
#   LLMM_SR_MASTER=1           SR on the master->bf16 param store (llmm/adamw.mojo).
#   LLMM_SR_SEED=<int>         shared SR seed, default 1746221221 (adamw +
#                              nvfp4; decorrelated by stream id, see
#                              llmm/rng_device.mojo's stream registry).
# Model layout
#   LLMM_UNTIED_HEAD=1         17th parameter tensor `lm_head` [V_p, C] (separate
#                              from wte); model files version 13 (fp32) / 15
#                              (bf16). The head trains from step 0 unless
#                              -untie_at keeps it tied to wte (idle) first.
#   LLMM_ROTARY=1              half-truncated rotary on q/k instead of the
#                              learned position embedding; `wpe` stays in the
#                              parameter layout but is unused. llmm/rotary.mojo.
#   LLMM_QK_NORM=1             RMS-normalize q and k per head before the
#                              attention scores (no affine); pair with
#                              -attn_scale. llmm/qk_norm.mojo.
# Memory (LM head, ZeRO-3)
#   LLMM_LM_HEAD_VOCAB_TILES=<K>  split the LM head into K vocab tiles (default
#                              8); 1 = one GEMM over the whole padded vocab.
#   LLMM_LM_HEAD_CHUNKED_CE=1  chunked cross-entropy: the full (B*T, V_p) logits
#                              activation never exists, at the cost of one
#                              extra LM-head forward GEMM per step.
#   LLMM_Z3_WTE_ONDEMAND=1     ZeRO-3: gather each LM-head vocab tile's wte rows
#                              on demand instead of keeping wte resident. Not
#                              safe standalone (see Z3_WTE_ONDEMAND below).
#   LLMM_Z3_HEAD_RESIDENT=1    ZeRO-3, untied build: keep the whole head in the
#                              embed window instead of gathering it per tile.
# Numerics / dispatch
#   LLMM_NO_TF32=1             true IEEE fp32 GEMMs (llmm/vendor.mojo).
#   LLMM_FORCE_PORTABLE_GPU=1  vendor-neutral GPU path (llmm/vendor.mojo).
#   LLMM_DISABLE_METAL=1       CPU fallback on Apple GPU (llmm/vendor.mojo).
#   WORLD_SIZE=<int>           comptime monomorphization value, default 1;
#                              runtime env WORLD_SIZE must match.
# Debug (multi-rank gradient probes; inert unless -D defined)
#   LLMM_DEBUG_LOCAL_GRADNORM=1  per-rank LOCAL grad norm print pre-reduce.
#   LLMM_DEBUG_TENSOR_NANSCAN=1  per-rank post-backward pre-reduce non-finite
#                              scan of every parameter-class-per-layer gradient
#                              slice; prints ALL non-finite slices in backward
#                              execution order. ZeRO-0/1 (non-bucketing) only.
#   LLMM_DEBUG_RANK_STAGGER=1  delay rank r by ~120 ms x r before the first
#                              backward, so ranks do not enter it in lockstep
#                              (fp8 multi-rank NaN probe).
# Runtime env vars (read at startup, not -D)
#   LLMM_USE_CPU=1             force CPU dispatch (raises under bf16-storage
#                              builds, which includes fp8/fp4).
#   LLMM_OUTPUT_DIR=<path>     override output_log_dir.
#   LLMM_SAVE_EVERY=<int>      override checkpoint_every.
#   LLMM_OPTIMIZER=adamw|muon  override the -opt optimizer (default adamw).
#   LLMM_MUON_MOMENTUM=<f>     override -mu, Muon momentum (default 0.95).
#   LLMM_MUON_MOMENTUM_START=<f>  override -mu_start (default: equal to -mu).
#   LLMM_MUON_MOMENTUM_WARMUP=<n> override -mu_warmup steps (default 0 = off).
#   LLMM_QK_CLIP=<f>           override -qk_clip, max attention logit (0=off).
#   LLMM_ATTN_SCALE=<f>        override -attn_scale (0 = 1/sqrt(head_dim)).
#   LLMM_RECOMPUTE=1           test_gpt2 only: activation-recompute build in
#                              run_test. Not read by train_gpt2 (see docs).
# Profiling (out of precision scope): LLMM_ATTN_PROFILE, LLMM_PROFILE_*,
#   LLMM_THREAD_TRACE, LLMM_TRACE.
# ===----------------------------------------------------------------------=== #
def _resolve_precision() -> StaticString:
    """Resolve the `LLMM_PRECISION` axis, honoring the `LLMM_BF16=1` back-
    compat alias (== `LLMM_PRECISION=bf16`). Comptime-errors if both are set
    inconsistently, or if `LLMM_PRECISION` is set to something other than
    fp32 | bf16 | fp8 | fp4.
    """
    comptime bf16_alias = is_defined["LLMM_BF16"]()
    comptime has_precision = is_defined["LLMM_PRECISION"]()
    comptime precision_str = get_defined_string["LLMM_PRECISION", "fp32"]()

    comptime if bf16_alias and has_precision:
        comptime assert precision_str == "bf16", (
            "LLMM_BF16=1 and LLMM_PRECISION set to something other than bf16"
            " are inconsistent — set only one"
        )
        return "bf16"
    elif bf16_alias:
        return "bf16"
    else:
        comptime assert (
            precision_str == "fp32"
            or precision_str == "bf16"
            or precision_str == "fp8"
            or precision_str == "fp4"
        ), "unknown LLMM_PRECISION value (expected fp32 | bf16 | fp8 | fp4)"
        return precision_str


comptime PRECISION = _resolve_precision()
# -D LLMM_FP8_FWD_ONLY=1 keeps the fp8 forward linears but forces the four
# per-block backward sites onto their bf16 matmul_bwd branch. Default unset is
# full fp8 backward.

# fp4's backward (matmul_bwd_fp4) is a separate branch at the two
# FP4-eligible MLP sites: it has a different signature (no AmaxStates; an
# sr_step counter) than fp8's matmul_bwd_lowp, so it is not folded into
# FP8_BWD_ENABLED.
comptime FP8_BWD_ENABLED = (PRECISION == "fp8") and not is_defined[
    "LLMM_FP8_FWD_ONLY"
]()

# Per-site fp8 gates (default all on). Setting -D LLMM_FP8_SITE_<SITE>=0
# routes that single site to the bf16 matmul_fwd/matmul_bwd branch in BOTH
# passes — a site disabled in forward MUST be disabled in backward, because
# matmul_fwd_lowp's transpose cache and the site's AmaxState scale are only
# valid if that site's forward ran this step.
comptime FP8_SITE_QKV = get_defined_int["LLMM_FP8_SITE_QKV", 1]() != 0
comptime FP8_SITE_ATTN_PROJ = (
    get_defined_int["LLMM_FP8_SITE_ATTN_PROJ", 1]() != 0
)
comptime FP8_SITE_FC = get_defined_int["LLMM_FP8_SITE_FC", 1]() != 0
comptime FP8_SITE_PROJ = get_defined_int["LLMM_FP8_SITE_PROJ", 1]() != 0
comptime STORAGE_DTYPE = (
    DType.float32 if PRECISION == "fp32" else DType.bfloat16
)
comptime GPT2_DTYPE = STORAGE_DTYPE  # the name the model code uses
comptime MASTER_DTYPE = DType.float32
# `USE_BF16` means "keep an fp32 master + bf16 storage"; fp8/fp4 storage is
# also bf16 (see above), so they inherit the same fp32-master path in
# llmm/adamw.mojo and llmm/zero.mojo, and the `_dispatch_cpu` GPU-only guard
# (which raises whenever `USE_BF16`) also keeps fp8/fp4 off the CPU target
# (AArch64 codegen crashes if a low-precision build instantiates it).
comptime USE_BF16 = STORAGE_DTYPE == DType.bfloat16

# FP4 layer-range policy: NVFP4 applies ONLY to the MLP linears (fc/fc_proj)
# of MIDDLE transformer blocks; qkv/attn_proj/attention/LN/embeddings/LM-head
# stay bf16 EVERYWHERE regardless of PRECISION (see the four call sites below
# — only two of the four Matmul sites even consult these bounds).
# `LLMM_FP4_FIRST` defaults to 2 (first 2 blocks stay bf16). `LLMM_FP4_LAST`
# defaults to `num_layer - 2` (final 2 blocks stay bf16) — resolved at
# runtime (`-1` sentinel below) since `num_layer` is a runtime value (the
# model descriptor, e.g. `-e d12`, is not known at comptime), not a comptime
# constant; override either bound with
# `-D LLMM_FP4_FIRST=<int>`/`-D LLMM_FP4_LAST=<int>` (e.g. for the 12-layer
# d12 default this is layers [2, 10), i.e. layers 2..9 in fp4). Only
# elaborated/consulted under `PRECISION == "fp4"` — inert (unread) for every
# other PRECISION value.
comptime FP4_FIRST = get_defined_int["LLMM_FP4_FIRST", 2]()
comptime FP4_LAST_RAW = get_defined_int["LLMM_FP4_LAST", -1]()
comptime GPT2_MAGIC = 20240520
# llm.c's model-file magic (the HF starter-pack gpt2_124M*.bin that `make data`
# downloads); same header layout and version convention as ours.
comptime GPT2_MAGIC_LEGACY = 20240326
comptime EPSILON = 1e-5

# RMS-normalize q and k per head before the attention scores (no affine;
# llmm/qk_norm.mojo). Opt-in: -D LLMM_QK_NORM=1. Pair with -attn_scale.
comptime QK_NORM = get_defined_int["LLMM_QK_NORM", 0]() != 0
# From-scratch init draws the same random numbers as llm.c (and PyTorch) so the
# initial weights are bit-identical: seed 42, weights ~N(0, 0.02), the residual
# projections additionally scaled by 1/sqrt(2*L). See gpt_build_from_descriptor.
comptime INIT_RNG_SEED = get_defined_int["LLMM_INIT_SEED", 42]()
comptime INIT_WEIGHT_STD = Float32(0.02)
# Residual-projection init (attn_proj_weight, proj_weight), -D LLMM_ZERO_INIT_PROJ:
#   0 (default)  N(0, 0.02/sqrt(2L))  -- GPT-2 / llm.c
#   1            all zeros            -- modded-nanogpt (every block starts as the
#                                       identity on the residual stream)
#   2            N(0, 0.02*0.1)       -- "small nonzero" arm
# The RNG draw is performed in every mode and only the VALUE written changes, so
# the stream position of every later tensor (and wte/wpe/qkv/fc) is identical
# across modes. wte (tied LM head) is never touched. See allocate_parameters_random.
comptime ZERO_INIT_PROJ = get_defined_int["LLMM_ZERO_INIT_PROJ", 0]()
# Attention exp on the soft-exp targets (CPU, and Metal's attention_fwd_gpu /
# backward kernels; the cuBLAS GEMM attention path ignores it): the default is
# the FA4 degree-4 2^f polynomial (llmm/attention.mojo software_emulated_exp),
# max relative error 7.8e-4. Harmless for the default model (verify-cpu passes),
# but -D LLMM_MLP_ACT=relu2 on GELU-pretrained GPT-2 weights grows the residual
# stream to ~1.2e5 by layer 3, and that 7.8e-4 then fails verify-cpu: loss
# 7.1832 vs 7.1847, 13/16 gradients at l2_ratio ~0.8. With libm exp the same
# build matches a float64 forward to ~1e-6 per activation and passes all 16
# gradients. So relu2 builds use exact exp; the default stays bit-identical.
# See docs/ai/w5_w6_zero_init_proj_and_relu2_2026-10-30.md.
comptime ATTN_SOFT_EXP = not MLP_RELU2
# -D LLMM_ROTARY=1: modded-nanogpt half-truncated rotary on q/k, no learned
# position embedding. `wpe` stays in the parameter layout (descriptor,
# checkpoint tensor list, ZeRO shards, Muon owner-space unchanged) but is not
# added in the forward, gets no gradient, is zero in a from-scratch init and is
# excluded from the AdamW ranges. See docs/ai/rotary_embeddings_w8_2026-10-30.md.
comptime ROTARY = get_defined_int["LLMM_ROTARY", 0]() != 0
# Architecture flags word persisted in checkpoint headers (0 = default build).
# Model files carry the rotary bit (0) and the QK-norm bit (2) (an untied model
# file is marked by its version, 13/15); state files additionally carry
# ARCH_FLAG_UNTIED (bit 1) when written by the untied-LM-head build, so
# STATE_ARCH_FLAGS is what a state file must match and ARCH_FLAGS what a model
# file must match. Files written before bit 2 existed record rotary only; fix a
# copy with scripts/set_checkpoint_arch_flags.py.
comptime ARCH_FLAGS = (ARCH_FLAG_ROTARY if ROTARY else 0) | (
    ARCH_FLAG_QK_NORM if QK_NORM else 0
)
comptime STATE_ARCH_FLAGS = ARCH_FLAGS | (
    ARCH_FLAG_UNTIED if UNTIED_HEAD else 0
)


def _arch_flag_mismatch(got: Int, expected: Int) -> String:
    """Name every architecture bit on which `got` and `expected` differ."""
    var out = String("")
    var diff = got ^ expected
    if (diff & ARCH_FLAG_ROTARY) != 0:
        out += (
            "rotary (file "
            + ("on" if (got & ARCH_FLAG_ROTARY) != 0 else "off")
            + ", build "
            + ("on" if (expected & ARCH_FLAG_ROTARY) != 0 else "off")
            + "; -D LLMM_ROTARY); "
        )
    if (diff & ARCH_FLAG_UNTIED) != 0:
        out += (
            "untied head (file "
            + ("untied" if (got & ARCH_FLAG_UNTIED) != 0 else "tied")
            + ", build "
            + ("untied" if (expected & ARCH_FLAG_UNTIED) != 0 else "tied")
            + "; -D LLMM_UNTIED_HEAD); "
        )
    if (diff & ARCH_FLAG_QK_NORM) != 0:
        out += (
            "QK-norm (file "
            + ("on" if (got & ARCH_FLAG_QK_NORM) != 0 else "off")
            + ", build "
            + ("on" if (expected & ARCH_FLAG_QK_NORM) != 0 else "off")
            + "; -D LLMM_QK_NORM); "
        )
    var rest = diff & ~(ARCH_FLAG_ROTARY | ARCH_FLAG_UNTIED | ARCH_FLAG_QK_NORM)
    if rest != 0:
        out += "unknown flag bits " + String(rest) + "; "
    return out


def check_arch_flags(
    what: String, got: Int, strict: Bool, expected: Int = ARCH_FLAGS
) raises:
    """Refuse a checkpoint whose architecture flags disagree with this build.

    `strict` (resume: state file and the model file saved with it) requires
    equality in both directions. Non-strict (initializing from a model .bin)
    refuses only a flagged file in a build without that flag: a flag-0 file is
    an ordinary pretrained init (the speedrun-style conversion of GPT-2
    weights; the verify gates start rotary and QK-norm builds from it), while a
    rotary- or QK-norm-trained file is meaningless without that flag.
    `expected` is the build's word: ARCH_FLAGS for model files,
    STATE_ARCH_FLAGS for state files. The error names each mismatched bit.
    """
    if got == expected:
        return
    if strict or (got & ~expected) != 0:
        raise Error(
            "Cannot load "
            + what
            + ": it was written with architecture flags="
            + String(got)
            + " (1=rotary, 2=untied head, 4=QK-norm) but this binary was built"
            " with flags="
            + String(expected)
            + "; mismatched: "
            + _arch_flag_mismatch(got, expected)
            + "rebuild with the matching -D flags"
        )


def unflagged_init_note(
    what: String, got: Int, expected: Int = ARCH_FLAGS
) -> String:
    """The note printed when a model is initialised (trainer `-e`, infer_gpt2,
    test_gpt2, profile) from a file that records fewer architecture flags than
    the build has, or "" when there is nothing to say.

    Allowed, not refused: files written before QK-norm had a flag bit record
    rotary only, and the verify gates and bf16 smoke tests start flagged builds
    from the unflagged pretrained gpt2_124M*.bin on purpose. Silence was the
    failure mode (a published rotary+QK-norm model ran at loss 8.55 in a
    rotary-only build with nothing printed), so say it.
    """
    var missing = expected & ~got
    if missing == 0:
        return String("")
    return (
        "[note] this build has architecture flags "
        + String(expected)
        + " (1=rotary, 4=QK-norm) but "
        + what
        + " records "
        + String(got)
        + ": it is a stock/pretrained init or predates the flag. Running it"
        " with"
        " the build's architecture; if it was trained with the missing flags,"
        " write a corrected copy with scripts/set_checkpoint_arch_flags.py"
        " (an unflagged file cannot be told apart from a stock one)."
    )


def check_hf_arch(
    config_path: String, arch: HfArch, expected: Int = ARCH_FLAGS
) raises:
    """Refuse a config.json whose architecture this build cannot honour.

    A stock "gpt2" config must carry no flags and no rotary/qk_norm true. An
    "llm_mojo_gpt2" config must carry a nonzero known-bits `llm_mojo_arch_flags`
    AND `rotary` / `qk_norm` booleans that agree with it (the two are written
    together; a hand-edited or mutant config where they differ is not a file
    this loader can vouch for), then goes through `check_arch_flags`.
    Shapes are checked per tensor at load; a square matrix stored transposed
    cannot be seen from shape, scripts/check_hf_export.py is the gate for it.
    """
    if arch.model_type == HF_MODEL_TYPE_LLM_MOJO:
        if arch.arch_flags == 0:
            raise Error(
                "Cannot load "
                + config_path
                + ": model_type llm_mojo_gpt2 without llm_mojo_arch_flags"
            )
        var want_rotary = 1 if (arch.arch_flags & ARCH_FLAG_ROTARY) != 0 else 0
        var want_qk = 1 if (arch.arch_flags & ARCH_FLAG_QK_NORM) != 0 else 0
        if arch.rotary != want_rotary or arch.qk_norm != want_qk:
            raise Error(
                "Cannot load "
                + config_path
                + ": llm_mojo_arch_flags="
                + String(arch.arch_flags)
                + " disagrees with the config's own rotary / qk_norm keys ("
                + "rotary="
                + _hf_bool_text(arch.rotary)
                + ", qk_norm="
                + _hf_bool_text(arch.qk_norm)
                + "); refusing a config that contradicts itself"
            )
    elif arch.model_type != HF_MODEL_TYPE_STOCK or arch.arch_flags != 0:
        raise Error(
            "Cannot load "
            + config_path
            + ": model_type '"
            + arch.model_type
            + "' with arch flags "
            + String(arch.arch_flags)
            + " is neither a stock gpt2 nor an llm_mojo_gpt2 export"
        )
    elif arch.rotary == 1 or arch.qk_norm == 1:
        raise Error(
            "Cannot load "
            + config_path
            + ": a stock gpt2 config that says rotary/qk_norm true"
        )
    check_arch_flags(config_path, arch.arch_flags, False, expected=expected)


def _hf_bool_text(v: Int) -> String:
    if v == -1:
        return String("absent")
    if v == 0:
        return String("false")
    if v == 1:
        return String("true")
    return String("not a boolean")


# GPT-2 / GPT-3 share the 50257-token tokenizer, padded to a multiple of 128.
comptime SCRATCH_VOCAB_SIZE = 50257
comptime SCRATCH_PADDED_VOCAB_SIZE = 50304


@always_inline
def _layer_in_fp4_range(layer: Int, num_layers: Int) -> Bool:
    """True if `layer` falls in the FP4-eligible middle-block range (the
    `FP4_FIRST`/`FP4_LAST_RAW` comptime constants above). `LLMM_FP4_LAST`'s
    `-1` sentinel resolves to `num_layers - 2` here (runtime, since
    `num_layers` is not a comptime value). Only meaningful under
    `PRECISION == "fp4"`; call sites comptime-gate on that before consulting
    this (see the FC/Proj matmul sites in the forward pass).
    """
    var fp4_last = FP4_LAST_RAW if FP4_LAST_RAW >= 0 else num_layers - 2
    return layer >= FP4_FIRST and layer < fp4_last


# ===----------------------------------------------------------------------=== #
# printf0 — rank-0-only print, mirroring llm.c's printf0 macro
# ===----------------------------------------------------------------------=== #


@always_inline
def printf0(rank: Int, msg: String):
    """Print `msg` only on rank 0 (the master process), like llm.c's printf0."""
    if rank == 0:
        print(msg)


comptime OUTLIER_DETECTOR_WINDOW_SIZE = 128


struct OutlierDetector(Copyable, Movable):
    """Sliding-window z-score detector for the loss and gradient norm, ported
    from llm.c's outlier_detector.h. update() returns the z-score of the new
    value against the window, or NaN until the window (128 samples) fills.
    """

    var buffer: List[Float64]
    var count: Int
    var index: Int
    var sum: Float64
    var sum_sq: Float64

    def __init__(out self):
        self.buffer = List[Float64]()
        for _ in range(OUTLIER_DETECTOR_WINDOW_SIZE):
            self.buffer.append(0.0)
        self.count = 0
        self.index = 0
        self.sum = 0.0
        self.sum_sq = 0.0

    def update(mut self, new_value: Float64) -> Float64:
        if self.count < OUTLIER_DETECTOR_WINDOW_SIZE:
            # Still building up the window: record and report "not enough data".
            self.buffer[self.count] = new_value
            self.sum += new_value
            self.sum_sq += new_value * new_value
            self.count += 1
            return nan[DType.float64]()

        # Window full: pop the oldest value, push the new one, return z-score.
        var old_value = self.buffer[self.index]
        self.sum -= old_value
        self.sum_sq -= old_value * old_value
        self.buffer[self.index] = new_value
        self.sum += new_value
        self.sum_sq += new_value * new_value
        self.index = (self.index + 1) % OUTLIER_DETECTOR_WINDOW_SIZE
        var mean = self.sum / Float64(OUTLIER_DETECTOR_WINDOW_SIZE)
        var variance = (
            self.sum_sq / Float64(OUTLIER_DETECTOR_WINDOW_SIZE)
        ) - mean * mean
        var std_dev = sqrt(variance)
        if std_dev == 0.0:
            return 0.0
        return (new_value - mean) / std_dev


def _ffmt(x: Float64, decimals: Int) -> String:
    """Format `x` with a fixed number of decimal places (no printf in Mojo)."""
    if isnan(x):
        return "nan"
    var neg = x < 0.0
    var v = -x if neg else x
    var scale = 1
    for _ in range(decimals):
        scale *= 10
    var scaled = Int(v * Float64(scale) + 0.5)  # round half up
    var int_part = scaled // scale
    var frac_part = scaled % scale
    var out = String(int_part)
    if decimals > 0:
        var frac = String(frac_part)
        while frac.byte_length() < decimals:
            var padded = "0" + frac
            frac = padded^
        out += "." + frac
    return ("-" + out) if neg else out


def _zfmt(z: Float64) -> String:
    """Format a z-score with an explicit sign, like llm.c's `%+.2f`."""
    if isnan(z):
        return "nan"
    var body = _ffmt(z, 2)
    return body if z < 0.0 else "+" + body


# ===----------------------------------------------------------------------=== #
# Parameter Tensors
# ===----------------------------------------------------------------------=== #


struct Parameters:
    comptime wte = 0
    comptime wpe = 1
    comptime ln_1_gamma = 2
    comptime ln_1_beta = 3
    comptime qkv_weight = 4
    comptime qkv_bias = 5
    comptime attn_proj_weight = 6
    comptime attn_proj_bias = 7
    comptime ln_2_gamma = 8
    comptime ln_2_beta = 9
    comptime fc_weight = 10
    comptime fc_bias = 11
    comptime proj_weight = 12
    comptime proj_bias = 13
    comptime ln_f_gamma = 14
    comptime ln_f_beta = 15
    # Untied build: tensor 16. Tied build: alias of wte (see UNTIED_HEAD).
    comptime lm_head = 16 if UNTIED_HEAD else 0


def _parameter_name(t: Int) -> StaticString:
    """Human-readable name of a `Parameters` class index (debug prints)."""
    if t == Parameters.wte:
        return "wte"
    elif t == Parameters.wpe:
        return "wpe"
    elif t == Parameters.ln_1_gamma:
        return "ln_1_gamma"
    elif t == Parameters.ln_1_beta:
        return "ln_1_beta"
    elif t == Parameters.qkv_weight:
        return "qkv_weight"
    elif t == Parameters.qkv_bias:
        return "qkv_bias"
    elif t == Parameters.attn_proj_weight:
        return "attn_proj_weight"
    elif t == Parameters.attn_proj_bias:
        return "attn_proj_bias"
    elif t == Parameters.ln_2_gamma:
        return "ln_2_gamma"
    elif t == Parameters.ln_2_beta:
        return "ln_2_beta"
    elif t == Parameters.fc_weight:
        return "fc_weight"
    elif t == Parameters.fc_bias:
        return "fc_bias"
    elif t == Parameters.proj_weight:
        return "proj_weight"
    elif t == Parameters.proj_bias:
        return "proj_bias"
    elif t == Parameters.ln_f_gamma:
        return "ln_f_gamma"
    elif t == Parameters.ln_f_beta:
        return "ln_f_beta"
    elif UNTIED_HEAD and t == Parameters.lm_head:
        return "lm_head"
    else:
        return "unknown"


struct ParameterTensors[
    dtype: DType = DType.float32,
]:
    var params_memory: MutMemPtr[Self.dtype]

    # Encoder
    var wte: MutMemPtr[Self.dtype]  # (V, C)
    var wpe: MutMemPtr[Self.dtype]  # (max(T), C)

    # Layer Norm 1
    var ln_1_gamma: MutMemPtr[Self.dtype]  # (L, C)
    var ln_1_beta: MutMemPtr[Self.dtype]  # (L, C)

    # Attention
    var qkv_weight: MutMemPtr[Self.dtype]  # (L, 3*C, C)
    var qkv_bias: MutMemPtr[Self.dtype]  # (L, 3*C)
    var attn_proj_weight: MutMemPtr[Self.dtype]  # (L, C, C)
    var attn_proj_bias: MutMemPtr[Self.dtype]  # (L, C)

    # Layer Norm 2
    var ln_2_gamma: MutMemPtr[Self.dtype]  # (L, C)
    var ln_2_beta: MutMemPtr[Self.dtype]  # (L, C)

    # MLP
    var fc_weight: MutMemPtr[Self.dtype]  # (L, 4*C, C)
    var fc_bias: MutMemPtr[Self.dtype]  # (L, 4*C)
    var proj_weight: MutMemPtr[Self.dtype]  # (L, C, 4*C)
    var proj_bias: MutMemPtr[Self.dtype]  # (L, C)

    # Layer Norm Final
    var ln_f_gamma: MutMemPtr[Self.dtype]  # (C, )
    var ln_f_beta: MutMemPtr[Self.dtype]  # (C, )

    # LM head (V_p, C). Untied build: its own tensor, last in the flat layout.
    # Tied build: never set (null). It is deliberately NOT a copied alias of
    # `wte`: params.wte / grads.wte are re-pointed at ZeRO-3 windows and the
    # gradient pool, so a copy would go stale. Consumers go through
    # GPT2._head_param_ptr / _head_grad_ptr, which read the live field.
    var lm_head: MutMemPtr[Self.dtype]

    def __init__(out self):
        self.params_memory = MutMemPtr[Self.dtype].unsafe_dangling()

        self.wte = MutMemPtr[Self.dtype].unsafe_dangling()
        self.wpe = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_1_gamma = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_1_beta = MutMemPtr[Self.dtype].unsafe_dangling()
        self.qkv_weight = MutMemPtr[Self.dtype].unsafe_dangling()
        self.qkv_bias = MutMemPtr[Self.dtype].unsafe_dangling()
        self.attn_proj_weight = MutMemPtr[Self.dtype].unsafe_dangling()
        self.attn_proj_bias = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_2_gamma = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_2_beta = MutMemPtr[Self.dtype].unsafe_dangling()
        self.fc_weight = MutMemPtr[Self.dtype].unsafe_dangling()
        self.fc_bias = MutMemPtr[Self.dtype].unsafe_dangling()
        self.proj_weight = MutMemPtr[Self.dtype].unsafe_dangling()
        self.proj_bias = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_f_gamma = MutMemPtr[Self.dtype].unsafe_dangling()
        self.ln_f_beta = MutMemPtr[Self.dtype].unsafe_dangling()
        self.lm_head = MutMemPtr[Self.dtype].unsafe_dangling()

    def point_parameters(
        mut self,
        param_sizes: List[Int],
        params_memory: MutMemPtr[Self.dtype],
    ) -> None:
        self.params_memory = params_memory

        comptime ParamPtr = MutMemPtr[Self.dtype]
        comptime ParamPtrPtr = Pointer[ParamPtr, MutAnyOrigin]

        var ptrs = List[ParamPtrPtr]()
        ptrs.append(ParamPtrPtr(to=self.wte))
        ptrs.append(ParamPtrPtr(to=self.wpe))
        ptrs.append(ParamPtrPtr(to=self.ln_1_gamma))
        ptrs.append(ParamPtrPtr(to=self.ln_1_beta))
        ptrs.append(ParamPtrPtr(to=self.qkv_weight))
        ptrs.append(ParamPtrPtr(to=self.qkv_bias))
        ptrs.append(ParamPtrPtr(to=self.attn_proj_weight))
        ptrs.append(ParamPtrPtr(to=self.attn_proj_bias))
        ptrs.append(ParamPtrPtr(to=self.ln_2_gamma))
        ptrs.append(ParamPtrPtr(to=self.ln_2_beta))
        ptrs.append(ParamPtrPtr(to=self.fc_weight))
        ptrs.append(ParamPtrPtr(to=self.fc_bias))
        ptrs.append(ParamPtrPtr(to=self.proj_weight))
        ptrs.append(ParamPtrPtr(to=self.proj_bias))
        ptrs.append(ParamPtrPtr(to=self.ln_f_gamma))
        ptrs.append(ParamPtrPtr(to=self.ln_f_beta))
        comptime if UNTIED_HEAD:
            ptrs.append(ParamPtrPtr(to=self.lm_head))

        var params_memory_iterator = self.params_memory

        for i in range(len(param_sizes)):
            ptrs[i][] = params_memory_iterator
            params_memory_iterator = params_memory_iterator.unsafe_offset(
                param_sizes[i]
            )


# ===----------------------------------------------------------------------=== #
# Activation Tensors
# ===----------------------------------------------------------------------=== #


struct Activations:
    comptime encoded = 0
    comptime ln_1 = 1
    comptime ln_1_mean = 2
    comptime ln_1_rstd = 3
    comptime qkv = 4
    comptime lse = 5
    comptime attn = 6
    comptime attn_proj = 7
    comptime residual_2 = 8
    comptime ln_2 = 9
    comptime ln_2_mean = 10
    comptime ln_2_rstd = 11
    comptime fch = 12
    comptime fch_gelu = 13
    comptime fc_proj = 14
    comptime residual_3 = 15
    comptime ln_f = 16
    comptime ln_f_mean = 17
    comptime ln_f_rstd = 18
    comptime logits = 19
    comptime losses = 20
    comptime q = 21
    comptime k = 22
    comptime v = 23
    comptime attn_merged = 24
    # Stored softmax probabilities [L, B, NH, T, T] (bf16). Persisting them lets
    # the backward READ P instead of recomputing QKᵀ (llm.c's approach), dropping
    # one big batched matmul per layer.
    comptime att_probs = 25


# The layernorm/attention statistics (mean, rstd, lse) and the per-token losses
# are always kept in fp32 (StatsDType), independent of the activation precision —
# matching llm.c. They live in a separate fp32 buffer so the main activations can
# be a lower precision (bf16/fp8) while these stay numerically safe.
comptime StatsDType = DType.float32


struct ActivationTensors[
    dtype: DType = DType.float32,
]:
    # Encoder
    var encoded: MutMemPtr[Self.dtype]  # (B, T, C)

    # Layer Norm 1
    var ln_1: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var ln_1_mean: MutMemPtr[StatsDType]  # (L, B, T)  fp32
    var ln_1_rstd: MutMemPtr[StatsDType]  # (L, B, T)  fp32

    # Attention
    var qkv: MutMemPtr[Self.dtype]  # (L, B, T, 3*C)
    var lse: MutMemPtr[StatsDType]  # (L, B, NH, T)  fp32
    var attn: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var attn_proj: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var residual_2: MutMemPtr[Self.dtype]  # (L, B, T, C)

    # Layer Norm 2
    var ln_2: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var ln_2_mean: MutMemPtr[StatsDType]  # (L, B, T)  fp32
    var ln_2_rstd: MutMemPtr[StatsDType]  # (L, B, T)  fp32

    # MLP
    var fch: MutMemPtr[Self.dtype]  # (L, B, T, 4*C)
    var fch_gelu: MutMemPtr[Self.dtype]  # (L, B, T, 4*C)
    var fc_proj: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var residual_3: MutMemPtr[Self.dtype]  # (L, B, T, C)

    # Layer Norm Final
    var ln_f: MutMemPtr[Self.dtype]  # (B, T, C)
    var ln_f_mean: MutMemPtr[StatsDType]  # (B, T)  fp32
    var ln_f_rstd: MutMemPtr[StatsDType]  # (B, T)  fp32
    var logits: MutMemPtr[Self.dtype]  # (B, T, V)
    var losses: MutMemPtr[StatsDType]  # (B, T)  fp32

    # Scratch / Split-attention
    var q: MutMemPtr[Self.dtype]  # (L, B, NH, T, HS)
    var k: MutMemPtr[Self.dtype]  # (L, B, NH, T, HS)
    var v: MutMemPtr[Self.dtype]  # (L, B, NH, T, HS)
    var attn_merged: MutMemPtr[Self.dtype]  # (L, B, T, C)
    var att_probs: MutMemPtr[
        Self.dtype
    ]  # (L, B, NH, T, T) stored softmax probs

    def __init__(out self):
        var null_a = MutMemPtr[Self.dtype].unsafe_dangling()
        var null_s = MutMemPtr[StatsDType].unsafe_dangling()
        self.encoded = null_a
        self.ln_1 = null_a
        self.ln_1_mean = null_s
        self.ln_1_rstd = null_s
        self.qkv = null_a
        self.lse = null_s
        self.attn = null_a
        self.attn_proj = null_a
        self.residual_2 = null_a
        self.ln_2 = null_a
        self.ln_2_mean = null_s
        self.ln_2_rstd = null_s
        self.fch = null_a
        self.fch_gelu = null_a
        self.fc_proj = null_a
        self.residual_3 = null_a
        self.ln_f = null_a
        self.ln_f_mean = null_s
        self.ln_f_rstd = null_s
        self.logits = null_a
        self.losses = null_s
        self.q = null_a
        self.k = null_a
        self.v = null_a
        self.attn_merged = null_a
        self.att_probs = null_a

    def point_activations(
        mut self,
        sizes: List[Int],
        main_memory: MutMemPtr[Self.dtype],
        stats_memory: MutMemPtr[StatsDType],
    ) -> None:
        # Same iterative layout as the parameters, but split across two blocks:
        # the main (param-precision) activations live in `main_memory`, the fp32
        # statistics/losses in `stats_memory`. Each list is (field-ptr, size) in
        # buffer order; a running cursor walks each block independently.
        comptime MainPtrPtr = Pointer[MutMemPtr[Self.dtype], MutAnyOrigin]
        comptime StatPtrPtr = Pointer[MutMemPtr[StatsDType], MutAnyOrigin]

        # Main (param-precision) activations, in buffer order, with their sizes.
        var mains = List[MainPtrPtr]()
        mains.append(MainPtrPtr(to=self.encoded))
        mains.append(MainPtrPtr(to=self.ln_1))
        mains.append(MainPtrPtr(to=self.qkv))
        mains.append(MainPtrPtr(to=self.attn))
        mains.append(MainPtrPtr(to=self.attn_proj))
        mains.append(MainPtrPtr(to=self.residual_2))
        mains.append(MainPtrPtr(to=self.ln_2))
        mains.append(MainPtrPtr(to=self.fch))
        mains.append(MainPtrPtr(to=self.fch_gelu))
        mains.append(MainPtrPtr(to=self.fc_proj))
        mains.append(MainPtrPtr(to=self.residual_3))
        mains.append(MainPtrPtr(to=self.ln_f))
        mains.append(MainPtrPtr(to=self.logits))
        mains.append(MainPtrPtr(to=self.q))
        mains.append(MainPtrPtr(to=self.k))
        mains.append(MainPtrPtr(to=self.v))
        mains.append(MainPtrPtr(to=self.attn_merged))
        mains.append(MainPtrPtr(to=self.att_probs))
        var main_idx = [
            Activations.encoded,
            Activations.ln_1,
            Activations.qkv,
            Activations.attn,
            Activations.attn_proj,
            Activations.residual_2,
            Activations.ln_2,
            Activations.fch,
            Activations.fch_gelu,
            Activations.fc_proj,
            Activations.residual_3,
            Activations.ln_f,
            Activations.logits,
            Activations.q,
            Activations.k,
            Activations.v,
            Activations.attn_merged,
            Activations.att_probs,
        ]

        # fp32 statistics/losses, in buffer order, with their sizes.
        var stats = List[StatPtrPtr]()
        stats.append(StatPtrPtr(to=self.ln_1_mean))
        stats.append(StatPtrPtr(to=self.ln_1_rstd))
        stats.append(StatPtrPtr(to=self.lse))
        stats.append(StatPtrPtr(to=self.ln_2_mean))
        stats.append(StatPtrPtr(to=self.ln_2_rstd))
        stats.append(StatPtrPtr(to=self.ln_f_mean))
        stats.append(StatPtrPtr(to=self.ln_f_rstd))
        stats.append(StatPtrPtr(to=self.losses))
        var stat_idx = [
            Activations.ln_1_mean,
            Activations.ln_1_rstd,
            Activations.lse,
            Activations.ln_2_mean,
            Activations.ln_2_rstd,
            Activations.ln_f_mean,
            Activations.ln_f_rstd,
            Activations.losses,
        ]

        var a = main_memory
        for i in range(len(mains)):
            mains[i][] = a
            a = a.unsafe_offset(sizes[main_idx[i]])

        var s = stats_memory
        for i in range(len(stats)):
            stats[i][] = s
            s = s.unsafe_offset(sizes[stat_idx[i]])


# ===----------------------------------------------------------------------=== #
# GPT-2 Model
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct GPT2Config:
    var max_seq_len: Int  # Max sequence length (e.g. 1024).
    var vocab_size: Int  # Vocab size (e.g. 50257).
    var num_layer: Int  # Number of layers (e.g. 12).
    var num_heads: Int  # Number of heads (e.g. 12).
    var channels: Int  # Number of channels (e.g. 768).
    var padded_vocab_size: Int  # Padded vocab size (%128 == 0, e.g. 50304).


# ===----------------------------------------------------------------------=== #
# Fp8State — shared per-tensor fp8 delayed-scaling state container.
#
# Each of the four per-block linear GEMMs (QKV projection, attention-output
# projection, MLP fc, MLP proj) needs its own delayed-scaling
# `AmaxState[FP8_SPEC]` PER TRANSFORMER LAYER — not one shared across layers —
# because delayed scaling's premise ("the scale used this step is derived
# from prior steps' amax") only holds if the amax history a site's scale is
# built from comes from repeated observations of *that same tensor*; layer
# 0's QKV weight and layer 11's QKV weight have unrelated magnitude
# statistics, so collapsing them onto one shared `AmaxState` would let one
# layer's outlier amax silently mis-scale every other layer's GEMM.
#
# Single source of truth for every fp8 GEMM operand's scaling state. Three
# role-groups per site, each a `List[AmaxState[FP8_SPEC]]` of length
# `num_layer`:
#   - `*_input`  — the site's forward input activation (E4M3).
#   - `*_weight` — the site's weight (E4M3, requantized every step from its
#     bf16 storage — weights change every step post-optimizer).
#   - `*_doutput` — the site's backward `d_output` gradient (E5M2).
#
# Forward's weight/input E4M3 `AmaxState`s are also what backward's "same
# tensors as forward" E4M3 operand reuses — backward reads `*_input`/
# `*_weight` (not new states) for dgrad's weight operand and wgrad's input
# operand; only the gradient operand (`*_doutput`, E5M2) is new state.
#
# The field type (`List[AmaxState[FP8_SPEC]]`) is always well-formed
# (FP8_SPEC is a fixed constant regardless of PRECISION — see
# llmm/lowp.mojo), so the `GPT2` struct declares this field unconditionally
# (mirrors the existing `master_buf`/`USE_BF16` convention: "always declare
# the field; make it an inert placeholder — empty lists here, a size-1 buffer
# there — under the regimes that don't need it"). It is `__init__`'s
# population loop that is comptime-gated on `PRECISION == "fp8"` (not on the
# broader fp8-or-fp4 condition — fp4 never reads this state, so gating on
# that would allocate 12 x num_layer unread `AmaxState`s and their GPU init
# kernels for no reason): under bf16/fp32/fp4,
# that branch is never elaborated, so no `AmaxState` (and therefore no GPU
# kernel launch — `AmaxState.__init__` compiles and enqueues an init kernel)
# is ever instantiated for those builds, preserving the invariant that no
# low-precision/GPU-only code may be instantiated for the `cpu` target
# exactly the way `_dispatch_cpu`'s `comptime if USE_BF16:` already does for
# the whole GPU dispatch path.
# ===----------------------------------------------------------------------=== #


struct Fp8State(Movable):
    """Per-layer, per-site `AmaxState[FP8_SPEC]` container for every fp8 GEMM
    operand in the model (the four per-block linears' input/weight/d_output).
    See the module comment above for the shape rationale. Empty lists unless
    `PRECISION == "fp8"`.
    """

    var qkv_input: List[AmaxState[FP8_SPEC]]
    var qkv_weight: List[AmaxState[FP8_SPEC]]
    var qkv_doutput: List[
        AmaxState[FP8_SPEC]
    ]  # backward d_output operand (E5M2)

    var attn_proj_input: List[AmaxState[FP8_SPEC]]
    var attn_proj_weight: List[AmaxState[FP8_SPEC]]
    var attn_proj_doutput: List[
        AmaxState[FP8_SPEC]
    ]  # backward d_output operand (E5M2)

    var fc_input: List[AmaxState[FP8_SPEC]]
    var fc_weight: List[AmaxState[FP8_SPEC]]
    var fc_doutput: List[
        AmaxState[FP8_SPEC]
    ]  # backward d_output operand (E5M2)

    var proj_input: List[AmaxState[FP8_SPEC]]
    var proj_weight: List[AmaxState[FP8_SPEC]]
    var proj_doutput: List[
        AmaxState[FP8_SPEC]
    ]  # backward d_output operand (E5M2)

    def __init__(out self, num_layer: Int, ctx: DeviceContext) raises:
        self.qkv_input = List[AmaxState[FP8_SPEC]]()
        self.qkv_weight = List[AmaxState[FP8_SPEC]]()
        self.qkv_doutput = List[AmaxState[FP8_SPEC]]()
        self.attn_proj_input = List[AmaxState[FP8_SPEC]]()
        self.attn_proj_weight = List[AmaxState[FP8_SPEC]]()
        self.attn_proj_doutput = List[AmaxState[FP8_SPEC]]()
        self.fc_input = List[AmaxState[FP8_SPEC]]()
        self.fc_weight = List[AmaxState[FP8_SPEC]]()
        self.fc_doutput = List[AmaxState[FP8_SPEC]]()
        self.proj_input = List[AmaxState[FP8_SPEC]]()
        self.proj_weight = List[AmaxState[FP8_SPEC]]()
        self.proj_doutput = List[AmaxState[FP8_SPEC]]()

        # See the module comment above: only elaborated for PRECISION ==
        # "fp8" GPU builds — bf16/fp32/fp4 leave every list empty and launch
        # no GPU kernels here.
        #
        # `-D LLMM_FP8_STATIC_SCALES=1`: every layer of a given (site, role)
        # shares the SAME one calibrated constant (`llmm/lowp.mojo`'s
        # `fp8_static_scale`) — deliberately NOT per-layer (unlike the
        # dynamic path's per-layer `AmaxState` history, which exists
        # because different layers have unrelated magnitude statistics —
        # see the module comment above `Fp8State`). Static mode instead
        # shares one hardcoded constant per tensor ROLE globally — the
        # calibration tool already picked the safe (min-over-layers,
        # margined) constant per (site, role), so reusing it for every layer
        # is intentional, not a simplification that drops per-layer coverage.
        comptime if PRECISION == "fp8":
            comptime if FP8_STATIC_SCALES:
                comptime qkv_input_s = fp8_static_scale["qkv", "input"]()
                comptime qkv_weight_s = fp8_static_scale["qkv", "weight"]()
                comptime qkv_doutput_s = fp8_static_scale["qkv", "doutput"]()
                comptime attn_proj_input_s = fp8_static_scale[
                    "attn_proj", "input"
                ]()
                comptime attn_proj_weight_s = fp8_static_scale[
                    "attn_proj", "weight"
                ]()
                comptime attn_proj_doutput_s = fp8_static_scale[
                    "attn_proj", "doutput"
                ]()
                comptime fc_input_s = fp8_static_scale["fc", "input"]()
                comptime fc_weight_s = fp8_static_scale["fc", "weight"]()
                comptime fc_doutput_s = fp8_static_scale["fc", "doutput"]()
                comptime proj_input_s = fp8_static_scale["proj", "input"]()
                comptime proj_weight_s = fp8_static_scale["proj", "weight"]()
                comptime proj_doutput_s = fp8_static_scale["proj", "doutput"]()
                for _ in range(num_layer):
                    self.qkv_input.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=qkv_input_s)
                    )
                    self.qkv_weight.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=qkv_weight_s)
                    )
                    self.qkv_doutput.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=qkv_doutput_s)
                    )
                    self.attn_proj_input.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=attn_proj_input_s)
                    )
                    self.attn_proj_weight.append(
                        AmaxState[FP8_SPEC](
                            ctx, static_scale=attn_proj_weight_s
                        )
                    )
                    self.attn_proj_doutput.append(
                        AmaxState[FP8_SPEC](
                            ctx, static_scale=attn_proj_doutput_s
                        )
                    )
                    self.fc_input.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=fc_input_s)
                    )
                    self.fc_weight.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=fc_weight_s)
                    )
                    self.fc_doutput.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=fc_doutput_s)
                    )
                    self.proj_input.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=proj_input_s)
                    )
                    self.proj_weight.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=proj_weight_s)
                    )
                    self.proj_doutput.append(
                        AmaxState[FP8_SPEC](ctx, static_scale=proj_doutput_s)
                    )
            else:
                for _ in range(num_layer):
                    self.qkv_input.append(AmaxState[FP8_SPEC](ctx))
                    self.qkv_weight.append(AmaxState[FP8_SPEC](ctx))
                    self.qkv_doutput.append(AmaxState[FP8_SPEC](ctx))
                    self.attn_proj_input.append(AmaxState[FP8_SPEC](ctx))
                    self.attn_proj_weight.append(AmaxState[FP8_SPEC](ctx))
                    self.attn_proj_doutput.append(AmaxState[FP8_SPEC](ctx))
                    self.fc_input.append(AmaxState[FP8_SPEC](ctx))
                    self.fc_weight.append(AmaxState[FP8_SPEC](ctx))
                    self.fc_doutput.append(AmaxState[FP8_SPEC](ctx))
                    self.proj_input.append(AmaxState[FP8_SPEC](ctx))
                    self.proj_weight.append(AmaxState[FP8_SPEC](ctx))
                    self.proj_doutput.append(AmaxState[FP8_SPEC](ctx))


def _gpt2_hyperparameters(depth: Int) raises -> Tuple[Int, Int]:
    """GPT-2 (channels, num_heads) for a given depth. Mirrors llm.c."""
    if depth == 6:
        return (384, 6)  # (unofficial) gpt2-tiny (30M)
    elif depth == 12:
        return (768, 12)  # gpt2 (124M)
    elif depth == 24:
        return (1024, 16)  # gpt2-medium (350M)
    elif depth == 36:
        return (1280, 20)  # gpt2-large (774M)
    elif depth == 48:
        return (1600, 25)  # gpt2-xl (1558M)
    elif depth == 60:
        return (1920, 30)  # (unofficial) 2.7B
    elif depth == 72:
        return (2880, 30)  # (unofficial) 7.3B
    elif depth == 84:
        return (3456, 36)  # (unofficial) 12.2B
    raise Error("Unsupported GPT-2 depth: " + String(depth))


def _gpt3_hyperparameters(channels: Int) raises -> Tuple[Int, Int]:
    """GPT-3 (depth, head_size) for a given channel count. Mirrors llm.c."""
    if channels == 384:
        return (6, 64)  # (unofficial) gpt3-tiny (31M)
    elif channels == 768:
        return (12, 64)  # gpt3-small (125M)
    elif channels == 1024:
        return (24, 64)  # gpt3-medium (350M)
    elif channels == 1536:
        return (24, 96)  # gpt3-large (760M)
    elif channels == 2048:
        return (24, 128)  # gpt3-xl (1.3B)
    elif channels == 2560:
        return (32, 80)  # gpt3-2.7B
    elif channels == 4096:
        return (32, 128)  # gpt3-6.7B
    elif channels == 5140:
        return (40, 128)  # gpt3-13B
    elif channels == 12288:
        return (96, 128)  # gpt3 (175B)
    raise Error("Unsupported GPT-3 channels: " + String(channels))


def parse_model_descriptor(descriptor: String) raises -> GPT2Config:
    """Build a randomly-initializable GPT2Config from a model descriptor.

    Supported descriptors (matching llm.c's gpt_build_from_descriptor):
      - "dX"       legacy GPT-2 with depth X, e.g. "d12"
      - "gpt2:dX"  explicit GPT-2 with depth X, e.g. "gpt2:d48"
      - "gpt3:cX"  GPT-3 with channel count X, e.g. "gpt3:c768"
    """
    var num_layer: Int
    var channels: Int
    var num_heads: Int
    var max_seq_len: Int

    if descriptor.startswith("gpt2:d"):
        num_layer = atol(descriptor[byte=6:])
        var ch_nh = _gpt2_hyperparameters(num_layer)
        channels = ch_nh[0]
        num_heads = ch_nh[1]
        max_seq_len = 1024
    elif descriptor.startswith("gpt3:c"):
        channels = atol(descriptor[byte=6:])
        var d_hs = _gpt3_hyperparameters(channels)
        num_layer = d_hs[0]
        var head_size = d_hs[1]
        if channels % head_size != 0:
            raise Error("GPT-3 channels not divisible by head size")
        num_heads = channels // head_size
        # NOTE: GPT-3 uses a context length of 2048 tokens (vs 1024 for GPT-2).
        max_seq_len = 2048
    elif descriptor.startswith("d"):
        num_layer = atol(descriptor[byte=1:])
        var ch_nh = _gpt2_hyperparameters(num_layer)
        channels = ch_nh[0]
        num_heads = ch_nh[1]
        max_seq_len = 1024
    else:
        raise Error("Unsupported model descriptor: " + descriptor)

    if num_layer <= 0:
        raise Error("Invalid depth in model descriptor: " + descriptor)

    return GPT2Config(
        max_seq_len=max_seq_len,
        vocab_size=SCRATCH_VOCAB_SIZE,
        num_layer=num_layer,
        num_heads=num_heads,
        channels=channels,
        padded_vocab_size=SCRATCH_PADDED_VOCAB_SIZE,
    )


# ===----------------------------------------------------------------------=== #
# Exact in-process device-memory accounting (LLMM_MEM_REPORT)
# ===----------------------------------------------------------------------=== #
#
# `nvidia-smi --query-gpu=memory.used` — what scripts/benchmark_zero.py samples —
# reports the CUDA *context's committed* footprint, which the DeviceContext
# caching allocator grows in coarse chunks (~256 MiB on this box). A structural
# change that removes, say, 150 MiB of resident buffers therefore frequently
# moves that reading by exactly zero: the freed bytes come out of slack inside an
# already-committed chunk. See docs/ai/zero_stage3_param_streaming_2026-07-14.md
# and docs/ai/zero_grad_bucketing_design_2026-07-14.md.
#
# The trainer, however, knows exactly what it asked for. Every long-lived device
# allocation is held in a `DeviceBuffer` field, and `len(buf)` is that buffer's
# element count, so `len(buf) * size_of[dtype]()` is an exact, quantization-free
# byte count. `GPT2.memory_report_json` sums those by buffer class and emits one
# machine-readable line per rank. Because it reads the live buffer objects rather
# than re-deriving sizes, it stays correct automatically when an allocation's
# size expression changes — that is the whole point of the instrument.
#
# Gated on the `LLMM_MEM_REPORT` environment variable so ordinary runs print
# nothing and pay nothing.


@always_inline
def _mem_bytes[dt: DType](b: DeviceBuffer[dt]) -> Int:
    """Exact device bytes held by `b`: element count times element size."""
    return len(b) * size_of[dt]()


@always_inline
def _mem_kv(name: StaticString, value: Int) -> String:
    """One `"name":value` JSON pair (integers only — no escaping needed)."""
    return '"' + String(name) + '":' + String(value)


@always_inline
def _mem_mark[
    dt: DType
](mut names: List[String], b: DeviceBuffer[dt], name: StaticString):
    """Record `name` when `b` is a placeholder rather than a live buffer.

    Every buffer field on `GPT2` is always constructed, so a configuration that
    does not use one leaves it at the struct's 1-element placeholder size (the
    codebase's own convention — see the `master_buf` and `grad_pool_buf` field
    comments). Byte counts alone therefore cannot distinguish "this buffer was
    eliminated" from "this buffer is genuinely tiny": both read as a handful of
    bytes. That distinction is not cosmetic. A change that stops allocating a
    buffer at all is a different result from one that shrinks it, and the report
    should be able to say so without the reader inferring it from a suspicious
    4-byte entry.
    """
    if len(b) <= 1:
        names.append(String(name))


@always_inline
def _mem_act_bytes[dt: DType](sizes: List[Int], idx: Int) -> Int:
    """Exact bytes of ONE activation tensor inside the shared activation buffer.

    Activation tensors are not separate allocations — they are slices of one big
    `acts_buf`, so there is no `DeviceBuffer` to measure and the size has to come
    from the model's own size table. This is the one place the accounting reads a
    size table instead of a live buffer; the table is what `point_activations`
    actually carved the buffer up with, so it is still a description of reality
    rather than a re-derivation of an allocation expression.

    Returns 0 when the table has not been populated yet — activations are sized
    on the first forward, so at the `post_alloc` phase there is genuinely nothing
    to report.
    """
    if idx >= len(sizes):
        return 0
    return sizes[idx] * size_of[dt]()


@always_inline
def _mem_str_array(names: List[String]) -> String:
    """A `List[String]` as a JSON array literal."""
    var s = String("[")
    for i in range(len(names)):
        if i > 0:
            s += ","
        s += '"' + names[i] + '"'
    s += "]"
    return s


# `recompute` enables activation (gradient) checkpointing: when True, the
# per-layer MLP activations fch (pre-GELU) and fch_gelu (post-GELU) are not
# persisted across the forward/backward boundary. They collapse to a single
# scratch slot that the forward fills and the backward rematerializes by
# re-running the same fused FC matmul (matmul_fwd[use_gelu=True]) from the
# still-resident ln_2. This reuses the forward's fused-GELU kernel and drops the
# two largest per-layer activation buffers (each B*T*4C), trading one FC GEMM
# per layer in backward for the memory. That activation-memory cut is what makes
# ZeRO-3 tractable (ZeRO-3 shards params/grads/optimizer but not activations).
@fieldwise_init
struct MuonSlot(Copyable, Movable):
    """One Muon matrix (group k, layer l) and where it lives in the owner space.

    `owner_idx = owner * S + local_off`: its index in the conceptual owner
    vector of W shards of S elements each (see `_build_muon_ownership`)."""

    var k: Int
    var l: Int
    var flat_off: Int  # offset in the flat parameter buffer
    var len: Int
    var owner: Int
    var local_off: Int  # offset inside the owner's shard
    var owner_idx: Int


@fieldwise_init
struct AdamSeg(Copyable, Movable):
    """A nonempty intersection of this rank's flat optimizer shard with one of
    the AdamW ranges (`_adamw_ranges`). `shard_rel` indexes the shard-sized
    m / master / grad-shard buffers, `compact_off` the compact Muon `v`."""

    var flat_start: Int
    var len: Int
    var shard_rel: Int
    var compact_off: Int


def master_dst_offset(
    segs: List[AdamSeg],
    a: Int,
    b: Int,
    lo: Int,
    compact: Bool,
    cap: Int,
) raises -> Int:
    """Index in the fp32 master buffer of flat parameter `a`, for a write of
    `[a, b)` that must stay inside one AdamW segment. Shard-relative `a - lo`
    unless the master is compact (sharded Muon, `_trim_flat_m_master`): then
    `compact_off + (a - flat_start)` of the segment holding `[a, b)`. Raises
    if no segment holds the range or the write would pass `cap` elements, so
    an out-of-bounds device write cannot happen silently."""
    var dst = a - lo
    if compact:
        var found = False
        for k in range(len(segs)):
            if (
                a >= segs[k].flat_start
                and b <= segs[k].flat_start + segs[k].len
            ):
                dst = segs[k].compact_off + (a - segs[k].flat_start)
                found = True
                break
        if not found:
            raise Error("master_dst_offset: range not inside an AdamW segment")
    if dst < 0 or dst + (b - a) > cap:
        raise Error(
            "master_dst_offset: master write out of bounds (dst="
            + String(dst)
            + " n="
            + String(b - a)
            + " cap="
            + String(cap)
            + ")"
        )
    return dst


struct GPT2[
    target: StaticString,
    CT: CompilationTarget,
    WORLD_SIZE: Int = 1,
    recompute: Bool = False,
]:
    # DeviceContext is parametric on its CompilationTarget (MAX 26.8): the CPU
    # path stores a distinct type from the GPU path, so the struct carries CT
    # (CPU_CTX_TARGET for target "cpu", GPU_CTX_TARGET otherwise).
    var ctx: DeviceContext[Self.CT]
    var config: GPT2Config

    # Buffer objects managing physical memory lifetimes
    var params_buf: DeviceBuffer[GPT2_DTYPE]
    var grads_buf: DeviceBuffer[GPT2_DTYPE]
    var m_buf: DeviceBuffer[MASTER_DTYPE]
    var v_buf: DeviceBuffer[MASTER_DTYPE]
    # fp32 master copy of the weights (size #params) for bf16/fp8 training; a
    # size-1 placeholder under fp32, where the params are their own master.
    var master_buf: DeviceBuffer[MASTER_DTYPE]
    # QK-clip: [L*NH] fp32 per-head max attention logit. `head_max_fwd_buf` is
    # written by every forward (zeroed at its start); backward folds it into
    # `head_max_buf`, the max over the current optimizer step's training
    # micro-steps. Eval/generation forwards never run backward, so they never
    # reach the step max.
    var head_max_buf: DeviceBuffer[DType.float32]
    var head_max_fwd_buf: DeviceBuffer[DType.float32]
    var acts_buf: DeviceBuffer[GPT2_DTYPE]
    var grad_acts_buf: DeviceBuffer[GPT2_DTYPE]
    # fp32 statistics/losses, split out from the main (param-precision) acts.
    var acts_stats_buf: DeviceBuffer[StatsDType]
    var grad_acts_stats_buf: DeviceBuffer[StatsDType]
    var inputs_buf: HostBuffer[DType.int32]
    var targets_buf: HostBuffer[DType.int32]
    # Device-resident copies of the token/target indices. On Metal a HostBuffer
    # pointer read from inside a GPU kernel silently returns zeros (the encoder
    # would then embed token 0 everywhere and the classifier would score against
    # target 0), so the GPU kernels must read these device buffers, uploaded via
    # enqueue_copy each forward. On CPU these are size-1 placeholders (the host
    # buffers are read directly).
    var inputs_dev_buf: DeviceBuffer[DType.int32]
    var targets_dev_buf: DeviceBuffer[DType.int32]
    var bucket_info_buf: HostBuffer[DType.int32]
    var workload_indices_buf: HostBuffer[DType.int32]
    # Device-resident copies of bucket_info / workload_indices. On Metal a
    # HostBuffer pointer read from inside a GPU kernel silently returns zeros,
    # so the wte-backward GPU kernel must read these device copies instead.
    var bucket_info_dev_buf: DeviceBuffer[DType.int32]
    var workload_indices_dev_buf: DeviceBuffer[DType.int32]
    # Row-sparse wte (encoder half of ZeRO roadmap item 1). Per micro-step the
    # batch names at most B*T of wte's 50304 rows, so the encoder's gradient
    # bucket and (under ZeRO-3) its parameter gather move only those rows.
    # `enc_bitmap_buf` is this rank's token-presence bitmap; `enc_bitmap_union_buf`
    # is the OR across ranks — the collectives demand identical range lists on
    # every rank and each rank sees a different batch, so the union is what all
    # ranks agree on. See llmm/encoder.mojo's "Encoder Row Map" section.
    var enc_bitmap_buf: HostBuffer[DType.uint32]
    var enc_bitmap_union_buf: HostBuffer[DType.uint32]
    var enc_row_of_token_buf: HostBuffer[DType.int32]
    var losses_host_buf: HostBuffer[StatsDType]
    var logits_host_buf: HostBuffer[GPT2_DTYPE]
    # Persistent scratch for calculate_grad_norm's GPU reduction (per-block
    # partial sums + the 1-element host readback). Sized once in
    # allocate_optimizer_moments (grid_x is fixed by num_sm/BLOCK_SIZE, not by
    # anything that changes step to step) and reused every step instead of
    # calling enqueue_create_buffer/enqueue_create_host_buffer per call.
    var grad_norm_out_buf: DeviceBuffer[DType.float32]
    var grad_norm_host_buf: HostBuffer[DType.float32]
    # grad_norm_out_buf's element count (grid_x), cached alongside it so
    # calculate_grad_norm doesn't re-query the GPU's SM count every step.
    var grad_norm_grid_x: Int

    # Model weights and their sizes
    var params: ParameterTensors[GPT2_DTYPE]
    var param_sizes: List[Int]
    var params_memory: MutMemPtr[GPT2_DTYPE]
    var num_parameters: Int

    # Gradients of the weights
    var grads: ParameterTensors[GPT2_DTYPE]
    var grads_memory: MutMemPtr[GPT2_DTYPE]

    # ZeRO-2/3 bucketed-backward gradient buffers (only allocated for
    # WORLD_SIZE > 1 and zero_stage >= 2; otherwise 1-element placeholders).
    # `grad_pool` is a small reused buffer holding one gradient *bucket* at a
    # time as backward produces it (the largest simultaneous bucket is
    # wte+wpe ~150 MB fp32, or one transformer layer ~27 MB). `grad_shard` is
    # the persistent optimizer-sized reduced-shard accumulator that AdamW
    # consumes: each bucket is reduce-scattered (and += accumulated across
    # grad-accum micro-steps) into it during backward. Peak gradient residency
    # becomes O(pool + shard) instead of O(full model). See
    # docs/ai/zero_grad_bucketing_design_2026-07-14.md.
    var grad_pool_buf: DeviceBuffer[GPT2_DTYPE]
    var grad_pool_memory: MutMemPtr[GPT2_DTYPE]
    var grad_pool_elems: Int
    var grad_shard_buf: DeviceBuffer[GPT2_DTYPE]
    var grad_shard_memory: MutMemPtr[GPT2_DTYPE]

    # Buffers for AdamW (always fp32, independent of the parameter precision).
    var m_memory: MutMemPtr[MASTER_DTYPE]
    var v_memory: MutMemPtr[MASTER_DTYPE]
    var master_memory: MutMemPtr[MASTER_DTYPE]
    var head_max_memory: MutMemPtr[DType.float32]
    var head_max_fwd_memory: MutMemPtr[DType.float32]
    # ROTARY only: fp32 [cos | sin] table, each [rotary_rows, head_dim/4].
    var rotary_table_buf: DeviceBuffer[DType.float32]
    var rotary_table: MutMemPtr[DType.float32]
    var rotary_rows: Int
    var qk_clip_tau: Float32  # <= 0 disables QK-clip
    # Record the per-head max attention logit (qk_max()) even when no clip is
    # applied (tau <= 0): the QK-norm measurement. Implied by tau > 0.
    var qk_track: Bool
    # q is multiplied by attn_scale * sqrt(head_dim) after the (optional) QK-norm
    # so the kernels' fixed 1/sqrt(head_dim) yields attn_scale. 1.0 = default.
    var attn_q_mul: Float32
    # WORLD_SIZE > 1: `head_max_buf` already holds the cross-rank max for this
    # step (set by _qk_sync_head_max, cleared by the backward fold), and the
    # clip was already applied inside the sharded Muon update().
    var qk_head_max_global: Bool
    var qk_clip_applied: Bool

    # Optimizer selection: 0 = AdamW everywhere, 1 = Muon on the 2-D block
    # matrices (Q/K/V, attn-proj, fc, proj) with AdamW on everything else.
    # Muon reuses `m_memory` as its momentum buffer. See `enable_muon`.
    var optimizer_kind: Int
    var muon_momentum: Float32
    # Muon only: multiplier on the scheduler lr for the AdamW-managed ranges
    # (wte, wpe, LayerNorm, biases); the Muon matrices keep the scheduler lr.
    var adam_lr_mult: Float32
    var muon_groups: List[MuonGroup]
    # Muon only: v (AdamW second moment) is compact -- just the AdamW-owned
    # ranges, concatenated. v_compact_bases[k] is range k's offset in v_memory;
    # v_num_parameters is its length. AdamW: v is full-size (== optimizer_num_parameters).
    var v_compact_bases: List[Int]
    var v_num_parameters: Int
    # Sharded Muon (WORLD_SIZE > 1, zero_stage >= 1): matrix-granular ownership
    # with owner-local buffers; see docs/ai/zero_sharded_muon_design_*.md.
    # muon_slots lists all 6L matrices in (k, l) order; muon_owned_groups are
    # this rank's <= 6 owner-space groups; muon_shard_elems is S (the per-rank
    # owner shard size) and muon_owned_elems is O_r <= S. The four buffers are
    # S-element (1-element placeholders until enable_muon allocates them).
    var muon_slots: List[MuonSlot]
    var muon_owned_groups: List[MuonGroup]
    var muon_shard_elems: Int
    var muon_owned_elems: Int
    var muon_p_buf: DeviceBuffer[GPT2_DTYPE]
    var muon_p_memory: MutMemPtr[GPT2_DTYPE]
    var muon_g_buf: DeviceBuffer[GPT2_DTYPE]
    var muon_g_memory: MutMemPtr[GPT2_DTYPE]
    var muon_m_buf: DeviceBuffer[MASTER_DTYPE]
    var muon_m_memory: MutMemPtr[MASTER_DTYPE]
    var muon_master_buf: DeviceBuffer[MASTER_DTYPE]
    var muon_master_memory: MutMemPtr[MASTER_DTYPE]

    # Activations of the model, and their sizes
    var acts: ActivationTensors[GPT2_DTYPE]
    var act_sizes: List[Int]
    var acts_memory: MutMemPtr[GPT2_DTYPE]
    var acts_stats_memory: MutMemPtr[StatsDType]
    var num_activations: Int

    # Gradients of the activations
    var grad_acts: ActivationTensors[GPT2_DTYPE]
    # Same shape as `act_sizes`, but on GPU builds the three tensors that are
    # dead on the GPU backward path (`fch`, `logits`, `att_probs` — see the
    # per-tensor trace above `zero_gradients`) are sized to 0, shrinking
    # `grad_acts_buf` by ~1.9 GB. On CPU this stays identical to `act_sizes`
    # (the CPU `matmul_d_weight_bwd` path reads the `fch`/`logits` scratch
    # args; `att_probs` is unused on both targets but kept full-size on CPU
    # for simplicity/symmetry).
    var grad_act_sizes: List[Int]
    var grad_acts_memory: MutMemPtr[GPT2_DTYPE]
    var grad_acts_stats_memory: MutMemPtr[StatsDType]
    var num_grads: Int

    # Shared per-tensor fp8 delayed-scaling state (see `Fp8State`'s docstring
    # above). Always declared (mirrors `master_buf`'s USE_BF16 convention);
    # populated only under PRECISION == "fp8" (empty lists otherwise).
    var fp8_state: Fp8State

    # Runstate Configurations
    var batch_size: Int  # The batch size of the current forward pass (Our B).
    var seq_len: Int  # The sequence length of the current forward pass (Our T).
    var inputs: MutMemPtr[
        DType.int32
    ]  # The input tokens for the current forward pass.
    var targets: MutMemPtr[
        DType.int32
    ]  # The target tokens for the current forward pass.
    # Device-resident token/target pointers for GPU kernels (see *_dev_buf).
    var inputs_dev: MutMemPtr[DType.int32]
    var targets_dev: MutMemPtr[DType.int32]
    var bucket_info: MutMemPtr[DType.int32]
    var workload_indices: MutMemPtr[DType.int32]
    var bucket_info_dev: MutMemPtr[DType.int32]
    var workload_indices_dev: MutMemPtr[DType.int32]
    var num_wte_buckets: Int
    var wte_bucket_capacity: Int
    # Row-sparse wte state, rebuilt every micro-step by build_encoder_buckets.
    var enc_bitmap: MutMemPtr[DType.uint32]
    var enc_bitmap_union: MutMemPtr[DType.uint32]
    var enc_row_of_token: MutMemPtr[DType.int32]
    var enc_row_sparse: Bool
    # True when the LM head reads `wte` (always, in the tied build). The untied
    # build sets it only for the tie phase of -untie_at and the idle-head test
    # hook: the 17th tensor then exists, is loaded, saved and sharded, but is
    # idle (no forward, no gradient, no optimizer update). See `_head_t`.
    var head_tied: Bool
    # -l_head: lr multiplier of the untied head's AdamW range; < 0 = same as
    # `adam_lr_mult` (the other AdamW ranges).
    var head_lr_mult: Float32
    # -untie_at: step s_u at which the head is untied (> 0: tied phase until
    # then; 0: untied from construction; -1: never). The head's Adam step
    # counter is `t - untie_step` (see `_head_adam_step`).
    var untie_step: Int
    # The model .bin being loaded carries its own head block (version 13/15).
    var file_untied: Bool
    var enc_num_rows: Int
    var enc_run_first: List[Int]
    var enc_run_len: List[Int]
    var mean_loss: Float32  # The mean loss for the current forward pass.
    var checkpoint_path: String  # The path to the checkpoint file.

    # Memory allocation tracking flags
    var has_allocated_params: Bool
    var has_allocated_acts: Bool
    var has_allocated_grads: Bool
    var has_allocated_optimizer_moments: Bool

    # Test-only fault injection (CPU target): when True, the CPU queue is
    # stalled in front of each async write that a synchronous host kernel
    # later reads, so a missing ctx.synchronize() loses its race every time
    # instead of ~1 in thousands. Always False outside tests. See
    # llmm.memory.stall_cpu_queue and tests/test_cpu_queue_ordering.mojo.
    var debug_stall_cpu_queue: Bool

    # Cache management
    var kv_cache: KVCache

    # Sharding and parallelism
    var zero_ctx: ZeroContext[Self.target, Self.WORLD_SIZE, Self.CT]
    var optimizer_num_parameters: Int
    var padded_num_parameters: Int

    # ZeRO-3 parameter streaming. When `z3_streaming` is set (only when
    # zero_stage >= 3, WORLD_SIZE > 1, and a real coordinator is attached), the
    # full parameter buffer is NOT resident: `params_buf`/`params_memory` hold
    # only this rank's flat shard `[rank*opt, (rank+1)*opt)` at local offset 0,
    # and forward/backward gather each transformer layer's tensors just-in-time
    # into `param_window_buf` (and the embedding/head tensors once per step into
    # `embed_window_buf`), re-pointing `self.params.*` at the windows. This drops
    # resident params from the full ~padded_num_parameters to
    # shard + one-layer + embed. Without a coordinator (the CPU equivalence
    # harness) streaming stays off and params remain fully resident, so that
    # path is unchanged.
    var z3_streaming: Bool
    var param_window_buf: DeviceBuffer[GPT2_DTYPE]
    var embed_window_buf: DeviceBuffer[GPT2_DTYPE]
    # LM-head vocab-tile gather window, allocated only under
    # `Z3_WTE_ONDEMAND` (otherwise a 1-element stub): holds one tile's wte rows
    # while its forward/backward GEMM runs, instead of keeping all V_p rows in
    # `embed_window_buf` for the whole step.
    var wte_tile_buf: DeviceBuffer[GPT2_DTYPE]
    # Chunked cross-entropy carry (LM_HEAD_CHUNKED_CE only; a 1-element stub
    # otherwise). Three fp32 vectors of B*T laid out back to back: the running
    # per-row softmax max, the running sum-exp, and the target column's logit.
    # This 3*B*T*4 B = 384 KiB at B=32,T=1024 is the ENTIRE state that has to
    # survive from forward to backward in place of a 6.1 GiB logits buffer.
    var ce_stats_buf: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        checkpoint_path: String,
        rank: Int,
        zero_stage: Int,
        ctx: DeviceContext[Self.CT],
        cpu_coordinator_ptr: Optional[
            Pointer[CpuCoordinator, MutUntrackedOrigin]
        ] = None,
    ) raises:
        self.ctx = ctx
        self.checkpoint_path = checkpoint_path
        self.has_allocated_params = False
        self.has_allocated_acts = False
        self.has_allocated_grads = False
        self.has_allocated_optimizer_moments = False
        self.debug_stall_cpu_queue = False
        self.kv_cache = KVCache()
        self.zero_ctx = ZeroContext[Self.target, Self.WORLD_SIZE, Self.CT](
            rank, zero_stage, ctx, cpu_coordinator_ptr
        )
        self.optimizer_num_parameters = 0
        self.padded_num_parameters = 0

        self.config = GPT2Config(
            max_seq_len=0,
            vocab_size=0,
            num_layer=0,
            num_heads=0,
            channels=0,
            padded_vocab_size=0,
        )
        # Trivial placeholder (num_layer=0 -> no AmaxState instances, no GPU
        # kernel launches even in an fp8 build): definite-initialization
        # requires every field set before the first `self.<method>()` call
        # below (`self.allocate_parameters`/etc.), mirroring `self.config`'s
        # own placeholder-then-real-value pattern immediately above. Replaced
        # with the real, per-layer-populated container once `self.config` is
        # finalized (see below, after the checkpoint/safetensors/from-scratch
        # branches and `self.allocate_gradients()`).
        self.fp8_state = Fp8State(0, ctx)

        var NULL_DTYPE_PTR = MutMemPtr[GPT2_DTYPE].unsafe_dangling()
        var NULL_MASTER_PTR = MutMemPtr[MASTER_DTYPE].unsafe_dangling()
        var NULL_INT32_PTR = MutMemPtr[DType.int32].unsafe_dangling()

        self.params_memory = NULL_DTYPE_PTR
        self.grads_memory = NULL_DTYPE_PTR
        self.grad_pool_memory = NULL_DTYPE_PTR
        self.grad_pool_elems = 0
        self.grad_shard_memory = NULL_DTYPE_PTR
        self.m_memory = NULL_MASTER_PTR
        self.v_memory = NULL_MASTER_PTR
        self.master_memory = NULL_MASTER_PTR
        self.optimizer_kind = 0
        self.muon_momentum = Float32(0.95)
        self.adam_lr_mult = Float32(1.0)
        self.muon_groups = List[MuonGroup]()
        self.v_compact_bases = List[Int]()
        self.v_num_parameters = 0
        self.muon_slots = List[MuonSlot]()
        self.muon_owned_groups = List[MuonGroup]()
        self.muon_shard_elems = 0
        self.muon_owned_elems = 0
        self.muon_p_memory = NULL_DTYPE_PTR
        self.muon_g_memory = NULL_DTYPE_PTR
        self.muon_m_memory = NULL_MASTER_PTR
        self.muon_master_memory = NULL_MASTER_PTR
        self.head_max_memory = NULL_MASTER_PTR
        self.head_max_fwd_memory = NULL_MASTER_PTR
        self.rotary_table = NULL_MASTER_PTR
        self.rotary_rows = 0
        self.qk_clip_tau = 0.0
        self.qk_track = False
        self.attn_q_mul = 1.0
        self.qk_head_max_global = False
        self.qk_clip_applied = False
        self.acts_memory = NULL_DTYPE_PTR
        self.grad_acts_memory = NULL_DTYPE_PTR
        self.acts_stats_memory = NULL_MASTER_PTR
        self.grad_acts_stats_memory = NULL_MASTER_PTR
        self.inputs = NULL_INT32_PTR
        self.targets = NULL_INT32_PTR
        self.inputs_dev = NULL_INT32_PTR
        self.targets_dev = NULL_INT32_PTR
        self.bucket_info = NULL_INT32_PTR
        self.workload_indices = NULL_INT32_PTR
        self.bucket_info_dev = NULL_INT32_PTR
        self.workload_indices_dev = NULL_INT32_PTR
        self.num_wte_buckets = 0
        self.wte_bucket_capacity = 0

        var NULL_UINT32_PTR = MutMemPtr[DType.uint32].unsafe_dangling()
        self.enc_bitmap = NULL_UINT32_PTR
        self.enc_bitmap_union = NULL_UINT32_PTR
        self.enc_row_of_token = NULL_INT32_PTR
        self.enc_row_sparse = False
        # Untied build: the head trains from construction. The tie phase
        # (-untie_at) and the idle-head test hook set this True again.
        self.head_tied = not UNTIED_HEAD
        self.head_lr_mult = Float32(-1.0)
        self.untie_step = 0
        self.file_untied = False
        self.enc_num_rows = 0
        self.enc_run_first = List[Int]()
        self.enc_run_len = List[Int]()

        self.num_parameters = 0
        self.num_activations = 0
        self.num_grads = 0
        self.batch_size = 0
        self.seq_len = 0
        self.mean_loss = -1.0  # -1.0 designates no loss has been computed yet.

        self.params = ParameterTensors[GPT2_DTYPE]()
        self.grads = ParameterTensors[GPT2_DTYPE]()
        self.acts = ActivationTensors[GPT2_DTYPE]()
        self.grad_acts = ActivationTensors[GPT2_DTYPE]()

        self.z3_streaming = False
        self.param_window_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.embed_window_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.wte_tile_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.ce_stats_buf = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.params_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.grads_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.grad_pool_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.grad_shard_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.m_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](1)
        self.v_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](1)
        self.master_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](1)
        self.muon_p_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.muon_g_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.muon_m_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](1)
        self.muon_master_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](1)
        self.head_max_buf = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.head_max_fwd_buf = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.rotary_table_buf = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.acts_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.grad_acts_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](1)
        self.acts_stats_buf = self.ctx.enqueue_create_buffer[StatsDType](1)
        self.grad_acts_stats_buf = self.ctx.enqueue_create_buffer[StatsDType](1)
        self.inputs_buf = self.ctx.enqueue_create_host_buffer[DType.int32](1)
        self.targets_buf = self.ctx.enqueue_create_host_buffer[DType.int32](1)
        self.inputs_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.targets_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.bucket_info_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](
            1
        )
        self.workload_indices_dev_buf = self.ctx.enqueue_create_buffer[
            DType.int32
        ](1)
        self.bucket_info_buf = self.ctx.enqueue_create_host_buffer[DType.int32](
            1
        )
        self.workload_indices_buf = self.ctx.enqueue_create_host_buffer[
            DType.int32
        ](1)
        self.enc_bitmap_buf = self.ctx.enqueue_create_host_buffer[DType.uint32](
            1
        )
        self.enc_bitmap_union_buf = self.ctx.enqueue_create_host_buffer[
            DType.uint32
        ](1)
        self.enc_row_of_token_buf = self.ctx.enqueue_create_host_buffer[
            DType.int32
        ](1)
        self.grad_norm_out_buf = self.ctx.enqueue_create_buffer[DType.float32](
            1
        )
        self.grad_norm_host_buf = self.ctx.enqueue_create_host_buffer[
            DType.float32
        ](1)
        self.grad_norm_grid_x = 1
        self.losses_host_buf = self.ctx.enqueue_create_host_buffer[StatsDType](
            1
        )
        self.logits_host_buf = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            1
        )
        self.ctx.synchronize()

        self.param_sizes = List[Int]()
        for _ in range(NUM_PARAMETER_TENSORS):
            self.param_sizes.append(0)

        self.act_sizes = List[Int]()
        for _ in range(NUM_ACTIVATION_TENSORS):
            self.act_sizes.append(0)

        self.grad_act_sizes = List[Int]()
        for _ in range(NUM_ACTIVATION_TENSORS):
            self.grad_act_sizes.append(0)

        # Two ways to initialize the model, mirroring llm.c's main():
        #  - `checkpoint_path` ends with ".bin": load config + weights from a
        #     checkpoint file (e.g. gpt2_124M.bin).
        #  - otherwise it is a model descriptor (e.g. "d12", "gpt2:d48",
        #    "gpt3:c768"): derive the config and random-init the weights so the
        #    run trains from scratch with PyTorch-identical initial conditions.
        if self.checkpoint_path.endswith(".bin"):
            var model_file = open(self.checkpoint_path, "r")
            var model_header = heap_alloc[Int32](256)
            read_and_copy[DType.int32](model_file, model_header, 256)

            var init_flags = Int(model_header.unsafe_load(MODEL_FLAGS_SLOT))
            var model_magic = model_header.unsafe_load(0)
            if model_magic != GPT2_MAGIC and model_magic != GPT2_MAGIC_LEGACY:
                print("Bad magic number in header: " + String(model_magic))
                model_header.unsafe_free()
                raise Error("GPT2 error: Invalid magic number in header")
            # llm.c's version convention: 3 => fp32 params, 5 => bf16 params.
            comptime EXPECTED_VERSION = 5 if GPT2_DTYPE == DType.bfloat16 else 3
            # Untied-head files (version + 10) are accepted only by the untied
            # build; the tied build refuses them rather than dropping the head.
            var file_version = Int(model_header.unsafe_load(1))
            comptime if UNTIED_HEAD:
                self.file_untied = file_version == EXPECTED_VERSION + 10
            if file_version != EXPECTED_VERSION and not self.file_untied:
                print(
                    "Bad version in header: "
                    + String(model_header.unsafe_load(1))
                )
                model_header.unsafe_free()
                raise Error("GPT2 error: Invalid version in header")
            check_arch_flags(self.checkpoint_path, init_flags, False)
            if self.zero_ctx.rank == 0:
                var note = unflagged_init_note(self.checkpoint_path, init_flags)
                if note != "":
                    print(note)

            self.config = GPT2Config(
                max_seq_len=Int(model_header.unsafe_load(2)),
                vocab_size=Int(model_header.unsafe_load(3)),
                num_layer=Int(model_header.unsafe_load(4)),
                num_heads=Int(model_header.unsafe_load(5)),
                channels=Int(model_header.unsafe_load(6)),
                padded_vocab_size=Int(model_header.unsafe_load(7)),
            )
            model_header.unsafe_free()

            self.allocate_parameters(model_file^)
        elif self.checkpoint_path.endswith(".safetensors"):
            # HuggingFace-exported checkpoint (see scripts/export_to_hf.py).
            # Config lives in a sibling config.json, not in the safetensors
            # header itself.
            var safetensors_path = self.checkpoint_path
            var slash_idx = safetensors_path.rfind("/").or_else(-1)
            var config_dir = String(
                safetensors_path[byte=0:slash_idx]
            ) if slash_idx >= 0 else String(".")
            var checkpoint_config = read_hf_gpt2_config(
                config_dir + "/config.json"
            )
            self.config = GPT2Config(
                max_seq_len=checkpoint_config.max_seq_len,
                vocab_size=checkpoint_config.vocab_size,
                num_layer=checkpoint_config.num_layer,
                num_heads=checkpoint_config.num_heads,
                channels=checkpoint_config.channels,
                padded_vocab_size=checkpoint_config.padded_vocab_size,
            )
            # Architecture: a stock "gpt2" export is the plain model; the
            # rotary / QK-norm export says so as model_type "llm_mojo_gpt2"
            # plus its flags word (header slot 20), and gets the same
            # refusal as a flagged .bin. Anything else is not ours to load.
            var hf_cfg = config_dir + "/config.json"
            var hf_arch = read_hf_arch(hf_cfg)
            check_hf_arch(hf_cfg, hf_arch)
            if self.zero_ctx.rank == 0:
                var note = unflagged_init_note(hf_cfg, hf_arch.arch_flags)
                if note != "":
                    print(note)
            self.allocate_parameters_from_safetensors(
                safetensors_path, hf_arch.arch_flags
            )
            if hf_arch.attn_scale > 0.0:
                self.set_attn_scale(Float32(hf_arch.attn_scale))
        else:
            # Build config from the descriptor and random-init the weights.
            self.config = parse_model_descriptor(self.checkpoint_path)
            self.allocate_parameters_random()

        # Row-sparse wte rides on the same condition as gradient bucketing
        # (ZeRO-2/3 at WORLD_SIZE > 1): those are exactly the stages where the
        # encoder's gradient goes through the pool + reduce-scatter path rather
        # than a full dense grads buffer. Must be set before
        # `allocate_gradients` so the pool is sized for a row chunk.
        self.enc_row_sparse = self._use_bucketing()
        self.allocate_gradients()

        # fp8 delayed-scaling state: one AmaxState per GEMM operand site per
        # layer. Config is finalized by all three branches above, so
        # config.num_layer is valid here. See `Fp8State`'s module comment for
        # why this is unconditional (empty lists, no GPU work, under
        # bf16/fp32/fp4 — the ctor's population loop is itself `comptime if
        # PRECISION == "fp8":` gated).
        self.fp8_state = Fp8State(self.config.num_layer, ctx)

        self.allocate_optimizer_moments()

        # ZeRO-3 parameter streaming: the parameter buffer was already allocated
        # shard-only by the allocation path (see `_z3_finalize_params`); now that
        # the optimizer master copy is seeded, allocate the per-layer / embedding
        # gather windows. `z3_streaming` was set by the allocation path.
        if self.z3_streaming:
            self._z3_alloc_windows()

        # Activations and activation gradients keep the empty placeholders set
        # at the top of this constructor: they are sized per (B, T) by
        # `allocate_activations` on the first forward.

        # The compact terminal layout (llmm/term.mojo) folds this summary into
        # the trainer's one-line header.
        if self.zero_ctx.rank == 0 and plain_output():
            print("Model Summary:")
            print("--------------------------------")
            print("Model Name: GPT-2")
            print("Model Magic Number: " + String(GPT2_MAGIC))
            print("Model Config:")
            print("--------------------------------")
            print("Max Sequence Length: " + String(self.config.max_seq_len))
            print("Vocab Size: " + String(self.config.vocab_size))
            print("Number of Layers: " + String(self.config.num_layer))
            print("Number of Heads: " + String(self.config.num_heads))
            print("Number of Channels: " + String(self.config.channels))
            print("Padded Vocab Size: " + String(self.config.padded_vocab_size))
            print("--------------------------------")
            print("Number of Parameters: " + String(self.num_parameters))
            print("--------------------------------")
            print("Number of Activations: " + String(self.num_activations))
            print("--------------------------------")
            print("Number of Gradients: " + String(self.num_grads))
            print("--------------------------------")

    # ===------------------------------------------------------------------=== #
    # ZeRO-3 parameter streaming helpers
    # ===------------------------------------------------------------------=== #

    @always_inline
    def _z3_param_offset(self, t: Int) -> Int:
        """Flat offset of parameter tensor `t` in the conceptual full parameter
        vector (tensors are laid out back-to-back by `point_parameters`).
        Same as `param_offset`."""
        return self.param_offset(t)

    @always_inline
    def _z3_shard_ptr(self) -> Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]:
        """This rank's persistent parameter shard base (offset 0 == full-vector
        index rank*optimizer_num_parameters) as a collective-ready pointer."""
        return rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
            self.params_memory.as_unsafe_any_origin()
        )

    @always_inline
    def _z3_want_streaming(self) -> Bool:
        """True when ZeRO-3 parameter streaming should be active: stage >= 3, a
        real world size, and a coordinator attached (a real multi-rank run). The
        CPU equivalence harness passes no coordinator and stays non-streaming.
        """
        comptime if Self.WORLD_SIZE > 1:
            if (
                self.zero_ctx.zero_stage >= 3
                and self.zero_ctx.cpu_coordinator_ptr
            ):
                return True
        return False

    def _z3_finalize_params(
        mut self, host_full: Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]
    ) raises:
        """Shared tail of the three parameter-allocation paths. `host_full` holds
        all `num_parameters` params on the host. Under ZeRO-3 streaming the
        device `params_buf` is allocated at only shard size and seeded with this
        rank's slice `[rank*opt, rank*opt+opt)` — the full parameter buffer is
        NEVER made resident on the device (which is what actually lowers peak;
        freeing a full device buffer later does not, because the runtime's
        caching allocator keeps its high-water mark). Otherwise the full padded
        buffer is allocated and seeded.

        `point_parameters` is still run so the non-streaming paths are unchanged;
        for streaming its outputs are stale (they assume the full layout) but
        harmless — forward/backward re-point `self.params.*` into the gather
        windows before every use.
        """
        var stream = self._z3_want_streaming()
        var buf_size = (
            self.optimizer_num_parameters if stream else self.padded_num_parameters
        )
        self.params_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](buf_size)
        self.params_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
        self.params_memory = rebind_mut_mem[GPT2_DTYPE](
            self.params_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        if stream:
            var off = self.zero_ctx.rank * self.optimizer_num_parameters
            var ln = min(
                self.num_parameters - off, self.optimizer_num_parameters
            )
            if ln > 0:
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.params_memory.as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                        (host_full.unsafe_offset(off)).as_unsafe_any_origin()
                    ),
                    size=ln,
                )
        else:
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.params_memory.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                    host_full.as_unsafe_any_origin()
                ),
                size=self.num_parameters,
            )
        self.ctx.synchronize()
        self.params.point_parameters(self.param_sizes, self.params_memory)
        self.z3_streaming = stream
        self.has_allocated_params = True

    def _z3_alloc_windows(mut self) raises:
        """Allocate the ZeRO-3 streaming gather windows (once, after params are
        set up): a per-layer window (one transformer layer's 12 tensors) and an
        embedding/head window (wte, wpe, ln_f gamma/beta)."""
        var L = self.config.num_layer
        var layer_win = 0
        for t in range(Parameters.ln_1_gamma, Parameters.ln_f_gamma):
            layer_win += self.param_sizes[t] // L
        self.param_window_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
            layer_win
        )
        var embed_win = (
            self.param_sizes[Parameters.wpe]
            + self.param_sizes[Parameters.ln_f_gamma]
            + self.param_sizes[Parameters.ln_f_beta]
        )
        # wte dominates this window (147 MiB vs 2.4 MiB for wpe+ln_f at GPT-2
        # 124M). Under Z3_WTE_ONDEMAND it leaves the window entirely and the LM
        # head gathers one vocab tile at a time; otherwise it stays resident
        # because the encoder still indexes arbitrary rows out of it.
        comptime if not Z3_WTE_ONDEMAND:
            embed_win += self.param_sizes[Parameters.wte]
        comptime if UNTIED_HEAD and Z3_HEAD_RESIDENT:
            embed_win += self.param_sizes[Parameters.lm_head]
        self.embed_window_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
            embed_win
        )
        comptime if Z3_WTE_ONDEMAND or Z3_HEAD_ONDEMAND:
            self.wte_tile_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
                self._lm_head_tile_rows() * self.config.channels
            )
        self.ctx.synchronize()

    def _z3_stream_embed(mut self) raises:
        """Gather wte / wpe / ln_f_{gamma,beta} into `embed_window_buf` and point
        `self.params.{wte,wpe,ln_f_gamma,ln_f_beta}` at it. These are not
        per-layer, so this runs once per forward and the window stays valid
        through the LM head and the whole backward (params do not change until
        `update()`)."""
        var idxs = List[Int]()
        comptime if not Z3_WTE_ONDEMAND:
            idxs.append(Parameters.wte)
        idxs.append(Parameters.wpe)
        idxs.append(Parameters.ln_f_gamma)
        idxs.append(Parameters.ln_f_beta)
        comptime if UNTIED_HEAD and Z3_HEAD_RESIDENT:
            idxs.append(Parameters.lm_head)
        var dst_offsets = List[Int]()
        var flat_starts = List[Int]()
        var lengths = List[Int]()
        var acc = 0
        for k in range(len(idxs)):
            var t = idxs[k]
            dst_offsets.append(acc)
            flat_starts.append(self._z3_param_offset(t))
            lengths.append(self.param_sizes[t])
            acc += self.param_sizes[t]

        var wbase = rebind_mut_mem[GPT2_DTYPE](
            self.embed_window_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.zero_ctx.allgather_ranges[GPT2_DTYPE](
            self._z3_shard_ptr(),
            self.optimizer_num_parameters,
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                wbase.as_unsafe_any_origin()
            ),
            dst_offsets,
            flat_starts,
            lengths,
        )
        var b = 0
        comptime if not Z3_WTE_ONDEMAND:
            self.params.wte = wbase.unsafe_offset(dst_offsets[0])
            b = 1
        self.params.wpe = wbase.unsafe_offset(dst_offsets[b])
        self.params.ln_f_gamma = wbase.unsafe_offset(dst_offsets[b + 1])
        self.params.ln_f_beta = wbase.unsafe_offset(dst_offsets[b + 2])
        comptime if UNTIED_HEAD and Z3_HEAD_RESIDENT:
            self.params.lm_head = wbase.unsafe_offset(dst_offsets[b + 3])

    def _lm_head_tile(
        mut self, tile_start: Int, tile_rows: Int
    ) raises -> MutMemPtr[GPT2_DTYPE]:
        """Address of vocab rows `[tile_start, tile_start+tile_rows)` of `wte`
        for one LM-head tile GEMM.

        Normally this is plain pointer arithmetic into the resident tensor.
        Under ZeRO-3 with `Z3_WTE_ONDEMAND` the rows are not resident, so this
        all-gathers exactly that flat range into `wte_tile_buf` first. The range
        is a pure function of the tile index, which every rank walks
        identically, so the collective's range lists stay rank-invariant."""
        comptime if Z3_WTE_ONDEMAND or Z3_HEAD_ONDEMAND:
            # Untied build: only a trained head is gathered per tile. The idle
            # head (tied phase) reads the resident `wte` in the embed window.
            var gather = self.z3_streaming
            comptime if Z3_HEAD_ONDEMAND:
                gather = gather and not self.head_tied
            if gather:
                var c = self.config.channels
                var dst_offsets: List[Int] = [0]
                var flat_starts: List[Int] = [
                    self._z3_param_offset(self._head_t()) + tile_start * c
                ]
                var lengths: List[Int] = [tile_rows * c]
                var tbase = rebind_mut_mem[GPT2_DTYPE](
                    self.wte_tile_buf.unsafe_ptr().as_unsafe_any_origin()
                )
                self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                    self._z3_shard_ptr(),
                    self.optimizer_num_parameters,
                    rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        tbase.as_unsafe_any_origin()
                    ),
                    dst_offsets,
                    flat_starts,
                    lengths,
                )
                return tbase
        return self._head_param_ptr().unsafe_offset(
            tile_start * self.config.channels
        )

    def _z3_stream_layer(mut self, layer: Int) raises:
        """Gather transformer `layer`'s 12 tensors into `param_window_buf` and
        re-point the 12 per-layer `self.params.*` bases so that the existing
        `self.params.<t> + layer*stride` addressing in forward/backward lands on
        the window (base is offset by `-layer*stride`; the negative term is pure
        address arithmetic, never dereferenced out of range)."""
        var L = self.config.num_layer
        var idxs = [
            Parameters.ln_1_gamma,
            Parameters.ln_1_beta,
            Parameters.qkv_weight,
            Parameters.qkv_bias,
            Parameters.attn_proj_weight,
            Parameters.attn_proj_bias,
            Parameters.ln_2_gamma,
            Parameters.ln_2_beta,
            Parameters.fc_weight,
            Parameters.fc_bias,
            Parameters.proj_weight,
            Parameters.proj_bias,
        ]
        var dst_offsets = List[Int]()
        var flat_starts = List[Int]()
        var lengths = List[Int]()
        var acc = 0
        for k in range(len(idxs)):
            var t = idxs[k]
            var stride = self.param_sizes[t] // L
            dst_offsets.append(acc)
            flat_starts.append(self._z3_param_offset(t) + layer * stride)
            lengths.append(stride)
            acc += stride

        var wbase = rebind_mut_mem[GPT2_DTYPE](
            self.param_window_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        var wptr = rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
            wbase.as_unsafe_any_origin()
        )
        if self.optimizer_kind == 1 and len(self.muon_slots) > 0:
            # Sharded Muon: the 6 matrices live in the owner space, the other
            # 8 tensors in the flat AdamW shard. Two gathers, same window.
            var a_dst = List[Int]()
            var a_src = List[Int]()
            var a_len = List[Int]()
            for k in range(len(idxs)):
                var t = idxs[k]
                if (
                    t == Parameters.qkv_weight
                    or t == Parameters.attn_proj_weight
                    or t == Parameters.fc_weight
                    or t == Parameters.proj_weight
                ):
                    continue
                a_dst.append(dst_offsets[k])
                a_src.append(flat_starts[k])
                a_len.append(lengths[k])
            var m_dst = List[Int]()
            var m_src = List[Int]()
            var m_len = List[Int]()
            var cc = self.config.channels * self.config.channels
            for k in range(6):
                ref sl = self.muon_slots[k * L + layer]
                var wi = 2  # qkv_weight (Q, K, V row blocks)
                if k == 3:
                    wi = 4
                elif k == 4:
                    wi = 8
                elif k == 5:
                    wi = 10
                m_dst.append(dst_offsets[wi] + (k * cc if k < 3 else 0))
                m_src.append(sl.owner_idx)
                m_len.append(sl.len)
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                self._z3_shard_ptr(),
                self.optimizer_num_parameters,
                wptr,
                a_dst,
                a_src,
                a_len,
            )
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.muon_p_memory.as_unsafe_any_origin()
                ),
                self.muon_shard_elems,
                wptr,
                m_dst,
                m_src,
                m_len,
            )
        else:
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                self._z3_shard_ptr(),
                self.optimizer_num_parameters,
                wptr,
                dst_offsets,
                flat_starts,
                lengths,
            )

        # Re-base so the existing `<ptr> + layer*stride` addressing in
        # forward/backward lands on this layer's window slot.
        self.params.ln_1_gamma = wbase.unsafe_offset(
            (dst_offsets[0] - layer * lengths[0])
        )
        self.params.ln_1_beta = wbase.unsafe_offset(
            (dst_offsets[1] - layer * lengths[1])
        )
        self.params.qkv_weight = wbase.unsafe_offset(
            (dst_offsets[2] - layer * lengths[2])
        )
        self.params.qkv_bias = wbase.unsafe_offset(
            (dst_offsets[3] - layer * lengths[3])
        )
        self.params.attn_proj_weight = wbase.unsafe_offset(
            (dst_offsets[4] - layer * lengths[4])
        )
        self.params.attn_proj_bias = wbase.unsafe_offset(
            (dst_offsets[5] - layer * lengths[5])
        )
        self.params.ln_2_gamma = wbase.unsafe_offset(
            (dst_offsets[6] - layer * lengths[6])
        )
        self.params.ln_2_beta = wbase.unsafe_offset(
            (dst_offsets[7] - layer * lengths[7])
        )
        self.params.fc_weight = wbase.unsafe_offset(
            (dst_offsets[8] - layer * lengths[8])
        )
        self.params.fc_bias = wbase.unsafe_offset(
            (dst_offsets[9] - layer * lengths[9])
        )
        self.params.proj_weight = wbase.unsafe_offset(
            (dst_offsets[10] - layer * lengths[10])
        )
        self.params.proj_bias = wbase.unsafe_offset(
            (dst_offsets[11] - layer * lengths[11])
        )

    def _z3_gather_full(
        mut self, dst: Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]
    ) raises:
        """Reconstruct the full parameter vector (natural layout) into `dst` from
        the per-rank shards. Collective — every rank must call it. Used only for
        checkpoint writing, where the persistent state is shard-only."""
        var dst_offsets = List[Int]()
        var flat_starts = List[Int]()
        var lengths = List[Int]()
        var sharded_muon = self.optimizer_kind == 1 and len(self.muon_slots) > 0
        for t in range(NUM_PARAMETER_TENSORS):
            if sharded_muon and (
                t == Parameters.qkv_weight
                or t == Parameters.attn_proj_weight
                or t == Parameters.fc_weight
                or t == Parameters.proj_weight
            ):
                continue  # gathered from the owner space below
            var o = self._z3_param_offset(t)
            dst_offsets.append(o)
            flat_starts.append(o)
            lengths.append(self.param_sizes[t])
        self.zero_ctx.allgather_ranges[GPT2_DTYPE](
            self._z3_shard_ptr(),
            self.optimizer_num_parameters,
            dst,
            dst_offsets,
            flat_starts,
            lengths,
        )
        if sharded_muon:
            var m_dst = List[Int]()
            var m_src = List[Int]()
            var m_len = List[Int]()
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                m_dst.append(sl.flat_off)
                m_src.append(sl.owner_idx)
                m_len.append(sl.len)
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.muon_p_memory.as_unsafe_any_origin()
                ),
                self.muon_shard_elems,
                dst,
                m_dst,
                m_src,
                m_len,
            )

    def _compute_param_sizes(mut self) raises:
        """Fill param_sizes, num_parameters, and the optimizer sharding counts
        from the current config. Shared by the checkpoint and from-scratch
        allocation paths.
        """
        comptime if UNTIED_HEAD:
            comptime assert not Z3_WTE_ONDEMAND, (
                "LLMM_UNTIED_HEAD=1 is incompatible with LLMM_Z3_WTE_ONDEMAND:"
                " the on-demand tile gather is designed around the tied wte"
                " (untied ZeRO-3 gathers the head per tile instead)."
            )
        var max_T = self.config.max_seq_len
        var L = self.config.num_layer
        var C = self.config.channels
        var V_p = self.config.padded_vocab_size

        self.param_sizes[Parameters.wte] = V_p * C
        self.param_sizes[Parameters.wpe] = max_T * C
        self.param_sizes[Parameters.ln_1_gamma] = L * C
        self.param_sizes[Parameters.ln_1_beta] = L * C
        self.param_sizes[Parameters.qkv_weight] = L * (3 * C) * C
        self.param_sizes[Parameters.qkv_bias] = L * (3 * C)
        self.param_sizes[Parameters.attn_proj_weight] = L * C * C
        self.param_sizes[Parameters.attn_proj_bias] = L * C
        self.param_sizes[Parameters.ln_2_gamma] = L * C
        self.param_sizes[Parameters.ln_2_beta] = L * C
        self.param_sizes[Parameters.fc_weight] = L * (4 * C) * C
        self.param_sizes[Parameters.fc_bias] = L * (4 * C)
        self.param_sizes[Parameters.proj_weight] = L * C * (4 * C)
        self.param_sizes[Parameters.proj_bias] = L * C
        self.param_sizes[Parameters.ln_f_gamma] = C
        self.param_sizes[Parameters.ln_f_beta] = C
        comptime if UNTIED_HEAD:
            self.param_sizes[Parameters.lm_head] = V_p * C

        var num_parameters = 0
        for i in range(NUM_PARAMETER_TENSORS):
            num_parameters += self.param_sizes[i]
        self.num_parameters = num_parameters
        # Stochastic rounding keys each draw by (step, flat parameter index)
        # packed as step << 32 | index (llmm/rng_device.mojo's
        # rng_step_counter). Past 2^32 parameters the index would spill into
        # the step bits and elements i and i + 2^32 would share a draw, so a
        # model that large (gpt3:c4096 and up) is refused instead.
        comptime if SR_MASTER_ENABLED:
            if num_parameters > SR_MAX_PARAMETERS:
                raise Error(
                    "LLMM_SR_MASTER supports at most 2^32 parameters (the"
                    " stochastic-rounding counter holds the parameter index"
                    " in 32 bits); this model has "
                    + String(num_parameters)
                )

        # Calculate optimizer sharding parameters
        comptime if Self.WORLD_SIZE > 1:
            # Round the per-rank shard length up to a multiple of the AdamW
            # SIMD width. Each rank's optimizer step indexes params/grads at
            # `rank * optimizer_num_parameters`, and adamw_update issues
            # `alignment = align_of[SIMD[dtype, width]]` (naturally width
            # elements) aligned vector loads/stores. If the shard length is
            # not a multiple of that width, every rank>0 shard offset is
            # misaligned and the aligned CPU load faults (segfault). Padding
            # the shard keeps every offset aligned; the extra tail elements
            # live in the zero-filled padding region of the params/grads
            # buffers (both sized to padded_num_parameters).
            #
            # padded_num_parameters is shard * WORLD_SIZE for EVERY stage
            # (including 0): the GPU collectives are staged reduce-scatter +
            # all-gather over equal per-rank slices, so allreduce (stage 0/1)
            # also needs the buffer length divisible by WORLD_SIZE * width.
            comptime shard_align = simd_width_of[GPT2_DTYPE]()
            var base_shard = (
                self.num_parameters + Self.WORLD_SIZE - 1
            ) // Self.WORLD_SIZE
            var comm_shard = (
                (base_shard + shard_align - 1) // shard_align
            ) * shard_align
            self.padded_num_parameters = comm_shard * Self.WORLD_SIZE
            # Stages 1/2/3 shard the optimizer; stage 0 (DDP) updates all
            # parameters on every rank.
            if self.zero_ctx.zero_stage >= 1:
                self.optimizer_num_parameters = comm_shard
            else:
                self.optimizer_num_parameters = self.num_parameters
            # Multi-GPU staged collectives stage one comm shard through
            # scratch; size it (and build peer device handles) now that the
            # shard size is known. No-op on CPU / WORLD_SIZE 1.
            self.zero_ctx.ensure_comm_setup(
                comm_shard * size_of[Scalar[GPT2_DTYPE]]()
            )
        else:
            self.optimizer_num_parameters = self.num_parameters
            self.padded_num_parameters = self.num_parameters

    def allocate_parameters(mut self, var model_file: FileHandle) raises:
        # Alloc space for all the parameters then read them in.
        self._compute_param_sizes()

        # Allocate parameters using device context host buffer.
        self.params = ParameterTensors[GPT2_DTYPE]()
        var temp_host_buf = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            self.num_parameters
        )
        self.ctx.synchronize()
        var temp_ptr = rebind_mut_mem[GPT2_DTYPE](
            temp_host_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        # Exact length: a tied file carries N16 elements, an untied file N17;
        # anything else is a different layout (or truncated), not a short read.
        var want_elems = self.num_parameters
        comptime if UNTIED_HEAD:
            if not self.file_untied:
                want_elems -= self.param_sizes[Parameters.lm_head]
        var want_bytes = 256 * 4 + want_elems * size_of[GPT2_DTYPE]()
        var have_bytes = Int(getsize(self.checkpoint_path))
        if have_bytes != want_bytes:
            raise Error(
                "GPT2 error: model file "
                + self.checkpoint_path
                + " is "
                + String(have_bytes)
                + " bytes, expected "
                + String(want_bytes)
            )
        comptime if UNTIED_HEAD:
            var head_n = self.param_sizes[Parameters.lm_head]
            var body_n = self.num_parameters - head_n
            if self.file_untied:
                read_and_copy[GPT2_DTYPE](
                    model_file, temp_ptr, self.num_parameters
                )
            else:
                # Tied file (version 3/5): read the 16-tensor blob and
                # initialize the head as a copy of wte (padding rows are zero
                # in both).
                read_and_copy[GPT2_DTYPE](model_file, temp_ptr, body_n)
                for i in range(head_n):
                    temp_ptr[unsafe_offset=body_n + i] = temp_ptr[
                        unsafe_offset=i
                    ]
        else:
            read_and_copy[GPT2_DTYPE](model_file, temp_ptr, self.num_parameters)
        model_file^.close()

        self._z3_finalize_params(
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                temp_ptr.as_unsafe_any_origin()
            )
        )

    def allocate_parameters_random(mut self) raises:
        """Allocate parameters and fill them with a GPT-2 random init, exactly
        matching llm.c's `gpt_build_from_descriptor` (and therefore PyTorch):
        weights ~ N(0, 0.02), biases 0, layernorm gammas 1, and the residual
        projections (attn_proj_weight, proj_weight) scaled by 1/sqrt(2*L). The
        tensors are drawn in PyTorch's layer-by-layer order so the random stream
        lines up bit-for-bit.
        """
        self._compute_param_sizes()

        var L = self.config.num_layer
        var C = self.config.channels
        var V = self.config.vocab_size

        self.params = ParameterTensors[GPT2_DTYPE]()

        # Host buffer holding the final params (in GPT2_DTYPE), zero-initialized
        # so all biases / layernorm betas are left at 0.
        var host_params = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            self.num_parameters
        )
        self.ctx.synchronize()
        var hp = rebind_mut_mem[GPT2_DTYPE](
            host_params.unsafe_ptr().as_unsafe_any_origin()
        )
        for i in range(self.num_parameters):
            hp[unsafe_offset=i] = Scalar[GPT2_DTYPE](0.0)

        # fp32 scratch for the normal_ draws, sized to the largest single draw
        # (wte is V*C; the per-layer weight draws are at most 4*C*C).
        var max_draw = V * C
        if self.config.max_seq_len * C > max_draw:
            max_draw = self.config.max_seq_len * C
        if 4 * C * C > max_draw:
            max_draw = 4 * C * C
        var fp32_scratch = heap_alloc[Scalar[DType.float32]](max_draw)
        var fp32_ptr = rebind_mut_mem[DType.float32](
            fp32_scratch.as_unsafe_any_origin()
        )

        var rng = MT19937(UInt32(INIT_RNG_SEED))
        var residual_scale = Float32(1.0) / sqrt(Float32(2.0 * Float64(L)))

        # Mirror gpt_build_from_descriptor: outer loop over layers, inner over
        # the 16 parameter tensors, keeping a running offset into the flat param
        # buffer. `offset` restarts every layer; layered weight tensors index
        # into their own per-layer slice via `layer_offset`.
        for l in range(L):
            var offset = 0
            for i in range(NUM_PARAMETER_TENSORS):
                var n_elem = self.param_sizes[i]
                # Layernorm gammas (ln_1/ln_2/ln_f) are initialized to 1, once.
                if l == 0 and (
                    i == Parameters.ln_1_gamma
                    or i == Parameters.ln_2_gamma
                    or i == Parameters.ln_f_gamma
                ):
                    for j in range(n_elem):
                        hp[unsafe_offset=offset + j] = Scalar[GPT2_DTYPE](1.0)
                # Weight tensors: wte/wpe once at l==0, the per-layer attention
                # and MLP weights every layer.
                var is_layer_weight = (
                    i == Parameters.qkv_weight
                    or i == Parameters.attn_proj_weight
                    or i == Parameters.fc_weight
                    or i == Parameters.proj_weight
                )
                var is_embedding = l == 0 and (
                    i == Parameters.wte or i == Parameters.wpe
                )
                if is_embedding or is_layer_weight:
                    var n = n_elem
                    var layer_offset = 0
                    if i == Parameters.wte:
                        # init the V real rows, not the padded Vp rows
                        n = V * C
                    if is_layer_weight:
                        n = n // L
                        layer_offset = l * n
                    # Residual-stream projections get the 1/sqrt(2*L) scaling.
                    var scale = INIT_WEIGHT_STD
                    var is_proj = (
                        i == Parameters.attn_proj_weight
                        or i == Parameters.proj_weight
                    )
                    if is_proj:
                        scale = INIT_WEIGHT_STD * residual_scale
                        comptime if ZERO_INIT_PROJ == 2:
                            scale = INIT_WEIGHT_STD * Float32(0.1)
                    # Always draw, even when the projection is zeroed below, so
                    # the RNG stream (and every other tensor) is unchanged.
                    normal_(rng, fp32_ptr, n, Float32(0.0), scale)
                    comptime if ZERO_INIT_PROJ == 1:
                        if is_proj:
                            for j in range(n):
                                fp32_ptr[unsafe_offset=j] = Float32(0.0)
                    # ROTARY: the wpe draw is still consumed so every later
                    # tensor gets the same values as in a non-rotary build with
                    # this seed, but the (already zeroed) wpe is left at zero.
                    var keep = True
                    comptime if ROTARY:
                        keep = i != Parameters.wpe
                    for j in range(n if keep else 0):
                        hp[unsafe_offset=offset + layer_offset + j] = fp32_ptr[
                            unsafe_offset=j
                        ].cast[GPT2_DTYPE]()
                offset += n_elem

        fp32_scratch.unsafe_free()

        # Copy the host params to the device (shard-only under ZeRO-3 streaming).
        self._z3_finalize_params(
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                hp.as_unsafe_any_origin()
            )
        )

    def allocate_parameters_from_safetensors(
        mut self, safetensors_path: String, arch_flags: Int = 0
    ) raises:
        """Allocate parameters and populate them from a HuggingFace-exported
        `.safetensors` checkpoint (see `scripts/export_to_hf.py`, which
        produces these from our own `.bin` format).

        Reuses the exact same downstream layout as `allocate_parameters`
        (flat `temp_host_buf` in canonical parameter order -> device copy ->
        `ParameterTensors.point_parameters`) — only how the host buffer gets
        populated differs. `self.config` must already be set (from the
        sibling `config.json`) before calling this.
        """
        self._compute_param_sizes()

        var L = self.config.num_layer
        var C = self.config.channels
        var V = self.config.vocab_size
        var V_p = self.config.padded_vocab_size
        var max_T = self.config.max_seq_len

        self.params = ParameterTensors[GPT2_DTYPE]()
        var temp_host_buf = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            self.num_parameters
        )
        self.ctx.synchronize()
        var hp = rebind_mut_mem[GPT2_DTYPE](
            temp_host_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        for i in range(self.num_parameters):
            hp[unsafe_offset=i] = Scalar[GPT2_DTYPE](0.0)

        var st = SafetensorsFile(safetensors_path)

        # Shapes against config.json before any read: a config that does not
        # describe these tensors would otherwise copy the wrong amount into
        # the wrong block. (The transposed matrices are shape-checked inside
        # read_tensor; a SQUARE one stored the wrong way round cannot be seen
        # from shape -- scripts/check_hf_export.py is the gate for that.)
        st.expect_shape("transformer.wte.weight", V, C)
        if "transformer.wpe.weight" in st.tensors:
            st.expect_shape("transformer.wpe.weight", max_T, C)
        for l in range(L):
            var lp = "transformer.h." + String(l)
            st.expect_shape(lp + ".ln_1.weight", C)
            st.expect_shape(lp + ".ln_1.bias", C)
            st.expect_shape(lp + ".attn.c_attn.bias", 3 * C)
            st.expect_shape(lp + ".attn.c_proj.bias", C)
            st.expect_shape(lp + ".ln_2.weight", C)
            st.expect_shape(lp + ".ln_2.bias", C)
            st.expect_shape(lp + ".mlp.c_fc.bias", 4 * C)
            st.expect_shape(lp + ".mlp.c_proj.bias", C)
        st.expect_shape("transformer.ln_f.weight", C)
        st.expect_shape("transformer.ln_f.bias", C)

        # wte: HF export drops the (V_p - V) padding rows entirely (see
        # export_to_hf.py's `w[key][:(V-Vp), :]` slice) — read the real V
        # rows into the front of our (V_p, C)-sized block; the trailing
        # padding rows stay zero, exactly as fused_classifier already
        # ignores them (it masks dlogits/loss to the real V columns, see
        # llmm/fused_classifier.mojo).
        var base = 0
        st.read_tensor[GPT2_DTYPE](
            "transformer.wte.weight", hp.unsafe_offset(base)
        )
        base += V_p * C

        # wpe: a rotary export omits it (the tensor is all zero and never
        # read, scripts/export_to_hf.py); the block stays zero, as in a
        # from-scratch rotary init. Any other export must carry it.
        if (arch_flags & ARCH_FLAG_ROTARY) == 0 or (
            "transformer.wpe.weight" in st.tensors
        ):
            st.read_tensor[GPT2_DTYPE](
                "transformer.wpe.weight", hp.unsafe_offset(base)
            )
        base += max_T * C

        # ln_1_gamma / ln_1_beta: each layer's C values are concatenated
        # back-to-back across the whole L*C block (llm.c/our own layout
        # groups by tensor TYPE across all layers, not by layer).
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".ln_1.weight",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".ln_1.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C

        # qkv_weight: HF stores Conv1D-style (C, 3C) — the transpose of our
        # (3C, C) — per export_to_hf.py's `mk_tensor(..., transpose=True)`.
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".attn.c_attn.weight",
                hp.unsafe_offset(base).unsafe_offset(l * (3 * C * C)),
                transpose_rows=3 * C,
                transpose_cols=C,
            )
        base += L * (3 * C) * C
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".attn.c_attn.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * (3 * C)),
            )
        base += L * (3 * C)

        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".attn.c_proj.weight",
                (hp.unsafe_offset(base)).unsafe_offset(l * (C * C)),
                transpose_rows=C,
                transpose_cols=C,
            )
        base += L * C * C
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".attn.c_proj.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C

        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".ln_2.weight",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".ln_2.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C

        # fc_weight (mlp.c_fc): HF stores (C, 4C), the transpose of our
        # (4C, C).
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".mlp.c_fc.weight",
                hp.unsafe_offset(base).unsafe_offset(l * (4 * C * C)),
                transpose_rows=4 * C,
                transpose_cols=C,
            )
        base += L * (4 * C) * C
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".mlp.c_fc.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * (4 * C)),
            )
        base += L * (4 * C)

        # proj_weight (mlp.c_proj): HF stores (4C, C), the transpose of our
        # (C, 4C).
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".mlp.c_proj.weight",
                (hp.unsafe_offset(base)).unsafe_offset(l * (C * 4 * C)),
                transpose_rows=C,
                transpose_cols=4 * C,
            )
        base += L * C * (4 * C)
        for l in range(L):
            st.read_tensor[GPT2_DTYPE](
                "transformer.h." + String(l) + ".mlp.c_proj.bias",
                (hp.unsafe_offset(base)).unsafe_offset(l * C),
            )
        base += L * C

        st.read_tensor[GPT2_DTYPE](
            "transformer.ln_f.weight", hp.unsafe_offset(base)
        )
        base += C
        st.read_tensor[GPT2_DTYPE](
            "transformer.ln_f.bias", hp.unsafe_offset(base)
        )
        base += C

        comptime if UNTIED_HEAD:
            # Head block: HF's `lm_head.weight` (V real rows; padding rows stay
            # zero) when the export carries one, else a copy of wte. GPT-2
            # exports tie it to wte, so both give the same bytes there.
            if "lm_head.weight" in st.tensors:
                st.read_tensor[GPT2_DTYPE](
                    "lm_head.weight", hp.unsafe_offset(base)
                )
            else:
                for i in range(V_p * C):
                    hp[unsafe_offset=base + i] = hp[unsafe_offset=i]
            base += V_p * C

        self._z3_finalize_params(
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                hp.as_unsafe_any_origin()
            )
        )

    def _use_bucketing(self) -> Bool:
        """True when backward should reduce-scatter gradient buckets one by one
        instead of materializing the full gradient buffer. Enabled for the
        sharded-gradient stages (ZeRO-2/3) at WORLD_SIZE > 1; z0/z1 keep the
        monolithic full grads buffer (z1 all-reduces it, z0 is DDP)."""
        comptime if Self.WORLD_SIZE > 1:
            return self.zero_ctx.zero_stage >= 2
        else:
            return False

    def _lm_head_tile_rows(self) -> Int:
        """Vocab rows in one LM-head tile.

        Derived from `config.padded_vocab_size` and the compile-time
        `LLMM_LM_HEAD_VOCAB_TILES` only — deliberately NOT from batch_size /
        seq_len, which are still 0 when `allocate_gradients()` sizes the pool
        during construction. It is also identical on every rank, which is what
        makes the per-tile reduce-scatter / all-gather range lists
        rank-invariant (the collectives apply the caller's offsets to peer
        buffers, so divergent lists would corrupt silently rather than hang).
        """
        var v_p = self.config.padded_vocab_size
        if LM_HEAD_VOCAB_TILES <= 1:
            return v_p
        var t = ceildiv(v_p, LM_HEAD_VOCAB_TILES)
        if v_p >= 128:
            t = ceildiv(t, 128) * 128
        return min(max(t, 1), v_p)

    def _lm_head_num_tiles(self) -> Int:
        return ceildiv(self.config.padded_vocab_size, self._lm_head_tile_rows())

    def _chunked_ce(self) -> Bool:
        """Whether this step runs the chunked (two-pass) cross-entropy.

        `LLMM_LM_HEAD_CHUNKED_CE` asks for it; more than one vocab tile is what
        makes it mean anything. At K=1 the "chunk" would be the whole
        vocabulary, so the flag degrades to the stock single-pass classifier
        rather than paying the recompute for nothing."""
        comptime if LM_HEAD_CHUNKED_CE:
            return self._lm_head_num_tiles() > 1
        else:
            return False

    def _ce_stats_ptr(mut self) -> MutMemPtr[DType.float32]:
        """Base of the chunked cross-entropy carry: `[m | s | x_target]`, each
        B*T floats long."""
        return rebind_mut_mem[DType.float32](
            self.ce_stats_buf.unsafe_ptr().as_unsafe_any_origin()
        )

    def _logits_elems(self, batch_size: Int, seq_len: Int) -> Int:
        """Elements to allocate for `acts.logits`.

        Unchunked this is the full `(B*T, V_p)` matrix. Chunked it is one vocab
        tile, `(B*T, tile_rows)` — EXCEPT that the no-targets forward (the
        generation/inference path: `train_gpt2 -g`, `infer_gpt2`) still writes
        and reads all V_p columns of a row, because its callers index
        `acts.logits + row*V_p`. Those calls run at B=1 with T <= max_seq_len,
        so reserving `min(B*T, max_seq_len) * V_p` covers every one of them.
        That reserve is independent of the training batch size — 206 MiB at
        GPT-2 124M — which is why chunking still pays at B=32 (6.1 GiB down to
        the larger of one tile and the reserve) and pays nothing at all when
        B*T <= max_seq_len."""
        var v_p = self.config.padded_vocab_size
        var rows = batch_size * seq_len
        if not self._chunked_ce():
            return rows * v_p
        var tile = rows * self._lm_head_tile_rows()
        var infer_reserve = min(rows, self.config.max_seq_len) * v_p
        return max(tile, infer_reserve)

    def _per_layer_pool_elems(self) -> Int:
        """Total element count of one transformer layer's 12 weight-gradient
        tensors (their per-layer strides summed) — the pool footprint of the
        per-layer bucket."""
        var s = 0
        for i in range(Parameters.ln_1_gamma, Parameters.proj_bias + 1):
            s += self.param_sizes[i] // self.config.num_layer
        return s

    def _enc_max_rows(self) -> Int:
        """Worst-case distinct `wte` rows the row map can name in one
        micro-step. The map is built from the UNION of every rank's batch, so
        the bound is WORLD_SIZE*B*T rows, capped by the vocabulary. This sizes
        the row map itself (run lists, compact inputs), not the pool."""
        var bt = self.batch_size * self.seq_len
        return min(Self.WORLD_SIZE * bt, self.config.vocab_size)

    def _enc_chunk_rows(self) -> Int:
        """Rows of compact wte gradient resident in the pool at once.

        The encoder backward walks the batch's rows in chunks of this size and
        reduce-scatters each chunk, so the pool is bounded by a constant rather
        than by B*T. That matters because `_enc_max_rows` saturates: at
        B=32,T=1024 the union across ranks approaches the whole vocabulary and
        a B*T-derived bound would save nothing. Small shapes still get the
        tighter bound, since a chunk never needs to exceed the row map."""
        var cap = ENC_ROW_CHUNK_ROWS
        if self.batch_size != 0:
            cap = min(cap, self._enc_max_rows())
        return min(cap, self.config.vocab_size)

    def _enc_grad_pool_elems(self) -> Int:
        """Pool footprint of the encoder gradient bucket (Bucket 4): one chunk
        of row-sparse wte gradient plus dense wpe. Falls back to the dense wte
        size when row-sparsity is off."""
        var wpe = self.param_sizes[Parameters.wpe]
        if not self.enc_row_sparse:
            return self.param_sizes[Parameters.wte] + wpe
        return self._enc_chunk_rows() * self.config.channels + wpe

    def _grad_pool_elems(self) -> Int:
        """Largest simultaneous gradient bucket: one LM-head vocab tile vs the
        encoder's row chunk vs one transformer layer's 12 tensors.

        With vocab tiling and the row-sparse encoder both active, neither
        tied-`wte` bucket holds the whole [V_p, C] tensor, so there is no
        combined `wte + wpe` term. Each term covers the full tensor on its own
        fallback path instead:

          * `_lm_head_tile_rows()` returns `V_p` when tiling is off
            (LLMM_LM_HEAD_VOCAB_TILES <= 1), so the LM-head term is the full
            wte in that configuration. Bucket 1 carries no wpe.
          * `_enc_grad_pool_elems()` returns `wte + wpe` outright when
            row-sparsity is off, and chunk + wpe when it is on.

        So the bound is at least `wte + wpe` unless both are active; the floor
        drops only then.
        """
        var lm_head = self._lm_head_tile_rows() * self.config.channels
        return max(
            lm_head,
            max(self._enc_grad_pool_elems(), self._per_layer_pool_elems()),
        )

    def _zero_grad_pool(mut self, cnt: Int) raises:
        """Zero the first `cnt` elements of the gradient pool before a bucket's
        weight-gradient kernels run (they += accumulate). The pool is recycled
        across buckets and micro-steps, so this clears the previous occupant."""
        comptime if is_cpu[Self.target]():
            for i in range(cnt):
                self.grad_pool_memory[unsafe_offset=i] = Scalar[GPT2_DTYPE](0)
        else:
            self.ctx.enqueue_memset(
                self.grad_pool_buf.create_sub_buffer[GPT2_DTYPE](0, cnt),
                Scalar[GPT2_DTYPE](0),
            )

    def _reduce_grad_bucket(
        mut self,
        dest_starts: List[Int],
        pool_offsets: List[Int],
        lengths: List[Int],
    ) raises:
        """Reduce-scatter one gradient bucket from the pool into the persistent
        shard accumulator (+= across ranks and micro-steps)."""
        self.zero_ctx.reducescatter_buckets[GPT2_DTYPE](
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                self.grad_pool_memory.as_unsafe_any_origin()
            ),
            dest_starts,
            pool_offsets,
            lengths,
            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                self.grad_shard_memory.as_unsafe_any_origin()
            ),
            self.optimizer_num_parameters,
        )

    def _encoder_backward_row_sparse(
        mut self,
        enc_bucket_info: MutMemPtr[DType.int32],
        enc_workload_indices: MutMemPtr[DType.int32],
        flat_wte: Int,
        flat_wpe: Int,
        batch_size: Int,
        seq_len: Int,
        channels: Int,
    ) raises:
        """Encoder gradient bucket over only the rows this batch touched.

        The dense version materializes all 50304 wte rows (147 MiB) to hold the
        <= B*T rows that are actually non-zero. This walks the compact rows in
        chunks of `_enc_chunk_rows()` instead, reduce-scattering each chunk
        before reusing the pool, so peak pool residency is a constant rather
        than a function of vocabulary size *or* batch size.

        Chunking (rather than one compact bucket) is what makes the saving
        survive at scale: the row set is the union across ranks, and at
        B=32,T=1024 that union approaches the whole vocabulary, so a
        `min(WORLD_SIZE*B*T, V)`-sized bucket would save nothing there.

        Every quantity below — row count, chunk count, chunk boundaries, range
        lists — derives from the union row map and compile-time constants, so
        all ranks compute identical lists. That is required, not incidental:
        see `ZeroContext.assert_ranges_agree`.
        """
        var pool = self.grad_pool_memory
        var wpe_size = self.param_sizes[Parameters.wpe]
        var chunk_rows = self._enc_chunk_rows()
        var num_chunks = max(1, ceildiv(self.enc_num_rows, chunk_rows))
        var bucket_cursor = 0

        for j in range(num_chunks):
            var row_lo = j * chunk_rows
            var row_hi = min(row_lo + chunk_rows, self.enc_num_rows)
            var chunk_elems = (row_hi - row_lo) * channels
            var first_chunk = j == 0

            # dwpe rides along in chunk 0 only; it does not depend on the row
            # chunk, so recomputing it per chunk would accumulate it twice.
            var zero_cnt = chunk_elems
            if first_chunk:
                zero_cnt += wpe_size
            self._zero_grad_pool(zero_cnt)
            self.grads.wte = pool
            self.grads.wpe = pool.unsafe_offset(chunk_elems)

            # Buckets come out of build_wte_buckets in ascending compact-row
            # order, so this chunk's buckets are a contiguous slice and one
            # forward scan over all chunks visits each bucket once.
            var bucket_start = bucket_cursor
            while bucket_cursor < self.num_wte_buckets:
                var row = Int(
                    self.bucket_info[
                        unsafe_offset=bucket_cursor * WTE_BUCKET_IDX_SIZE + 2
                    ]
                )
                if row >= row_hi:
                    break
                bucket_cursor += 1

            # The kernels write row r at dwte_ptr + r*channels using absolute
            # compact rows, so bias the base pointer down by the chunk's first
            # row. Every row the kernels touch is >= row_lo, so every address
            # formed lands inside the pool.
            encoder_bwd[GPT2_DTYPE, Self.target](
                as_mut_kernel[GPT2_DTYPE](
                    pool.unsafe_offset(-(row_lo * channels))
                ),
                as_mut_kernel[GPT2_DTYPE](self.grads.wpe),
                as_immut_kernel_from_mut[DType.int32](
                    enc_bucket_info.unsafe_offset(
                        bucket_start * WTE_BUCKET_IDX_SIZE
                    )
                ),
                as_immut_kernel_from_mut[DType.int32](enc_workload_indices),
                as_immut_kernel_from_mut[GPT2_DTYPE](self.grad_acts.encoded),
                bucket_cursor - bucket_start,
                batch_size,
                seq_len,
                channels,
                self.ctx,
                include_wpe=first_chunk and not ROTARY,
            )

            # Map this chunk's compact rows back to flat `wte` ranges. Compact
            # row `cum + i` of run k is global row `run_first[k] + i`.
            var d = List[Int]()
            var po = List[Int]()
            var ln = List[Int]()
            var cum = 0
            for k in range(len(self.enc_run_first)):
                var lo = max(cum, row_lo)
                var hi = min(cum + self.enc_run_len[k], row_hi)
                if hi > lo:
                    d.append(
                        flat_wte
                        + (self.enc_run_first[k] + (lo - cum)) * channels
                    )
                    po.append((lo - row_lo) * channels)
                    ln.append((hi - lo) * channels)
                cum += self.enc_run_len[k]
            if first_chunk:
                d.append(flat_wpe)
                po.append(chunk_elems)
                ln.append(wpe_size)
            self._reduce_grad_bucket(d, po, ln)

    def allocate_gradients(mut self) raises:
        self.grads = ParameterTensors[GPT2_DTYPE]()
        if self._use_bucketing():
            # ZeRO-2/3 bucketed backward: do NOT allocate the full padded
            # gradient buffer. Instead keep a small reused per-bucket pool and
            # a persistent optimizer-sized reduced-shard accumulator. Backward
            # repoints self.grads.* into the pool per bucket, reduce-scatters
            # each into grad_shard, and recycles the pool — peak gradient
            # residency O(pool + shard) instead of O(full model). See
            # docs/ai/zero_grad_bucketing_design_2026-07-14.md.
            self.grad_pool_elems = self._grad_pool_elems()
            self.grad_pool_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
                self.grad_pool_elems
            )
            self.grad_pool_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
            self.grad_shard_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
                self.optimizer_num_parameters
            )
            self.grad_shard_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
            self.ctx.synchronize()
            self.grad_pool_memory = rebind_mut_mem[GPT2_DTYPE](
                self.grad_pool_buf.unsafe_ptr().as_unsafe_any_origin()
            )
            self.grad_shard_memory = rebind_mut_mem[GPT2_DTYPE](
                self.grad_shard_buf.unsafe_ptr().as_unsafe_any_origin()
            )
            # grads_memory / self.grads.* point at the pool base. Their per-
            # tensor pointers are overwritten per bucket in backward before any
            # kernel writes through them (the pool is far smaller than the full
            # tensor-major layout, so the raw + layer*stride arithmetic
            # point_parameters computes here is never dereferenced as-is).
            self.grads_memory = self.grad_pool_memory
            self.grads.point_parameters(self.param_sizes, self.grads_memory)
            self.num_grads = self.num_parameters
            self.has_allocated_grads = True
            return

        self.grads_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
            self.padded_num_parameters
        )
        self.grads_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
        self.ctx.synchronize()
        self.grads_memory = rebind_mut_mem[GPT2_DTYPE](
            self.grads_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.grads.point_parameters(self.param_sizes, self.grads_memory)
        self.num_grads = self.num_parameters

        # ZeRO-0/1 all-reduce the gradients IN PLACE in grads_memory: after
        # the reduce every rank holds the full cross-rank gradient sum. ZeRO-0
        # updates all of it; ZeRO-1's optimizer reads only its own shard
        # [rank*opt, (rank+1)*opt) at grads_memory + rank*opt.

        self.has_allocated_grads = True

    def set_attn_scale(mut self, attn_scale: Float32):
        """Fixed attention scale (replaces 1/sqrt(head_dim)); <= 0 keeps the
        default. Folded into q (see llmm/qk_norm.mojo)."""
        if attn_scale <= 0.0:
            self.attn_q_mul = 1.0
        else:
            var hd = Float32(self.config.channels // self.config.num_heads)
            self.attn_q_mul = attn_scale * sqrt(hd)

    def enable_qk_clip(
        mut self,
        tau: Float32,
        planted_head_max_only: Bool = False,
        track_only: Bool = False,
    ) raises:
        """Track per-(layer, head) max attention logits during forward and
        allow `qk_clip_step` to rescale Q/K rows. tau <= 0 disables.

        `planted_head_max_only` (tests) lifts the CPU-target raise: the CPU
        attention path records no logits, so the caller must plant
        `head_max_memory` itself or the clip never fires."""
        if tau <= 0.0 and not track_only:
            self.qk_clip_tau = 0.0
            return
        # The logit max is recorded only by the GPU causal-softmax kernel; the
        # CPU attention path has no hook, so QK-clip there would silently never
        # fire.
        comptime if is_cpu[Self.target]():
            if not planted_head_max_only:
                raise Error(
                    "QK-clip needs a GPU target (no CPU logit-max hook)"
                )
        # Multi-rank: the per-head maxima are allreduce-maxed so every rank
        # applies the same clip (docs/ai/zero_sharded_muon_design_*.md).
        # Supported: ZeRO-0 with either optimizer (full-buffer clip) and
        # ZeRO-1/2/3 Muon (clip applied in owner space inside update(); the
        # qkv bias is clipped in the resident params, or the flat shard under
        # ZeRO-3 streaming). AdamW with ZeRO >= 1 keeps Q/K rows in flat
        # shards (a third layout), so it stays unsupported.
        comptime if Self.WORLD_SIZE > 1:
            if self.zero_ctx.zero_stage >= 1 and self.optimizer_kind != 1:
                raise Error(
                    "QK-clip with WORLD_SIZE > 1 and ZeRO >= 1 needs -opt muon"
                    " (AdamW keeps Q/K rows in flat shards)"
                )
        var n = self.config.num_layer * self.config.num_heads
        self.head_max_buf = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.head_max_buf.enqueue_fill(Scalar[DType.float32](0.0))
        self.head_max_fwd_buf = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.head_max_fwd_buf.enqueue_fill(Scalar[DType.float32](0.0))
        self.ctx.synchronize()
        self.head_max_memory = rebind_mut_mem[DType.float32](
            self.head_max_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.head_max_fwd_memory = rebind_mut_mem[DType.float32](
            self.head_max_fwd_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.qk_clip_tau = tau if tau > 0.0 else 0.0
        self.qk_track = True

    def qk_clip_step(mut self) raises:
        """Call after the optimizer step: rescale Q/K projection rows (and
        biases) of every head whose step-max logit exceeded tau. At
        WORLD_SIZE > 1 with sharded Muon the clip already ran inside
        `update()` (see `_qk_clip_sharded`), so this is a no-op there."""
        if self.qk_clip_tau <= 0.0:
            return
        if self.qk_clip_applied:
            self.qk_clip_applied = False
            return
        self._qk_sync_head_max()
        var w_off = 0
        for i in range(Parameters.qkv_weight):
            w_off += self.param_sizes[i]
        var b_off = 0
        for i in range(Parameters.qkv_bias):
            b_off += self.param_sizes[i]
        qk_clip_apply[GPT2_DTYPE, Self.target](
            as_mut_kernel[GPT2_DTYPE](self.params_memory),
            as_mut_kernel[MASTER_DTYPE](self.master_memory),
            USE_BF16,
            w_off,
            b_off,
            as_immut_kernel_from_mut[DType.float32](self.head_max_memory),
            self.config.num_layer,
            self.config.num_heads,
            self.config.channels,
            self.qk_clip_tau,
            self.ctx,
        )

    def qk_max(mut self) raises -> Float32:
        """Max attention logit over all (layer, head) and all training
        micro-steps of the current optimizer step. Valid from the step's last
        backward until the next step's first backward (eval/generation
        forwards in between do not change it). Syncs the device. At
        WORLD_SIZE > 1 this is the GLOBAL max (a collective: every rank must
        call it)."""
        if not self.qk_track:
            return 0.0
        self._qk_sync_head_max()
        var n = self.config.num_layer * self.config.num_heads
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](n)
        self.ctx.enqueue_copy(host, self.head_max_buf)
        self.ctx.synchronize()
        var best = Float32(0.0)
        for i in range(n):
            best = max(best, host[i])
        return best

    def _qk_sync_head_max(mut self) raises:
        """WORLD_SIZE > 1: replace `head_max_buf` by the cross-rank elementwise
        max (each rank saw different data; clipping on local maxima would let
        the replicas' Q/K diverge). Idempotent within a step; a collective, so
        every rank must reach it. No-op at WORLD_SIZE == 1."""
        comptime if Self.WORLD_SIZE > 1:
            if self.qk_head_max_global:
                return
            var n = self.config.num_layer * self.config.num_heads
            var src = self.ctx.enqueue_create_host_buffer[DType.float32](n)
            var dst = self.ctx.enqueue_create_host_buffer[DType.float32](n)
            self.ctx.enqueue_copy(src, self.head_max_buf)
            self.ctx.synchronize()
            self.zero_ctx.allreduce_max_host[DType.float32](
                rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
                    src.unsafe_ptr().as_unsafe_any_origin()
                ),
                rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
                    dst.unsafe_ptr().as_unsafe_any_origin()
                ),
                n,
            )
            self.ctx.enqueue_copy(self.head_max_buf, dst)
            self.ctx.synchronize()
            self.qk_head_max_global = True

    def _qk_clip_sharded(mut self) raises:
        """ZeRO-1/2/3 sharded Muon: apply QK-clip where the data lives, between the
        local updates and the gathers of `_update_sharded_muon`. Q/K rows of
        the matrices this rank owns are scaled in the owner-space param (and
        master) copy; the qkv-bias entries inside this rank's flat optimizer
        shard are scaled in params and the flat master shard. The gathers then
        carry the clipped values to every rank. A collective (max-reduce)."""
        comptime if Self.WORLD_SIZE > 1:
            self._qk_sync_head_max()
            var C = self.config.channels
            var NH = self.config.num_heads
            var head_max = as_immut_kernel_from_mut[DType.float32](
                self.head_max_memory
            )
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                # Group 0 = Q, group 1 = K of the fused qkv weight.
                if sl.owner != self.zero_ctx.rank or sl.k > 1:
                    continue
                qk_clip_matrix[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](
                        self.muon_p_memory.unsafe_offset(sl.local_off)
                    ),
                    as_mut_kernel[MASTER_DTYPE](
                        self.muon_master_memory.unsafe_offset(sl.local_off)
                    ),
                    USE_BF16,
                    sl.l,
                    head_max,
                    NH,
                    C,
                    self.qk_clip_tau,
                    self.ctx,
                )
            var b_lo = self.param_offset(Parameters.qkv_bias)
            var b_hi = b_lo + self.config.num_layer * 3 * C
            var segs = self._adamw_shard_segments()
            for i in range(len(segs)):
                ref sg = segs[i]
                var a = max(sg.flat_start, b_lo)
                var b = min(sg.flat_start + sg.len, b_hi)
                if b <= a:
                    continue
                # ZeRO-1/2 (and non-streaming ZeRO-3): params_memory is the
                # full buffer, offset `a`. ZeRO-3 streaming: params_memory is
                # only this rank's flat shard, so index shard-relative.
                var p_off = a
                if self.z3_streaming:
                    p_off = sg.shard_rel + (a - sg.flat_start)
                qk_clip_bias_range[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](
                        self.params_memory.unsafe_offset(p_off)
                    ),
                    as_mut_kernel[MASTER_DTYPE](
                        self.master_memory.unsafe_offset(
                            sg.compact_off + (a - sg.flat_start)
                        )
                    ),
                    USE_BF16,
                    a - b_lo,
                    b - a,
                    head_max,
                    NH,
                    C,
                    self.qk_clip_tau,
                    self.ctx,
                )
            self.ctx.synchronize()
            self.qk_clip_applied = True

    def allocate_optimizer_moments(mut self) raises:
        var n = self.optimizer_num_parameters
        # Adam moments are always fp32 (MASTER_DTYPE), independent of param dtype.
        self.m_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](n)
        self.v_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](n)
        self.m_buf.enqueue_fill(Scalar[MASTER_DTYPE](0.0))
        self.v_buf.enqueue_fill(Scalar[MASTER_DTYPE](0.0))
        self.ctx.synchronize()
        self.m_memory = rebind_mut_mem[MASTER_DTYPE](
            self.m_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.v_memory = rebind_mut_mem[MASTER_DTYPE](
            self.v_buf.unsafe_ptr().as_unsafe_any_origin()
        )

        comptime if USE_BF16:
            # Mixed precision: keep an fp32 master copy of the weights, seeded
            # from the loaded (low-precision) params promoted to fp32. A one-time
            # host round-trip with the cast (this runs once at startup).
            self.master_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](n)
            self.master_memory = rebind_mut_mem[MASTER_DTYPE](
                self.master_buf.unsafe_ptr().as_unsafe_any_origin()
            )
            # The master copy shadows THIS RANK's optimizer shard. For sharded
            # stages (WORLD_SIZE > 1, zero_stage >= 1) that shard lives at
            # rank * optimizer_num_parameters — seeding from offset 0 would
            # give every rank rank-0's weights as its master and corrupt all
            # rank > 0 shards on the first bf16 update. (The last rank's shard
            # may extend into the zero-filled padding; harmless to copy.)
            # Under ZeRO-3 streaming params_memory holds ONLY this rank's shard
            # at offset 0, so read the master seed from there; otherwise the
            # shard lives at rank*opt inside the full resident buffer.
            var master_src_offset = 0
            comptime if Self.WORLD_SIZE > 1:
                if self.zero_ctx.zero_stage >= 1 and not self.z3_streaming:
                    master_src_offset = (
                        self.zero_ctx.rank * self.optimizer_num_parameters
                    )
            var host_p = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](n)
            var host_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n)
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    host_p.unsafe_ptr().as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                    (
                        self.params_memory.unsafe_offset(master_src_offset)
                    ).as_unsafe_any_origin()
                ),
                size=n,
            )
            self.ctx.synchronize()
            for i in range(n):
                host_m[i] = host_p[i].cast[MASTER_DTYPE]()
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[MASTER_DTYPE], MutAnyOrigin]](
                    self.master_memory.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[MASTER_DTYPE], ImmAnyOrigin]](
                    host_m.unsafe_ptr().as_unsafe_any_origin()
                ),
                size=n,
            )
            self.ctx.synchronize()

        # Persistent scratch for calculate_grad_norm's GPU reduction (see the
        # field comment): sized once here to grid_x, the same
        # num_sm/BLOCK_SIZE/RESIDENT_THREADS formula calculate_grad_norm uses
        # to launch global_norm_squared_gpu, so it never needs to reallocate
        # per step. CPU targets don't reduce through this buffer, so a size-1
        # placeholder (matching the __init__ placeholder above) is enough.
        comptime if is_gpu[Self.target]():
            comptime BLOCK_SIZE = 512
            comptime RESIDENT_THREADS = 2048
            var num_sm = self.ctx.device().get_attribute(
                DeviceAttribute.MULTIPROCESSOR_COUNT
            )
            self.grad_norm_grid_x = ceildiv(
                num_sm * RESIDENT_THREADS, BLOCK_SIZE
            )
            self.grad_norm_out_buf = self.ctx.enqueue_create_buffer[
                DType.float32
            ](self.grad_norm_grid_x)
            self.grad_norm_host_buf = self.ctx.enqueue_create_host_buffer[
                DType.float32
            ](1)

        self.has_allocated_optimizer_moments = True

    def _allocate_rotary_table(mut self) raises:
        """Build the [cos | sin] fp32 table once, sized to the model's max
        sequence length (the wpe row count), which also covers generation."""
        if self.rotary_rows > 0:
            return
        var T_max = self.config.max_seq_len
        var hd = self.config.channels // self.config.num_heads
        var tbl = rotary_table_host(T_max, hd)
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](len(tbl))
        for i in range(len(tbl)):
            host[i] = tbl[i]
        self.rotary_table_buf = self.ctx.enqueue_create_buffer[DType.float32](
            len(tbl)
        )
        self.ctx.enqueue_copy(self.rotary_table_buf, host)
        self.ctx.synchronize()
        self.rotary_table = rebind_mut_mem[DType.float32](
            self.rotary_table_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.rotary_rows = T_max

    def _att_probs_addr(self) -> Int:
        """Where attention stores / reads the softmax probs P, or 0 when the
        allocation was skipped (hal flash route: see `allocate_activations`)."""
        if self.act_sizes[Activations.att_probs] == 0:
            return 0
        return Int(self.acts.att_probs)

    def allocate_activations(mut self, batch_size: Int, seq_len: Int) raises:
        self.batch_size = batch_size
        self.seq_len = seq_len

        var B = batch_size
        var T = seq_len
        var C = self.config.channels
        var V_p = self.config.padded_vocab_size
        var L = self.config.num_layer
        var NH = self.config.num_heads

        self.act_sizes[Activations.encoded] = B * T * C
        self.act_sizes[Activations.ln_1] = L * B * T * C
        self.act_sizes[Activations.ln_1_mean] = L * B * T
        self.act_sizes[Activations.ln_1_rstd] = L * B * T
        self.act_sizes[Activations.qkv] = L * B * T * 3 * C
        self.act_sizes[Activations.lse] = L * B * NH * T
        self.act_sizes[Activations.attn] = L * B * T * C
        self.act_sizes[Activations.attn_proj] = L * B * T * C
        self.act_sizes[Activations.residual_2] = L * B * T * C
        self.act_sizes[Activations.ln_2] = L * B * T * C
        self.act_sizes[Activations.ln_2_mean] = L * B * T
        self.act_sizes[Activations.ln_2_rstd] = L * B * T
        # With activation recompute on, fch and fch_gelu are not persisted per
        # layer: they collapse to a single-layer scratch slot that forward fills
        # and backward rematerializes via the fused FC matmul (see `recompute`).
        var fch_layers = L
        comptime if Self.recompute:
            fch_layers = 1
        self.act_sizes[Activations.fch] = fch_layers * B * T * 4 * C
        self.act_sizes[Activations.fch_gelu] = fch_layers * B * T * 4 * C
        self.act_sizes[Activations.fc_proj] = L * B * T * C
        self.act_sizes[Activations.residual_3] = L * B * T * C
        self.act_sizes[Activations.ln_f] = B * T * C
        self.act_sizes[Activations.ln_f_mean] = B * T
        self.act_sizes[Activations.ln_f_rstd] = B * T
        self.act_sizes[Activations.logits] = self._logits_elems(B, T)
        self.act_sizes[Activations.losses] = B * T
        self.act_sizes[Activations.q] = L * B * T * C
        self.act_sizes[Activations.k] = L * B * T * C
        self.act_sizes[Activations.v] = L * B * T * C
        self.act_sizes[Activations.attn_merged] = L * B * T * C
        # The stored softmax probabilities [L, B, NH, T, T] are never read or
        # written when attention takes the hal flash route (fwd and bwd both,
        # same predicate as the dispatch); skip the allocation (1.21 GB bf16 /
        # 2.42 GB fp32 at B=4 T=1024).
        if hal_flash_skips_att_probs[GPT2_DTYPE, Self.target](
            self.config.channels // NH
        ):
            self.act_sizes[Activations.att_probs] = 0
        else:
            self.act_sizes[Activations.att_probs] = L * B * NH * T * T

        var num_activations = 0
        for i in range(NUM_ACTIVATION_TENSORS):
            num_activations += self.act_sizes[i]
        self.num_activations = num_activations

        if plain_output():
            print("Number of Activations: " + String(self.num_activations))

        # `grad_act_sizes` mirrors `act_sizes`, except that on GPU builds
        # `fch`, `logits`, and `att_probs` are zeroed out: those three
        # `grad_acts` tensors are never meaningfully read or written on the
        # GPU backward path (`logits`/`fch` grads are passed only as the
        # unused `scratch` arg of `matmul_bwd`'s GPU d_weight path —
        # llmm/matmul.mojo `matmul_d_weight_bwd`, `is_gpu[target]()` branch
        # never touches `scratch_ptr`, cuBLAS and vendor-neutral fallback
        # alike; `att_probs`'s grad is never referenced at all — backward
        # reads the *forward*-stored probs via `acts.att_probs`/`kv_cache`,
        # and dP/dS/P live in separate persistent GEMM scratch). This drops
        # `grad_acts_buf` by ~1.9 GB. The CPU d_weight path's `else` branch
        # DOES materialize into `scratch_ptr` (host transpose), so CPU keeps
        # the full sizes; `att_probs` is unused on both targets but left
        # full-size on CPU for simplicity.
        for i in range(NUM_ACTIVATION_TENSORS):
            self.grad_act_sizes[i] = self.act_sizes[i]
        comptime if is_gpu[Self.target]():
            self.grad_act_sizes[Activations.fch] = 0
            self.grad_act_sizes[Activations.logits] = 0
            self.grad_act_sizes[Activations.att_probs] = 0

        # The fp32 statistics/losses are split into their own buffer; everything
        # else stays in the main (param-precision) buffer.
        var stats_size = (
            self.act_sizes[Activations.ln_1_mean]
            + self.act_sizes[Activations.ln_1_rstd]
            + self.act_sizes[Activations.lse]
            + self.act_sizes[Activations.ln_2_mean]
            + self.act_sizes[Activations.ln_2_rstd]
            + self.act_sizes[Activations.ln_f_mean]
            + self.act_sizes[Activations.ln_f_rstd]
            + self.act_sizes[Activations.losses]
        )
        var main_size = num_activations - stats_size

        var num_grad_activations = 0
        for i in range(NUM_ACTIVATION_TENSORS):
            num_grad_activations += self.grad_act_sizes[i]
        # `stats_size` is identical for grad_act_sizes (none of the three
        # shrunk tensors are stats entries).
        var grad_main_size = num_grad_activations - stats_size
        if plain_output():
            print(
                "Number of Activation Gradients: "
                + String(num_grad_activations)
            )

        # Re-allocate device memory and point the structures
        self.acts_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](main_size)
        # Zero once so the stored att_probs' above-diagonal half stays 0 (the
        # causal softmax writes only the lower triangle each step).
        self.ctx.enqueue_memset(self.acts_buf, Scalar[GPT2_DTYPE](0))
        self.grad_acts_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
            grad_main_size
        )
        # One-time full zero at allocation time. Per step, `zero_gradients`
        # (GPU path) only re-zeroes the five accumulator tensors (encoded,
        # attn_proj, residual_2, fc_proj, residual_3); every other grad_acts
        # tensor is overwritten before its first read or never touched on
        # the GPU path (see the per-tensor trace this alloc-time zero backs
        # up as defense-in-depth for step 0).
        self.ctx.enqueue_memset(self.grad_acts_buf, Scalar[GPT2_DTYPE](0))
        self.acts_stats_buf = self.ctx.enqueue_create_buffer[StatsDType](
            stats_size
        )
        self.grad_acts_stats_buf = self.ctx.enqueue_create_buffer[StatsDType](
            stats_size
        )
        if self._chunked_ce():
            self.ce_stats_buf = self.ctx.enqueue_create_buffer[DType.float32](
                3 * B * T
            )
            self.ctx.enqueue_memset(self.ce_stats_buf, Float32(0))

        self.inputs_buf = self.ctx.enqueue_create_host_buffer[DType.int32](
            self.batch_size * self.seq_len
        )
        self.targets_buf = self.ctx.enqueue_create_host_buffer[DType.int32](
            self.batch_size * self.seq_len
        )
        # GPU-visible device copies of the token/target indices (see field docs).
        self.inputs_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](
            self.batch_size * self.seq_len
        )
        self.targets_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](
            self.batch_size * self.seq_len
        )

        # Encoder backward scratch: one bucket per (token, channel_group).
        var wte_c_per_warp = 128
        var num_channel_groups = (C + wte_c_per_warp - 1) // wte_c_per_warp
        self.wte_bucket_capacity = B * T * num_channel_groups
        self.bucket_info_buf = self.ctx.enqueue_create_host_buffer[DType.int32](
            self.wte_bucket_capacity * 4
        )
        self.workload_indices_buf = self.ctx.enqueue_create_host_buffer[
            DType.int32
        ](B * T)

        # Row-map scratch. All host-side: the row map is derived from the host
        # copy of the token ids and consumed by host code that builds bucket
        # rows and collective range lists, so none of it needs to be on device.
        if self.enc_row_sparse:
            var bm_words = bitmap_words(self.config.vocab_size)
            self.enc_bitmap_buf = self.ctx.enqueue_create_host_buffer[
                DType.uint32
            ](bm_words)
            self.enc_bitmap_union_buf = self.ctx.enqueue_create_host_buffer[
                DType.uint32
            ](bm_words)
            self.enc_row_of_token_buf = self.ctx.enqueue_create_host_buffer[
                DType.int32
            ](self.config.vocab_size)

        self.losses_host_buf = self.ctx.enqueue_create_host_buffer[StatsDType](
            self.batch_size * self.seq_len
        )
        self.logits_host_buf = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            self.config.padded_vocab_size
        )

        self.ctx.synchronize()

        self.acts_memory = rebind_mut_mem[GPT2_DTYPE](
            self.acts_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.grad_acts_memory = rebind_mut_mem[GPT2_DTYPE](
            self.grad_acts_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.acts_stats_memory = rebind_mut_mem[StatsDType](
            self.acts_stats_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.grad_acts_stats_memory = rebind_mut_mem[StatsDType](
            self.grad_acts_stats_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.inputs = rebind_mut_mem[DType.int32](
            self.inputs_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.targets = rebind_mut_mem[DType.int32](
            self.targets_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.inputs_dev = rebind_mut_mem[DType.int32](
            self.inputs_dev_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.targets_dev = rebind_mut_mem[DType.int32](
            self.targets_dev_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.bucket_info = rebind_mut_mem[DType.int32](
            self.bucket_info_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.workload_indices = rebind_mut_mem[DType.int32](
            self.workload_indices_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.enc_bitmap = rebind_mut_mem[DType.uint32](
            self.enc_bitmap_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.enc_bitmap_union = rebind_mut_mem[DType.uint32](
            self.enc_bitmap_union_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.enc_row_of_token = rebind_mut_mem[DType.int32](
            self.enc_row_of_token_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.bucket_info_dev_buf = self.ctx.enqueue_create_buffer[DType.int32](
            self.wte_bucket_capacity * 4
        )
        self.workload_indices_dev_buf = self.ctx.enqueue_create_buffer[
            DType.int32
        ](B * T)
        self.bucket_info_dev = rebind_mut_mem[DType.int32](
            self.bucket_info_dev_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.workload_indices_dev = rebind_mut_mem[DType.int32](
            self.workload_indices_dev_buf.unsafe_ptr().as_unsafe_any_origin()
        )

        self.acts.point_activations(
            self.act_sizes, self.acts_memory, self.acts_stats_memory
        )
        self.grad_acts.point_activations(
            self.grad_act_sizes,
            self.grad_acts_memory,
            self.grad_acts_stats_memory,
        )
        self.has_allocated_acts = True
        comptime if ROTARY:
            self._allocate_rotary_table()

    def build_encoder_buckets(mut self, batch_size: Int, seq_len: Int) raises:
        if self.enc_row_sparse:
            self._build_encoder_row_map(batch_size, seq_len)
        self.num_wte_buckets = build_wte_buckets(
            as_immut_kernel_from_mut[DType.int32](self.inputs),
            as_mut_kernel[DType.int32](self.bucket_info),
            as_mut_kernel[DType.int32](self.workload_indices),
            batch_size,
            seq_len,
            self.config.vocab_size,
            self.config.channels,
            self.wte_bucket_capacity,
            as_immut_kernel_from_mut[DType.int32](self.enc_row_of_token),
            self.enc_row_sparse,
        )

    def _build_encoder_row_map(mut self, batch_size: Int, seq_len: Int) raises:
        """Derive this micro-step's compact `wte` row set, identically on every
        rank.

        Three steps, and the middle one is the whole reason this method exists.

        1. Mark the token ids this rank's batch actually uses. An embedding
           gradient is naturally sparse: a row of `wte` receives gradient only
           if its token appears in the batch, so B*T positions can touch at
           most B*T of the 50304 rows.

        2. OR those bitmaps across ranks. Ranks are data-parallel — each reads
           a different slice of the data — so their token sets genuinely
           differ. But `reducescatter_buckets` indexes every PEER's pool at
           offsets taken from the CALLING rank's range list, so ranks holding
           different lists read each other's gradients at the wrong rows. That
           does not deadlock (both barriers sit outside the per-range loop); it
           silently produces wrong gradients. Taking the union here makes the
           row set rank-invariant before any range list is derived from it,
           which is what buys the right to call the collective at all.

        3. Turn the union into coalesced runs. Every rank runs the identical
           deterministic pass over the identical union bitmap, so all ranks
           agree without any further communication.
        """
        var total = batch_size * seq_len
        build_token_bitmap(
            as_immut_kernel_from_mut[DType.int32](self.inputs),
            as_mut_kernel[DType.uint32](self.enc_bitmap),
            total,
            self.config.vocab_size,
        )
        self.zero_ctx.allreduce_or_host[DType.uint32](
            rebind[Pointer[Scalar[DType.uint32], MutAnyOrigin]](
                self.enc_bitmap.as_unsafe_any_origin()
            ),
            rebind[Pointer[Scalar[DType.uint32], MutAnyOrigin]](
                self.enc_bitmap_union.as_unsafe_any_origin()
            ),
            bitmap_words(self.config.vocab_size),
        )
        self.enc_num_rows = build_row_runs(
            as_immut_kernel_from_mut[DType.uint32](self.enc_bitmap_union),
            as_mut_kernel[DType.int32](self.enc_row_of_token),
            self.config.vocab_size,
            self._enc_max_rows(),
            ENC_MERGE_GAP_ROWS,
            self.enc_run_first,
            self.enc_run_len,
        )

    def forward(
        mut self,
        inputs: MutMemPtr[DType.int32],
        targets: MutMemPtr[DType.int32],
        batch_size: Int,
        seq_len: Int,
        grad_accum_steps: Int = 1,
    ) raises:
        var NULL_DTYPE_PTR = MutMemPtr[GPT2_DTYPE].unsafe_dangling()
        var NULL_MASTER_PTR = MutMemPtr[MASTER_DTYPE].unsafe_dangling()
        var NULL_INT32_PTR = MutMemPtr[DType.int32].unsafe_dangling()

        if (
            not self.has_allocated_params
            or self.params_memory == NULL_DTYPE_PTR
        ):
            raise Error("GPT2 error: Parameters not allocated")
        if not self.has_allocated_grads or self.grads_memory == NULL_DTYPE_PTR:
            raise Error("GPT2 error: Gradients not allocated")
        if (
            not self.has_allocated_optimizer_moments
            or self.m_memory == NULL_MASTER_PTR
            or self.v_memory == NULL_MASTER_PTR
        ):
            raise Error("GPT2 error: Optimizer moments not allocated")
        var vocab_size = self.config.vocab_size
        var vocab_size_padded = self.config.padded_vocab_size
        var num_layers = self.config.num_layer
        var num_heads = self.config.num_heads
        var channels = self.config.channels

        # Lazily allocate activations if needed.
        if (
            not self.has_allocated_acts
            or self.acts_memory == NULL_DTYPE_PTR
            or self.grad_acts_memory == NULL_DTYPE_PTR
        ):
            self.allocate_activations(batch_size, seq_len)
        else:
            # The existing activation/gradient allocations must be able to
            # hold this batch; growing them would need a resize+reallocate
            # path, so a larger B or T raises instead.
            if seq_len > self.seq_len or batch_size > self.batch_size:
                raise Error(
                    "GPT2 error: Sequence length or batch size is larger than"
                    " the previous allocations"
                )

        unsafe_memcpy(dest=self.inputs, src=inputs, count=batch_size * seq_len)

        if targets != NULL_INT32_PTR:
            unsafe_memcpy(
                dest=self.targets, src=targets, count=batch_size * seq_len
            )

        # On GPU, upload the token/target indices into device-resident buffers.
        # A HostBuffer pointer read from inside a Metal kernel silently yields
        # zeros, so the encoder / fused classifier must read these device copies.
        # `enc_inputs` / `cls_targets` pick the correct pointer per target below.
        var enc_inputs = self.inputs
        var cls_targets = self.targets
        comptime if is_gpu[Self.target]():
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[DType.int32], MutAnyOrigin]](
                    self.inputs_dev.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[DType.int32], ImmAnyOrigin]](
                    self.inputs.as_unsafe_any_origin()
                ),
                size=batch_size * seq_len,
            )
            enc_inputs = self.inputs_dev
            if targets != NULL_INT32_PTR:
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[DType.int32], MutAnyOrigin]](
                        self.targets_dev.as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[DType.int32], ImmAnyOrigin]](
                        self.targets.as_unsafe_any_origin()
                    ),
                    size=batch_size * seq_len,
                )
                cls_targets = self.targets_dev
            # Metal: in-order queue guarantees host→device copies complete
            # before subsequent GPU kernels see inputs_dev/targets_dev; staging
            # buffer reuse is safe because forward() syncs at the mean_loss
            # read-back (line ~1925) before the next micro-step can overwrite.
            comptime if not HAS_METAL:
                self.ctx.synchronize()

        self.build_encoder_buckets(batch_size, seq_len)

        # On GPU (Metal), bucket_info/workload_indices are HostBuffers and their
        # raw pointers read as zeros inside Metal kernels. Upload the just-built
        # host data to device buffers so the wte-backward GPU kernel reads correctly.
        comptime if is_gpu[Self.target]():
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[DType.int32], MutAnyOrigin]](
                    self.bucket_info_dev.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[DType.int32], ImmAnyOrigin]](
                    self.bucket_info.as_unsafe_any_origin()
                ),
                size=self.num_wte_buckets * 4,
            )
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[DType.int32], MutAnyOrigin]](
                    self.workload_indices_dev.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[DType.int32], ImmAnyOrigin]](
                    self.workload_indices.as_unsafe_any_origin()
                ),
                size=batch_size * seq_len,
            )
            # Metal: in-order queue ensures bucket_info_dev/workload_indices_dev
            # are visible to encoder_fwd before it starts — no explicit sync needed.
            comptime if not HAS_METAL:
                self.ctx.synchronize()

        comptime if Self.WORLD_SIZE > 1:
            if self.z3_streaming:
                # ZeRO-3 streaming: params are shard-only at rest. Gather the
                # embedding/head tensors once here (needed by the encoder now and
                # the LM head / final layernorm later); each transformer layer's
                # tensors are gathered just-in-time inside the layer loop below.
                self._z3_stream_embed()
                self.ctx.synchronize()
            elif self.zero_ctx.zero_stage >= 3:
                # Non-streaming ZeRO-3 (the CPU equivalence harness runs with no
                # coordinator): params stay fully resident and this all-gather is
                # a no-op. Kept so that path's behaviour is unchanged.
                self.zero_ctx.allgather(
                    rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.params_memory.as_unsafe_any_origin()
                    ),
                    self.optimizer_num_parameters,
                )
                self.ctx.synchronize()

        #########################################################
        # Forward Pass
        #########################################################

        var residual: MutMemPtr[GPT2_DTYPE]
        encoder_fwd[GPT2_DTYPE, Self.target, use_wpe=not ROTARY](
            as_mut_kernel[GPT2_DTYPE](self.acts.encoded),
            as_immut_kernel_from_mut[DType.int32](enc_inputs),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.params.wte),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.params.wpe),
            batch_size,
            seq_len,
            channels,
            self.ctx,
        )

        if self.qk_track:
            # Each forward records its own per-head logit maxima from zero.
            self.head_max_fwd_buf.enqueue_fill(Scalar[DType.float32](0.0))

        for layer in range(num_layers):
            # ZeRO-3 streaming: gather this layer's parameters just-in-time and
            # re-point self.params.* into the per-layer window before the l_*
            # slices below are taken.
            if self.z3_streaming:
                self._z3_stream_layer(layer)

            if (
                layer == 0
            ):  # First layer, use the encoded activations as the pointer
                residual = self.acts.encoded
            else:
                residual = self.acts.residual_3.unsafe_offset(
                    (layer - 1) * batch_size * seq_len * channels
                )

            var l_ln_1_gamma = self.params.ln_1_gamma.unsafe_offset(
                layer * channels
            )
            var l_ln_1_beta = self.params.ln_1_beta.unsafe_offset(
                layer * channels
            )
            var l_qkv_weight = self.params.qkv_weight.unsafe_offset(
                layer * (3 * channels) * channels
            )
            var l_qkv_bias = self.params.qkv_bias.unsafe_offset(
                layer * (3 * channels)
            )
            var l_attn_proj_weight = self.params.attn_proj_weight.unsafe_offset(
                layer * channels * channels
            )
            var l_attn_proj_bias = self.params.attn_proj_bias.unsafe_offset(
                layer * channels
            )
            var l_ln_2_gamma = self.params.ln_2_gamma.unsafe_offset(
                layer * channels
            )
            var l_ln_2_beta = self.params.ln_2_beta.unsafe_offset(
                layer * channels
            )
            var l_fc_weight = self.params.fc_weight.unsafe_offset(
                layer * (4 * channels) * channels
            )
            var l_fc_bias = self.params.fc_bias.unsafe_offset(
                layer * (4 * channels)
            )
            var l_proj_weight = self.params.proj_weight.unsafe_offset(
                layer * channels * (4 * channels)
            )
            var l_proj_bias = self.params.proj_bias.unsafe_offset(
                layer * channels
            )

            var l_ln_1 = self.acts.ln_1.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_ln_1_mean = self.acts.ln_1_mean.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_ln_1_rstd = self.acts.ln_1_rstd.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_qkv = self.acts.qkv.unsafe_offset(
                layer * batch_size * seq_len * (3 * channels)
            )
            var l_q = self.acts.q.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_k = self.acts.k.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_v = self.acts.v.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_lse = self.acts.lse.unsafe_offset(
                layer * batch_size * num_heads * seq_len
            )
            var l_attn = self.acts.attn.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_attn_merged = self.acts.attn_merged.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_attn_proj = self.acts.attn_proj.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_residual_2 = self.acts.residual_2.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_ln_2 = self.acts.ln_2.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_ln_2_mean = self.acts.ln_2_mean.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_ln_2_rstd = self.acts.ln_2_rstd.unsafe_offset(
                layer * batch_size * seq_len
            )
            # fch / fch_gelu live in a single-layer scratch slot when recompute
            # is on, so their per-layer offset collapses to 0.
            var fch_layer = layer
            comptime if Self.recompute:
                fch_layer = 0
            var l_fch = self.acts.fch.unsafe_offset(
                fch_layer * batch_size * seq_len * (4 * channels)
            )
            var l_fch_gelu = self.acts.fch_gelu.unsafe_offset(
                fch_layer * batch_size * seq_len * (4 * channels)
            )
            var l_fc_proj = self.acts.fc_proj.unsafe_offset(
                layer * batch_size * seq_len * channels
            )
            var l_residual_3 = self.acts.residual_3.unsafe_offset(
                layer * batch_size * seq_len * channels
            )

            # 1. LayerNorm 1 / Residual Fused
            if layer == 0:
                layernorm_fwd[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](residual),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_gamma),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_beta),
                    EPSILON,
                    as_mut_kernel[StatsDType](l_ln_1_mean),
                    as_mut_kernel[StatsDType](l_ln_1_rstd),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    self.ctx,
                )
            else:
                var prev_residual_2 = self.acts.residual_2.unsafe_offset(
                    (layer - 1) * batch_size * seq_len * channels
                )
                var prev_fc_proj = self.acts.fc_proj.unsafe_offset(
                    (layer - 1) * batch_size * seq_len * channels
                )
                layernorm_fused_residual_fwd[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](residual),
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](prev_residual_2),
                    as_mut_kernel[GPT2_DTYPE](prev_fc_proj),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_gamma),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_beta),
                    EPSILON,
                    as_mut_kernel[StatsDType](l_ln_1_mean),
                    as_mut_kernel[StatsDType](l_ln_1_rstd),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    self.ctx,
                )

            # Matmul QKV. Always bf16, even under LLMM_PRECISION=fp4 (the
            # recipe keeps attention's QKV/out proj + softmax out of FP4 —
            # docs/ai/fp4_training_recipes_research.md §1 "Selective
            # high-precision layers"); only PRECISION=="fp8" takes the
            # matmul_fwd_lowp path here.
            comptime if PRECISION == "fp8" and FP8_SITE_QKV:
                matmul_fwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_qkv),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(3 * channels),
                    self.fp8_state.qkv_input[layer],
                    self.fp8_state.qkv_weight[layer],
                    "qkv",
                    layer,
                    self.ctx,
                )
            else:
                matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_qkv),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(3 * channels),
                    self.ctx,
                )

            # Attention Forward (handles QKV Split/Transpose and Merge Heads internally).
            var head_dim = channels // num_heads
            # Store-P: the forward stores this layer's softmax probs P into
            # acts.att_probs[layer] so the backward reads them back instead of
            # recomputing QKᵀ. Enabled on BOTH targets.
            #
            # NOTE (Metal recompute): disabling the store (att_probs_addr=0)
            # makes the backward take the true per-layer QKᵀ recompute (correct,
            # verified 16/16). The Metal backward must not treat the single,
            # layer-overwritten gemm_att scratch (p_buf) as "the stored P":
            # forward and backward run as two separate whole-model loops, so at
            # backward time p_buf holds only the LAST forward layer's P, which
            # would alias every backward layer to it and amplify gradients with
            # depth. Recompute is NOT enabled because it is a net LOSS with the
            # tensor-core Metal GEMM kernels: measured +3.5% step time (fp32
            # 736.6→762.9 ms, bf16 587.1→606.8 ms, B=4 T=1024) — the att_probs
            # store is not the bottleneck, so the extra backward QKᵀ GEMM costs
            # more than the store saves. Make `_att_probs_addr` return 0 on
            # Metal (`if not HAS_METAL`) to trade that 3.5% for ~2.4 GB (fp32)
            # less memory if T-scaling (att_probs grows as T²) ever makes the
            # store dominate.
            self.kv_cache.att_probs_addr = self._att_probs_addr()
            self.kv_cache.att_probs_layer = layer
            self.kv_cache.att_probs_stride = (
                batch_size * num_heads * seq_len * seq_len
            )
            attention_fwd[
                GPT2_DTYPE,
                Self.target,
                use_soft_exp=ATTN_SOFT_EXP,
                qk_norm=QK_NORM,
                rotary=ROTARY,
            ](
                as_mut_kernel[GPT2_DTYPE](l_qkv),
                as_mut_kernel[GPT2_DTYPE](l_q),
                as_mut_kernel[GPT2_DTYPE](l_k),
                as_mut_kernel[GPT2_DTYPE](l_v),
                as_mut_kernel[GPT2_DTYPE](l_attn),
                as_mut_kernel[GPT2_DTYPE](l_attn_merged),
                as_mut_kernel[StatsDType](l_lse),
                Int64(batch_size),
                Int64(num_heads),
                Int64(seq_len),
                Int64(head_dim),
                self.ctx,
                cache=rebind[KVCachePtr](Pointer(to=self.kv_cache)),
                head_max=Optional[MutKernelPtr[DType.float32]](
                    as_mut_kernel[DType.float32](
                        self.head_max_fwd_memory.unsafe_offset(
                            layer * num_heads
                        )
                    )
                ) if self.qk_track else None,
                q_mul=self.attn_q_mul,
                rot_table=as_immut_kernel_from_mut[DType.float32](
                    self.rotary_table
                ),
                rot_rows=self.rotary_rows,
            )

            # Matmul Attn Proj. Always bf16 under fp4 (same rationale as the
            # QKV site above — attention stays out of FP4 per the recipe).
            comptime if PRECISION == "fp8" and FP8_SITE_ATTN_PROJ:
                matmul_fwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_attn_proj),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_attn_merged),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(channels),
                    self.fp8_state.attn_proj_input[layer],
                    self.fp8_state.attn_proj_weight[layer],
                    "attn_proj",
                    layer,
                    self.ctx,
                )
            else:
                matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_attn_proj),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_attn_merged),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(channels),
                    self.ctx,
                )
            # LayerNorm 2 & Residual.
            layernorm_fused_residual_fwd[GPT2_DTYPE, Self.target](
                as_mut_kernel[GPT2_DTYPE](l_residual_2),
                as_mut_kernel[GPT2_DTYPE](l_ln_2),
                as_mut_kernel[GPT2_DTYPE](residual),
                as_mut_kernel[GPT2_DTYPE](l_attn_proj),
                as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_2_gamma),
                as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_2_beta),
                EPSILON,
                as_mut_kernel[StatsDType](l_ln_2_mean),
                as_mut_kernel[StatsDType](l_ln_2_rstd),
                Int64(batch_size),
                Int64(seq_len),
                Int64(channels),
                self.ctx,
            )

            # Matmul FC (fused GELU). One of the two FP4-eligible MLP
            # linears (docs/ai/fp4_training_recipes_research.md §1): under
            # PRECISION=="fp4", middle blocks (_layer_in_fp4_range) take
            # matmul_fwd_fp4; first/last blocks fall through to the same
            # bf16 matmul_fwd the fp32/bf16 builds use. fp8 is unchanged
            # (matmul_fwd_lowp on every layer, byte-identical to before).
            comptime if PRECISION == "fp8" and FP8_SITE_FC:
                matmul_fwd_lowp[GPT2_DTYPE, Self.target, use_gelu=True](
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](l_fch),
                    as_mut_kernel[GPT2_DTYPE](l_ln_2),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(4 * channels),
                    self.fp8_state.fc_input[layer],
                    self.fp8_state.fc_weight[layer],
                    "fc",
                    layer,
                    self.ctx,
                )
            elif PRECISION == "fp4":
                if _layer_in_fp4_range(layer, num_layers):
                    matmul_fwd_fp4[GPT2_DTYPE, Self.target, use_gelu=True](
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](l_fch),
                        as_mut_kernel[GPT2_DTYPE](l_ln_2),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_bias),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(channels),
                        Int64(4 * channels),
                        self.ctx,
                    )
                else:
                    matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=True](
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](l_fch),
                        as_mut_kernel[GPT2_DTYPE](l_ln_2),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_bias),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(channels),
                        Int64(4 * channels),
                        self.ctx,
                    )
            else:
                matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=True](
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](l_fch),
                    as_mut_kernel[GPT2_DTYPE](l_ln_2),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(4 * channels),
                    self.ctx,
                )

            # Matmul Proj. The other FP4-eligible MLP linear — same
            # three-way dispatch as the FC site above.
            comptime if PRECISION == "fp8" and FP8_SITE_PROJ:
                matmul_fwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_fc_proj),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(4 * channels),
                    Int64(channels),
                    self.fp8_state.proj_input[layer],
                    self.fp8_state.proj_weight[layer],
                    "proj",
                    layer,
                    self.ctx,
                )
            elif PRECISION == "fp4":
                if _layer_in_fp4_range(layer, num_layers):
                    matmul_fwd_fp4[GPT2_DTYPE, Self.target, use_gelu=False](
                        as_mut_kernel[GPT2_DTYPE](l_fc_proj),
                        as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_bias),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(4 * channels),
                        Int64(channels),
                        self.ctx,
                    )
                else:
                    matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=False](
                        as_mut_kernel[GPT2_DTYPE](l_fc_proj),
                        as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_bias),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(4 * channels),
                        Int64(channels),
                        self.ctx,
                    )
            else:
                matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](l_fc_proj),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(4 * channels),
                    Int64(channels),
                    self.ctx,
                )

        # Final LayerNorm
        var last_residual_3 = self.acts.residual_3.unsafe_offset(
            (num_layers - 1) * batch_size * seq_len * channels
        )
        var last_residual_2 = self.acts.residual_2.unsafe_offset(
            (num_layers - 1) * batch_size * seq_len * channels
        )
        var last_fc_proj = self.acts.fc_proj.unsafe_offset(
            (num_layers - 1) * batch_size * seq_len * channels
        )
        layernorm_fused_residual_fwd[GPT2_DTYPE, Self.target](
            as_mut_kernel[GPT2_DTYPE](last_residual_3),
            as_mut_kernel[GPT2_DTYPE](self.acts.ln_f),
            as_mut_kernel[GPT2_DTYPE](last_residual_2),
            as_mut_kernel[GPT2_DTYPE](last_fc_proj),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.params.ln_f_gamma),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.params.ln_f_beta),
            EPSILON,
            as_mut_kernel[StatsDType](self.acts.ln_f_mean),
            as_mut_kernel[StatsDType](self.acts.ln_f_rstd),
            Int64(batch_size),
            Int64(seq_len),
            Int64(channels),
            self.ctx,
        )

        # Output Logits (wte has no bias). Vocab-tiled: `logits` is row-major
        # [B*T, V_p], so tile t writes the column slice [t0, t0+oc) with the
        # full V_p row stride, and reads wte rows [t0, t0+oc) — a contiguous row
        # range. The reduction axis is `channels`, which tiling does not split,
        # so the logits are bit-identical to the untiled GEMM.
        var lm_tile_rows = self._lm_head_tile_rows()
        # Chunked cross-entropy takes over the whole LM head + classifier when
        # there are targets. Without targets there is no loss to compute and the
        # caller wants raw logits for every column, so the stock path runs.
        var chunked_ce = self._chunked_ce() and targets != NULL_INT32_PTR
        if self._chunked_ce() and targets == NULL_INT32_PTR:
            # Generation/inference under chunking: the full-width write below
            # needs the inference reserve `_logits_elems` set aside. Anything
            # that outgrows it is a bug in that sizing, not a silent overrun.
            if (
                batch_size * seq_len * vocab_size_padded
                > self.act_sizes[Activations.logits]
            ):
                raise Error(
                    "GPT2 error: chunked cross-entropy is on and this"
                    " no-targets forward needs more logits room than the"
                    " inference reserve holds"
                )
        if chunked_ce:
            # Two-pass online softmax over vocab tiles. `acts.logits` is a
            # single PACKED [B*T, oc] tile, reused by every tile — the full
            # (B*T, V_p) matrix is never formed. Pass 1 accumulates the running
            # per-row (max, sum-exp) and the target logit; the loss epilogue and
            # pass 2 (in backward()) consume those.
            var rows = batch_size * seq_len
            var m_ptr = self._ce_stats_ptr()
            var s_ptr = m_ptr.unsafe_offset(rows)
            var xt_ptr = m_ptr.unsafe_offset(2 * rows)
            var t0 = 0
            var first = True
            while t0 < vocab_size_padded:
                var oc = min(lm_tile_rows, vocab_size_padded - t0)
                var w_tile = self._lm_head_tile(t0, oc)
                matmul_lm_head_fwd_tile[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                    oc,  # packed: the tile IS the buffer
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.ln_f),
                    as_immut_kernel_from_mut[GPT2_DTYPE](w_tile),
                    rows,
                    channels,
                    oc,
                    self.ctx,
                )
                # No sync between the GEMM and the reduction: cuBLASLt is bound
                # to `ctx.stream()` (see `_matmul_cublaslt`) and enqueued
                # kernels run on that same stream, so the ordering is the
                # stream's. The one sync this path needs is the shared
                # `not HAS_METAL` sync after the branch, which guards the
                # device->host loss copy.
                chunked_ce_pass1[GPT2_DTYPE, Self.target](
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.logits),
                    as_mut_kernel[DType.float32](m_ptr),
                    as_mut_kernel[DType.float32](s_ptr),
                    as_mut_kernel[DType.float32](xt_ptr),
                    as_immut_kernel_from_mut[DType.int32](cls_targets),
                    rows,
                    oc,
                    t0,
                    # Live vocabulary columns in this tile: everything at or
                    # past V is the [V, V_p) padding and must not enter the
                    # softmax reduction.
                    max(min(oc, vocab_size - t0), 0),
                    first,
                    self.ctx,
                )
                first = False
                t0 += lm_tile_rows
        elif self._lm_head_num_tiles() == 1:
            # K=1: the single "tile" is the whole head (a plain pointer unless
            # ZeRO-3 streams the untied head, see `_lm_head_tile`).
            var w_head = self._lm_head_tile(0, vocab_size_padded)
            matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=False, has_bias=False](
                as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                as_mut_kernel[GPT2_DTYPE](self.acts.ln_f),
                as_immut_kernel_from_mut[GPT2_DTYPE](w_head),
                as_immut_kernel_from_mut[GPT2_DTYPE](NULL_DTYPE_PTR),
                Int64(batch_size),
                Int64(seq_len),
                Int64(channels),
                Int64(vocab_size_padded),
                self.ctx,
            )
        else:
            var t0 = 0
            while t0 < vocab_size_padded:
                var oc = min(lm_tile_rows, vocab_size_padded - t0)
                var w_tile = self._lm_head_tile(t0, oc)
                matmul_lm_head_fwd_tile[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](
                        self.acts.logits.unsafe_offset(t0)
                    ),
                    vocab_size_padded,
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.ln_f),
                    as_immut_kernel_from_mut[GPT2_DTYPE](w_tile),
                    batch_size * seq_len,
                    channels,
                    oc,
                    self.ctx,
                )
                t0 += lm_tile_rows
        # Metal: matmul_fwd and fused_classifier are both GPU kernels; the
        # in-order queue sequences them without an explicit sync.
        comptime if not HAS_METAL:
            self.ctx.synchronize()

        # Fused classifier: cross-entropy loss AND dlogits in ONE pass (llm.c's
        # structure). Since dL/dloss = 1/(B·T·grad_accum_steps) is a constant, we
        # seed it here and write dlogits in-place into acts.logits now — the
        # backward reads them directly and skips a second 206M-element pass.
        if targets != NULL_INT32_PTR:
            var dloss_mean = Scalar[DType.float32](1.0) / Scalar[DType.float32](
                batch_size * seq_len * grad_accum_steps
            )
            for i in range(batch_size * seq_len):
                self.losses_host_buf[i] = dloss_mean
            comptime if is_cpu[Self.target]():
                if self.debug_stall_cpu_queue:
                    stall_cpu_queue(self.ctx)
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[StatsDType], MutAnyOrigin]](
                    self.grad_acts.losses.as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[StatsDType], ImmAnyOrigin]](
                    self.losses_host_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                size=batch_size * seq_len,
            )
            # The dL/dloss seed above is an ASYNC enqueue_copy, but on CPU it is
            # read SYNCHRONOUSLY on the host: fused_classifier_cpu runs under
            # sync_parallelize and never enters the device queue, so nothing
            # orders it after the copy. Without this barrier the reader races
            # the copy, and any row whose `d_losses_ptr[idx]` read wins sees the
            # buffer's PRE-copy contents — zero, or uninitialized heap on a
            # freshly allocated model. That row's dlogits are then garbage, and
            # since dlogits is the root of the whole backward, EVERY parameter
            # gradient is corrupted. The loss is unaffected (it is computed from
            # the logits before the in-place dlogits overwrite), which is what
            # made this so hard to see: ~1 in 4000 CPU steps, silently wrong
            # gradients.
            #
            # Placed BEFORE the chunked/dense branch on purpose. The dense arm
            # reads grad_acts.losses right below; the chunked arm defers that
            # read to backward's pass 2. synchronize() drains the queue, so one
            # barrier here makes the seed visible to BOTH, whenever they get to
            # it — rather than leaving the chunked path to re-derive the same
            # ordering requirement somewhere less obvious.
            #
            # GPU targets need no barrier — there the copy and the consuming
            # kernel are both enqueued on this context's stream, which already
            # orders them.
            comptime if is_cpu[Self.target]():
                self.ctx.synchronize()

            if chunked_ce:
                # The tiles already went past in pass 1; all that is left is
                # the log-softmax epilogue on the finished (max, sum-exp).
                # dlogits are NOT written here — backward's pass 2 recomputes
                # each tile and produces them one tile at a time.
                var rows = batch_size * seq_len
                var m_ptr = self._ce_stats_ptr()
                chunked_ce_loss[Self.target](
                    as_mut_kernel[StatsDType](self.acts.losses),
                    as_immut_kernel_from_mut[DType.float32](m_ptr),
                    as_immut_kernel_from_mut[DType.float32](
                        m_ptr.unsafe_offset(rows)
                    ),
                    as_immut_kernel_from_mut[DType.float32](
                        m_ptr.unsafe_offset(2 * rows)
                    ),
                    rows,
                    self.ctx,
                )
            else:
                fused_classifier[GPT2_DTYPE, Self.target, write_d_logits=True](
                    as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                    as_mut_kernel[StatsDType](self.acts.losses),
                    as_immut_kernel_from_mut[DType.float32](
                        self.grad_acts.losses
                    ),
                    as_immut_kernel_from_mut[DType.int32](cls_targets),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(vocab_size),
                    Int64(vocab_size_padded),
                    self.ctx,
                )

            # Non-Metal: ensure fused_classifier completes before the
            # device→host copy that follows (no in-order guarantee on CUDA).
            # Metal: in-order queue sequences fused_classifier → enqueue_copy
            # automatically; the actual CPU read is guarded by the sync below.
            comptime if not HAS_METAL:
                self.ctx.synchronize()

            var count = batch_size * seq_len
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[StatsDType], MutAnyOrigin]](
                    self.losses_host_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[StatsDType], ImmAnyOrigin]](
                    self.acts.losses.as_unsafe_any_origin()
                ),
                size=count,
            )
            self.ctx.synchronize()

            var total_loss: Float32 = 0.0
            for i in range(count):
                total_loss += self.losses_host_buf[i].cast[DType.float32]()
            self.mean_loss = total_loss / Float32(count)

    def sample_next_token(mut self, t: Int, mut coin: Float32) raises -> Int:
        """Sample the token following position t-1 from the last forward().

        Shared by the training loop's periodic sample and infer_gpt2, so the
        logits readback lives in exactly one place. Copies the first
        vocab_size logits of row t-1 (B=1 layout) into logits_host_buf and
        samples from them in their native GPT2_DTYPE; sample_softmax widens
        each element to fp32 on read. A previous duplicate of this code in the
        training loop reinterpreted the bf16 buffer as float32 and produced
        gibberish samples (docs/ai/attention_stale_upper_triangle_generation_bug.md).
        """
        var vocab_size = self.config.vocab_size
        var dev_logits_ptr = self.acts.logits.unsafe_offset(
            (t - 1) * self.config.padded_vocab_size
        )
        self.ctx.enqueue_copy(
            dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                self.logits_host_buf.unsafe_ptr().as_unsafe_any_origin()
            ),
            src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                dev_logits_ptr.as_unsafe_any_origin()
            ),
            size=vocab_size,
        )
        self.ctx.synchronize()
        var logits = rebind[ImmutMemPtr[GPT2_DTYPE]](
            self.logits_host_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        return sample_softmax[GPT2_DTYPE](logits, vocab_size, coin)

    def zero_gradients(mut self, zero_param_grads: Bool = True) raises:
        # Activation gradients are scratch and are always re-zeroed. Parameter
        # gradients accumulate across micro-steps, so they are only zeroed on the
        # first micro-step (zero_param_grads=False on later micro-steps lets the
        # backward kernels keep `+=`-accumulating into them).
        comptime if is_cpu[Self.target]():
            if self.debug_stall_cpu_queue:
                stall_cpu_queue(self.ctx)
        if zero_param_grads and self.has_allocated_grads:
            if self._use_bucketing():
                # No monolithic gradient buffer exists under bucketing: zero the
                # reduced-shard accumulator once at the first micro-step. Each
                # bucket's reduce-scatter += accumulates into it across the
                # grad-accum loop, and backward zeroes each pool slice itself
                # before its bucket's kernels run.
                self.grad_shard_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
                if self.optimizer_kind == 1:
                    # Owner-space accumulator for the Muon matrices.
                    self.muon_g_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
            else:
                self.grads_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))

        comptime if is_cpu[Self.target]():
            # CPU backward kernels were not audited for overwrite-vs-accumulate
            # semantics (that trace only covers the GPU dispatch), so keep the
            # original full-buffer zero here (guarded exactly as before this
            # change). This is not the perf target.
            if self.has_allocated_acts:
                self.grad_acts_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
        else:
            if self.has_allocated_acts:
                # Of the 18 tensors in grad_acts_buf, only 5 are read-modify-
                # write accumulators: `encoded`, `attn_proj`, `residual_2`,
                # `fc_proj`, and `residual_3` are the `+=` targets of the
                # fused-residual-backward broadcast (layernorm.mojo
                # ~1653-1663). Every other tensor is overwritten before its
                # first read (e.g. cuBLASLt d_input GEMMs, beta=0) or never
                # touched on the GPU path (`fch`, `logits`, `att_probs` are
                # passed only as an unused GPU-path scratch arg). Zeroing just
                # these accumulators instead of the full 3.29 GB buffer drops
                # the fill from ~17.5 ms to ~1.6 ms/step.
                #
                # `attn_proj`+`residual_2` and `fc_proj`+`residual_3` are
                # adjacent in `ActivationTensors.point_activations`'s buffer
                # layout (no stats tensor in between — those live in a
                # separate buffer), so each pair is one contiguous fill.
                # Offsets/counts are derived from `self.grad_act_sizes` (not
                # `self.act_sizes`, and not hardcoded): on GPU builds `fch`,
                # `logits`, `att_probs` are sized 0 in `grad_act_sizes` (see
                # `allocate_activations`), which shifts the fc_proj/
                # residual_3 offset down by `fch`'s size — using `act_sizes`
                # here (the *forward* acts layout, still full-size) would
                # compute an offset into memory `grad_acts_buf` does not
                # have. This also tracks other config changes
                # (`Self.recompute` shrinking `fch`/`fch_gelu`).
                var off_encoded = 0
                var cnt_encoded = self.grad_act_sizes[Activations.encoded]

                var off_attn_proj = (
                    self.grad_act_sizes[Activations.encoded]
                    + self.grad_act_sizes[Activations.ln_1]
                    + self.grad_act_sizes[Activations.qkv]
                    + self.grad_act_sizes[Activations.attn]
                )
                var cnt_attn_proj_residual_2 = (
                    self.grad_act_sizes[Activations.attn_proj]
                    + self.grad_act_sizes[Activations.residual_2]
                )

                var off_fc_proj = (
                    off_attn_proj
                    + cnt_attn_proj_residual_2
                    + self.grad_act_sizes[Activations.ln_2]
                    + self.grad_act_sizes[Activations.fch]
                    + self.grad_act_sizes[Activations.fch_gelu]
                )
                var cnt_fc_proj_residual_3 = (
                    self.grad_act_sizes[Activations.fc_proj]
                    + self.grad_act_sizes[Activations.residual_3]
                )

                self.ctx.enqueue_memset(
                    self.grad_acts_buf.create_sub_buffer[GPT2_DTYPE](
                        off_encoded, cnt_encoded
                    ),
                    Scalar[GPT2_DTYPE](0),
                )
                self.ctx.enqueue_memset(
                    self.grad_acts_buf.create_sub_buffer[GPT2_DTYPE](
                        off_attn_proj, cnt_attn_proj_residual_2
                    ),
                    Scalar[GPT2_DTYPE](0),
                )
                self.ctx.enqueue_memset(
                    self.grad_acts_buf.create_sub_buffer[GPT2_DTYPE](
                        off_fc_proj, cnt_fc_proj_residual_3
                    ),
                    Scalar[GPT2_DTYPE](0),
                )
        # Metal: enqueue_memset/fill ops and subsequent backward kernels are
        # all on the same in-order queue; no sync needed for GPU→GPU ordering.
        comptime if not HAS_METAL:
            self.ctx.synchronize()

    def backward(
        mut self,
        grad_accum_steps: Int = 1,
        micro_step: Int = 0,
        step: Int = 0,
    ) raises:
        if self.mean_loss == -1.0:
            raise Error("GPT2 error: must call forward pass first")
        if not self.has_allocated_acts:
            raise Error("GPT2 error: activations not allocated")

        # Zero the parameter gradients only at the first micro-step so they
        # accumulate over the gradient-accumulation loop.
        self.zero_gradients(zero_param_grads=(micro_step == 0))

        if self.qk_track:
            # QK-clip: fold this micro-step's forward logit maxima into the
            # optimizer-step max (overwrite on micro-step 0). Done here, not in
            # forward, so eval/generation forwards never count toward the clip.
            qk_head_max_fold[Self.target](
                as_mut_kernel[DType.float32](self.head_max_memory),
                as_immut_kernel_from_mut[DType.float32](
                    self.head_max_fwd_memory
                ),
                self.config.num_layer * self.config.num_heads,
                micro_step == 0,
                self.ctx,
            )
            self.qk_head_max_global = False

        var NULL_DTYPE_PTR = MutMemPtr[GPT2_DTYPE].unsafe_dangling()

        # fp4 SR step counter: unique per (training step, micro-step) so
        # grad-accum micro-steps draw distinct dither; only consulted under
        # fp4.
        var fp4_sr_step = step * grad_accum_steps + micro_step

        var batch_size = self.batch_size
        var seq_len = self.seq_len
        var channels = self.config.channels
        var num_layers = self.config.num_layer
        var num_heads = self.config.num_heads
        var vocab_size = self.config.vocab_size
        var vocab_size_padded = self.config.padded_vocab_size
        var head_dim = channels // num_heads
        var layer_stride = batch_size * seq_len * channels
        var qkv_layer_stride = layer_stride * 3
        var fch_layer_stride = layer_stride * 4

        # ZeRO-2/3 backward gradient bucketing (see
        # docs/ai/zero_grad_bucketing_design_2026-07-14.md). Instead of writing
        # the whole tensor-major gradient buffer and reduce-scattering once at
        # the end, each bucket (the LM-head wte grad; ln_f; each transformer
        # layer's 12 tensors; the encoder wte/wpe grad) is produced into a small
        # reused pool by repointing self.grads.* into it, then reduce-scattered
        # into the persistent shard accumulator and the pool recycled.
        var bucketing = self._use_bucketing()
        # Flat base (global padded-parameter offset) of every parameter tensor:
        # prefix sums of param_sizes, matching point_parameters' tensor-major
        # layout that the optimizer shard slices [r*opt, (r+1)*opt) tile.
        var flat_base = List[Int]()
        var _fb_acc = 0
        for i in range(len(self.param_sizes)):
            flat_base.append(_fb_acc)
            _fb_acc += self.param_sizes[i]
        # Per-layer stride (param_sizes[i] / num_layers) and pool slot for each
        # of the 12 per-layer tensors [ln_1_gamma .. proj_bias]; other tensors
        # get stride 0 / slot 0 (their buckets start at pool offset 0).
        var layer_grad_stride = List[Int]()
        var pool_slot = List[Int]()
        var _ps_acc = 0
        for i in range(len(self.param_sizes)):
            if Parameters.ln_1_gamma <= i <= Parameters.proj_bias:
                layer_grad_stride.append(self.param_sizes[i] // num_layers)
                pool_slot.append(_ps_acc)
                _ps_acc += self.param_sizes[i] // num_layers
            else:
                layer_grad_stride.append(0)
                pool_slot.append(0)
        var per_layer_pool = _ps_acc
        var wte_size = self.param_sizes[Parameters.wte]
        var wpe_size = self.param_sizes[Parameters.wpe]
        var pool = self.grad_pool_memory

        ##############################################################
        # Backward Pass
        ##############################################################

        # NOTE: The fused classifier (cross-entropy loss + dlogits) runs ONCE,
        # in forward(), which wrote dlogits in-place into acts.logits with the
        # constant dL/dloss = 1/(B·T·grad_accum_steps). The backward reads them
        # directly here, with no second 206M-element pass (matches llm.c).

        # Bucket 1 — wte (LM-head contribution). wte is tied (written again by
        # encoder_bwd at the end); reduce-scatter linearity lets its two
        # contributions accumulate onto the shard separately so it need not stay
        # resident across the layer loop.
        var lm_tile_rows = self._lm_head_tile_rows()
        if self._chunked_ce():
            # Chunked cross-entropy, pass 2. forward() left only the per-row
            # (max, sum-exp) behind, so each tile's logits are RECOMPUTED here
            # (one extra LM-head forward GEMM per step in total), turned into
            # that tile's dlogits in place, and consumed immediately by the same
            # tile's d_weight/d_input GEMMs.
            #
            # A tile's dlogits are transient, so their producer and consumer had
            # to fuse — but only with each other, and both live here. forward()
            # and backward() stay the two separable calls they always were,
            # because the ONLY thing this pass needs from pass 1 is the per-row
            # (max, sum-exp) pair, not the logits. Recomputing is legal because
            # both GEMM inputs — acts.ln_f and params.wte — are unchanged since
            # forward (parameters do not move until update()).
            var rows = batch_size * seq_len
            var m_ptr = self._ce_stats_ptr()
            var s_ptr = m_ptr.unsafe_offset(rows)
            var cls_targets = self.targets
            comptime if is_gpu[Self.target]():
                cls_targets = self.targets_dev
            var t0 = 0
            var first = True
            while t0 < vocab_size_padded:
                var oc = min(lm_tile_rows, vocab_size_padded - t0)
                if bucketing:
                    self._set_head_grad_ptr(
                        pool
                    )  # pool[0 : oc*C], recycled per tile
                    self._zero_grad_pool(oc * channels)
                var dw = pool if bucketing else (
                    self._head_grad_ptr().unsafe_offset(t0 * channels)
                )
                var w_tile = self._lm_head_tile(t0, oc)

                # Recompute this tile's logits into the packed scratch. The
                # inputs (`ln_f`, `wte`) have not changed since forward, so this
                # reproduces pass 1's values exactly.
                matmul_lm_head_fwd_tile[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                    oc,
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.ln_f),
                    as_immut_kernel_from_mut[GPT2_DTYPE](w_tile),
                    rows,
                    channels,
                    oc,
                    self.ctx,
                )
                # Same stream-ordering argument as the forward pass: the
                # recompute GEMM, this conversion, and the backward GEMMs below
                # are all on `ctx.stream()`, in that order.
                chunked_ce_pass2[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                    as_immut_kernel_from_mut[DType.float32](m_ptr),
                    as_immut_kernel_from_mut[DType.float32](s_ptr),
                    as_immut_kernel_from_mut[DType.float32](
                        self.grad_acts.losses
                    ),
                    as_immut_kernel_from_mut[DType.int32](cls_targets),
                    rows,
                    oc,
                    t0,
                    max(min(oc, vocab_size - t0), 0),
                    self.ctx,
                )

                matmul_lm_head_bwd_tile[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](self.grad_acts.ln_f),
                    as_mut_kernel[GPT2_DTYPE](dw),
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.logits),
                    oc,  # packed
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.ln_f),
                    as_immut_kernel_from_mut[GPT2_DTYPE](w_tile),
                    as_mut_kernel[GPT2_DTYPE](self.grad_acts.logits),
                    rows,
                    channels,
                    oc,
                    not first,  # accumulate d_ln_f after the first tile
                    self.ctx,
                )
                if bucketing:
                    var d = List[Int]()
                    d.append(flat_base[self._head_t()] + t0 * channels)
                    var po = List[Int]()
                    po.append(0)
                    var ln = List[Int]()
                    ln.append(oc * channels)
                    self._reduce_grad_bucket(d, po, ln)
                first = False
                t0 += lm_tile_rows
        elif self._lm_head_num_tiles() == 1:
            if bucketing:
                self._set_head_grad_ptr(pool)  # pool[0 : wte_size]
                self._zero_grad_pool(wte_size)

            # LM head matmul backward (wte has no bias).
            var w_head = self._lm_head_tile(0, vocab_size_padded)
            matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=False, has_bias=False](
                as_mut_kernel[GPT2_DTYPE](self.grad_acts.ln_f),
                as_mut_kernel[GPT2_DTYPE](self._head_grad_ptr()),
                as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                as_mut_kernel[GPT2_DTYPE](self.acts.logits),
                as_mut_kernel[GPT2_DTYPE](self.acts.ln_f),
                as_immut_kernel_from_mut[GPT2_DTYPE](w_head),
                as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                as_mut_kernel[GPT2_DTYPE](self.grad_acts.logits),
                Int64(batch_size),
                Int64(seq_len),
                Int64(channels),
                Int64(vocab_size_padded),
                self.ctx,
            )

            if bucketing:
                var d = List[Int]()
                d.append(flat_base[self._head_t()])
                var po = List[Int]()
                po.append(0)
                var ln = List[Int]()
                ln.append(wte_size)
                self._reduce_grad_bucket(d, po, ln)
        else:
            # Vocab-tiled LM head backward. Each tile owns a contiguous row
            # range of wte and its gradient, so under bucketing the pool only
            # ever holds ONE tile (tile_rows*C) instead of all of wte, and each
            # tile is reduce-scattered onto the shard before the pool is
            # recycled — reduce-scatter is linear, so the per-tile
            # contributions sum exactly as the single whole-wte bucket did.
            # d_ln_f, by contrast, sums over the vocabulary: the first tile
            # overwrites it and the rest accumulate.
            var t0 = 0
            var first = True
            while t0 < vocab_size_padded:
                var oc = min(lm_tile_rows, vocab_size_padded - t0)
                if bucketing:
                    self._set_head_grad_ptr(
                        pool
                    )  # pool[0 : oc*C], recycled per tile
                    self._zero_grad_pool(oc * channels)
                var dw = pool if bucketing else (
                    self._head_grad_ptr().unsafe_offset(t0 * channels)
                )
                var w_tile = self._lm_head_tile(t0, oc)
                matmul_lm_head_bwd_tile[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](self.grad_acts.ln_f),
                    as_mut_kernel[GPT2_DTYPE](dw),
                    as_immut_kernel_from_mut[GPT2_DTYPE](
                        self.acts.logits.unsafe_offset(t0)
                    ),
                    vocab_size_padded,
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.acts.ln_f),
                    as_immut_kernel_from_mut[GPT2_DTYPE](w_tile),
                    as_mut_kernel[GPT2_DTYPE](self.grad_acts.logits),
                    batch_size * seq_len,
                    channels,
                    oc,
                    not first,  # accumulate d_ln_f after the first tile
                    self.ctx,
                )
                if bucketing:
                    var d = List[Int]()
                    d.append(flat_base[self._head_t()] + t0 * channels)
                    var po = List[Int]()
                    po.append(0)
                    var ln = List[Int]()
                    ln.append(oc * channels)
                    self._reduce_grad_bucket(d, po, ln)
                first = False
                t0 += lm_tile_rows

        if bucketing:
            # Bucket 2 — ln_f (gamma at pool[0], beta at pool[C]).
            self.grads.ln_f_gamma = pool
            self.grads.ln_f_beta = pool.unsafe_offset(channels)
            self._zero_grad_pool(2 * channels)

        # Final fused LayerNorm backward.
        var last_layer = num_layers - 1
        var last_residual_3 = self.acts.residual_3.unsafe_offset(
            last_layer * layer_stride
        )
        var last_residual_2 = self.acts.residual_2.unsafe_offset(
            last_layer * layer_stride
        )
        var last_fc_proj = self.acts.fc_proj.unsafe_offset(
            last_layer * layer_stride
        )
        var d_last_residual_2 = self.grad_acts.residual_2.unsafe_offset(
            last_layer * layer_stride
        )
        var d_last_fc_proj = self.grad_acts.fc_proj.unsafe_offset(
            last_layer * layer_stride
        )

        layernorm_fused_residual_bwd[GPT2_DTYPE, Self.target](
            as_mut_kernel[GPT2_DTYPE](d_last_residual_2),
            as_mut_kernel[GPT2_DTYPE](d_last_fc_proj),
            as_mut_kernel[GPT2_DTYPE](self.grad_acts.ln_f),
            as_mut_kernel[GPT2_DTYPE](last_residual_3),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.params.ln_f_gamma),
            as_mut_kernel[StatsDType](self.acts.ln_f_mean),
            as_mut_kernel[StatsDType](self.acts.ln_f_rstd),
            as_mut_kernel[GPT2_DTYPE](self.grads.ln_f_gamma),
            as_mut_kernel[GPT2_DTYPE](self.grads.ln_f_beta),
            as_mut_kernel[GPT2_DTYPE](
                self.grad_acts.residual_3.unsafe_offset(
                    last_layer * layer_stride
                )
            ),
            # No incoming residual gradient to seed here (ln_f receives only
            # the LM-head matmul backward's d_output); HAS_RESID_IN defaults
            # False, so this placeholder is never read.
            as_immut_kernel_from_mut[GPT2_DTYPE](NULL_DTYPE_PTR),
            Int64(batch_size),
            Int64(seq_len),
            Int64(channels),
            self.ctx,
        )

        if bucketing:
            var d = List[Int]()
            d.append(flat_base[Parameters.ln_f_gamma])
            d.append(flat_base[Parameters.ln_f_beta])
            var po = List[Int]()
            po.append(0)
            po.append(channels)
            var ln = List[Int]()
            ln.append(channels)
            ln.append(channels)
            self._reduce_grad_bucket(d, po, ln)

        # Backward through the transformer blocks.
        for layer in range(num_layers - 1, -1, -1):
            # ZeRO-3 streaming: re-gather this layer's parameters (the forward's
            # per-layer window only retained the last layer). The embedding/head
            # window from the forward is still valid (params are unchanged until
            # update()), so the LM-head / final-layernorm backward above reused
            # it directly.
            if self.z3_streaming:
                self._z3_stream_layer(layer)

            var layer_offset = layer * layer_stride

            # Bucket 3 (per layer) — repoint the 12 weight-grad tensors into the
            # pool so the existing `self.grads.X + layer*stride_X` arithmetic
            # below lands at `pool + pool_slot_X`, then zero the layer's pool
            # slice (the weight-grad kernels += accumulate).
            if bucketing:
                self.grads.ln_1_gamma = pool.unsafe_offset(
                    pool_slot[Parameters.ln_1_gamma]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.ln_1_gamma])
                )
                self.grads.ln_1_beta = pool.unsafe_offset(
                    pool_slot[Parameters.ln_1_beta]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.ln_1_beta])
                )
                self.grads.qkv_weight = pool.unsafe_offset(
                    pool_slot[Parameters.qkv_weight]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.qkv_weight])
                )
                self.grads.qkv_bias = pool.unsafe_offset(
                    pool_slot[Parameters.qkv_bias]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.qkv_bias])
                )
                self.grads.attn_proj_weight = pool.unsafe_offset(
                    pool_slot[Parameters.attn_proj_weight]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.attn_proj_weight])
                )
                self.grads.attn_proj_bias = pool.unsafe_offset(
                    pool_slot[Parameters.attn_proj_bias]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.attn_proj_bias])
                )
                self.grads.ln_2_gamma = pool.unsafe_offset(
                    pool_slot[Parameters.ln_2_gamma]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.ln_2_gamma])
                )
                self.grads.ln_2_beta = pool.unsafe_offset(
                    pool_slot[Parameters.ln_2_beta]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.ln_2_beta])
                )
                self.grads.fc_weight = pool.unsafe_offset(
                    pool_slot[Parameters.fc_weight]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.fc_weight])
                )
                self.grads.fc_bias = pool.unsafe_offset(
                    pool_slot[Parameters.fc_bias]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.fc_bias])
                )
                self.grads.proj_weight = pool.unsafe_offset(
                    pool_slot[Parameters.proj_weight]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.proj_weight])
                )
                self.grads.proj_bias = pool.unsafe_offset(
                    pool_slot[Parameters.proj_bias]
                ).unsafe_offset(
                    -(layer * layer_grad_stride[Parameters.proj_bias])
                )
                self._zero_grad_pool(per_layer_pool)

            var l_ln_1_gamma = self.params.ln_1_gamma.unsafe_offset(
                layer * channels
            )
            var l_ln_1_beta = self.params.ln_1_beta.unsafe_offset(
                layer * channels
            )
            var l_qkv_weight = self.params.qkv_weight.unsafe_offset(
                layer * (3 * channels) * channels
            )
            var l_qkv_bias = self.params.qkv_bias.unsafe_offset(
                layer * (3 * channels)
            )
            var l_attn_proj_weight = self.params.attn_proj_weight.unsafe_offset(
                layer * channels * channels
            )
            var l_attn_proj_bias = self.params.attn_proj_bias.unsafe_offset(
                layer * channels
            )
            var l_ln_2_gamma = self.params.ln_2_gamma.unsafe_offset(
                layer * channels
            )
            var l_ln_2_beta = self.params.ln_2_beta.unsafe_offset(
                layer * channels
            )
            var l_fc_weight = self.params.fc_weight.unsafe_offset(
                layer * (4 * channels) * channels
            )
            var l_fc_bias = self.params.fc_bias.unsafe_offset(
                layer * (4 * channels)
            )
            var l_proj_weight = self.params.proj_weight.unsafe_offset(
                layer * channels * (4 * channels)
            )
            var l_proj_bias = self.params.proj_bias.unsafe_offset(
                layer * channels
            )

            var d_l_ln_1_gamma = self.grads.ln_1_gamma.unsafe_offset(
                layer * channels
            )
            var d_l_ln_1_beta = self.grads.ln_1_beta.unsafe_offset(
                layer * channels
            )
            var d_l_qkv_weight = self.grads.qkv_weight.unsafe_offset(
                layer * (3 * channels) * channels
            )
            var d_l_qkv_bias = self.grads.qkv_bias.unsafe_offset(
                layer * (3 * channels)
            )
            var d_l_attn_proj_weight = (
                self.grads.attn_proj_weight.unsafe_offset(
                    layer * channels * channels
                )
            )
            var d_l_attn_proj_bias = self.grads.attn_proj_bias.unsafe_offset(
                layer * channels
            )
            var d_l_ln_2_gamma = self.grads.ln_2_gamma.unsafe_offset(
                layer * channels
            )
            var d_l_ln_2_beta = self.grads.ln_2_beta.unsafe_offset(
                layer * channels
            )
            var d_l_fc_weight = self.grads.fc_weight.unsafe_offset(
                layer * (4 * channels) * channels
            )
            var d_l_fc_bias = self.grads.fc_bias.unsafe_offset(
                layer * (4 * channels)
            )
            var d_l_proj_weight = self.grads.proj_weight.unsafe_offset(
                layer * channels * (4 * channels)
            )
            var d_l_proj_bias = self.grads.proj_bias.unsafe_offset(
                layer * channels
            )

            var l_ln_1 = self.acts.ln_1.unsafe_offset(layer_offset)
            var l_ln_1_mean = self.acts.ln_1_mean.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_ln_1_rstd = self.acts.ln_1_rstd.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_qkv = self.acts.qkv.unsafe_offset(layer * qkv_layer_stride)
            var l_q = self.acts.q.unsafe_offset(layer_offset)
            var l_k = self.acts.k.unsafe_offset(layer_offset)
            var l_v = self.acts.v.unsafe_offset(layer_offset)
            var l_lse = self.acts.lse.unsafe_offset(
                layer * batch_size * num_heads * seq_len
            )
            var l_attn = self.acts.attn.unsafe_offset(layer_offset)
            var l_attn_merged = self.acts.attn_merged.unsafe_offset(
                layer_offset
            )
            var l_attn_proj = self.acts.attn_proj.unsafe_offset(layer_offset)
            var l_residual_2 = self.acts.residual_2.unsafe_offset(layer_offset)
            var l_ln_2 = self.acts.ln_2.unsafe_offset(layer_offset)
            var l_ln_2_mean = self.acts.ln_2_mean.unsafe_offset(
                layer * batch_size * seq_len
            )
            var l_ln_2_rstd = self.acts.ln_2_rstd.unsafe_offset(
                layer * batch_size * seq_len
            )
            # With recompute on, fch / fch_gelu (and their grads) share a single
            # scratch slot, so the per-layer offset collapses to 0; backward
            # rematerializes them below before the MLP backward kernels run.
            var fch_layer = layer
            comptime if Self.recompute:
                fch_layer = 0
            var l_fch = self.acts.fch.unsafe_offset(
                fch_layer * fch_layer_stride
            )
            var l_fch_gelu = self.acts.fch_gelu.unsafe_offset(
                fch_layer * fch_layer_stride
            )
            var l_fc_proj = self.acts.fc_proj.unsafe_offset(layer_offset)

            var d_l_ln_1 = self.grad_acts.ln_1.unsafe_offset(layer_offset)
            var d_l_qkv = self.grad_acts.qkv.unsafe_offset(
                layer * qkv_layer_stride
            )
            var d_l_q = self.grad_acts.q.unsafe_offset(layer_offset)
            var d_l_k = self.grad_acts.k.unsafe_offset(layer_offset)
            var d_l_v = self.grad_acts.v.unsafe_offset(layer_offset)
            var d_l_attn = self.grad_acts.attn.unsafe_offset(layer_offset)
            var d_l_attn_merged = self.grad_acts.attn_merged.unsafe_offset(
                layer_offset
            )
            var d_l_attn_proj = self.grad_acts.attn_proj.unsafe_offset(
                layer_offset
            )
            var d_l_ln_2 = self.grad_acts.ln_2.unsafe_offset(layer_offset)
            var d_l_fch = self.grad_acts.fch.unsafe_offset(
                fch_layer * fch_layer_stride
            )
            var d_l_fch_gelu = self.grad_acts.fch_gelu.unsafe_offset(
                fch_layer * fch_layer_stride
            )
            var d_l_fc_proj = self.grad_acts.fc_proj.unsafe_offset(layer_offset)

            var d_block_input: MutMemPtr[GPT2_DTYPE]
            if layer == 0:
                d_block_input = self.grad_acts.encoded
            else:
                d_block_input = self.grad_acts.residual_3.unsafe_offset(
                    (layer - 1) * layer_stride
                )

            # Recompute checkpointing: rematerialize fch (pre-GELU) and fch_gelu
            # (post-GELU) into the scratch slot by re-running the same fused FC
            # matmul the forward used, reading the still-resident ln_2. Both MLP
            # backward kernels below then read them exactly as in the no-recompute
            # path. Bit-identical to having stored them, since the GEMM + GELU are
            # deterministic in the same inputs.
            comptime if Self.recompute:
                matmul_fwd[GPT2_DTYPE, Self.target, use_gelu=True](
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](l_fch),
                    as_mut_kernel[GPT2_DTYPE](l_ln_2),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_bias),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(4 * channels),
                    self.ctx,
                )

            # GOTCHA (gradient flow): GELU lives at the 4C boundary between FC
            # and PROJ. Its gradient must fuse into THIS (PROJ) backward —
            # use_gelu=True here, use_gelu=False in the FC backward below. The
            # reverse assignment is wrong: gelu'() would run at C-wide stride
            # instead of 4C-wide, corrupting d_ln_2. (llm.c: gelu fuses into the
            # fcproj backward, not the fc one.) See metal_port_gotchas_and_optimizations.md C2.
            #
            # MLP projection backward (fused GELU). The GELU nonlinearity sits
            # between the FC matmul (produces fch, 4C-wide pre-activation) and
            # this projection matmul (consumes fch_gelu, 4C-wide). Its gradient
            # must therefore be applied at the 4C boundary — i.e. fused into
            # THIS backward, which crosses that boundary going from d_fc_proj to
            # d(fch_gelu) and on to d(fch). With use_gelu=True and pre_gelu=l_fch,
            # matmul_d_input_bwd computes d_l_fch_gelu = gelu'(l_fch) ⊙
            # (d_fc_proj @ proj_weight) = d_fch (post-GELU-grad, still 4C-wide).
            # fp8 site: C=4*channels, OC=channels;
            # input=l_fch_gelu, weight=l_proj_weight, d_output=d_l_fc_proj.
            comptime if FP8_BWD_ENABLED and FP8_SITE_PROJ:
                matmul_bwd_lowp[GPT2_DTYPE, Self.target, use_gelu=True](
                    as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](d_l_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_proj_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_proj),
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](l_fch),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(4 * channels),
                    Int64(channels),
                    self.fp8_state.proj_input[layer],
                    self.fp8_state.proj_weight[layer],
                    self.fp8_state.proj_doutput[layer],
                    "proj",
                    layer,
                    self.ctx,
                )
            elif PRECISION == "fp4":
                # fp4 site (MLP-eligible middle blocks only): same
                # C=4*channels, OC=channels, input=l_fch_gelu,
                # weight=l_proj_weight, d_output=d_l_fc_proj mapping as the
                # fp8 branch above; outside `_layer_in_fp4_range` falls
                # through to the same bf16 `matmul_bwd` the fp32/bf16/first-
                # last-block-under-fp4 builds use (matches the forward pass's
                # FC/Proj three-way dispatch).
                if _layer_in_fp4_range(layer, num_layers):
                    matmul_bwd_fp4[GPT2_DTYPE, Self.target, use_gelu=True](
                        as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](d_l_proj_weight),
                        as_mut_kernel[GPT2_DTYPE](d_l_proj_bias),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_proj),
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                        as_mut_kernel[GPT2_DTYPE](l_fch),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(4 * channels),
                        Int64(channels),
                        self.ctx,
                        sr_step=fp4_sr_step,
                    )
                else:
                    matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=True](
                        as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](d_l_proj_weight),
                        as_mut_kernel[GPT2_DTYPE](d_l_proj_bias),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_proj),
                        as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                        as_mut_kernel[GPT2_DTYPE](l_fch),
                        as_mut_kernel[GPT2_DTYPE](d_l_attn),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(4 * channels),
                        Int64(channels),
                        self.ctx,
                    )
            else:
                matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=True](
                    as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](d_l_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_proj_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_proj),
                    as_mut_kernel[GPT2_DTYPE](l_fch_gelu),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](l_fch),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(4 * channels),
                    Int64(channels),
                    self.ctx,
                )

            # MLP FC backward (no GELU — d_l_fch_gelu already carries d_fch, the
            # post-GELU-grad, from the fused projection backward above). This
            # matmul lives entirely below the GELU, so it just backprops the
            # linear FC: d_l_ln_2 = d_fch @ fc_weight.
            # fp8 site: C=channels, OC=4*channels; input=l_ln_2,
            # weight=l_fc_weight, d_output=d_l_fch_gelu.
            comptime if FP8_BWD_ENABLED and FP8_SITE_FC:
                matmul_bwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_2),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](l_ln_2),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(4 * channels),
                    self.fp8_state.fc_input[layer],
                    self.fp8_state.fc_weight[layer],
                    self.fp8_state.fc_doutput[layer],
                    "fc",
                    layer,
                    self.ctx,
                )
            elif PRECISION == "fp4":
                # fp4 site (MLP-eligible middle blocks only): same
                # C=channels, OC=4*channels, input=l_ln_2, weight=l_fc_weight,
                # d_output=d_l_fch_gelu mapping as the fp8 branch above.
                if _layer_in_fp4_range(layer, num_layers):
                    matmul_bwd_fp4[GPT2_DTYPE, Self.target, use_gelu=False](
                        as_mut_kernel[GPT2_DTYPE](d_l_ln_2),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_weight),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_bias),
                        as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](l_ln_2),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                        as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(channels),
                        Int64(4 * channels),
                        self.ctx,
                        sr_step=fp4_sr_step,
                    )
                else:
                    matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=False](
                        as_mut_kernel[GPT2_DTYPE](d_l_ln_2),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_weight),
                        as_mut_kernel[GPT2_DTYPE](d_l_fc_bias),
                        as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                        as_mut_kernel[GPT2_DTYPE](l_ln_2),
                        as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                        as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                        as_mut_kernel[GPT2_DTYPE](d_l_fch),
                        Int64(batch_size),
                        Int64(seq_len),
                        Int64(channels),
                        Int64(4 * channels),
                        self.ctx,
                    )
            else:
                matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_2),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_fc_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                    as_mut_kernel[GPT2_DTYPE](l_ln_2),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_fc_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](d_l_fch),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(4 * channels),
                    self.ctx,
                )

            # GOTCHA (gradient flow): the fused LN backward only adds LN_dinp to
            # its targets (`d_inp1 += LN_dinp; d_inp2 += LN_dinp`). The incoming
            # residual gradient dR must be seeded into both targets BEFORE the fused
            # kernel runs; omitting this drops the identity-skip and causes block
            # gradients to decay geometrically with depth.
            # See docs/ai/metal_port_gotchas_and_optimizations.md C1.
            #
            # HAS_RESID_IN=True fuses that seed into the SAME kernel pass as
            # the `+= LN2_dinp` accumulate (GPU: one launch instead of a
            # separate `residual_grad_broadcast` kernel before this call;
            # CPU: unchanged — see layernorm_fused_residual_bwd's CPU
            # branch). The forward op is residual_2 = block_input + attn_proj
            # (then ln_2 = LN(residual_2)); its backward must produce
            # d_block_input = d_attn_proj = LN2_dinp + d_residual_2, where the
            # incoming d_residual_2 = dR (grad flowing back through the residual
            # stream). That incoming gradient is exactly what the MLP-proj
            # backward just consumed as d_output (d_l_fc_proj), since the next
            # residual add is residual_3 = residual_2 + fc_proj. Without this
            # seed the residual identity skip is dropped and block gradients
            # decay geometrically with depth.
            layernorm_fused_residual_bwd[
                GPT2_DTYPE, Self.target, HAS_RESID_IN=True
            ](
                as_mut_kernel[GPT2_DTYPE](d_block_input),
                as_mut_kernel[GPT2_DTYPE](d_l_attn_proj),
                as_mut_kernel[GPT2_DTYPE](d_l_ln_2),
                as_mut_kernel[GPT2_DTYPE](l_residual_2),
                as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_2_gamma),
                as_mut_kernel[StatsDType](l_ln_2_mean),
                as_mut_kernel[StatsDType](l_ln_2_rstd),
                as_mut_kernel[GPT2_DTYPE](d_l_ln_2_gamma),
                as_mut_kernel[GPT2_DTYPE](d_l_ln_2_beta),
                as_mut_kernel[GPT2_DTYPE](
                    self.grad_acts.residual_2.unsafe_offset(layer_offset)
                ),
                as_immut_kernel_from_mut[GPT2_DTYPE](d_l_fc_proj),
                Int64(batch_size),
                Int64(seq_len),
                Int64(channels),
                self.ctx,
            )

            # Attention projection backward.
            # fp8 site: C=channels, OC=channels;
            # input=l_attn_merged, weight=l_attn_proj_weight,
            # d_output=d_l_attn_proj.
            comptime if FP8_BWD_ENABLED and FP8_SITE_ATTN_PROJ:
                matmul_bwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_merged),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj),
                    as_mut_kernel[GPT2_DTYPE](l_attn_merged),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(channels),
                    self.fp8_state.attn_proj_input[layer],
                    self.fp8_state.attn_proj_weight[layer],
                    self.fp8_state.attn_proj_doutput[layer],
                    "attn_proj",
                    layer,
                    self.ctx,
                )
            else:
                matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_merged),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj),
                    as_mut_kernel[GPT2_DTYPE](l_attn_merged),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_attn_proj_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(channels),
                    self.ctx,
                )

            # Attention backward — read the forward-stored probs P from
            # acts.att_probs[layer] (see the forward store note; recompute is
            # correct but a net perf loss with the current Metal GEMM kernels).
            self.kv_cache.att_probs_addr = self._att_probs_addr()
            self.kv_cache.att_probs_layer = layer
            self.kv_cache.att_probs_stride = (
                batch_size * num_heads * seq_len * seq_len
            )
            attention_bwd[
                GPT2_DTYPE,
                Self.target,
                use_soft_exp=ATTN_SOFT_EXP,
                qk_norm=QK_NORM,
                rotary=ROTARY,
            ](
                as_mut_kernel[GPT2_DTYPE](d_l_qkv),
                as_mut_kernel[GPT2_DTYPE](d_l_q),
                as_mut_kernel[GPT2_DTYPE](d_l_k),
                as_mut_kernel[GPT2_DTYPE](d_l_v),
                as_mut_kernel[GPT2_DTYPE](d_l_attn),
                as_mut_kernel[GPT2_DTYPE](d_l_attn_merged),
                as_mut_kernel[GPT2_DTYPE](l_q),
                as_mut_kernel[GPT2_DTYPE](l_k),
                as_mut_kernel[GPT2_DTYPE](l_v),
                as_mut_kernel[GPT2_DTYPE](l_attn),
                as_mut_kernel[StatsDType](l_lse),
                Int64(batch_size),
                Int64(num_heads),
                Int64(seq_len),
                Int64(head_dim),
                self.ctx,
                cache=rebind[KVCachePtr](Pointer(to=self.kv_cache)),
                qkv_ptr=as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv),
                q_mul=self.attn_q_mul,
                rot_table=as_immut_kernel_from_mut[DType.float32](
                    self.rotary_table
                ),
                rot_rows=self.rotary_rows,
            )

            # QKV matmul backward.
            # fp8 site: C=channels, OC=3*channels; input=l_ln_1,
            # weight=l_qkv_weight, d_output=d_l_qkv.
            comptime if FP8_BWD_ENABLED and FP8_SITE_QKV:
                matmul_bwd_lowp[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv),
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(3 * channels),
                    self.fp8_state.qkv_input[layer],
                    self.fp8_state.qkv_weight[layer],
                    self.fp8_state.qkv_doutput[layer],
                    "qkv",
                    layer,
                    self.ctx,
                )
            else:
                matmul_bwd[GPT2_DTYPE, Self.target, use_gelu=False](
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv_weight),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv_bias),
                    as_mut_kernel[GPT2_DTYPE](d_l_qkv),
                    as_mut_kernel[GPT2_DTYPE](l_ln_1),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_qkv_weight),
                    as_mut_kernel[GPT2_DTYPE](NULL_DTYPE_PTR),
                    as_mut_kernel[GPT2_DTYPE](d_l_fch_gelu),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    Int64(3 * channels),
                    self.ctx,
                )

            # LayerNorm 1 backward.
            if layer == 0:
                # d_block_input (encoded) already holds the accumulated residual
                # gradient dR_0 (seed + ln_2 backward above). The plain
                # layernorm_bwd overwrites its d_x output, so route the LN1 input
                # gradient into a dead scratch (grad_acts.residual_3[0] — layer
                # 1's backward already consumed it) and then add it into encoded,
                # preserving the residual identity skip into the encoder.
                var ln1_scratch = self.grad_acts.residual_3
                # GOTCHA (gradient flow): layernorm_bwd reconstructs
                # xhat = (input - mean)/rstd from the PRE-NORM INPUT, not the
                # normed output. For layer 0, that input is acts.encoded (the
                # encoder output), not l_ln_1 (the LN output). Passing l_ln_1
                # corrupts xhat and hence dgamma; dbeta is unaffected (it only
                # depends on d_out, not xhat). Bug class: C3 (July 2026).
                # See docs/ai/metal_port_gotchas_and_optimizations.md C3.
                # LN1's forward INPUT for layer 0 is the encoder output
                # (acts.encoded); layernorm_bwd needs that pre-norm input to
                # form xhat = (input - mean)*rstd, NOT l_ln_1 (the normed
                # OUTPUT). Passing the output corrupts xhat and hence the
                # gamma gradient (dbeta, which ignores xhat, stays correct).
                layernorm_bwd[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](self.acts.encoded),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_gamma),
                    as_mut_kernel[StatsDType](l_ln_1_mean),
                    as_mut_kernel[StatsDType](l_ln_1_rstd),
                    as_mut_kernel[GPT2_DTYPE](ln1_scratch),
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1_gamma),
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1_beta),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    self.ctx,
                )
                # encoded += LN1_dinp (the second broadcast target, attn_proj[0],
                # is already consumed and dead, so the extra add is harmless).
                residual_grad_broadcast[GPT2_DTYPE, Self.target](
                    as_mut_kernel[GPT2_DTYPE](d_block_input),
                    as_mut_kernel[GPT2_DTYPE](d_l_attn_proj),
                    as_immut_kernel_from_mut[GPT2_DTYPE](ln1_scratch),
                    batch_size * seq_len * channels,
                    self.ctx,
                )
            else:
                var prev_layer_offset = (layer - 1) * layer_stride
                # Seed the incoming residual gradient d_R_L (accumulated into
                # d_block_input by the ln_2 residual backward above) into the
                # ln_1 residual-backward targets residual_2[L-1] / fc_proj[L-1]
                # — the two forward inputs whose sum is this layer's block input
                # (residual_3[L-1] = residual_2[L-1] + fc_proj[L-1]). The fused
                # `+= LN1_dinp` then yields the full d_R_L split that becomes
                # layer L-1's incoming residual gradient. HAS_RESID_IN=True
                # fuses this seed into the same kernel pass as the LN1
                # input-gradient accumulate (see the ln_2 call site above for
                # the full rationale).
                layernorm_fused_residual_bwd[
                    GPT2_DTYPE, Self.target, HAS_RESID_IN=True
                ](
                    as_mut_kernel[GPT2_DTYPE](
                        self.grad_acts.residual_2.unsafe_offset(
                            prev_layer_offset
                        )
                    ),
                    as_mut_kernel[GPT2_DTYPE](
                        self.grad_acts.fc_proj.unsafe_offset(prev_layer_offset)
                    ),
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1),
                    as_mut_kernel[GPT2_DTYPE](
                        self.acts.residual_3.unsafe_offset(prev_layer_offset)
                    ),
                    as_immut_kernel_from_mut[GPT2_DTYPE](l_ln_1_gamma),
                    as_mut_kernel[StatsDType](l_ln_1_mean),
                    as_mut_kernel[StatsDType](l_ln_1_rstd),
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1_gamma),
                    as_mut_kernel[GPT2_DTYPE](d_l_ln_1_beta),
                    as_mut_kernel[GPT2_DTYPE](
                        self.grad_acts.residual_3.unsafe_offset(
                            prev_layer_offset
                        )
                    ),
                    as_immut_kernel_from_mut[GPT2_DTYPE](d_block_input),
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    self.ctx,
                )

            # Reduce-scatter this layer's 12 weight-grad tensors as one bucket
            # (one collective / barrier per layer). Each tensor's global flat
            # range is flat_base[X] + layer*stride_X; its pool sub-range is
            # pool_slot[X] : +stride_X.
            if bucketing:
                var d = List[Int]()
                var po = List[Int]()
                var ln = List[Int]()
                var muon_split = self.optimizer_kind == 1
                for i in range(Parameters.ln_1_gamma, Parameters.proj_bias + 1):
                    if muon_split and (
                        i == Parameters.qkv_weight
                        or i == Parameters.attn_proj_weight
                        or i == Parameters.fc_weight
                        or i == Parameters.proj_weight
                    ):
                        continue  # Call B below: routed to the owner
                    d.append(flat_base[i] + layer * layer_grad_stride[i])
                    po.append(pool_slot[i])
                    ln.append(layer_grad_stride[i])
                self._reduce_grad_bucket(d, po, ln)
                if muon_split:
                    # Call B: this layer's 6 Muon matrices (Q, K, V are row
                    # blocks of the fused qkv weight, contiguous in the pool)
                    # go to their owners' slots in the owner-space gradient
                    # buffer. Identical lists on every rank (static table).
                    var md = List[Int]()
                    var mpo = List[Int]()
                    var mln = List[Int]()
                    var cc = channels * channels
                    for k in range(6):
                        ref sl = self.muon_slots[k * num_layers + layer]
                        md.append(sl.owner_idx)
                        mln.append(sl.len)
                        if k < 3:
                            mpo.append(
                                pool_slot[Parameters.qkv_weight] + k * cc
                            )
                        elif k == 3:
                            mpo.append(pool_slot[Parameters.attn_proj_weight])
                        elif k == 4:
                            mpo.append(pool_slot[Parameters.fc_weight])
                        else:
                            mpo.append(pool_slot[Parameters.proj_weight])
                    self.zero_ctx.reducescatter_buckets[GPT2_DTYPE](
                        rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                            self.grad_pool_memory.as_unsafe_any_origin()
                        ),
                        md,
                        mpo,
                        mln,
                        rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                            self.muon_g_memory.as_unsafe_any_origin()
                        ),
                        self.muon_shard_elems,
                    )

        # Bucket 4 — wte (encoder contribution, accumulates onto the shard via
        # reduce-scatter linearity) + wpe.
        #
        # On GPU (Metal), bucket_info/workload_indices are HostBuffers whose raw
        # pointers read as zeros inside Metal kernels — use device copies uploaded
        # during forward's build_encoder_buckets phase.
        var enc_bucket_info = self.bucket_info
        var enc_workload_indices = self.workload_indices
        comptime if is_gpu[Self.target]():
            enc_bucket_info = self.bucket_info_dev
            enc_workload_indices = self.workload_indices_dev

        if bucketing and self.enc_row_sparse:
            self._encoder_backward_row_sparse(
                enc_bucket_info,
                enc_workload_indices,
                flat_base[Parameters.wte],
                flat_base[Parameters.wpe],
                batch_size,
                seq_len,
                channels,
            )
        else:
            # Dense path: the whole [V_p, C] gradient at once. Used by ZeRO-0/1
            # (no bucketing — grads.wte is the real gradient buffer) and by
            # single-rank runs.
            if bucketing:
                self.grads.wte = pool  # pool[0 : wte_size]
                self.grads.wpe = pool.unsafe_offset(
                    wte_size
                )  # pool[wte_size : +wpe_size]
                self._zero_grad_pool(wte_size + wpe_size)

            encoder_bwd[GPT2_DTYPE, Self.target](
                as_mut_kernel[GPT2_DTYPE](self.grads.wte),
                as_mut_kernel[GPT2_DTYPE](self.grads.wpe),
                as_immut_kernel_from_mut[DType.int32](enc_bucket_info),
                as_immut_kernel_from_mut[DType.int32](enc_workload_indices),
                as_immut_kernel_from_mut[GPT2_DTYPE](self.grad_acts.encoded),
                self.num_wte_buckets,
                batch_size,
                seq_len,
                channels,
                self.ctx,
                include_wpe=not ROTARY,
            )

            if bucketing:
                var d = List[Int]()
                d.append(flat_base[Parameters.wte])
                d.append(flat_base[Parameters.wpe])
                var po = List[Int]()
                po.append(0)
                po.append(wte_size)
                var ln = List[Int]()
                ln.append(wte_size)
                ln.append(wpe_size)
                self._reduce_grad_bucket(d, po, ln)

        # Wait for all GPU backward kernels to finish. Metal's enqueue_copy
        # (device→host) requires the source buffer to be idle; without this
        # synchronize the runtime raises "Invalid Metal buffer pointer" when
        # callers try to read gradient values immediately after backward().
        comptime if is_gpu[Self.target]():
            self.ctx.synchronize()

        comptime if Self.WORLD_SIZE > 1:
            # ZeRO-2/3 bucketing already reduce-scattered every bucket into the
            # shard accumulator inline above — once PER micro-step (the shard
            # += accumulates across the grad-accum loop, so the full gradient
            # never has to stay resident). Nothing left to do at either end.
            if bucketing:
                return
            # Reduce gradients across ranks ONLY on the last micro-step of the
            # gradient-accumulation loop (llm.c semantics). Reducing every
            # micro-step would be wrong, not just wasteful: the stage-0/1
            # allreduce is in place, so a second micro-step would accumulate
            # local grads on top of the already-summed global grads and then
            # re-sum, multiply-counting earlier contributions.
            if micro_step != grad_accum_steps - 1:
                return
            # Only ZeRO-0 (DDP) and ZeRO-1 reach this point (`bucketing` is
            # exactly "ZeRO-2/3" at WORLD_SIZE > 1 and returned above). Both
            # use allreduce: the full gradient sum is replicated to all ranks
            # (2N communication). ZeRO-1 then reads grads_memory + rank*opt in
            # the optimizer step. ZeRO-2/3 instead reduce-scattered each bucket
            # (N communication) into the grad_shard accumulator during the
            # backward pass itself.
            # -D LLMM_DEBUG_LOCAL_GRADNORM=1: print each rank's LOCAL grad
            # norm BEFORE the cross-rank reduce — discriminates "a rank's
            # fp8 backward produced NaN locally" from "the collective
            # corrupted finite local grads".
            comptime if is_defined["LLMM_DEBUG_LOCAL_GRADNORM"]():
                var local_norm = self.calculate_grad_norm()
                print(
                    "DEBUG rank",
                    self.zero_ctx.rank,
                    "local grad norm pre-reduce:",
                    local_norm,
                )
            # -D LLMM_DEBUG_TENSOR_NANSCAN=1: localize WHICH gradient
            # tensor is NaN on this rank BEFORE the cross-rank reduce.
            # Non-bucketing path only — the bucketing early-return above
            # precedes this, so grads_memory holds the full tensor-major
            # gradient here.
            comptime if is_defined["LLMM_DEBUG_TENSOR_NANSCAN"]():
                self._debug_grad_nanscan(self.zero_ctx.rank, step, micro_step)
            # Padded length: the staged GPU allreduce slices the buffer into
            # WORLD_SIZE equal SIMD-aligned shards. The padding tail is
            # zero-filled at allocation and never written by backward, so
            # reducing it is a harmless no-op.
            self.zero_ctx.allreduce(
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.grads_memory.as_unsafe_any_origin()
                ),
                self.padded_num_parameters,
            )
            self.ctx.synchronize()

    def param_offset(self, index: Int) -> Int:
        """Element offset of parameter tensor `index` in the flat buffer."""
        var off = 0
        for i in range(index):
            off += self.param_sizes[i]
        return off

    def enable_muon(
        mut self, momentum: Float32, adam_lr_mult: Float32 = Float32(1.0)
    ) raises:
        """Switch `update()` to Muon for the 2-D block matrices (AdamW keeps
        embeddings, biases and LayerNorm). Call after the parameter layout and
        `allocate_optimizer_moments` exist.

        At WORLD_SIZE > 1 and ZeRO-1 the Muon matrices are sharded by
        matrix-granular ownership into owner-local buffers (see
        `_build_muon_ownership`); ZeRO-2 reduce-scatters each matrix's
        gradient straight to its owner; ZeRO-3 (streaming and not) additionally
        keeps the owner copy as the authoritative parameters.
        """
        # Under sharded Muon this trims m/master to A_r and builds the
        # owner buffers; a second call would read the trimmed buffers as if
        # they were still shard-sized (out of bounds), so refuse it.
        if self.optimizer_kind == 1:
            raise Error("GPT2 error: enable_muon called twice")
        var L = self.config.num_layer
        var C = self.config.channels
        var qkv = self.param_offset(Parameters.qkv_weight)
        var groups = List[MuonGroup]()
        for k in range(3):  # Q, K, V row blocks of the fused [L, 3C, C]
            groups.append(MuonGroup(qkv + k * C * C, C, C, L, 3 * C * C))
        groups.append(
            MuonGroup(
                self.param_offset(Parameters.attn_proj_weight),
                C,
                C,
                L,
                C * C,
            )
        )
        groups.append(
            MuonGroup(
                self.param_offset(Parameters.fc_weight), 4 * C, C, L, 4 * C * C
            )
        )
        groups.append(
            MuonGroup(
                self.param_offset(Parameters.proj_weight),
                C,
                4 * C,
                L,
                4 * C * C,
            )
        )
        self.muon_groups = groups^
        self.muon_momentum = momentum
        self.adam_lr_mult = adam_lr_mult
        self.optimizer_kind = 1
        # The constructor already allocated a full-size v; Muon matrices never
        # read it, so replace it with a compact one covering only this rank's
        # AdamW segments (allocating here, not in the constructor, keeps the
        # AdamW path untouched). Assigning drops the full buffer.
        var segs = self._adamw_shard_segments()
        var total = 0
        for i in range(len(segs)):
            total += segs[i].len
        var sharded = False
        comptime if Self.WORLD_SIZE > 1:
            sharded = self.zero_ctx.zero_stage >= 1
        # v_compact_bases is the whole-buffer (ZeRO-0) layout used by
        # _update_hybrid: one entry per AdamW range. Sharded paths index v by
        # AdamSeg.compact_off instead and never read it.
        var bases = List[Int]()
        if not sharded:
            var ranges = self._adamw_ranges()
            var acc = 0
            for k in range(len(ranges) // 2):
                bases.append(acc)
                acc += max(ranges[2 * k + 1] - ranges[2 * k], 0)
        self.v_compact_bases = bases^
        self.v_num_parameters = total
        # A_r can be 0 on tiny configs; never ask for a 0-element buffer.
        self.v_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](max(total, 1))
        self.v_buf.enqueue_fill(Scalar[MASTER_DTYPE](0.0))
        self.ctx.synchronize()
        self.v_memory = rebind_mut_mem[MASTER_DTYPE](
            self.v_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        if sharded:
            self._trim_flat_m_master(segs)
        comptime if Self.WORLD_SIZE > 1:
            if self.zero_ctx.zero_stage >= 1:
                self._build_muon_ownership()

    def _trim_flat_m_master(mut self, segs: List[AdamSeg]) raises:
        """Sharded Muon only. Replace the shard-sized flat `m` and `master`
        with buffers of A_r elements (the same layout as the compact `v`):
        AdamW segment k moves from `shard_rel` to `compact_off`. The Muon
        matrix positions of the old buffers were never read (momentum and
        master for those live in the owner-space buffers)."""
        var n = self.optimizer_num_parameters
        var total = self.v_num_parameters
        var n_alloc = max(total, 1)
        var old_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n)
        var new_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n_alloc)
        self.ctx.synchronize()
        self._copy_device_to_host[MASTER_DTYPE](old_m, self.m_memory, n)
        self.ctx.synchronize()
        for i in range(n_alloc):
            new_m[i] = Scalar[MASTER_DTYPE](0)
        self._compact_copy(old_m, new_m, segs)
        self.m_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](n_alloc)
        self.ctx.synchronize()
        self.m_memory = rebind_mut_mem[MASTER_DTYPE](
            self.m_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self._copy_host_to_device[MASTER_DTYPE](self.m_memory, new_m, n_alloc)
        comptime if USE_BF16:
            var old_ms = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n)
            var new_ms = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](
                n_alloc
            )
            self.ctx.synchronize()
            self._copy_device_to_host[MASTER_DTYPE](
                old_ms, self.master_memory, n
            )
            self.ctx.synchronize()
            for i in range(n_alloc):
                new_ms[i] = Scalar[MASTER_DTYPE](0)
            self._compact_copy(old_ms, new_ms, segs)
            self.master_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](
                n_alloc
            )
            self.ctx.synchronize()
            self.master_memory = rebind_mut_mem[MASTER_DTYPE](
                self.master_buf.unsafe_ptr().as_unsafe_any_origin()
            )
            self._copy_host_to_device[MASTER_DTYPE](
                self.master_memory, new_ms, n_alloc
            )
        self.ctx.synchronize()

    def _compact_copy(
        self,
        src: HostBuffer[MASTER_DTYPE],
        dst: HostBuffer[MASTER_DTYPE],
        segs: List[AdamSeg],
    ):
        """dst[compact_off + i] = src[shard_rel + i] for every segment."""
        for k in range(len(segs)):
            for i in range(segs[k].len):
                dst[segs[k].compact_off + i] = src[segs[k].shard_rel + i]

    def _m_count(self) -> Int:
        """Element count of the m blob in state files: compact (A_r) under
        sharded Muon, the full shard otherwise."""
        if self._sharded_muon():
            return self.v_num_parameters
        return self.optimizer_num_parameters

    def _owner_of(self, k: Int, l: Int) -> Int:
        """Rank that owns Muon matrix (group k, layer l): (k*L + l) mod W."""
        return (k * self.config.num_layer + l) % Self.WORLD_SIZE

    def _build_muon_ownership(mut self) raises:
        """Build the ownership table, this rank's owner-space groups, and the
        four owner-local buffers (params, momentum, master, grad), then seed
        the owned params: from the full (consistent) `params_memory` at
        ZeRO-1/2 and non-streaming ZeRO-3, or by a W-round gather from the
        flat shards under ZeRO-3 streaming (only the shard is resident)."""
        comptime W = Self.WORLD_SIZE
        var L = self.config.num_layer
        var rank = self.zero_ctx.rank
        var ng = len(self.muon_groups)
        # Pass 1: per-owner running offsets in (k asc, l asc) order.
        var running = List[Int](length=W, fill=0)
        var slots = List[MuonSlot]()
        for k in range(ng):
            ref g = self.muon_groups[k]
            var n = g.rows * g.cols
            for l in range(L):
                var o = self._owner_of(k, l)
                slots.append(
                    MuonSlot(
                        k=k,
                        l=l,
                        flat_off=g.offset + l * g.stride,
                        len=n,
                        owner=o,
                        local_off=running[o],
                        owner_idx=0,
                    )
                )
                running[o] += n
        var max_o = 0
        for r in range(W):
            max_o = max(max_o, running[r])
        comptime simd_w = simd_width_of[GPT2_DTYPE]()
        var S = max(((max_o + simd_w - 1) // simd_w) * simd_w, simd_w)
        for i in range(len(slots)):
            slots[i].owner_idx = slots[i].owner * S + slots[i].local_off
        self.muon_shard_elems = S
        self.muon_owned_elems = running[rank]

        # This rank's groups: group k's share is the arithmetic progression
        # l0, l0+W, ... (consecutive in the owner space), so it stays one
        # strided-batched MuonGroup.
        var owned = List[MuonGroup]()
        for k in range(ng):
            ref g = self.muon_groups[k]
            var l0 = (rank - (k * L) % W + W) % W
            if l0 >= L:
                continue
            var count = (L - l0 + W - 1) // W
            var local_off = 0
            for i in range(len(slots)):
                if slots[i].k == k and slots[i].l == l0:
                    local_off = slots[i].local_off
            owned.append(
                MuonGroup(
                    offset=local_off,
                    rows=g.rows,
                    cols=g.cols,
                    count=count,
                    stride=g.rows * g.cols,
                    sr_offset=g.offset + l0 * g.stride,
                    sr_stride=W * g.stride,
                )
            )
        self.muon_slots = slots^
        self.muon_owned_groups = owned^

        self.muon_p_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](S)
        self.muon_g_buf = self.ctx.enqueue_create_buffer[GPT2_DTYPE](S)
        self.muon_m_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](S)
        self.muon_p_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
        self.muon_g_buf.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
        self.muon_m_buf.enqueue_fill(Scalar[MASTER_DTYPE](0.0))
        comptime if USE_BF16:
            self.muon_master_buf = self.ctx.enqueue_create_buffer[MASTER_DTYPE](
                S
            )
            self.muon_master_buf.enqueue_fill(Scalar[MASTER_DTYPE](0.0))
        self.ctx.synchronize()
        self.muon_p_memory = rebind_mut_mem[GPT2_DTYPE](
            self.muon_p_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.muon_g_memory = rebind_mut_mem[GPT2_DTYPE](
            self.muon_g_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.muon_m_memory = rebind_mut_mem[MASTER_DTYPE](
            self.muon_m_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        self.muon_master_memory = rebind_mut_mem[MASTER_DTYPE](
            self.muon_master_buf.unsafe_ptr().as_unsafe_any_origin()
        )
        # The owner gathers (and reduce-scatters) stage up to one matrix, at
        # most S elements, through the comm scratch. Size it before seeding.
        self.zero_ctx.ensure_comm_setup(
            max(self.optimizer_num_parameters, S) * size_of[GPT2_DTYPE]()
        )
        if self.z3_streaming:
            # ZeRO-3 streaming: only the flat shard is resident, so the owned
            # matrices are collected in W rounds. In round o every rank
            # gathers owner o's slots into a scratch laid out as owner o's
            # shard; only rank o keeps it. The lists come from the static
            # table, so they agree on all ranks.
            var scratch = self.ctx.enqueue_create_buffer[GPT2_DTYPE](S)
            scratch.enqueue_fill(Scalar[GPT2_DTYPE](0.0))
            self.ctx.synchronize()
            var sp = rebind_mut_mem[GPT2_DTYPE](
                scratch.unsafe_ptr().as_unsafe_any_origin()
            )
            for o in range(W):
                var r_dst = List[Int]()
                var r_src = List[Int]()
                var r_len = List[Int]()
                for i in range(len(self.muon_slots)):
                    ref sl = self.muon_slots[i]
                    if sl.owner != o:
                        continue
                    r_dst.append(sl.local_off)
                    r_src.append(sl.flat_off)
                    r_len.append(sl.len)
                if len(r_len) == 0:
                    continue
                self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                    self._z3_shard_ptr(),
                    self.optimizer_num_parameters,
                    rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        sp.as_unsafe_any_origin()
                    ),
                    r_dst,
                    r_src,
                    r_len,
                )
                self.ctx.synchronize()
                if o == rank:
                    self.ctx.enqueue_copy(
                        dst_ptr=rebind[
                            Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]
                        ](self.muon_p_memory.as_unsafe_any_origin()),
                        src_ptr=rebind[
                            Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]
                        ](sp.as_unsafe_any_origin()),
                        size=self.muon_owned_elems,
                    )
                self.ctx.synchronize()
        else:
            # Seed the owned params from the full buffer (consistent).
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                if sl.owner != rank:
                    continue
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.muon_p_memory.unsafe_offset(
                            sl.local_off
                        ).as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                        self.params_memory.unsafe_offset(
                            sl.flat_off
                        ).as_unsafe_any_origin()
                    ),
                    size=sl.len,
                )
        self.ctx.synchronize()
        comptime if USE_BF16:
            var host_p = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](S)
            var host_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](S)
            self.ctx.synchronize()
            self._copy_device_to_host[GPT2_DTYPE](host_p, self.muon_p_memory, S)
            self.ctx.synchronize()
            for i in range(S):
                host_m[i] = host_p[i].cast[MASTER_DTYPE]()
            self._copy_host_to_device[MASTER_DTYPE](
                self.muon_master_memory, host_m, S
            )
            self.ctx.synchronize()

    def _adamw_shard_segments(self) -> List[AdamSeg]:
        """Nonempty intersections of this rank's flat optimizer shard
        [lo, hi) with the AdamW ranges (5; 6 in the untied build), ascending. `compact_off` is the
        prefix sum of the lengths (the compact Muon `v` layout). At W=1 or
        ZeRO-0, [lo, hi) = [0, N) and these are exactly `_adamw_ranges()`."""
        var lo = 0
        var hi = self.num_parameters
        comptime if Self.WORLD_SIZE > 1:
            if self.zero_ctx.zero_stage >= 1:
                lo = self.zero_ctx.rank * self.optimizer_num_parameters
                hi = min(
                    lo + self.optimizer_num_parameters, self.num_parameters
                )
        var ranges = self._adamw_ranges()
        var segs = List[AdamSeg]()
        var acc = 0
        for k in range(len(ranges) // 2):
            var a = max(ranges[2 * k], lo)
            var b = min(ranges[2 * k + 1], hi)
            if b <= a:
                continue
            segs.append(AdamSeg(a, b - a, a - lo, acc))
            acc += b - a
        return segs^

    def _v_count(self) -> Int:
        """Element count of the v blob in state files: compact under Muon."""
        if self.optimizer_kind == 1:
            return self.v_num_parameters
        return self.optimizer_num_parameters

    def _adamw_ranges(self) -> List[Int]:
        """[start0, end0, start1, end1, ...] of the flat-buffer ranges AdamW
        owns when Muon is enabled: everything except the Muon matrices."""
        var r = List[Int]()
        comptime if ROTARY:
            # wpe is unused under rotary: leave it out of the AdamW ranges
            # (the range split is wte | skip wpe | ln_1.. .. qkv_weight).
            r.append(0)
            r.append(self.param_offset(Parameters.wpe))
            r.append(self.param_offset(Parameters.ln_1_gamma))
        else:
            r.append(0)
        r.append(self.param_offset(Parameters.qkv_weight))
        r.append(self.param_offset(Parameters.qkv_bias))
        r.append(self.param_offset(Parameters.attn_proj_weight))
        r.append(self.param_offset(Parameters.attn_proj_bias))
        r.append(self.param_offset(Parameters.fc_weight))
        r.append(self.param_offset(Parameters.fc_bias))
        r.append(self.param_offset(Parameters.proj_weight))
        r.append(self.param_offset(Parameters.proj_bias))
        comptime if UNTIED_HEAD:
            # Body tail [proj_bias, head) and the head [head, N) are separate
            # ranges so the head can get its own treatment; concatenation order
            # (and therefore every compact-v offset of the other ranges) is the
            # same as the tied layout's.
            r.append(self.param_offset(Parameters.lm_head))
            r.append(self.param_offset(Parameters.lm_head))
        r.append(self.num_parameters)
        return r^

    @always_inline
    def _head_t(self) -> Int:
        """Index of the parameter tensor the LM head reads: `wte` while
        `head_tied` (the untied head tensor, if any, is idle), and
        `Parameters.lm_head` once the untied build clears `head_tied`."""
        comptime if UNTIED_HEAD:
            if not self.head_tied:
                return Parameters.lm_head
        return Parameters.wte

    @always_inline
    def _head_param_ptr(self) -> MutMemPtr[GPT2_DTYPE]:
        """Live pointer to the weights the LM head multiplies by."""
        comptime if UNTIED_HEAD:
            if not self.head_tied:
                return self.params.lm_head
        return self.params.wte

    @always_inline
    def _head_grad_ptr(self) -> MutMemPtr[GPT2_DTYPE]:
        """Live pointer to where the LM head's weight gradient accumulates."""
        comptime if UNTIED_HEAD:
            if not self.head_tied:
                return self.grads.lm_head
        return self.grads.wte

    @always_inline
    def _set_head_grad_ptr(mut self, p: MutMemPtr[GPT2_DTYPE]):
        """Re-point the LM head's gradient base (gradient pool / bucketing).
        Writes the live field of whichever tensor the head reads, so the
        encoder's `grads.wte` is untouched once the head is untied."""
        comptime if UNTIED_HEAD:
            if not self.head_tied:
                self.grads.lm_head = p
                return
        self.grads.wte = p

    def _head_config(self, config: AdamWConfig) -> AdamWConfig:
        """AdamW config for the untied head range: the scheduler lr times
        `-l_head` (sentinel < 0: same multiplier as the other AdamW ranges,
        `adam_lr_mult`). Betas, eps, weight decay and grad_scale are shared
        with the body. The step counter is offset separately (`_head_adam_step`).
        """
        var mult = self.head_lr_mult
        if mult < Float32(0.0):
            mult = self.adam_lr_mult
        return AdamWConfig(
            learning_rate=config.learning_rate * mult,
            beta1=config.beta1,
            beta2=config.beta2,
            eps=config.eps,
            weight_decay=config.weight_decay,
            grad_scale=config.grad_scale,
        )

    def _head_adam_step(self, t: UInt32) -> UInt32:
        """Adam step counter for the head range: `t - s_u` after an untie at
        s_u > 0 (fresh bias correction, like a parameter newly added to an
        optimizer), plain `t` when untied from construction."""
        comptime if UNTIED_HEAD:
            if self.untie_step > 0:
                return t - UInt32(self.untie_step)
        return t

    def _untie_apply_range(
        mut self, src: MutMemPtr[GPT2_DTYPE], e0: Int, count: Int, params: Bool
    ) raises:
        """Write head elements `[e0, e0+count)` (values at `src[0:count]`, the
        wte values for the same rows) into THIS rank's slice of the optimizer
        layout: the ZeRO-3 shard in `params_memory` (when `params`; the other
        layouts hold full params and were copied wholesale) and, in bf16, the
        fp32 master (promoted from the same values, as `load_checkpoint` does).
        Purely local: it clips `[h_off+e0, +count)` to the rank's flat shard
        `[rank*opt, rank*opt+opt)` (the whole flat vector when unsharded)."""
        var h_off = self.param_offset(Parameters.lm_head)
        var lo = 0
        var hi = self.num_parameters
        comptime if Self.WORLD_SIZE > 1:
            if self.zero_ctx.zero_stage >= 1:
                lo = self.zero_ctx.rank * self.optimizer_num_parameters
                hi = min(
                    lo + self.optimizer_num_parameters, self.num_parameters
                )
        var a = max(h_off + e0, lo)
        var b = min(h_off + e0 + count, hi)
        if b <= a:
            return
        var m = b - a
        var src_off = a - (h_off + e0)
        var dst_local = a - lo
        if params:
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.params_memory.unsafe_offset(
                        dst_local
                    ).as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                    src.unsafe_offset(src_off).as_unsafe_any_origin()
                ),
                size=m,
            )
            self.ctx.synchronize()
        comptime if USE_BF16:
            var host_h = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](m)
            var host_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](m)
            self.ctx.synchronize()
            self._copy_device_to_host[GPT2_DTYPE](
                host_h, src.unsafe_offset(src_off), m
            )
            self.ctx.synchronize()
            for i in range(m):
                host_m[i] = host_h[i].cast[MASTER_DTYPE]()
            # Sharded Muon keeps the master compact (`compact_off` layout):
            # the shard-relative `dst_local` is out of bounds for the head.
            var compact = self._sharded_muon()
            var mdst = master_dst_offset(
                self._adamw_shard_segments(),
                a,
                b,
                lo,
                compact,
                self.v_num_parameters if compact else (hi - lo),
            )
            self._copy_host_to_device[MASTER_DTYPE](
                self.master_memory.unsafe_offset(mdst), host_m, m
            )
            self.ctx.synchronize()

    def untie_head(mut self) raises:
        """The `-untie_at` transition: head := wte (params, and the fp32
        master in bf16 builds, promoted from the copied params exactly as
        `load_checkpoint` does so a resumed and a continuous run agree), then
        `head_tied = False`. m and v are still zero (the head was skipped
        while tied); the head's step counter restarts via `_head_adam_step`.

        Collective under ZeRO-3 streaming (every rank must call it): params are
        shard-only there, so wte is all-gathered one vocab tile at a time into
        the head tile buffer (bounded memory; with LLMM_Z3_HEAD_RESIDENT=1 the
        embed window is refreshed instead) and each rank keeps the slice that
        overlaps its own shard. Otherwise params are full on every rank and the
        copy is local; only the sharded bf16 master needs the per-rank slice."""
        comptime if UNTIED_HEAD:
            var n = self.config.padded_vocab_size * self.config.channels
            var h_off = self.param_offset(Parameters.lm_head)
            var w_off = self.param_offset(Parameters.wte)
            self.ctx.synchronize()
            if self.z3_streaming:
                comptime if Z3_HEAD_RESIDENT:
                    self._z3_stream_embed()
                    self.ctx.synchronize()
                    self._untie_apply_range(self.params.wte, 0, n, True)
                else:
                    var c = self.config.channels
                    var vp = self.config.padded_vocab_size
                    var tr = self._lm_head_tile_rows()
                    var tbase = rebind_mut_mem[GPT2_DTYPE](
                        self.wte_tile_buf.unsafe_ptr().as_unsafe_any_origin()
                    )
                    var t0 = 0
                    while t0 < vp:
                        var oc = min(tr, vp - t0)
                        var dst_offsets: List[Int] = [0]
                        var flat_starts: List[Int] = [w_off + t0 * c]
                        var lengths: List[Int] = [oc * c]
                        self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                            self._z3_shard_ptr(),
                            self.optimizer_num_parameters,
                            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                                tbase.as_unsafe_any_origin()
                            ),
                            dst_offsets,
                            flat_starts,
                            lengths,
                        )
                        self.ctx.synchronize()
                        self._untie_apply_range(tbase, t0 * c, oc * c, True)
                        t0 += tr
            else:
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.params_memory.unsafe_offset(
                            h_off
                        ).as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                        self.params_memory.unsafe_offset(
                            w_off
                        ).as_unsafe_any_origin()
                    ),
                    size=n,
                )
                self.ctx.synchronize()
                comptime if USE_BF16:
                    self._untie_apply_range(
                        self.params_memory.unsafe_offset(w_off), 0, n, False
                    )
            self.head_tied = False

    def _head_idle_from(self, flat_start: Int) -> Bool:
        """True when a flat range starting at `flat_start` lies in the untied
        head and the head is not being trained (tied phase). The
        tied build has no head range, so this is constant False there."""
        comptime if UNTIED_HEAD:
            return self.head_tied and flat_start >= self.param_offset(
                Parameters.lm_head
            )
        else:
            return False

    def _adamw_flat(
        mut self,
        n: Int,
        p: MutKernelPtr[GPT2_DTYPE],
        g: MutKernelPtr[GPT2_DTYPE],
        master: MutKernelPtr[MASTER_DTYPE],
        m: MutKernelPtr[MASTER_DTYPE],
        v: MutKernelPtr[MASTER_DTYPE],
        flat_lo: Int,
        t: UInt32,
        config: AdamWConfig,
    ) raises:
        """One AdamW call over `n` elements of the flat parameter vector
        starting at flat index `flat_lo`; p/g/master/m/v already point at that
        slice (`flat_lo` also keys the stochastic-rounding stream, see
        `adamw_update`'s `sr_offset`). Tied build: exactly the single
        whole-slice `adamw_update` the five update() sites always made. Untied build: the slice is cut at the
        head offset: the body part uses `config`, the head part (unless the
        head is tied/idle) uses `_head_config(config)`."""
        var n_use = n
        comptime if UNTIED_HEAD:
            var head_off = self.param_offset(Parameters.lm_head)
            n_use = min(n, max(head_off - flat_lo, 0))
            # Head part of the slice: [max(flat_lo, head_off), flat_lo + n),
            # own lr multiplier; skipped while the head is tied (idle).
            var head_skip = max(head_off - flat_lo, 0)
            var n_head = n - head_skip
            if n_head > 0 and not self.head_tied:
                adamw_update[GPT2_DTYPE, Self.target](
                    n_head,
                    p.unsafe_offset(head_skip),
                    g.unsafe_offset(head_skip),
                    master.unsafe_offset(head_skip),
                    USE_BF16,
                    m.unsafe_offset(head_skip),
                    v.unsafe_offset(head_skip),
                    self._head_adam_step(t),
                    self._head_config(config),
                    self.ctx,
                    sr_offset=flat_lo + head_skip,
                )
        if n_use <= 0:
            return
        adamw_update[GPT2_DTYPE, Self.target](
            n_use,
            p,
            g,
            master,
            USE_BF16,
            m,
            v,
            t,
            config,
            self.ctx,
            sr_offset=flat_lo,
        )

    def _update_hybrid(
        mut self,
        t: UInt32,
        config: AdamWConfig,
    ) raises:
        """Muon step: AdamW over the non-matrix ranges, then one muon_update
        over the Muon groups. Whole-buffer (unsharded) layouts only."""
        var ranges = self._adamw_ranges()
        for k in range(len(ranges) // 2):
            var start = ranges[2 * k]
            var n = ranges[2 * k + 1] - start
            if n <= 0 or self._head_idle_from(start):
                continue
            var range_config = self._adam_config(config)
            var range_t = t
            comptime if UNTIED_HEAD:
                if start >= self.param_offset(Parameters.lm_head):
                    range_config = self._head_config(config)
                    range_t = self._head_adam_step(t)
            adamw_update[GPT2_DTYPE, Self.target](
                n,
                as_mut_kernel[GPT2_DTYPE](
                    self.params_memory.unsafe_offset(start)
                ),
                as_mut_kernel[GPT2_DTYPE](
                    self.grads_memory.unsafe_offset(start)
                ),
                as_mut_kernel[MASTER_DTYPE](
                    self.master_memory.unsafe_offset(start)
                ),
                USE_BF16,
                as_mut_kernel[MASTER_DTYPE](self.m_memory.unsafe_offset(start)),
                as_mut_kernel[MASTER_DTYPE](
                    self.v_memory.unsafe_offset(self.v_compact_bases[k])
                ),
                range_t,
                range_config,
                self.ctx,
                sr_offset=start,
            )
        var muon_config = MuonConfig(
            learning_rate=config.learning_rate,
            momentum=self.muon_momentum,
            weight_decay=config.weight_decay,
            grad_scale=config.grad_scale,
            ns_steps=5,
            nesterov=True,
        )
        muon_update[GPT2_DTYPE, Self.target](
            self.muon_groups,
            as_mut_kernel[GPT2_DTYPE](self.params_memory),
            as_immut_kernel_from_mut[GPT2_DTYPE](self.grads_memory),
            as_mut_kernel[MASTER_DTYPE](self.master_memory),
            USE_BF16,
            as_mut_kernel[MASTER_DTYPE](self.m_memory),
            t,
            muon_config,
            self.ctx,
        )

    def _adam_config(self, config: AdamWConfig) -> AdamWConfig:
        """AdamW config for the AdamW-managed ranges under Muon: scheduler lr
        times `adam_lr_mult` (applied after the scheduler; 1.0 is exact)."""
        return AdamWConfig(
            learning_rate=config.learning_rate * self.adam_lr_mult,
            beta1=config.beta1,
            beta2=config.beta2,
            eps=config.eps,
            weight_decay=config.weight_decay,
            grad_scale=config.grad_scale,
        )

    def _muon_config(self, config: AdamWConfig) -> MuonConfig:
        return MuonConfig(
            learning_rate=config.learning_rate,
            momentum=self.muon_momentum,
            weight_decay=config.weight_decay,
            grad_scale=config.grad_scale,
            ns_steps=5,
            nesterov=True,
        )

    def _update_sharded_muon(
        mut self,
        t: UInt32,
        config: AdamWConfig,
    ) raises:
        """ZeRO-1/2/3 Muon step (ZeRO-1 grads were all-reduced, ZeRO-2/3 grads
        were bucket-reduced to their owners): pack the owned gradients (ZeRO-1
        only), AdamW over this rank's flat-shard segments, Muon over the
        owner-space groups, then propagate both parts at ZeRO-1/2. ZeRO-3 does
        not propagate: under streaming `params_memory` is the flat shard only
        (AdamW writes it shard-relative) and `muon_p_shard` is the source the
        next forward gathers from. Never goes through `_update_hybrid`, which
        assumes unsharded buffers."""
        comptime if Self.WORLD_SIZE > 1:
            var rank = self.zero_ctx.rank
            var lo = rank * self.optimizer_num_parameters
            # ZeRO-2 (bucketed): backward already reduce-scattered the Muon
            # gradients into muon_g and the AdamW ones into grad_shard.
            var bucketed = self._use_bucketing()
            # Pack owned gradients into the owner-space gradient shard.
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                if sl.owner != rank or bucketed:
                    continue
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.muon_g_memory.unsafe_offset(
                            sl.local_off
                        ).as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                        self.grads_memory.unsafe_offset(
                            sl.flat_off
                        ).as_unsafe_any_origin()
                    ),
                    size=sl.len,
                )
            # The CPU Muon reference reads the packed gradients directly on
            # the host, so the (queued) pack copies must have landed first.
            self.ctx.synchronize()
            var segs = self._adamw_shard_segments()
            for i in range(len(segs)):
                ref sg = segs[i]
                if self._head_idle_from(sg.flat_start):
                    continue
                var g_seg = self.grads_memory.unsafe_offset(sg.flat_start)
                if bucketed:
                    g_seg = self.grad_shard_memory.unsafe_offset(sg.shard_rel)
                var seg_config = self._adam_config(config)
                var seg_t = t
                comptime if UNTIED_HEAD:
                    if sg.flat_start >= self.param_offset(Parameters.lm_head):
                        seg_config = self._head_config(config)
                        seg_t = self._head_adam_step(t)
                adamw_update[GPT2_DTYPE, Self.target](
                    sg.len,
                    as_mut_kernel[GPT2_DTYPE](
                        self.params_memory.unsafe_offset(
                            sg.shard_rel if self.z3_streaming else sg.flat_start
                        )
                    ),
                    as_mut_kernel[GPT2_DTYPE](g_seg),
                    as_mut_kernel[MASTER_DTYPE](
                        self.master_memory.unsafe_offset(sg.compact_off)
                    ),
                    USE_BF16,
                    as_mut_kernel[MASTER_DTYPE](
                        self.m_memory.unsafe_offset(sg.compact_off)
                    ),
                    as_mut_kernel[MASTER_DTYPE](
                        self.v_memory.unsafe_offset(sg.compact_off)
                    ),
                    seg_t,
                    seg_config,
                    self.ctx,
                    # The pointers use shard-relative and compact offsets;
                    # the stochastic-rounding stream is keyed by the flat
                    # index, so each rank draws its own parameters' bits.
                    sr_offset=sg.flat_start,
                )
            if len(self.muon_owned_groups) > 0:
                muon_update[GPT2_DTYPE, Self.target](
                    self.muon_owned_groups,
                    as_mut_kernel[GPT2_DTYPE](self.muon_p_memory),
                    as_immut_kernel_from_mut[GPT2_DTYPE](self.muon_g_memory),
                    as_mut_kernel[MASTER_DTYPE](self.muon_master_memory),
                    USE_BF16,
                    as_mut_kernel[MASTER_DTYPE](self.muon_m_memory),
                    t,
                    self._muon_config(config),
                    self.ctx,
                )
            self.ctx.synchronize()

            # QK-clip: after every local write, before the gathers.
            if self.qk_clip_tau > 0.0:
                self._qk_clip_sharded()

            # ZeRO-3: no propagation. Streaming re-gathers from the flat shard
            # (AdamW tensors) and the owner space (Muon matrices) in the next
            # forward; the non-streaming harness has no peers to propagate to.
            if self.zero_ctx.zero_stage >= 3:
                return

            # Propagate AdamW: own slice stays in place (self-copy skipped as
            # dst == shard address); peers' AdamW regions are pulled.
            var a_dst = List[Int]()
            var a_len = List[Int]()
            var ranges = self._adamw_ranges()
            for k in range(len(ranges) // 2):
                var n = ranges[2 * k + 1] - ranges[2 * k]
                if n <= 0:
                    continue
                a_dst.append(ranges[2 * k])
                a_len.append(n)
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.params_memory.unsafe_offset(lo).as_unsafe_any_origin()
                ),
                self.optimizer_num_parameters,
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.params_memory.as_unsafe_any_origin()
                ),
                a_dst,
                a_dst,
                a_len,
            )
            # Propagate Muon matrices from their owners' owner-space shards.
            var m_dst = List[Int]()
            var m_src = List[Int]()
            var m_len = List[Int]()
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                m_dst.append(sl.flat_off)
                m_src.append(sl.owner_idx)
                m_len.append(sl.len)
            self.zero_ctx.allgather_ranges[GPT2_DTYPE](
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.muon_p_memory.as_unsafe_any_origin()
                ),
                self.muon_shard_elems,
                rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.params_memory.as_unsafe_any_origin()
                ),
                m_dst,
                m_src,
                m_len,
            )
            self.ctx.synchronize()

    def update(
        mut self,
        t: UInt32,
        learning_rate: Scalar[DType.float32],
        beta1: Scalar[DType.float32] = Scalar[DType.float32](0.9),
        beta2: Scalar[DType.float32] = Scalar[DType.float32](0.999),
        eps: Scalar[DType.float32] = Scalar[DType.float32](1e-8),
        weight_decay: Scalar[DType.float32] = Scalar[DType.float32](0.0),
        grad_scale: Scalar[DType.float32] = Scalar[DType.float32](1.0),
    ) raises:
        var scaled_grad_scale = grad_scale
        comptime if Self.WORLD_SIZE > 1:
            scaled_grad_scale = grad_scale / Scalar[DType.float32](
                Self.WORLD_SIZE
            )

        var config = AdamWConfig(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            grad_scale=scaled_grad_scale,
        )

        comptime if Self.WORLD_SIZE > 1:
            if self.optimizer_kind == 1 and self.zero_ctx.zero_stage >= 1:
                # Sharded Muon owns its own propagation (it must not fall into
                # the flat allgather below, which would overwrite the fresh
                # Muon matrices with stale flat copies).
                self._update_sharded_muon(t, config)
                return

        # The optimizer reads/writes the fp32 master copy when USE_BF16; in pure
        # fp32 `master_memory` is null and `has_master=USE_BF16` is False, so the
        # params are their own master (see llmm.adamw).

        comptime if is_cpu[Self.target]():
            var p_ptr: MutMemPtr[GPT2_DTYPE] = self.params_memory
            var g_ptr: MutMemPtr[GPT2_DTYPE] = self.grads_memory
            var update_num_params = self.num_parameters
            var update_flat_lo = 0

            comptime if Self.WORLD_SIZE > 1:
                if self.zero_ctx.zero_stage >= 1:
                    var offset = (
                        self.zero_ctx.rank * self.optimizer_num_parameters
                    )
                    var local_num_params = min(
                        self.num_parameters - offset,
                        self.optimizer_num_parameters,
                    )
                    # ZeRO-3 streaming keeps only the shard resident at
                    # params_memory offset 0; otherwise the shard lives at
                    # rank*opt inside the full param buffer.
                    p_ptr = self.params_memory.unsafe_offset(
                        (0 if self.z3_streaming else offset)
                    )
                    # ZeRO-1 all-reduced the full grads buffer, so its shard
                    # is the slice at grads_memory + offset.
                    g_ptr = self.grads_memory.unsafe_offset(offset)
                    # ZeRO-2/3 (bucketing) keep no full grads buffer: the
                    # reduced shard is the accumulator grad_shard_memory[0 : opt].
                    if self._use_bucketing():
                        g_ptr = self.grad_shard_memory
                    update_num_params = local_num_params
                    update_flat_lo = offset

            var hybrid_done = False
            if self.optimizer_kind == 1:
                self._update_hybrid(t, config)
                hybrid_done = True
            if update_num_params > 0 and not hybrid_done:
                self._adamw_flat(
                    update_num_params,
                    as_mut_kernel[GPT2_DTYPE](p_ptr),
                    as_mut_kernel[GPT2_DTYPE](g_ptr),
                    as_mut_kernel[MASTER_DTYPE](self.master_memory),
                    as_mut_kernel[MASTER_DTYPE](self.m_memory),
                    as_mut_kernel[MASTER_DTYPE](self.v_memory),
                    update_flat_lo,
                    t,
                    config,
                )

            self.ctx.synchronize()

            comptime if Self.WORLD_SIZE > 1:
                # ZeRO-3 does NOT allgather after the optimizer step — the next
                # forward() call gathers param shards just-in-time.
                # ZeRO-1 and ZeRO-2 allgather here so params_memory is consistent
                # before the next forward (they do not pre-gather in forward).
                if (
                    self.zero_ctx.zero_stage >= 1
                    and self.zero_ctx.zero_stage < 3
                ):
                    self.zero_ctx.allgather(
                        rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                            self.params_memory.as_unsafe_any_origin()
                        ),
                        self.optimizer_num_parameters,
                    )
                    self.ctx.synchronize()
        else:
            comptime if Self.WORLD_SIZE > 1:
                if self.zero_ctx.zero_stage == 0:
                    # ZeRO-0 (DDP): every rank updates all params using full grads.
                    if self.optimizer_kind == 1:
                        self._update_hybrid(t, config)
                    else:
                        self._adamw_flat(
                            self.num_parameters,
                            as_mut_kernel[GPT2_DTYPE](self.params_memory),
                            as_mut_kernel[GPT2_DTYPE](self.grads_memory),
                            as_mut_kernel[MASTER_DTYPE](self.master_memory),
                            as_mut_kernel[MASTER_DTYPE](self.m_memory),
                            as_mut_kernel[MASTER_DTYPE](self.v_memory),
                            0,
                            t,
                            config,
                        )
                elif self.zero_ctx.zero_stage == 1:
                    # ZeRO-1: grads were allreduced — read shard from grads_memory + offset.
                    var offset = (
                        self.zero_ctx.rank * self.optimizer_num_parameters
                    )
                    var local_num_params = min(
                        self.num_parameters - offset,
                        self.optimizer_num_parameters,
                    )
                    if local_num_params > 0:
                        self._adamw_flat(
                            local_num_params,
                            as_mut_kernel[GPT2_DTYPE](
                                self.params_memory.unsafe_offset(offset)
                            ),
                            as_mut_kernel[GPT2_DTYPE](
                                self.grads_memory.unsafe_offset(offset)
                            ),
                            as_mut_kernel[MASTER_DTYPE](self.master_memory),
                            as_mut_kernel[MASTER_DTYPE](self.m_memory),
                            as_mut_kernel[MASTER_DTYPE](self.v_memory),
                            offset,
                            t,
                            config,
                        )
                    self.ctx.synchronize()
                    # Allgather so params_memory is consistent before the next forward.
                    self.zero_ctx.allgather(
                        rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                            self.params_memory.as_unsafe_any_origin()
                        ),
                        self.optimizer_num_parameters,
                    )
                    self.ctx.synchronize()
                else:
                    # ZeRO 2/3: backward reduce-scattered every gradient
                    # bucket into this rank's reduced shard, the accumulator
                    # grad_shard_memory[0 : opt] (`_use_bucketing()` is True
                    # for every stage >= 2 at WORLD_SIZE > 1).
                    var offset = (
                        self.zero_ctx.rank * self.optimizer_num_parameters
                    )
                    var local_num_params = min(
                        self.num_parameters - offset,
                        self.optimizer_num_parameters,
                    )
                    var g_shard = self.grads_memory.unsafe_offset(offset)
                    if self._use_bucketing():
                        g_shard = self.grad_shard_memory
                    # ZeRO-3 streaming keeps only the shard resident at
                    # params_memory offset 0; ZeRO-2 (and non-streaming ZeRO-3)
                    # index the shard at rank*opt inside the full param buffer.
                    var p_off = 0 if self.z3_streaming else offset
                    if local_num_params > 0:
                        self._adamw_flat(
                            local_num_params,
                            as_mut_kernel[GPT2_DTYPE](
                                self.params_memory.unsafe_offset(p_off)
                            ),
                            as_mut_kernel[GPT2_DTYPE](g_shard),
                            as_mut_kernel[MASTER_DTYPE](self.master_memory),
                            as_mut_kernel[MASTER_DTYPE](self.m_memory),
                            as_mut_kernel[MASTER_DTYPE](self.v_memory),
                            offset,
                            t,
                            config,
                        )
                    self.ctx.synchronize()
                    # ZeRO-2 allgathers here so params_memory is immediately consistent.
                    if self.zero_ctx.zero_stage == 2:
                        self.zero_ctx.allgather(
                            rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                                self.params_memory.as_unsafe_any_origin()
                            ),
                            self.optimizer_num_parameters,
                        )
                        self.ctx.synchronize()
            else:
                if self.optimizer_kind == 1:
                    self._update_hybrid(t, config)
                else:
                    self._adamw_flat(
                        self.num_parameters,
                        as_mut_kernel[GPT2_DTYPE](self.params_memory),
                        as_mut_kernel[GPT2_DTYPE](self.grads_memory),
                        as_mut_kernel[MASTER_DTYPE](self.master_memory),
                        as_mut_kernel[MASTER_DTYPE](self.m_memory),
                        as_mut_kernel[MASTER_DTYPE](self.v_memory),
                        0,
                        t,
                        config,
                    )

    def calculate_grad_norm(mut self) raises -> Float32:
        """Global L2 norm of the parameter gradients (sqrt of the sum of squares
        over all `num_parameters` grads), used for gradient clipping and the
        grad-norm z-score. Reuses the llmm.global_norm kernels.

        Multi-rank consistency: after backward() the gradient state differs by
        stage. ZeRO-0/1 all-reduce, so grads_memory holds the identical global
        gradient sum on every rank and the local norm IS the global norm.
        ZeRO-2/3 reduce-scatter each gradient bucket into the grad_shard
        accumulator, so a rank only ever holds its own reduced shard
        [rank*opt, (rank+1)*opt) of the global gradient (there is no full
        grads buffer). There we take the sum of squares over this rank's
        REDUCED shard in grad_shard_memory (the shards tile the full vector),
        then sum those partials across ranks via the host-side scalar
        all-reduce. This makes stage-2/3 clipping decisions identical to
        stage-0/1 (up to fp summation order).

        Normalization: after the cross-rank reduce, grads hold the SUM over
        ranks while the optimizer applies grad_scale / WORLD_SIZE (i.e. the
        mean). Returning ||sum|| would make the clip threshold engage
        WORLD_SIZE times earlier than single-GPU / llm.c (which clips on the
        mean-grad norm), so divide by WORLD_SIZE: clipping then rescales the
        effective mean gradient to unit norm exactly like llm.c.
        """
        var n = self.num_parameters
        # The idle untied head has no gradient; reduce over the body only so
        # the CPU chunk partition (global_norm_squared_cpu splits n by core
        # count) is the tied build's and the norm is bit-identical to it.
        comptime if UNTIED_HEAD:
            if self.head_tied:
                n = self.param_offset(Parameters.lm_head)
        var grads_src = self.grads_memory
        var sharded = False
        comptime if Self.WORLD_SIZE > 1:
            if self.zero_ctx.zero_stage >= 2:
                # optimizer_num_parameters includes the zero-filled padding
                # tail on the last rank(s); zeros contribute nothing. ZeRO-2/3
                # always bucket (`_use_bucketing()` is this same condition), so
                # the reduced shard is the accumulator, not a slice of a full
                # grads buffer at rank*opt.
                n = self.optimizer_num_parameters
                grads_src = self.grad_shard_memory
                sharded = True
        var sumsq = self._grad_sumsq(grads_src, n)
        if self.optimizer_kind == 1:
            comptime if Self.WORLD_SIZE > 1:
                # ZeRO-2 Muon: the matrices' reduced gradients live in the
                # owner-space accumulator; the flat shard holds zeros there.
                if self._use_bucketing():
                    sumsq += self._grad_sumsq(
                        self.muon_g_memory, self.muon_shard_elems
                    )
        if sharded:
            sumsq = Float32(self.zero_ctx.allreduce_scalar(Float64(sumsq)))
        return sqrt(sumsq) / Float32(Self.WORLD_SIZE)

    def _grad_sumsq(
        mut self, src: MutMemPtr[GPT2_DTYPE], n: Int
    ) raises -> Float32:
        """Sum of squares of `n` gradient elements at `src` (this rank only)."""
        comptime width = simd_width_of[GPT2_DTYPE]()

        comptime if is_cpu[Self.target]():
            var host_out = heap_alloc[Scalar[DType.float32]](1)
            host_out[unsafe_offset=0] = Scalar[DType.float32](0.0)
            global_norm_squared_cpu[GPT2_DTYPE, width](
                rebind[MutKernelPtr[DType.float32]](
                    host_out.as_unsafe_any_origin()
                ),
                as_immut_kernel_from_mut[GPT2_DTYPE](src),
                n,
            )
            var sumsq = host_out[unsafe_offset=0]
            host_out.unsafe_free()
            return sumsq
        else:
            comptime BLOCK_SIZE = 512
            var grid_x = self.grad_norm_grid_x
            # Per-block partial sums land in out_buf[0:grid_x]; the aggregate
            # kernel reduces them into out_buf[0]. out_buf/host_out are
            # persistent (grad_norm_out_buf/grad_norm_host_buf, sized once in
            # allocate_optimizer_moments) rather than reallocated every call —
            # this runs once per training step, so a fresh
            # enqueue_create_buffer/enqueue_create_host_buffer here would
            # otherwise reallocate device/host memory on every step.
            self.grad_norm_out_buf.enqueue_fill(Scalar[DType.float32](0.0))
            # Metal: unsafe_ptr() is a CPU-side query (pointer value, not
            # content); the fill and subsequent norm kernel are sequenced by
            # the in-order queue — no sync needed here.
            comptime if not HAS_METAL:
                self.ctx.synchronize()
            var out_ptr = rebind_mut_mem[DType.float32](
                self.grad_norm_out_buf.unsafe_ptr().as_unsafe_any_origin()
            )

            comptime norm_kernel = global_norm_squared_gpu[
                GPT2_DTYPE, BLOCK_SIZE, width
            ]
            var compiled_norm = self.ctx.compile_function[norm_kernel]()
            self.ctx.enqueue_function(
                compiled_norm,
                as_mut_kernel[DType.float32](out_ptr),
                as_immut_kernel_from_mut[GPT2_DTYPE](src),
                Int64(n),  # count (single slice)
                Int64(n),  # stride (unused with one slice)
                grid_dim=(grid_x, 1),
                block_dim=(BLOCK_SIZE,),
            )

            comptime agg_kernel = global_norm_aggregate_gpu[BLOCK_SIZE]
            var compiled_agg = self.ctx.compile_function[agg_kernel]()
            self.ctx.enqueue_function(
                compiled_agg,
                as_mut_kernel[DType.float32](out_ptr),
                Int64(grid_x),
                grid_dim=(1,),
                block_dim=(BLOCK_SIZE,),
            )
            # Metal: aggregate kernel → enqueue_copy (device→host) sequenced
            # by in-order queue; no sync needed before creating the host buffer.
            comptime if not HAS_METAL:
                self.ctx.synchronize()
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
                    self.grad_norm_host_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[DType.float32], ImmAnyOrigin]](
                    out_ptr.as_unsafe_any_origin()
                ),
                size=1,
            )
            self.ctx.synchronize()
            var sumsq = self.grad_norm_host_buf[0]
            return sumsq

    def _debug_grad_nanscan(
        mut self, rank: Int, step: Int, micro_step: Int
    ) raises:
        """-D LLMM_DEBUG_TENSOR_NANSCAN=1 probe: localize WHICH gradient
        tensor went NaN on this rank, BEFORE the cross-rank reduce.

        Scans grads_memory one parameter-class-per-layer slice at a time
        with the llmm.global_norm sum-of-squares kernel. Squares are non-
        negative, so a slice's sumsq is non-finite iff the slice contains
        a NaN or an Inf/overflowing value (no cancellation can hide it).
        Prints only when a non-finite slice exists, reporting ALL non-
        finite slices in backward execution order (LM-head wte; ln_f;
        layers last->first with per-layer sites proj -> fc -> ln_2 ->
        attn_proj -> qkv -> ln_1; encoder wpe last) plus the total count.
        Execution-order position bounds where corruption began: a NaN
        introduced at one site contaminates only later-executed (earlier-
        layer) tensors through the d_inp chain, never earlier-executed
        ones; a count of 1 indicates an isolated weight/bias-grad
        corruption. "layer -1" (printed @L-1) marks the non-per-layer
        tensors (wte/wpe/ln_f); wpe non-finite is the chain-reached-
        encoder sentinel, wte-alone the LM-head-wgrad sentinel.

        Only valid on the non-bucketing path (ZeRO-0/1): bucketing
        repoints grads.* into the recycled pool, so grads_memory never
        holds the full tensor-major gradient. backward() returns before
        the probe site when bucketing is on.
        """
        comptime if is_cpu[Self.target]():
            # The corruption under study is GPU-only; no CPU scan needed.
            return
        else:
            var L = self.config.num_layer
            # The 12 per-layer classes [ln_1_gamma .. proj_bias].
            var n_classes = Parameters.proj_bias - Parameters.ln_1_gamma + 1
            # Slot layout: 0 wte, 1 wpe, 2 ln_f_gamma, 3 ln_f_beta, then
            # 4 + k*L + layer for per-layer class k = t - ln_1_gamma.
            # Untied build: slot 4 is the separate lm_head gradient (a
            # fifth whole-tensor class) and the per-layer slots start at 5.
            comptime N_WHOLE = 5 if UNTIED_HEAD else 4
            var n_slots = N_WHOLE + n_classes * L

            # Flat base (prefix sums of param_sizes) — the tensor-major
            # grads_memory layout point_parameters established.
            var flat_base = List[Int]()
            var fb_acc = 0
            for i in range(len(self.param_sizes)):
                flat_base.append(fb_acc)
                fb_acc += self.param_sizes[i]

            # Debug-only path: per-call buffer creation is acceptable —
            # this runs after backward()'s synchronize, so it cannot
            # interleave with the kernels under investigation.
            var out_buf = self.ctx.enqueue_create_buffer[DType.float32](n_slots)
            var host_buf = self.ctx.enqueue_create_host_buffer[DType.float32](
                n_slots
            )
            out_buf.enqueue_fill(Scalar[DType.float32](0.0))
            comptime if not HAS_METAL:
                self.ctx.synchronize()
            var out_ptr = rebind_mut_mem[DType.float32](
                out_buf.unsafe_ptr().as_unsafe_any_origin()
            )

            comptime BLOCK_SIZE = 512
            comptime width = simd_width_of[GPT2_DTYPE]()
            # aligned=False: slice bases are element offsets into
            # grads_memory with no SIMD over-alignment promise; unaligned
            # loads are always safe and this path is debug-only.
            comptime scan_kernel = global_norm_squared_gpu[
                GPT2_DTYPE, BLOCK_SIZE, width, aligned=False
            ]
            var compiled_scan = self.ctx.compile_function[scan_kernel]()

            # Whole-tensor classes -> slots 0..3. grid (1,1): the kernel's
            # out_index is 0, so each launch accumulates into out_ptr+slot.
            var whole = List[Int]()
            whole.append(Parameters.wte)
            whole.append(Parameters.wpe)
            whole.append(Parameters.ln_f_gamma)
            whole.append(Parameters.ln_f_beta)
            comptime if UNTIED_HEAD:
                whole.append(Parameters.lm_head)
            for s in range(len(whole)):
                var t = whole[s]
                var n = self.param_sizes[t]
                self.ctx.enqueue_function(
                    compiled_scan,
                    as_mut_kernel[DType.float32](out_ptr.unsafe_offset(s)),
                    as_immut_kernel_from_mut[GPT2_DTYPE](
                        self.grads_memory.unsafe_offset(flat_base[t])
                    ),
                    Int64(n),  # count (single slice)
                    Int64(n),  # stride (unused with one slice)
                    grid_dim=(1, 1),
                    block_dim=(BLOCK_SIZE,),
                )

            # Per-layer classes: ONE launch per class with grid_y = L
            # slices of stride param_sizes[t]/L; grid_x = 1 makes the
            # kernel's out_index == block_idx.y == layer, so each layer's
            # sum lands at out_ptr[4 + k*L + layer], no aggregation pass.
            for k in range(n_classes):
                var t = Parameters.ln_1_gamma + k
                var stride = self.param_sizes[t] // L
                self.ctx.enqueue_function(
                    compiled_scan,
                    as_mut_kernel[DType.float32](
                        (out_ptr.unsafe_offset(N_WHOLE)).unsafe_offset(k * L)
                    ),
                    as_immut_kernel_from_mut[GPT2_DTYPE](
                        self.grads_memory.unsafe_offset(flat_base[t])
                    ),
                    Int64(stride),  # count per slice
                    Int64(stride),  # slice stride
                    grid_dim=(1, L),
                    block_dim=(BLOCK_SIZE,),
                )

            comptime if not HAS_METAL:
                self.ctx.synchronize()
            self._copy_device_to_host[DType.float32](host_buf, out_ptr, n_slots)
            self.ctx.synchronize()

            # Backward execution order: LM-head wte; ln_f; each layer from
            # last to first with its sites in backward order; encoder wpe
            # (wte is tied — its slot covers both contributions).
            var bwd_sites = List[Int]()
            bwd_sites.append(Parameters.proj_weight)
            bwd_sites.append(Parameters.proj_bias)
            bwd_sites.append(Parameters.fc_weight)
            bwd_sites.append(Parameters.fc_bias)
            bwd_sites.append(Parameters.ln_2_gamma)
            bwd_sites.append(Parameters.ln_2_beta)
            bwd_sites.append(Parameters.attn_proj_weight)
            bwd_sites.append(Parameters.attn_proj_bias)
            bwd_sites.append(Parameters.qkv_weight)
            bwd_sites.append(Parameters.qkv_bias)
            bwd_sites.append(Parameters.ln_1_gamma)
            bwd_sites.append(Parameters.ln_1_beta)

            var order_slot = List[Int]()
            var order_class = List[Int]()
            var order_layer = List[Int]()  # -1 = not a per-layer tensor
            comptime if UNTIED_HEAD:
                # The head wgrad runs first and is its own tensor; wte only
                # sees the encoder (placed with wpe at the end).
                order_slot.append(4)
                order_class.append(Parameters.lm_head)
                order_layer.append(-1)
            else:
                order_slot.append(0)
                order_class.append(Parameters.wte)
                order_layer.append(-1)
            order_slot.append(2)
            order_class.append(Parameters.ln_f_gamma)
            order_layer.append(-1)
            order_slot.append(3)
            order_class.append(Parameters.ln_f_beta)
            order_layer.append(-1)
            for layer in range(L - 1, -1, -1):
                for si in range(len(bwd_sites)):
                    var t = bwd_sites[si]
                    var k = t - Parameters.ln_1_gamma
                    order_slot.append(N_WHOLE + k * L + layer)
                    order_class.append(t)
                    order_layer.append(layer)
            comptime if UNTIED_HEAD:
                order_slot.append(0)
                order_class.append(Parameters.wte)
                order_layer.append(-1)
            order_slot.append(1)
            order_class.append(Parameters.wpe)
            order_layer.append(-1)

            # Round-2 §2.7 amendments: (1) `not isfinite` — garbage
            # operand bytes can decode to Inf or huge-finite values that
            # overflow to Inf in the sumsq, not only NaN; the claim is
            # "where non-finiteness appears", not "origin". (2) Print ALL
            # non-finite slices, not just the first: the tied wte slot
            # accumulates the LAST-executed encoder contribution, so any
            # d_inp-chain contamination reaches wte and a first-only
            # print would report "wte layer -1" and conceal the origin.
            # Sentinels: `wpe` non-finite => the d_inp chain reached the
            # encoder backward; `wte` alone (count 1) => isolated LM-head
            # wgrad corruption.
            var bad_count = 0
            var sites = String("")
            for i in range(len(order_slot)):
                if not isfinite(host_buf[order_slot[i]]):
                    bad_count += 1
                    if sites.byte_length() > 0:
                        sites += " "
                    sites += String(_parameter_name(order_class[i]))
                    sites += "@L"
                    sites += String(order_layer[i])
            if bad_count > 0:
                var msg = String("DEBUG rank ")
                msg += String(rank)
                msg += " nonfinite slices "
                msg += String(bad_count)
                msg += "/"
                msg += String(len(order_slot))
                msg += " | step "
                msg += String(step)
                msg += " micro_step "
                msg += String(micro_step)
                msg += " | bwd-order: "
                msg += sites
                print(msg)

    def _checkpoint_config(self) -> CheckpointConfig:
        return CheckpointConfig(
            max_seq_len=self.config.max_seq_len,
            vocab_size=self.config.vocab_size,
            num_layer=self.config.num_layer,
            num_heads=self.config.num_heads,
            channels=self.config.channels,
            padded_vocab_size=self.config.padded_vocab_size,
            untied_head=1 if UNTIED_HEAD else 0,
        )

    def _copy_device_to_host[
        dtype: DType
    ](mut self, host: HostBuffer[dtype], src: MutMemPtr[dtype], n: Int,) raises:
        self.ctx.enqueue_copy(
            dst_ptr=rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                host.unsafe_ptr().as_unsafe_any_origin()
            ),
            src_ptr=rebind[Pointer[Scalar[dtype], ImmAnyOrigin]](
                src.as_unsafe_any_origin()
            ),
            size=n,
        )

    def _copy_host_to_device[
        dtype: DType
    ](mut self, dst: MutMemPtr[dtype], host: HostBuffer[dtype], n: Int,) raises:
        self.ctx.enqueue_copy(
            dst_ptr=rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                dst.as_unsafe_any_origin()
            ),
            src_ptr=rebind[Pointer[Scalar[dtype], ImmAnyOrigin]](
                host.unsafe_ptr().as_unsafe_any_origin()
            ),
            size=n,
        )

    def _sharded_muon(self) -> Bool:
        """True when Muon momentum lives in the owner-local buffers (W > 1,
        ZeRO >= 1); the state file then carries a `muon_m` blob."""
        comptime if Self.WORLD_SIZE > 1:
            return self.optimizer_kind == 1 and self.zero_ctx.zero_stage >= 1
        else:
            return False

    def write_checkpoint(
        mut self,
        model_path: String,
        state_path: String,
        step: Int,
        loader: DataLoader,
        sampler_rng_state: UInt64,
    ) raises:
        """Write a model + optimizer-state checkpoint to disk.

        Rank 0 writes the full model file; every rank writes its own optimizer
        shard (m, v) to its `state_path`. Mirrors llm.c's split of model_*.bin
        (shared) and state_*_rank.bin (per-process).
        """
        # ZeRO-3 keeps only this rank's parameter shard resident in
        # params_memory after update() (the next forward re-gathers it). Gather
        # the full parameter set before snapshotting the model. Under streaming
        # the persistent buffer is shard-only, so reconstruct into a temporary
        # full buffer (a collective — all ranks participate); otherwise the
        # non-streaming ZeRO-3 all-gather refills the resident full buffer.
        var snap_full = self.ctx.enqueue_create_buffer[GPT2_DTYPE](
            self.num_parameters if self.z3_streaming else 1
        )
        var snap_src = self.params_memory
        comptime if Self.WORLD_SIZE > 1:
            if self.z3_streaming:
                self._z3_gather_full(
                    rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        snap_full.unsafe_ptr().as_unsafe_any_origin()
                    )
                )
                self.ctx.synchronize()
                snap_src = rebind_mut_mem[GPT2_DTYPE](
                    snap_full.unsafe_ptr().as_unsafe_any_origin()
                )
            elif self.zero_ctx.zero_stage >= 3:
                self.zero_ctx.allgather(
                    rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.params_memory.as_unsafe_any_origin()
                    ),
                    self.optimizer_num_parameters,
                )
                self.ctx.synchronize()

        if self.zero_ctx.rank == 0:
            var host_params = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
                self.num_parameters
            )
            self.ctx.synchronize()
            self._copy_device_to_host[GPT2_DTYPE](
                host_params, snap_src, self.num_parameters
            )
            self.ctx.synchronize()
            comptime if UNTIED_HEAD:
                if self.head_tied:
                    # Tied phase of -untie_at (or -untie_at 1): the head block
                    # is idle and stale; write the live tied weights (wte) so
                    # infer/eval/export of this file run the model that trained.
                    var hn = (
                        self.config.padded_vocab_size * self.config.channels
                    )
                    var ho = self.param_offset(Parameters.lm_head)
                    var wo = self.param_offset(Parameters.wte)
                    for i in range(hn):
                        host_params[ho + i] = host_params[wo + i]
            write_model_checkpoint(
                model_path,
                self._checkpoint_config(),
                rebind_mut_mem[GPT2_DTYPE](
                    host_params.unsafe_ptr().as_unsafe_any_origin()
                ),
                self.num_parameters,
                arch_flags=ARCH_FLAGS,
            )

        # AdamW moments are fp32 (MASTER_DTYPE), independent of the parameter
        # precision, so the state file stores them in fp32 (matching llm.c).
        var n_opt = self._m_count()
        var host_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n_opt)
        var n_v = self._v_count()
        var host_v = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n_v)
        self.ctx.synchronize()
        self._copy_device_to_host[MASTER_DTYPE](host_m, self.m_memory, n_opt)
        self._copy_device_to_host[MASTER_DTYPE](host_v, self.v_memory, n_v)
        self.ctx.synchronize()
        var tstate = make_training_state(
            loader,
            step,
            sampler_rng_state,
            optimizer_kind=self.optimizer_kind,
            flags=STATE_ARCH_FLAGS,
            untie_step=self.untie_step if UNTIED_HEAD else 0,
        )
        var n_mu = 0
        if self._sharded_muon():
            # Owner-local momentum (S elements) rides after m and v. The fp32
            # muon_master is not saved: like `master_buf` it is rebuilt from
            # the loaded params on resume (bf16 resume is therefore not
            # bit-exact; fp32 is).
            n_mu = self.muon_shard_elems
            tstate.zero_stage = self.zero_ctx.zero_stage
            tstate.muon_ownership_version = MUON_OWNERSHIP_VERSION
            tstate.muon_shard_elems = n_mu
        var host_mu = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](
            max(n_mu, 1)
        )
        self.ctx.synchronize()
        if n_mu > 0:
            self._copy_device_to_host[MASTER_DTYPE](
                host_mu, self.muon_m_memory, n_mu
            )
            self.ctx.synchronize()
        write_state_checkpoint[MASTER_DTYPE](
            state_path,
            tstate,
            rebind_mut_mem[MASTER_DTYPE](
                host_m.unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind_mut_mem[MASTER_DTYPE](
                host_v.unsafe_ptr().as_unsafe_any_origin()
            ),
            n_opt,
            n_v,
            muon_m_memory=rebind_mut_mem[MASTER_DTYPE](
                host_mu.unsafe_ptr().as_unsafe_any_origin()
            ),
        )

    def load_checkpoint(
        mut self, model_path: String, state_path: String
    ) raises -> TrainingState:
        """Restore params and optimizer moments from a checkpoint into device
        memory; return the TrainingState (step, rng, dataloader position).

        The model must already be allocated with the same config that wrote the
        checkpoint (build it from the same base checkpoint first). Each rank
        reads the shared model file plus its own optimizer-state shard.
        """
        # Resume must match the architecture flags exactly, in both
        # directions (rotary bit 0, untied-head bit 1, QK-norm bit 2), before any tensor is
        # read; then the -untie_at step, before any payload.
        var arch_peek = open(state_path, "r")
        var st_head = read_state_header(arch_peek)
        arch_peek^.close()
        check_arch_flags(
            state_path, st_head.flags, True, expected=STATE_ARCH_FLAGS
        )
        check_arch_flags(
            model_path, peek_model_header(model_path).arch_flags, True
        )
        comptime if UNTIED_HEAD:
            if st_head.untie_step != self.untie_step:
                raise Error(
                    "Cannot resume: state file "
                    + state_path
                    + " was written with untie step "
                    + String(st_head.untie_step)
                    + " (-1 never, 0 from start) but this run has "
                    + String(self.untie_step)
                    + "; pass the same -untie_at and -x as the original run"
                )
        var host_params = self.ctx.enqueue_create_host_buffer[GPT2_DTYPE](
            self.num_parameters
        )
        self.ctx.synchronize()
        # The checkpoint's layout must be this build's layout: a tied file in an
        # untied build (or the reverse) would leave the head unset or drop it.
        var ck_header = peek_model_header(model_path)
        if ck_header.config.untied_head != (1 if UNTIED_HEAD else 0):
            raise Error(
                "Cannot resume: model file "
                + model_path
                + " has "
                + (
                    "an untied" if ck_header.config.untied_head
                    != 0 else "a tied"
                )
                + " LM head (version "
                + String(ck_header.version)
                + ") but this build is "
                + ("untied" if UNTIED_HEAD else "tied")
                + " (-D LLMM_UNTIED_HEAD)"
            )
        _ = read_model_checkpoint(
            model_path,
            rebind_mut_mem[GPT2_DTYPE](
                host_params.unsafe_ptr().as_unsafe_any_origin()
            ),
            self.num_parameters,
        )
        if self.z3_streaming:
            # Streaming keeps only this rank's shard resident; copy just
            # [rank*opt, rank*opt+ln) of the loaded full vector into it.
            var off = self.zero_ctx.rank * self.optimizer_num_parameters
            var ln = min(
                self.num_parameters - off, self.optimizer_num_parameters
            )
            if ln > 0:
                self.ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                        self.params_memory.as_unsafe_any_origin()
                    ),
                    src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                        (
                            host_params.unsafe_ptr().unsafe_offset(off)
                        ).as_unsafe_any_origin()
                    ),
                    size=ln,
                )
        else:
            self._copy_host_to_device[GPT2_DTYPE](
                self.params_memory, host_params, self.num_parameters
            )
        self.ctx.synchronize()

        # Mixed precision: the fp32 master copy was seeded from the *initial*
        # params in allocate_optimizer_moments, which runs before this resume
        # load. Re-seed it from the just-loaded params — otherwise the first
        # post-resume update() writes bf16(stale_initial_master - delta) back
        # into params, discarding all trained progress (loss returns to ~11.0
        # for a from-scratch d12 run). The state file has no master copy, so
        # promoting the loaded low-precision params is the best restoration
        # (matches llm.c's fallback when master weights are absent).
        comptime if USE_BF16:
            # The master copy shadows THIS RANK's optimizer shard (see
            # allocate_optimizer_moments): master_buf holds
            # optimizer_num_parameters elements — comm_shard, NOT
            # num_parameters, for sharded stages (WORLD_SIZE > 1, ZeRO >= 1).
            # Copying num_parameters here overruns the shard-sized device
            # buffer (CUDA_ERROR_INVALID_VALUE on every rank), and seeding
            # from offset 0 would hand every rank rank-0's weights. Seed
            # exactly this rank's shard from the loaded params; the last
            # rank's shard may extend past num_parameters into the alignment
            # padding, which stays zero (host_params has no padding to read).
            var n_master = self.optimizer_num_parameters
            var master_src_offset = 0
            comptime if Self.WORLD_SIZE > 1:
                if self.zero_ctx.zero_stage >= 1:
                    master_src_offset = self.zero_ctx.rank * n_master
            var host_master = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](
                n_master
            )
            self.ctx.synchronize()
            for i in range(n_master):
                var src = master_src_offset + i
                var val = Scalar[GPT2_DTYPE](0)
                if src < self.num_parameters:
                    val = host_params[src]
                host_master[i] = val.cast[MASTER_DTYPE]()
            var n_master_copy = n_master
            if self._sharded_muon():
                # Master is compact (A_r elements, `compact_off` layout);
                # gather the AdamW segments from the shard-relative seed. The
                # ascending in-place copy is safe (compact_off <= shard_rel).
                var msegs = self._adamw_shard_segments()
                self._compact_copy(host_master, host_master, msegs)
                n_master_copy = self.v_num_parameters
            self._copy_host_to_device[MASTER_DTYPE](
                self.master_memory, host_master, n_master_copy
            )
            self.ctx.synchronize()

        # AdamW moments are fp32 (MASTER_DTYPE); read them back in fp32.
        var n_opt = self._m_count()
        var host_m = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n_opt)
        var n_v = self._v_count()
        # Peek the header first: the v blob length depends on optimizer_kind,
        # so refuse a cross-optimizer resume before reading mis-sized blobs.
        var peek_file = open(state_path, "r")
        var peek_kind = read_state_header(peek_file).optimizer_kind
        peek_file^.close()
        if peek_kind != self.optimizer_kind:
            raise Error(
                "Cannot resume: checkpoint was written with optimizer_kind="
                + String(peek_kind)
                + " (0=adamw, 1=muon) but this run uses "
                + String(self.optimizer_kind)
                + "; pass the matching -opt"
            )
        # The header does not record the m/v lengths. A Muon state file
        # written before v went compact holds a full-size v (zeros at the
        # Muon matrices); accept it (ZeRO-0 layouts only) and compact it
        # below. Every other layout is checked exactly by
        # read_state_checkpoint (header + m + v [+ muon_m], both directions).
        var elem = size_of[MASTER_DTYPE]()
        var head_bytes = CHECKPOINT_HEADER_SIZE * size_of[DType.int32]()
        var file_bytes = Int(getsize(state_path))
        var n_v_read = n_v
        if (
            file_bytes != head_bytes + (n_opt + n_v) * elem
            and self.optimizer_kind == 1
            and not self._sharded_muon()
            and self.zero_ctx.zero_stage == 0
            and file_bytes == head_bytes + 2 * n_opt * elem
        ):
            n_v_read = n_opt  # legacy full-size Muon v
        var sharded = self._sharded_muon()
        var n_mu = self.muon_shard_elems if sharded else 0
        var host_mu = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](
            max(n_mu, 1)
        )
        var host_v = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](n_v_read)
        self.ctx.synchronize()
        var state = read_state_checkpoint[MASTER_DTYPE](
            state_path,
            rebind_mut_mem[MASTER_DTYPE](
                host_m.unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind_mut_mem[MASTER_DTYPE](
                host_v.unsafe_ptr().as_unsafe_any_origin()
            ),
            n_opt,
            v_num_parameters=n_v_read,
            expect_num_processes=Self.WORLD_SIZE,
            expect_process_rank=self.zero_ctx.rank,
            muon_m_out=Optional[MutMemPtr[MASTER_DTYPE]](
                rebind_mut_mem[MASTER_DTYPE](
                    host_mu.unsafe_ptr().as_unsafe_any_origin()
                )
            ) if sharded else Optional[MutMemPtr[MASTER_DTYPE]](None),
            expect_muon_shard_elems=n_mu,
        )
        if n_v_read != n_v:
            # Legacy full-size v (ZeRO-0 layouts only; the exact length check
            # in read_state_checkpoint raises for anything else): gather each
            # AdamW segment to its compact offset. compact_off <= shard_rel
            # for disjoint ascending segments, so an ascending in-place copy
            # never overwrites an element before it is read.
            var segs = self._adamw_shard_segments()
            for k in range(len(segs)):
                for i in range(segs[k].len):
                    host_v[segs[k].compact_off + i] = host_v[
                        segs[k].shard_rel + i
                    ]
        if state.optimizer_kind != self.optimizer_kind:
            raise Error(
                "Cannot resume: checkpoint was written with optimizer_kind="
                + String(state.optimizer_kind)
                + " (0=adamw, 1=muon) but this run uses "
                + String(self.optimizer_kind)
                + "; pass the matching -opt"
            )
        self._copy_host_to_device[MASTER_DTYPE](self.m_memory, host_m, n_opt)
        self._copy_host_to_device[MASTER_DTYPE](self.v_memory, host_v, n_v)
        if sharded:
            self._load_muon_owner_state(host_params, host_mu)
        self.ctx.synchronize()
        return state^

    def _load_muon_owner_state(
        mut self,
        host_params: HostBuffer[GPT2_DTYPE],
        host_mu: HostBuffer[MASTER_DTYPE],
    ) raises:
        """Resume the owner-local Muon buffers: momentum from the state file;
        params re-seeded from the loaded full vector (the owner buffer is the
        source of truth for owned matrices); fp32 master (bf16 builds) rebuilt
        from those params, as `master_buf` is."""
        var S = self.muon_shard_elems
        var rank = self.zero_ctx.rank
        self._copy_host_to_device[MASTER_DTYPE](self.muon_m_memory, host_mu, S)
        for i in range(len(self.muon_slots)):
            ref sl = self.muon_slots[i]
            if sl.owner != rank:
                continue
            self.ctx.enqueue_copy(
                dst_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], MutAnyOrigin]](
                    self.muon_p_memory.unsafe_offset(
                        sl.local_off
                    ).as_unsafe_any_origin()
                ),
                src_ptr=rebind[Pointer[Scalar[GPT2_DTYPE], ImmAnyOrigin]](
                    (
                        host_params.unsafe_ptr().unsafe_offset(sl.flat_off)
                    ).as_unsafe_any_origin()
                ),
                size=sl.len,
            )
        comptime if USE_BF16:
            var host_ms = self.ctx.enqueue_create_host_buffer[MASTER_DTYPE](S)
            self.ctx.synchronize()
            for i in range(S):
                host_ms[i] = Scalar[MASTER_DTYPE](0)
            for i in range(len(self.muon_slots)):
                ref sl = self.muon_slots[i]
                if sl.owner != rank:
                    continue
                for e in range(sl.len):
                    host_ms[sl.local_off + e] = host_params[
                        sl.flat_off + e
                    ].cast[MASTER_DTYPE]()
            self._copy_host_to_device[MASTER_DTYPE](
                self.muon_master_memory, host_ms, S
            )
        self.ctx.synchronize()

    # ===------------------------------------------------------------------=== #
    # Exact in-process memory accounting (LLMM_MEM_REPORT)
    # ===------------------------------------------------------------------=== #

    def _untied_head_mem_json(self) -> String:
        """The `untied_head` key of the memory report: how many bytes of each
        long-lived buffer the head tensor occupies. Like `tensors`, these are
        slices of buffers already counted in `classes` (broken out, not added).
        `shard` means the buffer holds only this rank's flat shard, so the head
        contributes its overlap with `[rank*opt, rank*opt+opt)`; otherwise the
        buffer is full-size and holds all `H` head elements. The per-tile
        gather buffer and the resident-head escape hatch are separate keys,
        because they are the ZeRO-3 cost of the head."""
        var h = self.param_sizes[Parameters.lm_head]
        var h_off = self._z3_param_offset(Parameters.lm_head)
        var sharded = Self.WORLD_SIZE > 1 and self.zero_ctx.zero_stage >= 1
        var lo = self.zero_ctx.rank * self.optimizer_num_parameters
        var in_shard = max(
            0,
            min(h_off + h, lo + self.optimizer_num_parameters) - max(h_off, lo),
        )
        var p = size_of[GPT2_DTYPE]()
        var f = size_of[MASTER_DTYPE]()
        var opt_elems = in_shard if sharded else h
        var grad_elems = h
        if Self.WORLD_SIZE > 1 and self.zero_ctx.zero_stage >= 2:
            grad_elems = in_shard
        var param_elems = h
        if self.z3_streaming:
            param_elems = in_shard
        var tile_rows = 0
        var tile_bytes = 0
        comptime if Z3_HEAD_ONDEMAND:
            if self.z3_streaming:
                tile_rows = self._lm_head_tile_rows()
                tile_bytes = _mem_bytes(self.wte_tile_buf)
        var resident_win = 0
        comptime if Z3_HEAD_RESIDENT:
            if self.z3_streaming:
                resident_win = h * p
        var s = String('"untied_head":{')
        s += _mem_kv("head_elems", h)
        s += "," + _mem_kv("head_flat_offset", h_off)
        s += "," + _mem_kv("head_elems_in_rank_shard", in_shard)
        s += "," + _mem_kv("params_bytes", param_elems * p)
        s += "," + _mem_kv("grads_bytes", grad_elems * p)
        s += "," + _mem_kv("m_bytes", opt_elems * f)
        s += "," + _mem_kv("v_bytes", opt_elems * f)
        comptime if USE_BF16:
            s += "," + _mem_kv("master_bytes", opt_elems * f)
        s += "," + _mem_kv("z3_head_tile_rows", tile_rows)
        s += "," + _mem_kv("z3_head_tile_buf_bytes", tile_bytes)
        s += "," + _mem_kv("z3_head_resident_window_bytes", resident_win)
        s += "}"
        return s

    def memory_report_json(self, phase: String) raises -> String:
        """This rank's exact device-memory footprint as one JSON object.

        Reports every long-lived `DeviceBuffer` this rank owns, in bytes, both
        per buffer (`buffers`) and rolled up by class (`classes`), plus the
        driver's committed figure for the same device (`driver_used_bytes`) for
        comparison. The gap between `exact_total_bytes` and `driver_used_bytes`
        is the CUDA context overhead plus the caching allocator's slack — the
        very quantization that makes an ~150 MiB structural change invisible to
        `nvidia-smi`. See the module comment above `_mem_bytes`.

        Sizes are read from the live buffer objects, never re-derived from the
        expressions that produced them, so this stays honest when a buffer is
        resized elsewhere. Buffers that a given configuration does not use are
        1-element placeholders and show up as a handful of bytes rather than
        zero; that is real and is reported as-is — and `inactive_buffers` names
        them, so a structural elimination ("this buffer is gone") reads
        differently from a size change ("this buffer got smaller"). That
        distinction is what lets an approach which stops allocating a buffer
        entirely be scored against one that merely shrinks it.

        Not counted: host buffers (they are not device memory), transient
        per-step allocations made and dropped inside kernels' call sites, and
        the fp8 `AmaxState` scales (fp8 builds only, a few KiB). `driver_used_
        bytes` does see those, which is part of why both numbers are emitted.
        """
        var b_params = _mem_bytes(self.params_buf)
        var b_grads_full = _mem_bytes(self.grads_buf)
        var b_grad_pool = _mem_bytes(self.grad_pool_buf)
        var b_grad_shard = _mem_bytes(self.grad_shard_buf)
        var b_m = _mem_bytes(self.m_buf)
        var b_v = _mem_bytes(self.v_buf)
        var b_master = _mem_bytes(self.master_buf)
        var b_muon_p = _mem_bytes(self.muon_p_buf)
        var b_muon_g = _mem_bytes(self.muon_g_buf)
        var b_muon_m = _mem_bytes(self.muon_m_buf)
        var b_muon_master = _mem_bytes(self.muon_master_buf)
        var b_param_window = _mem_bytes(self.param_window_buf)
        var b_embed_window = _mem_bytes(self.embed_window_buf)
        var b_acts = _mem_bytes(self.acts_buf)
        var b_acts_stats = _mem_bytes(self.acts_stats_buf)
        var b_grad_acts = _mem_bytes(self.grad_acts_buf)
        var b_grad_acts_stats = _mem_bytes(self.grad_acts_stats_buf)
        var b_ce_stats = _mem_bytes(self.ce_stats_buf)
        var b_inputs_dev = _mem_bytes(self.inputs_dev_buf)
        var b_targets_dev = _mem_bytes(self.targets_dev_buf)
        var b_bucket_info_dev = _mem_bytes(self.bucket_info_dev_buf)
        var b_workload_dev = _mem_bytes(self.workload_indices_dev_buf)
        var b_grad_norm = _mem_bytes(self.grad_norm_out_buf)
        var b_comm = self.zero_ctx.comm_bytes()

        var c_params = b_params
        var c_grads = b_grads_full + b_grad_pool + b_grad_shard
        var c_optimizer = (
            b_m
            + b_v
            + b_master
            + b_muon_p
            + b_muon_g
            + b_muon_m
            + b_muon_master
        )
        var c_z3_windows = b_param_window + b_embed_window
        # The per-tile gather buffer is only a real allocation when a tile
        # gather is compiled in; elsewhere it is a 1-element stub that the
        # report has never counted (keeps the tied report byte-identical).
        var b_tile = 0
        comptime if Z3_WTE_ONDEMAND or Z3_HEAD_ONDEMAND:
            b_tile = _mem_bytes(self.wte_tile_buf)
            c_z3_windows += b_tile
        var c_activations = (
            b_acts + b_acts_stats + b_grad_acts + b_grad_acts_stats + b_ce_stats
        )
        var c_index = (
            b_inputs_dev + b_targets_dev + b_bucket_info_dev + b_workload_dev
        )
        var c_scratch = b_grad_norm
        var c_comm = b_comm
        var total = (
            c_params
            + c_grads
            + c_optimizer
            + c_z3_windows
            + c_activations
            + c_index
            + c_scratch
            + c_comm
        )

        # Driver-side view of the SAME device, for the quantization comparison.
        # This is a whole-device figure: it includes the CUDA context and any
        # co-tenant process, so it is a cross-check, not the headline number.
        var driver_used = 0
        var driver_total = 0
        comptime if is_gpu[Self.target]():
            var info = self.ctx.get_memory_info()
            driver_total = Int(info[1])
            driver_used = driver_total - Int(info[0])

        var s = String('{"schema":3')
        s += ',"phase":"' + phase + '"'
        s += "," + _mem_kv("rank", self.zero_ctx.rank)
        s += "," + _mem_kv("world_size", Self.WORLD_SIZE)
        s += "," + _mem_kv("zero_stage", self.zero_ctx.zero_stage)
        s += ',"precision":"' + String(PRECISION) + '"'
        s += "," + _mem_kv("z3_streaming", 1 if self.z3_streaming else 0)
        s += "," + _mem_kv("recompute", 1 if Self.recompute else 0)
        s += "," + _mem_kv("batch_size", self.batch_size)
        s += "," + _mem_kv("seq_len", self.seq_len)
        s += "," + _mem_kv("padded_vocab_size", self.config.padded_vocab_size)
        s += "," + _mem_kv("num_parameters", self.num_parameters)
        s += "," + _mem_kv("padded_num_parameters", self.padded_num_parameters)
        s += "," + _mem_kv(
            "optimizer_num_parameters", self.optimizer_num_parameters
        )
        s += "," + _mem_kv("grad_pool_elems", self.grad_pool_elems)
        # Untied-head builds only (the tied schema stays byte-identical). The
        # `untied_head` object is emitted further down; its presence is
        # the untied-build flag.
        comptime if UNTIED_HEAD:
            s += "," + _mem_kv("untie_step", self.untie_step)
            s += "," + _mem_kv("head_tied", 1 if self.head_tied else 0)

        s += ',"classes":{'
        s += _mem_kv("params", c_params)
        s += "," + _mem_kv("gradients", c_grads)
        s += "," + _mem_kv("optimizer", c_optimizer)
        s += "," + _mem_kv("z3_windows", c_z3_windows)
        s += "," + _mem_kv("activations", c_activations)
        s += "," + _mem_kv("index", c_index)
        s += "," + _mem_kv("scratch", c_scratch)
        s += "," + _mem_kv("comm", c_comm)
        s += "}"

        s += ',"buffers":{'
        s += _mem_kv("params_buf", b_params)
        s += "," + _mem_kv("grads_buf", b_grads_full)
        s += "," + _mem_kv("grad_pool_buf", b_grad_pool)
        s += "," + _mem_kv("grad_shard_buf", b_grad_shard)
        s += "," + _mem_kv("m_buf", b_m)
        s += "," + _mem_kv("v_buf", b_v)
        s += "," + _mem_kv("master_buf", b_master)
        s += "," + _mem_kv("muon_p_buf", b_muon_p)
        s += "," + _mem_kv("muon_g_buf", b_muon_g)
        s += "," + _mem_kv("muon_m_buf", b_muon_m)
        s += "," + _mem_kv("muon_master_buf", b_muon_master)
        s += "," + _mem_kv("param_window_buf", b_param_window)
        s += "," + _mem_kv("embed_window_buf", b_embed_window)
        comptime if Z3_WTE_ONDEMAND or Z3_HEAD_ONDEMAND:
            s += "," + _mem_kv("head_tile_buf", b_tile)
        s += "," + _mem_kv("acts_buf", b_acts)
        s += "," + _mem_kv("acts_stats_buf", b_acts_stats)
        s += "," + _mem_kv("grad_acts_buf", b_grad_acts)
        s += "," + _mem_kv("grad_acts_stats_buf", b_grad_acts_stats)
        s += "," + _mem_kv("ce_stats_buf", b_ce_stats)
        s += "," + _mem_kv("inputs_dev_buf", b_inputs_dev)
        s += "," + _mem_kv("targets_dev_buf", b_targets_dev)
        s += "," + _mem_kv("bucket_info_dev_buf", b_bucket_info_dev)
        s += "," + _mem_kv("workload_indices_dev_buf", b_workload_dev)
        s += "," + _mem_kv("grad_norm_out_buf", b_grad_norm)
        s += "," + _mem_kv("comm_scratch_total", b_comm)
        s += "}"

        # Buffers that this configuration does not allocate at all, as opposed
        # to allocating small. See `_mem_mark`. A diff that moves a name INTO
        # this list is reporting a structural elimination, not a size change.
        var inactive = List[String]()
        _mem_mark(inactive, self.params_buf, "params_buf")
        _mem_mark(inactive, self.grads_buf, "grads_buf")
        _mem_mark(inactive, self.grad_pool_buf, "grad_pool_buf")
        _mem_mark(inactive, self.grad_shard_buf, "grad_shard_buf")
        _mem_mark(inactive, self.m_buf, "m_buf")
        _mem_mark(inactive, self.v_buf, "v_buf")
        _mem_mark(inactive, self.master_buf, "master_buf")
        _mem_mark(inactive, self.muon_p_buf, "muon_p_buf")
        _mem_mark(inactive, self.muon_g_buf, "muon_g_buf")
        _mem_mark(inactive, self.muon_m_buf, "muon_m_buf")
        _mem_mark(inactive, self.muon_master_buf, "muon_master_buf")
        _mem_mark(inactive, self.param_window_buf, "param_window_buf")
        _mem_mark(inactive, self.embed_window_buf, "embed_window_buf")
        comptime if Z3_WTE_ONDEMAND or Z3_HEAD_ONDEMAND:
            _mem_mark(inactive, self.wte_tile_buf, "head_tile_buf")
        _mem_mark(inactive, self.acts_buf, "acts_buf")
        _mem_mark(inactive, self.acts_stats_buf, "acts_stats_buf")
        _mem_mark(inactive, self.grad_acts_buf, "grad_acts_buf")
        _mem_mark(inactive, self.grad_acts_stats_buf, "grad_acts_stats_buf")
        _mem_mark(inactive, self.ce_stats_buf, "ce_stats_buf")
        _mem_mark(inactive, self.inputs_dev_buf, "inputs_dev_buf")
        _mem_mark(inactive, self.targets_dev_buf, "targets_dev_buf")
        _mem_mark(inactive, self.bucket_info_dev_buf, "bucket_info_dev_buf")
        _mem_mark(
            inactive, self.workload_indices_dev_buf, "workload_indices_dev_buf"
        )
        _mem_mark(inactive, self.grad_norm_out_buf, "grad_norm_out_buf")
        s += ',"inactive_buffers":' + _mem_str_array(inactive)

        # Individually named activation tensors. These are slices of acts_buf,
        # already counted inside classes.activations — they are broken out, not
        # added, so do NOT include them in any total.
        #
        # `logits` is here because it is the term that actually dominates peak
        # memory at production shape, and a report that can resolve a 150 MiB
        # parameter-state change without showing the multi-GiB tensor sitting
        # next to it invites a true-but-misleading claim. It is (B, T,
        # padded_vocab_size) in the parameter precision, so it grows linearly in
        # batch and sequence length while the ZeRO-shardable state does not.
        var t_logits = _mem_act_bytes[GPT2_DTYPE](
            self.act_sizes, Activations.logits
        )
        var t_logits_grad = _mem_act_bytes[GPT2_DTYPE](
            self.grad_act_sizes, Activations.logits
        )
        var t_att_probs = _mem_act_bytes[GPT2_DTYPE](
            self.act_sizes, Activations.att_probs
        )
        var t_fch_gelu = _mem_act_bytes[GPT2_DTYPE](
            self.act_sizes, Activations.fch_gelu
        )
        s += ',"tensors":{'
        s += _mem_kv("logits", t_logits)
        s += "," + _mem_kv("logits_grad", t_logits_grad)
        s += "," + _mem_kv("att_probs", t_att_probs)
        s += "," + _mem_kv("fch_gelu", t_fch_gelu)
        s += "}"

        comptime if UNTIED_HEAD:
            s += "," + self._untied_head_mem_json()

        s += "," + _mem_kv("exact_total_bytes", total)
        s += "," + _mem_kv("driver_used_bytes", driver_used)
        s += "," + _mem_kv("driver_total_bytes", driver_total)
        s += "}"
        return s

    def print_memory_report(self, phase: String) raises:
        """Emit this rank's accounting line when `LLMM_MEM_REPORT` is set.

        Off unless the variable is non-empty, so normal runs are untouched.
        Every rank prints its own line (ranks are host threads sharing one
        stdout); the `rank` field is what tells them apart. The `[mem-report] `
        prefix is the stable handle scripts/benchmark_zero.py greps for.
        """
        if getenv("LLMM_MEM_REPORT") == "":
            return
        print("[mem-report] " + self.memory_report_json(phase))


# ===----------------------------------------------------------------------=== #
# The Main Training Loop!
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct TrainArgs(Copyable, Movable):
    """Parsed command-line configuration, mirroring train_gpt2.cu's main()."""

    var train_data_pattern: String  # -i  train tokens (glob ok)
    var val_data_pattern: String  # -j  val tokens (glob ok)
    # Shard file lists resolved from the patterns above. Populated ONCE on the
    # main thread (see main()) so the per-rank host threads never call into
    # CPython's glob — concurrent interpreter init crashes libpython.
    var train_files: List[String]
    var val_files: List[String]
    # Latest checkpoint step in -o (or -1), resolved ONCE in main() before rank
    # threads spawn so every rank resumes from the same step (per-rank
    # _find_max_step calls could disagree if a checkpoint landed mid-spawn).
    var resume_from_step: Int
    var load_filename: String  # -e  .bin checkpoint OR model descriptor
    var output_log_dir: String  # -o  checkpoint dir ("" = no logging)
    var checkpoint_every: Int  # -n  write a checkpoint every N steps
    var resume: Int  # -y  resume from latest checkpoint in -o
    var batch_size: Int  # -b  (micro) batch size B
    var seq_len: Int  # -t  sequence length T
    var total_batch_size: Int  # -d  desired total batch (-1 => B*T*procs)
    var learning_rate: Float32  # -l
    var lr_scheduler_type: String  # -k  cosine|linear|constant|wsd
    var warmup_iterations: Int  # -u
    var final_learning_rate_frac: Float32  # -q
    var cooldown_frac: Float32  # -cooldown  wsd decay-phase fraction
    var decay_shape: String  # -decay_shape  wsd: sqrt|linear
    var weight_decay: Float32  # -c
    var grad_clip: Float32  # -gc  max gradient norm (0 = no clipping)
    var val_loss_every: Int  # -v
    var val_max_steps: Int  # -m
    var sample_every: Int  # -s
    var gen_tokens: Int  # -g  genT
    var overfit_single_batch: Int  # -a
    var max_steps: Int  # -x  (-1 => run one epoch)
    var zero_stage: Int  # -z
    var optimizer: String  # -opt  adamw|muon
    var muon_momentum: Float32  # -mu  Muon momentum
    var beta1: Float32  # -b1  AdamW beta1 (AdamW ranges under Muon)
    var beta2: Float32  # -b2  AdamW beta2
    var eps: Float32  # -eps  AdamW epsilon
    var adam_lr_mult: Float32  # -l_adam  lr multiplier, AdamW ranges under Muon
    var head_lr_mult: Float32  # -l_head  untied head lr multiplier (< 0: l_adam)
    var untie_at: Float64  # -untie_at  fraction of -x trained tied (-1: unset)
    var muon_momentum_start: Float32  # -mu_start  (< 0: unset, use -mu)
    var muon_momentum_warmup: Int  # -mu_warmup  ramp steps (0 = off)
    var qk_clip_tau: Float32  # -qk_clip  max attention logit (0 = off)
    var attn_scale: Float32  # -attn_scale  fixed attention scale (0 = 1/sqrt(hd))
    var qk_log: Bool  # -qk_log  record/log max attention logit without clipping


def default_train_args() -> TrainArgs:
    """Default arguments, matching llm.c. The only deviation is `load_filename`,
    which defaults to the fp32 checkpoint `gpt2_124M.bin` (llm.c defaults to the
    bf16 file); build with -D LLMM_BF16=1 and pass `-e gpt2_124M_bf16.bin` for
    bf16.
    """
    return TrainArgs(
        train_data_pattern="./data/.tinyshakespeare/tiny_shakespeare_train.bin",
        val_data_pattern="./data/.tinyshakespeare/tiny_shakespeare_val.bin",
        train_files=List[String](),
        val_files=List[String](),
        resume_from_step=-1,
        load_filename="gpt2_124M.bin",
        output_log_dir="",
        checkpoint_every=0,
        resume=0,
        batch_size=4,
        seq_len=1024,
        total_batch_size=-1,
        learning_rate=Float32(3e-4),
        lr_scheduler_type="cosine",
        warmup_iterations=0,
        final_learning_rate_frac=Float32(1.0),
        cooldown_frac=Float32(0.2),
        decay_shape="sqrt",
        weight_decay=Float32(0.0),
        grad_clip=Float32(1.0),
        val_loss_every=20,
        val_max_steps=20,
        sample_every=20,
        gen_tokens=64,
        overfit_single_batch=0,
        max_steps=-1,
        zero_stage=0,
        optimizer="adamw",
        muon_momentum=Float32(0.95),
        beta1=Float32(0.9),
        beta2=Float32(0.999),
        eps=Float32(1e-8),
        adam_lr_mult=Float32(1.0),
        head_lr_mult=Float32(-1.0),
        untie_at=-1.0,
        muon_momentum_start=Float32(-1.0),
        muon_momentum_warmup=0,
        qk_clip_tau=Float32(0.0),
        attn_scale=Float32(0.0),
        qk_log=False,
    )


def _build_lr_scheduler(
    args: TrainArgs, train_num_batches: Int
) raises -> LearningRateScheduler:
    """Construct the LR scheduler. scheduler_type is a StaticString, so we
    dispatch the runtime string to the matching compile-time literal."""
    var k = args.lr_scheduler_type
    if k == "cosine":
        return LearningRateScheduler(
            "cosine",
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_iterations,
            train_num_batches=train_num_batches,
            final_learning_rate_fraction=args.final_learning_rate_frac,
        )
    elif k == "linear":
        return LearningRateScheduler(
            "linear",
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_iterations,
            train_num_batches=train_num_batches,
            final_learning_rate_fraction=args.final_learning_rate_frac,
        )
    elif k == "constant":
        return LearningRateScheduler(
            "constant",
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_iterations,
            train_num_batches=train_num_batches,
            final_learning_rate_fraction=args.final_learning_rate_frac,
        )
    elif k == "wsd":
        if args.decay_shape != "sqrt" and args.decay_shape != "linear":
            raise Error(
                "Invalid -decay_shape (sqrt|linear): " + args.decay_shape
            )
        if args.cooldown_frac < 0.0 or args.cooldown_frac > 1.0:
            raise Error("-cooldown must be in [0, 1]")
        if args.decay_shape == "linear":
            return LearningRateScheduler(
                "wsd",
                learning_rate=args.learning_rate,
                warmup_steps=args.warmup_iterations,
                train_num_batches=train_num_batches,
                final_learning_rate_fraction=args.final_learning_rate_frac,
                cooldown_fraction=args.cooldown_frac,
                decay_shape="linear",
            )
        return LearningRateScheduler(
            "wsd",
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_iterations,
            train_num_batches=train_num_batches,
            final_learning_rate_fraction=args.final_learning_rate_frac,
            cooldown_fraction=args.cooldown_frac,
            decay_shape="sqrt",
        )
    raise Error("Invalid scheduler type: " + k)


def _find_max_step(output_log_dir: String) raises -> Int:
    """Return the highest step N for which `model_N.bin` exists in the dir, or
    -1 if none is found. Used by `-y 1` to resume the latest checkpoint.

    Pure Mojo (std.os) on purpose: this must stay free of Python interop so it
    can never race the CPython interpreter across rank threads (see main() —
    it is resolved there, once, before rank threads spawn, and the result is
    passed into train() via TrainArgs.resume_from_step)."""
    if not isdir(output_log_dir):
        return -1
    var max_step = -1
    for entry in listdir(output_log_dir):
        var name = String(entry)
        if name.startswith("model_") and name.endswith(".bin"):
            var step = atol(name[byte = 6 : name.byte_length() - 4])
            if step > max_step:
                max_step = step
    return max_step


def _dataset_label(pattern: String) -> String:
    """`./data/.tinyshakespeare/tiny_shakespeare_train.bin` -> `tiny_shakespeare`.
    """
    var slash = pattern.rfind("/").or_else(-1)
    var name = String(pattern[byte = slash + 1 :]) if slash >= 0 else pattern
    for suffix in ["_train.bin", "_train_*.bin", "_*.bin", ".bin"]:
        if name.endswith(suffix):
            var stem_bytes = name.byte_length() - String(suffix).byte_length()
            return String(name[byte=:stem_bytes])
    return name


def _print_sample_piece(piece: String, at_line_start: Bool) raises -> Bool:
    """Stream one decoded token of the compact-layout sample.

    Each <|endoftext|> becomes a line break, every line is indented under the
    `▸ sample` heading, and blank lines are dropped. Returns whether the cursor
    now sits at the start of a line.
    """
    var start = at_line_start
    var lines = piece.replace("<|endoftext|>", "\n").split("\n")
    for i in range(len(lines)):
        if i > 0 and not start:
            print()
            start = True
        var text = String(lines[i].lstrip()) if start else String(lines[i])
        if start:
            if text.byte_length() == 0:
                continue
            print("  ", end="")
            start = False
        safe_print(text)
    return start


def _table_row(label: String, value: String) -> String:
    # "| <label padded to 21> | <value padded to 50> |", like llm.c's printf0.
    var lhs = label
    while lhs.byte_length() < 21:
        lhs += " "
    var rhs = value
    while rhs.byte_length() < 50:
        rhs += " "
    return "| " + lhs + " | " + rhs + " |"


def train[
    target: StaticString,
    WORLD_SIZE: Int = 1,
](
    args: TrainArgs,
    rank: Int = 0,
    cpu_coord: Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]] = Optional[
        Pointer[CpuCoordinator, MutUntrackedOrigin]
    ](),
) raises:
    # DeviceContext types are distinct per CompilationTarget: pick the typed
    # path at compile time.
    comptime if is_cpu[target]():
        _train[target, CPU_CTX_TARGET, WORLD_SIZE](args, rank, cpu_coord)
    else:
        _train[target, GPU_CTX_TARGET, WORLD_SIZE](args, rank, cpu_coord)


def _train[
    target: StaticString,
    CT: CompilationTarget,
    WORLD_SIZE: Int = 1,
](
    args: TrainArgs,
    rank: Int = 0,
    cpu_coord: Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]] = Optional[
        Pointer[CpuCoordinator, MutUntrackedOrigin]
    ](),
) raises:
    var ctx: DeviceContext[CT]
    comptime if is_cpu[target]():
        ctx = DeviceContext[CT](api="cpu")
    else:
        comptime if WORLD_SIZE > 1:
            # True data parallelism: rank r's model, activations, and
            # optimizer state live on GPU r. (Multi-rank GPU training is
            # NVIDIA-only; _try_gpu rejects world_size > 1 on Apple GPUs.)
            ctx = DeviceContext[CT](device_id=rank)
        else:
            ctx = DeviceContext[CT]()

    var zero_stage = args.zero_stage

    # If we are only overfitting a single batch for debugging, overfit the first
    # batch of val (it is smaller and faster), exactly like llm.c / train_gpt2.py.
    var train_data_pattern = args.train_data_pattern
    var train_files = args.train_files.copy()
    if args.overfit_single_batch == 1:
        # Overfit the (smaller, faster) first val batch, like llm.c.
        train_data_pattern = args.val_data_pattern
        train_files = args.val_files.copy()

    var B = args.batch_size
    var T = args.seq_len
    var tokens_per_fwdbwd = B * T * WORLD_SIZE
    var total_batch_size = args.total_batch_size
    if total_batch_size == -1:
        total_batch_size = tokens_per_fwdbwd
    if total_batch_size % tokens_per_fwdbwd != 0:
        raise Error(
            "total batch size ("
            + String(total_batch_size)
            + ") must be divisible by B*T*num_processes ("
            + String(tokens_per_fwdbwd)
            + ")"
        )
    var grad_accum_steps = total_batch_size // tokens_per_fwdbwd

    # Run output is a stream of events (llmm/log.mojo): llm.c's setup tables
    # and step lines in the plain format, one compact line each in pretty,
    # key=value lines for LLMs, JSON lines. scripts/train_log.py reads them all.
    var run_log = Log(enabled=rank == 0)
    var pretty = run_log.pretty()
    var style = run_log.style
    # Silences rank 0's setup tables outside the plain format (printf0 is
    # rank-gated already, so any rank other than 0 prints nothing either way).
    var setup_rank = rank if run_log.plain() else -1

    var bar = "+-----------------------+----------------------------------------------------+"
    printf0(setup_rank, bar)
    printf0(setup_rank, _table_row("Parameter", "Value"))
    printf0(setup_rank, bar)
    printf0(setup_rank, _table_row("train data pattern", train_data_pattern))
    printf0(setup_rank, _table_row("val data pattern", args.val_data_pattern))
    printf0(
        setup_rank,
        _table_row(
            "output log dir",
            "NULL" if args.output_log_dir == "" else args.output_log_dir,
        ),
    )
    printf0(
        setup_rank,
        _table_row("checkpoint_every", String(args.checkpoint_every)),
    )
    printf0(setup_rank, _table_row("resume", String(args.resume)))
    printf0(setup_rank, _table_row("micro batch size B", String(B)))
    printf0(setup_rank, _table_row("sequence length T", String(T)))
    printf0(
        setup_rank, _table_row("total batch size", String(total_batch_size))
    )
    printf0(setup_rank, _table_row("LR scheduler", args.lr_scheduler_type))
    printf0(
        setup_rank, _table_row("learning rate (LR)", String(args.learning_rate))
    )
    printf0(
        setup_rank,
        _table_row("warmup iterations", String(args.warmup_iterations)),
    )
    printf0(
        setup_rank,
        _table_row("final LR fraction", String(args.final_learning_rate_frac)),
    )
    printf0(
        setup_rank,
        _table_row("wsd cooldown fraction", String(args.cooldown_frac)),
    )
    printf0(setup_rank, _table_row("wsd decay shape", args.decay_shape))
    printf0(setup_rank, _table_row("weight decay", String(args.weight_decay)))
    # -mu_start < 0 means unset: ramp starts at -mu (no ramp).
    var muon_mu_start = (
        args.muon_momentum_start if args.muon_momentum_start
        >= 0.0 else args.muon_momentum
    )
    printf0(setup_rank, _table_row("optimizer", args.optimizer))
    comptime if ZERO_INIT_PROJ != 0:
        printf0(
            setup_rank, _table_row("zero_init_proj", String(ZERO_INIT_PROJ))
        )
    comptime if MLP_RELU2:
        printf0(setup_rank, _table_row("mlp_act", "relu2"))
    printf0(setup_rank, _table_row("qk clip tau", String(args.qk_clip_tau)))
    comptime if QK_NORM:
        printf0(setup_rank, _table_row("qk norm", "on"))
    if args.attn_scale > 0.0:
        printf0(setup_rank, _table_row("attn scale", String(args.attn_scale)))
    if args.optimizer == "muon":
        printf0(
            setup_rank, _table_row("muon momentum", String(args.muon_momentum))
        )
        printf0(
            setup_rank,
            _table_row("adam lr mult (l_adam)", String(args.adam_lr_mult)),
        )
        printf0(
            setup_rank,
            _table_row("muon momentum start", String(muon_mu_start)),
        )
        printf0(
            setup_rank,
            _table_row(
                "muon momentum warmup", String(args.muon_momentum_warmup)
            ),
        )
    printf0(
        setup_rank,
        _table_row(
            "adam b1/b2/eps",
            String(args.beta1)
            + "/"
            + String(args.beta2)
            + "/"
            + String(args.eps),
        ),
    )
    printf0(setup_rank, _table_row("max_steps", String(args.max_steps)))
    printf0(
        setup_rank, _table_row("val_loss_every", String(args.val_loss_every))
    )
    printf0(setup_rank, _table_row("val_max_steps", String(args.val_max_steps)))
    printf0(setup_rank, _table_row("sample_every", String(args.sample_every)))
    printf0(setup_rank, _table_row("genT", String(args.gen_tokens)))
    printf0(
        setup_rank,
        _table_row("overfit_single_batch", String(args.overfit_single_batch)),
    )
    printf0(setup_rank, bar)

    # Build the GPT-2 model from a checkpoint (.bin) or a descriptor (from
    # scratch). See GPT2.__init__ / parse_model_descriptor.
    var model = GPT2[target, CT, WORLD_SIZE](
        args.load_filename,
        rank,
        zero_stage,
        ctx,
        cpu_coordinator_ptr=cpu_coord,
    )
    if args.optimizer == "muon":
        model.enable_muon(args.muon_momentum, args.adam_lr_mult)
    comptime if UNTIED_HEAD:
        model.head_lr_mult = args.head_lr_mult
    if args.qk_clip_tau > 0:
        model.enable_qk_clip(args.qk_clip_tau)
    elif args.qk_log or (QK_NORM and not is_cpu[target]()):
        model.enable_qk_clip(0.0, track_only=True)
    # 0 keeps the model's own scale (a config.json-recorded one, see the
    # .safetensors branch of GPT2.__init__); q_mul starts at 1.0 either way.
    if args.attn_scale > 0.0:
        model.set_attn_scale(args.attn_scale)

    printf0(setup_rank, bar)
    printf0(setup_rank, _table_row("weight init method", args.load_filename))
    printf0(
        setup_rank,
        _table_row("max_sequence_length T", String(model.config.max_seq_len)),
    )
    printf0(
        setup_rank, _table_row("vocab_size V", String(model.config.vocab_size))
    )
    printf0(
        setup_rank,
        _table_row(
            "padded_vocab_size Vp", String(model.config.padded_vocab_size)
        ),
    )
    printf0(
        setup_rank, _table_row("num_layers L", String(model.config.num_layer))
    )
    printf0(
        setup_rank, _table_row("num_heads NH", String(model.config.num_heads))
    )
    printf0(setup_rank, _table_row("channels C", String(model.config.channels)))
    printf0(
        setup_rank, _table_row("num_parameters", String(model.num_parameters))
    )
    printf0(setup_rank, bar)

    # Exact allocation accounting, phase 1 of 2 (no-op unless LLMM_MEM_REPORT is
    # set). Here the params/gradients/optimizer/ZeRO-3-window buffers exist but
    # activations do not (they are sized on the first forward), which is exactly
    # what isolates the static, ZeRO-shardable footprint from the activation
    # footprint. The second call, after the training loop, is the steady state.
    model.print_memory_report("post_alloc")

    # Disk checkpointing: -o output_log_dir, -n checkpoint_every, -y resume.
    # The output dir is created in main() before rank threads spawn (even
    # rank 0 runs on a worker thread here, and Python/filesystem setup must
    # not race the other ranks' startup).
    var output_dir = args.output_log_dir
    var save_every = args.checkpoint_every

    # Build the dataloaders from the file lists resolved on the main thread
    # (see main()). Passing the resolved list keeps rank threads free of the
    # CPython glob call that would otherwise race across ranks.
    var train_tokens = train_data_pattern
    var val_tokens = args.val_data_pattern

    # Shuffle the train stream like llm.c's main() does (mt19937, seed 42 +
    # rank); the val stream stays sequential, also matching llm.c.
    var train_loader = DataLoader(
        train_files^, B, T, rank, WORLD_SIZE, should_shuffle=True
    )
    printf0(setup_rank, "Loaded train tokens from " + train_tokens)
    printf0(setup_rank, "Number of tokens: " + String(train_loader.num_tokens))
    var val_loader = DataLoader(args.val_files.copy(), B, T, rank, WORLD_SIZE)
    printf0(setup_rank, "Loaded val tokens from " + val_tokens)
    printf0(setup_rank, "Number of tokens: " + String(val_loader.num_tokens))

    # Build the tokenizer.
    var tokenizer = Tokenizer("gpt2_tokenizer.bin")
    printf0(setup_rank, "Loaded tokenizer from gpt2_tokenizer.bin")

    # Number of training/validation batches. With -x set we run exactly that
    # many steps; otherwise we run a single epoch over the training tokens.
    # One step consumes total_batch_size tokens (grad accumulation included),
    # matching llm.c — dividing by tokens_per_fwdbwd would count micro-batches
    # and inflate the epoch (and the cosine-decay horizon) by grad_accum_steps.
    var train_num_batches = args.max_steps
    if train_num_batches <= 0:
        train_num_batches = train_loader.num_tokens // total_batch_size
    # -untie_at: step s_u of the head transition (see GPT2.untie_step). The
    # head is tied (idle) while step < s_u; -1 never unties, 0 starts untied.
    var untie_step = 0
    comptime if UNTIED_HEAD:
        if args.untie_at >= 1.0:
            untie_step = -1
        elif args.untie_at > 0.0:
            untie_step = max(
                1, Int(args.untie_at * Float64(train_num_batches) + 1e-9)
            )
        model.untie_step = untie_step
        model.head_tied = untie_step != 0
    var val_num_batches = args.val_max_steps
    if val_loader.num_tokens // tokens_per_fwdbwd < val_num_batches:
        val_num_batches = val_loader.num_tokens // tokens_per_fwdbwd

    printf0(
        setup_rank,
        "batch_size B="
        + String(B)
        + " * seq_len T="
        + String(T)
        + " * num_processes="
        + String(WORLD_SIZE)
        + " and total_batch_size="
        + String(total_batch_size),
    )
    printf0(
        setup_rank,
        "=> setting grad_accum_steps=" + String(grad_accum_steps),
    )
    printf0(setup_rank, bar)
    printf0(
        setup_rank, _table_row("train_num_batches", String(train_num_batches))
    )
    printf0(setup_rank, _table_row("val_num_batches", String(val_num_batches)))
    printf0(setup_rank, _table_row("num_processes", String(WORLD_SIZE)))
    printf0(setup_rank, _table_row("zero_stage", String(zero_stage)))
    printf0(setup_rank, bar)

    # Build the learning rate scheduler.
    var learning_rate_scheduler = _build_lr_scheduler(args, train_num_batches)

    # Initialize some memory for generating samples from the model.
    var rng_state = UInt64(1337)
    var gen_max_length = args.gen_tokens
    var gen_tokens = heap_alloc[Scalar[DType.int32]](gen_max_length)
    var null_int32_ptr = MutMemPtr[DType.int32].unsafe_dangling()

    # Optionally resume params, optimizer moments, RNG and dataloader position
    # from the latest checkpoint in the output dir (mirrors llm.c's -y 1).
    # The step was resolved once in main() (see TrainArgs.resume_from_step) so
    # all ranks agree on it and no directory scan runs on rank threads.
    var start_step = 0
    if args.resume == 1 and output_dir != "":
        var resume_from = args.resume_from_step
        if resume_from >= 0:
            var model_path = (
                output_dir + "/model_" + String(resume_from) + ".bin"
            )
            var state_path = (
                output_dir
                + "/state_"
                + String(resume_from)
                + "_"
                + String(rank)
                + ".bin"
            )
            var resumed = model.load_checkpoint(model_path, state_path)
            comptime if UNTIED_HEAD:
                # Past the untie point the head was loaded from the files and
                # trains; at or before it the transition replays in the loop.
                if untie_step > 0 and resumed.step > untie_step:
                    model.head_tied = False
            restore_dataloader_state(train_loader, resumed)
            rng_state = resumed.sampler_rng_state
            start_step = resumed.step
            var resume_fields: List[Field] = [
                num("step", start_step),
                text("path", model_path),
            ]
            comptime if UNTIED_HEAD:
                resume_fields.append(
                    num("head_tied", 1 if model.head_tied else 0)
                )
                resume_fields.append(num("untie_step", untie_step))
            run_log.emit(
                "resume",
                NORMAL,
                resume_fields,
                pretty="  "
                + style.dim("resumed from step " + String(start_step)),
                plain="Resumed from checkpoint at step " + String(start_step),
            )
            # Barrier: every rank must finish READING its model/state files
            # before any rank may write. Combined with the no-resave below this
            # is belt and braces; allreduce_scalar is a no-op at WORLD_SIZE 1.
            _ = model.zero_ctx.allreduce_scalar(Float64(0.0))

    #####################################################################################
    # Training Loop
    #####################################################################################

    var tokens_per_step = WORLD_SIZE * B * T * grad_accum_steps
    var ema_tokens_per_second = 0.0
    # Sliding-window z-score detectors for the loss and gradient norm.
    var loss_detector = OutlierDetector()
    var grad_norm_detector = OutlierDetector()
    # Device name drives the MFU peak-FLOPs lookup; CPU has no entry => "n/a".
    var device_name = String("cpu")
    comptime if is_gpu[target]():
        device_name = ctx.device().get_name()

    # Model label and MFU count the tied-equivalent parameters (flops_params):
    # the LM-head GEMM is one V_p*C matmul whether its weight is wte (tied)
    # or a separate lm_head (untied), so the untied head's extra V_p*C stored
    # parameters must not be counted again (6*N would add 6*V_p*C FLOPs per
    # token for a lookup-only wte). `params` stays the true stored count.
    var flops_params = model.num_parameters
    comptime if UNTIED_HEAD:
        flops_params -= model.config.padded_vocab_size * model.config.channels
    var model_size = String(Int(Float64(flops_params) / 1e6 + 0.5)) + "M"
    var dataset = _dataset_label(train_data_pattern)
    var setup_fields: List[Field] = [
        text("model", "gpt2-" + model_size),
        num("params", model.num_parameters),
        text("data", dataset),
        num("B", B),
        num("T", T),
        num("steps", train_num_batches),
        num("lr", args.learning_rate),
        text("opt", args.optimizer),
        text("device", device_name),
        text("precision", String(PRECISION)),
        num("batch", total_batch_size, VERBOSE),
        num("grad_accum", grad_accum_steps, VERBOSE),
        num("grad_clip", args.grad_clip, VERBOSE),
        num("weight_decay", args.weight_decay, VERBOSE),
        num("qk_clip", args.qk_clip_tau, VERBOSE),
        num("muon_momentum", args.muon_momentum, VERBOSE),
        num("adam_lr_mult", args.adam_lr_mult, VERBOSE),
        num("adam_beta1", args.beta1, VERBOSE),
        num("adam_beta2", args.beta2, VERBOSE),
        num("adam_eps", args.eps, VERBOSE),
        num("muon_momentum_start", muon_mu_start, VERBOSE),
        num("muon_momentum_warmup", args.muon_momentum_warmup, VERBOSE),
        num("world_size", WORLD_SIZE, VERBOSE),
        num("zero_stage", zero_stage, VERBOSE),
        text("lr_schedule", args.lr_scheduler_type, VERBOSE),
        num("cooldown", args.cooldown_frac, VERBOSE),
        text("decay_shape", args.decay_shape, VERBOSE),
    ]
    comptime if UNTIED_HEAD:
        setup_fields.append(num("untied_head", 1, VERBOSE))
        setup_fields.append(num("l_head", args.head_lr_mult, VERBOSE))
        setup_fields.append(num("untie_at", args.untie_at, VERBOSE))
        setup_fields.append(num("untie_step", untie_step, VERBOSE))
    # Opt-in architecture/init flags are recorded only when non-default so the
    # default run's setup event stays byte-identical.
    comptime if ZERO_INIT_PROJ != 0:
        setup_fields.append(num("zero_init_proj", ZERO_INIT_PROJ))
    comptime if MLP_RELU2:
        setup_fields.append(text("mlp_act", "relu2"))
    run_log.emit(
        "setup",
        NORMAL,
        setup_fields,
        pretty=style.heading(
            "train",
            "GPT-2 "
            + model_size
            + " on "
            + dataset
            + " · B="
            + String(B)
            + " T="
            + String(T)
            + " · "
            + String(train_num_batches)
            + " steps · "
            + device_name,
        ),
    )
    # Where the streamed sample's cursor is, so line breaks never stack up.
    var sample_at_line_start = True
    var steps_width = String(train_num_batches).byte_length()
    # The run's closing numbers, for the `done` event.
    var last_val_loss = Float32(-1.0)
    var last_tok_s = 0.0

    for step in range(start_step, train_num_batches + 1):
        var last_step = step == train_num_batches

        # Once in a while estimate the validation loss.
        if args.val_loss_every > 0 and (
            step % args.val_loss_every == 0 or last_step
        ):
            var val_loss = Float32(0.0)
            val_loader.reset()
            for _ in range(val_num_batches):
                val_loader.next_batch()
                model.forward(val_loader.inputs, val_loader.targets, B, T)
                val_loss += model.mean_loss
            if val_num_batches > 0:
                val_loss /= Float32(val_num_batches)
            # Each rank evaluated its own shard of the val stream; average
            # across ranks (llm.c parity). No-op at WORLD_SIZE == 1.
            val_loss = Float32(
                model.zero_ctx.allreduce_scalar(Float64(val_loss))
                / Float64(WORLD_SIZE)
            )
            var val_fields: List[Field] = [
                num("step", step),
                num("loss", val_loss),
            ]
            run_log.emit(
                "val",
                NORMAL,
                val_fields,
                pretty="  "
                + style.accent("val loss")
                + "  "
                + style.bold(_ffmt(Float64(val_loss), 4)),
                plain="val loss " + String(val_loss),
            )
            last_val_loss = val_loss

        # Once in a while do model inference to print generated text. ALL
        # ranks run the generation forwards (like llm.c): at zero_stage >= 3
        # every forward() begins with a param all-gather, a collective whose
        # coordinator barriers deadlock if only rank 0 participates. Each rank
        # samples locally from its own logits; only rank 0 decodes/prints.
        if args.sample_every > 0 and (
            step > 0 and step % args.sample_every == 0 or last_step
        ):
            gen_tokens[unsafe_offset=0] = Scalar[DType.int32](
                tokenizer.eot_token
            )  # The GPT-2 EOT token kicks off generation.

            # Pretty and plain stream the sample token by token; llm and json
            # get it whole, as one `sample` event, once it is done.
            var stream_sample = run_log.at(NORMAL) and (
                pretty or run_log.plain()
            )
            var sample_text = String()
            if stream_sample and pretty:
                printf0(rank, "")
                printf0(
                    rank,
                    style.heading("sample", "after " + String(step) + " steps"),
                )
                sample_at_line_start = True
            elif stream_sample:
                printf0(rank, "generating:\n---")
            for t in range(1, gen_max_length):
                # NOTE: Inference is wasteful here because for each t we recompute all activations between 0 and t.
                # In a real inference setting we would use a separate code for this anyway.
                # Inference is here only for sanity checking.
                model.forward(gen_tokens, null_int32_ptr, 1, t)
                var coin = random_f32(rng_state)
                var next_token = model.sample_next_token(t, coin)
                gen_tokens[unsafe_offset=t] = Scalar[DType.int32](next_token)
                if rank == 0:
                    var token_str = tokenizer.decode(next_token)
                    sample_text += token_str
                    if stream_sample and pretty:
                        sample_at_line_start = _print_sample_piece(
                            token_str, sample_at_line_start
                        )
                    elif stream_sample:
                        safe_print(token_str)
            if stream_sample and pretty:
                if not sample_at_line_start:
                    printf0(rank, "")
            elif stream_sample:
                printf0(rank, "\n---")
            var sample_fields: List[Field] = [
                num("step", step),
                text("text", sample_text),
            ]
            run_log.emit("sample", NORMAL, sample_fields)

        # Once in a while checkpoint the optimization state (all ranks).
        if (
            save_every > 0
            and output_dir != ""
            # Do not re-save the step we just resumed from (llm.c: `resuming ==
            # 0`). It already exists on disk and is identical; rewriting it
            # raced with peer ranks still reading model_k.bin (truncate-then-
            # write => "Failed to read enough bytes").
            and not (start_step > 0 and step == start_step)
            and ((step > 0 and step % save_every == 0) or last_step)
        ):
            var model_path = output_dir + "/model_" + String(step) + ".bin"
            var state_path = (
                output_dir
                + "/state_"
                + String(step)
                + "_"
                + String(rank)
                + ".bin"
            )
            model.write_checkpoint(
                model_path, state_path, step, train_loader, rng_state
            )
            var checkpoint_fields: List[Field] = [
                num("step", step),
                text("path", model_path),
            ]
            run_log.emit(
                "checkpoint",
                NORMAL,
                checkpoint_fields,
                pretty="  " + style.dim("checkpoint  " + model_path),
                plain="Writing checkpoint at step " + String(step),
            )

        if last_step:
            break

        # -untie_at transition: after the checkpoint above (so the checkpoint
        # at s_u is pre-untie) and before this step trains.
        comptime if UNTIED_HEAD:
            if untie_step > 0 and step == untie_step and model.head_tied:
                model.untie_head()
                var untie_fields: List[Field] = [
                    text("head_from", "wte"),
                    text("master", "promoted"),
                    text("moments", "fresh"),
                    num("step", step),
                ]
                run_log.emit(
                    "untie",
                    NORMAL,
                    untie_fields,
                    pretty="  "
                    + style.dim("untie  head := wte at step " + String(step)),
                    plain="Untied LM head at step " + String(step),
                )

        # --------------- TRAINING SECTION -------------------
        # If overfitting a single batch for debugging, reset the loader so every
        # step re-reads the same batch (matches llm.c / train_gpt2.py).
        if args.overfit_single_batch == 1:
            train_loader.reset()

        var time_start = global_perf_counter_ns()

        # Gradient/loss accumulation over micro-batches. Gradients accumulate
        # inside backward (zeroed only on micro_step 0); the loss is averaged.
        var accumulated_loss = Float32(0.0)
        for micro_step in range(grad_accum_steps):
            train_loader.next_batch()
            model.forward(
                train_loader.inputs,
                train_loader.targets,
                B,
                T,
                grad_accum_steps,
            )
            accumulated_loss += model.mean_loss
            # -D LLMM_DEBUG_RANK_STAGGER=1: break rank-lockstep entry into the
            # FIRST backward (probe: if staggering alone cures the fp8
            # multi-rank NaN, concurrent first-execution is the arming
            # condition). ~120ms x rank via usleep, first micro-step only.
            comptime if is_defined["LLMM_DEBUG_RANK_STAGGER"]():
                if step == start_step + 1 and micro_step == 0:
                    _ = external_call["usleep", Int32](UInt32(rank * 120000))
            model.backward(grad_accum_steps, micro_step, step)
        model.ctx.synchronize()
        accumulated_loss /= Float32(grad_accum_steps)
        # Average the loss over ranks so the printed loss covers the whole
        # global batch (llm.c parity). No-op at WORLD_SIZE == 1.
        accumulated_loss = Float32(
            model.zero_ctx.allreduce_scalar(Float64(accumulated_loss))
            / Float64(WORLD_SIZE)
        )

        var zloss = loss_detector.update(Float64(accumulated_loss))
        var step_learning_rate = learning_rate_scheduler.get_learning_rate(step)
        # Muon momentum ramp: computed once per step (0-based `step`, so a
        # resumed run at start_step lands on the same value as a continuous
        # one); update()/_muon_config read the field.
        var step_muon_momentum = muon_momentum_at(
            step,
            muon_mu_start,
            args.muon_momentum,
            args.muon_momentum_warmup,
        )
        model.muon_momentum = step_muon_momentum

        # Gradient norm, its z-score, and clipping to a max norm of -gc
        # (1.0 by default, like llm.c's train_gpt2.cu; 0 turns it off, which
        # is what llm.c's CPU train_gpt2.c does).
        var grad_norm = model.calculate_grad_norm()
        var zgrad = grad_norm_detector.update(Float64(grad_norm))
        var grad_clip = args.grad_clip
        var grad_scale = (
            grad_clip / grad_norm if grad_clip > 0.0
            and grad_norm > grad_clip else Float32(1.0)
        )

        model.update(
            UInt32(step + 1),
            step_learning_rate,
            beta1=args.beta1,
            beta2=args.beta2,
            eps=args.eps,
            weight_decay=args.weight_decay,
            grad_scale=grad_scale,
        )
        model.ctx.synchronize()
        # Read the step's max logit BEFORE the clip so the log shows what the
        # step produced; the clip then rescales W_q/W_k for the next forward.
        var qk_max = model.qk_max()
        model.qk_clip_step()
        model.ctx.synchronize()
        var time_end = global_perf_counter_ns()
        # --------------- TRAINING SECTION END -------------------

        var time_elapsed_ms = Float64(time_end - time_start) / 1e6
        var tokens_per_second = (
            Float64(tokens_per_step) / time_elapsed_ms * 1000.0
        )
        # Smooth tok/s with a bias-corrected EMA, treating step 0 as warmup.
        var bias_corrected_ema = tokens_per_second
        if step > 0:
            ema_tokens_per_second = (
                0.95 * ema_tokens_per_second + 0.05 * tokens_per_second
            )
            var bias_correction = 1.0 - exp(Float64(step) * log(0.95))
            bias_corrected_ema = ema_tokens_per_second / bias_correction

        var mfu = estimate_mfu(
            flops_params,
            model.config.num_layer,
            model.config.channels,
            T,
            B * T * grad_accum_steps,
            time_elapsed_ms / 1000.0,
            device_name,
            USE_BF16,
        )
        var prec_label = String(PRECISION)
        var mfu_str = (
            String("n/a") if mfu < 0.0 else _ffmt(mfu * 100.0, 1) + "%"
        )

        # One event per step. llm/json always carry loss, ms and tok/s; norm,
        # lr, the z-scores and MFU join them at `verbose` (plain always shows
        # them, being llm.c's line).
        var step_pretty = String()
        var step_plain = String()
        if pretty:
            step_pretty = (
                "  "
                + style.dim("step")
                + " "
                + pad_left(String(step + 1), steps_width)
                + "/"
                + String(train_num_batches)
                + "  "
                + style.dim("loss")
                + " "
                + _ffmt(Float64(accumulated_loss), 4)
                + "  "
                + style.dim(pad_left(_ffmt(time_elapsed_ms, 1), 7) + " ms")
                + "  "
                + pad_left(_ffmt(bias_corrected_ema, 0), 6)
                + " "
                + style.dim("tok/s")
            )
            if run_log.at(VERBOSE):
                step_pretty += style.dim(
                    "  norm "
                    + _ffmt(Float64(grad_norm), 2)
                    + "  lr "
                    + String(step_learning_rate)
                    + "  mfu "
                    + mfu_str
                )
        elif run_log.plain():
            step_plain = (
                "step "
                + String(step + 1)
                + "/"
                + String(train_num_batches)
                + " | loss "
                + _ffmt(Float64(accumulated_loss), 6)
                + " ("
                + _zfmt(zloss)
                + "z)| norm "
                + _ffmt(Float64(grad_norm), 4)
                + " ("
                + _zfmt(zgrad)
                + "z)| lr "
                + String(step_learning_rate)
                + " | "
                + _ffmt(time_elapsed_ms, 2)
                + " ms | "
                + mfu_str
                + " "
                + prec_label
                + " MFU | "
                + _ffmt(bias_corrected_ema, 0)
                + " tok/s"
            )
        var step_fields: List[Field] = [
            num("step", step + 1),
            num("steps", train_num_batches),
            num("loss", _ffmt(Float64(accumulated_loss), 6)),
            num("ms", _ffmt(time_elapsed_ms, 2)),
            num("tok_s", _ffmt(bias_corrected_ema, 0)),
            num("norm", _ffmt(Float64(grad_norm), 4), VERBOSE),
            num("lr", step_learning_rate, VERBOSE),
            num("muon_mu", step_muon_momentum, VERBOSE),
            num("zloss", zloss, VERBOSE),
            num("zgrad", zgrad, VERBOSE),
            num(
                "mfu_pct",
                "nan" if mfu < 0.0 else _ffmt(mfu * 100.0, 1),
                VERBOSE,
            ),
        ]
        if model.qk_track:
            step_fields.append(num("qk_max", qk_max, VERBOSE))
        run_log.emit(
            "step", NORMAL, step_fields, pretty=step_pretty, plain=step_plain
        )
        last_tok_s = bias_corrected_ema

    # Exact allocation accounting, phase 2 of 2 (no-op unless LLMM_MEM_REPORT is
    # set): steady state, with activations and the ZeRO collective scratches
    # sized by real steps. `driver_used_bytes` read here is effectively the
    # run's high-water mark — the DeviceContext caching allocator never returns
    # a committed chunk, so the driver figure only ever ratchets up.
    model.print_memory_report("steady")

    # The run's verdict line: what `quiet` keeps. Plain stays llm.c's output.
    var done_fields: List[Field] = [
        num("steps", train_num_batches),
        num("tok_s", _ffmt(last_tok_s, 0)),
    ]
    var done_pretty = (
        "  " + style.good("done") + "  " + String(train_num_batches) + " steps"
    )
    if last_val_loss >= 0.0:
        done_fields.append(num("val_loss", last_val_loss))
        done_pretty += style.dim(" · val loss ") + _ffmt(
            Float64(last_val_loss), 4
        )
    done_pretty += style.dim(" · ") + _ffmt(last_tok_s, 0) + style.dim(" tok/s")
    run_log.emit("done", QUIET, done_fields, pretty=done_pretty)

    train_loader.close()
    val_loader.close()


def _dispatch_world_size[
    target: StaticString
](
    args: TrainArgs,
    rank: Int,
    world_size: Int,
    cpu_coord: Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]],
) raises:
    # train() is monomorphized on WORLD_SIZE (a comptime parameter), so a runtime
    # world_size can only dispatch to an instantiation compiled into this binary:
    # the common sizes below, plus whatever this binary was built for
    # (-D WORLD_SIZE=..., exposed as WORLD_SIZE_DEF). Listing WORLD_SIZE_DEF as
    # one branch is what makes larger sizes (16/32/64/...) reachable, without
    # compiling an instantiation for every possible size.
    if world_size == 1:
        train[target, 1](args, rank, cpu_coord)
    elif world_size == 2:
        train[target, 2](args, rank, cpu_coord)
    elif world_size == 4:
        train[target, 4](args, rank, cpu_coord)
    elif world_size == 8:
        train[target, 8](args, rank, cpu_coord)
    elif world_size == WORLD_SIZE_DEF:
        train[target, WORLD_SIZE_DEF](args, rank, cpu_coord)
    else:
        raise Error(
            "Unsupported world_size: "
            + String(world_size)
            + ". Supported values: 1, 2, 4, 8, or the compile-time WORLD_SIZE: "
            + String(WORLD_SIZE_DEF)
        )


def _print_usage():
    print("Usage: ./train_gpt2 [options]")
    print("Options (mirroring Karpathy's train_gpt2.cu):")
    print("  -h, --help  print this help message and exit")
    print("  -i <string> train data filename pattern (glob ok)")
    print("  -j <string> val data filename pattern (glob ok)")
    print(
        "  -e <string> input .bin filename OR model descriptor (dX / gpt2:dX /"
        " gpt3:cX) to train from scratch"
    )
    print("  -o <string> output log/checkpoint dir (default = none)")
    print("  -n <int>    write a checkpoint every N steps (default 0)")
    print("  -y <int>    resume from latest checkpoint in -o? (0/1)")
    print("  -b <int>    (micro) batch size B (default = 4)")
    print("  -t <int>    sequence length T (default = 1024)")
    print(
        "  -d <int>    total desired batch size (default = B*T*num_processes)"
    )
    print("  -l <float>  learning rate (default = 3e-4)")
    print(
        "  -k <string> learning rate scheduler: cosine|linear|constant|wsd"
        " (default = cosine)"
    )
    print("  -u <int>    learning rate warmup iterations (default = 0)")
    print(
        "  -q <float>  final learning rate fraction (default = 1.0); with"
        " -k linear, below 1 decays and above 1 rises"
    )
    print("  -cooldown <float> wsd: decay-phase fraction (default = 0.2)")
    print("  -decay_shape <string> wsd: sqrt|linear (default = sqrt)")
    print("  -c <float>  weight decay (default = 0.0)")
    print(
        "  -gc <float> clip the gradient norm to this, 0 = off (default = 1.0,"
        " like train_gpt2.cu; llm.c's CPU train_gpt2.c does not clip)"
    )
    print("  -v <int>    val_loss_every (default = 20)")
    print("  -m <int>    val_max_steps (default = 20)")
    print("  -s <int>    sample_every (default = 20)")
    print("  -g <int>    genT, tokens of inference to generate (default = 64)")
    print("  -a <int>    overfit a single batch? 0/1 (default = 0)")
    print("  -x <int>    max_steps (-1 = one epoch, default)")
    print(
        "  -z <int>    zero_stage, ZeRO optimization stage 0/1/2/3 (default 0)"
    )
    print("  -opt <str>  optimizer: adamw|muon (default = adamw)")
    print("  -mu <float> Muon momentum (default = 0.95)")
    print(
        "  -l_adam <float> lr multiplier for the AdamW ranges (wte, wpe, LN,"
        " biases) under -opt muon (default = 1.0; refused with -opt adamw)"
    )
    print(
        "  -untie_at <float> untied build only: train with the head tied to"
        " wte for this fraction of -x, then untie (0 = untied from start,"
        " >= 1 = never; default 0)"
    )
    print(
        "  -l_head <float> lr multiplier for the untied LM head, needs a build"
        " with -D LLMM_UNTIED_HEAD=1 (default = same as -l_adam)"
    )
    print("  -b1 <float> AdamW beta1 (default = 0.9)")
    print("  -b2 <float> AdamW beta2 (default = 0.999)")
    print("  -eps <float> AdamW epsilon (default = 1e-8)")
    print(
        "  -mu_start <float> Muon momentum at step 0 of the ramp (default ="
        " -mu)"
    )
    print(
        "  -mu_warmup <int> steps to ramp momentum mu_start -> mu (default 0 ="
        " off)"
    )
    print("  -qk_clip <float> max attention logit, 0 = off (default = 0)")
    print(
        "  -attn_scale <float> fixed attention scale, 0 = 1/sqrt(head_dim)"
        " (default = 0; speedrun uses 0.12 with -D LLMM_QK_NORM=1)"
    )
    print("  -qk_log <0/1> log the max attention logit without clipping")
    print("  -pn <int>   num_processes / world_size (default = 1)")
    print("  -pr <int>   process_rank (default = 0)")


def _error_usage() raises:
    _print_usage()
    raise Error("invalid command-line usage")


def _parse_train_args(
    mut args: TrainArgs, mut rank: Int, mut world_size: Int
) raises -> Bool:
    # Seeds TrainArgs from env vars, then parses llm.c-style flags over them.
    # Returns False when -h/--help was handled and the caller should exit.
    var cli = argv()

    # Env variables seed the defaults; command-line flags override them below.
    var env_rank = getenv("RANK")
    if env_rank != "":
        rank = atol(env_rank)
    var env_world_size = getenv("WORLD_SIZE")
    if env_world_size != "":
        world_size = atol(env_world_size)
    var env_zero_stage = getenv("ZERO_STAGE")
    if env_zero_stage != "":
        args.zero_stage = atol(env_zero_stage)
    if getenv("LLMM_OUTPUT_DIR") != "":
        args.output_log_dir = getenv("LLMM_OUTPUT_DIR")
    if getenv("LLMM_SAVE_EVERY") != "":
        args.checkpoint_every = atol(getenv("LLMM_SAVE_EVERY"))
    if getenv("LLMM_OPTIMIZER") != "":
        args.optimizer = getenv("LLMM_OPTIMIZER")
    if getenv("LLMM_MUON_MOMENTUM") != "":
        args.muon_momentum = Float32(atof(getenv("LLMM_MUON_MOMENTUM")))
    if getenv("LLMM_LR_HEAD_MULT") != "":
        args.head_lr_mult = Float32(atof(getenv("LLMM_LR_HEAD_MULT")))
    if getenv("LLMM_UNTIE_AT") != "":
        args.untie_at = atof(getenv("LLMM_UNTIE_AT"))
    if getenv("LLMM_LR_ADAM_MULT") != "":
        args.adam_lr_mult = Float32(atof(getenv("LLMM_LR_ADAM_MULT")))
    if getenv("LLMM_MUON_MOMENTUM_START") != "":
        args.muon_momentum_start = Float32(
            atof(getenv("LLMM_MUON_MOMENTUM_START"))
        )
    if getenv("LLMM_MUON_MOMENTUM_WARMUP") != "":
        args.muon_momentum_warmup = atol(getenv("LLMM_MUON_MOMENTUM_WARMUP"))
    if getenv("LLMM_QK_CLIP") != "":
        args.qk_clip_tau = Float32(atof(getenv("LLMM_QK_CLIP")))
    if getenv("LLMM_ATTN_SCALE") != "":
        args.attn_scale = Float32(atof(getenv("LLMM_ATTN_SCALE")))

    # Parse the flags. Each is "-x" or "-xy" followed by a value, like llm.c.
    var i = 1
    while i < len(cli):
        var flag = String(cli[i])
        # Help takes no value, so handle it before the "must have a value" check.
        if flag == "-h" or flag == "--help":
            _print_usage()
            return False
        if (
            i + 1 >= len(cli)
            or not flag.startswith("-")
            or flag.byte_length() < 2
        ):
            _error_usage()
        var val = String(cli[i + 1])
        if flag == "-i":
            args.train_data_pattern = val
        elif flag == "-j":
            args.val_data_pattern = val
        elif flag == "-e":
            args.load_filename = val
        elif flag == "-o":
            args.output_log_dir = val
        elif flag == "-n":
            args.checkpoint_every = atol(val)
        elif flag == "-y":
            args.resume = atol(val)
        elif flag == "-b":
            args.batch_size = atol(val)
        elif flag == "-t":
            args.seq_len = atol(val)
        elif flag == "-d":
            args.total_batch_size = atol(val)
        elif flag == "-l":
            args.learning_rate = Float32(atof(val))
        elif flag == "-k":
            args.lr_scheduler_type = val
        elif flag == "-u":
            args.warmup_iterations = atol(val)
        elif flag == "-q":
            args.final_learning_rate_frac = Float32(atof(val))
        elif flag == "-cooldown":
            args.cooldown_frac = Float32(atof(val))
        elif flag == "-decay_shape":
            args.decay_shape = val
        elif flag == "-c":
            args.weight_decay = Float32(atof(val))
        elif flag == "-gc":
            args.grad_clip = Float32(atof(val))
        elif flag == "-v":
            args.val_loss_every = atol(val)
        elif flag == "-m":
            args.val_max_steps = atol(val)
        elif flag == "-s":
            args.sample_every = atol(val)
        elif flag == "-g":
            args.gen_tokens = atol(val)
        elif flag == "-a":
            args.overfit_single_batch = atol(val)
        elif flag == "-x":
            args.max_steps = atol(val)
        elif flag == "-z":
            args.zero_stage = atol(val)
        elif flag == "-opt":
            args.optimizer = val
        elif flag == "-mu":
            args.muon_momentum = Float32(atof(val))
        elif flag == "-b1":
            args.beta1 = Float32(atof(val))
        elif flag == "-b2":
            args.beta2 = Float32(atof(val))
        elif flag == "-eps":
            args.eps = Float32(atof(val))
        elif flag == "-l_adam":
            args.adam_lr_mult = Float32(atof(val))
        elif flag == "-untie_at":
            args.untie_at = atof(val)
        elif flag == "-l_head":
            args.head_lr_mult = Float32(atof(val))
        elif flag == "-mu_start":
            args.muon_momentum_start = Float32(atof(val))
        elif flag == "-mu_warmup":
            args.muon_momentum_warmup = atol(val)
        elif flag == "-qk_clip":
            args.qk_clip_tau = Float32(atof(val))
        elif flag == "-attn_scale":
            args.attn_scale = Float32(atof(val))
        elif flag == "-qk_log":
            args.qk_log = atol(val) != 0
        elif flag == "-pn":
            world_size = atol(val)
        elif flag == "-pr":
            rank = atol(val)
        else:
            print("Unknown flag: " + flag)
            _error_usage()
        i += 2
    if args.zero_stage < 0 or args.zero_stage > 3:
        print(
            "Invalid -z / ZERO_STAGE "
            + String(args.zero_stage)
            + ": expected 0, 1, 2 or 3"
        )
        _error_usage()
    # Sampling writes genT tokens and runs the forward at lengths 1..genT-1,
    # which must fit the activations allocated for -t.
    if args.sample_every > 0 and (
        args.gen_tokens < 1 or args.gen_tokens - 1 > args.seq_len
    ):
        print(
            "Invalid -g "
            + String(args.gen_tokens)
            + ": expected 1 <= genT <= -t + 1 (-t is "
            + String(args.seq_len)
            + "); use -s 0 to turn sampling off"
        )
        _error_usage()
    if args.optimizer != "adamw" and args.optimizer != "muon":
        print("Invalid -opt '" + args.optimizer + "': expected adamw or muon")
        _error_usage()
    if args.adam_lr_mult != Float32(1.0) and args.optimizer != "muon":
        print(
            "-l_adam / LLMM_LR_ADAM_MULT only applies with -opt muon (AdamW"
            " already uses -l for every parameter); refusing"
        )
        _error_usage()
    comptime if not UNTIED_HEAD:
        if args.head_lr_mult != Float32(-1.0) or args.untie_at != -1.0:
            print(
                "-l_head / -untie_at (LLMM_LR_HEAD_MULT / LLMM_UNTIE_AT) need"
                " the untied-head build (-D LLMM_UNTIED_HEAD=1); refusing"
            )
            _error_usage()
    if args.untie_at < 0.0 and args.untie_at != -1.0:
        print("Invalid -untie_at: expected a fraction in [0, 1]")
        _error_usage()
    if args.head_lr_mult < 0.0 and args.head_lr_mult != Float32(-1.0):
        print("Invalid -l_head: must be >= 0 (0 freezes the head)")
        _error_usage()
    if args.adam_lr_mult < 0.0:
        print("Invalid -l_adam: must be >= 0 (0 freezes the AdamW ranges)")
        _error_usage()
    return True


def _dispatch_cpu(args: TrainArgs, world_size: Int) raises:
    # CPU training is fp32 by policy (matching profile_gpt2.mojo): a bf16 (or
    # fp8/fp4, which also store bf16 — see USE_BF16 above) build must not
    # instantiate the "cpu" dispatch — the CPU low-precision GEMM packing path
    # crashes AArch64 instruction selection at compile time.
    comptime if USE_BF16:
        raise Error(
            "'"
            + String(PRECISION)
            + "' builds support only the GPU target (CPU stays fp32)."
            " Rebuild with -D LLMM_PRECISION=fp32 (or without -D LLMM_BF16=1)"
            " to train on CPU."
        )
    else:
        if plain_output():
            print("Training on CPU.")
        if world_size == 1:
            _dispatch_world_size["cpu"](
                args,
                0,
                world_size,
                Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]](),
            )
        else:
            var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
            cpu_coord_ptr[] = CpuCoordinator(world_size)
            var rank_failed = heap_alloc[Int](world_size)
            for r in range(world_size):
                rank_failed[unsafe_offset=r] = 0

            def _run_rank(rank: Int) {imm}:
                try:
                    _dispatch_world_size["cpu"](
                        args, rank, world_size, cpu_coord_ptr
                    )
                except e:
                    print("Rank", rank, "failed:", e)
                    rank_failed[unsafe_offset=rank] = 1
                    # Release the peers. Without this they rendezvous with a
                    # cohort permanently one short and spin forever: the run
                    # wedges with idle devices instead of exiting, and the
                    # failure above is the only trace, in a log nobody is
                    # tailing. See CpuBarrier's docstring.
                    cpu_coord_ptr[].abort()

            fp8_mutex_preseed()
            sync_parallelize(_run_rank, world_size)
            cpu_coord_ptr[].free()
            cpu_coord_ptr.unsafe_free()
            _raise_if_rank_failed(rank_failed, world_size)


def _try_gpu(args: TrainArgs, rank: Int, world_size: Int) raises -> Bool:
    """Dispatch GPU training when this build and host support it; else False."""
    # The "gpu" target is comptime-guarded: stdlib GPU-arch lookup fails the
    # build on hosts with no accelerator (e.g. CPU-only Linux).
    comptime if has_accelerator():
        # Metal disabled at compile time (-D LLMM_DISABLE_METAL=1).
        comptime if has_apple_gpu_accelerator() and not HAS_METAL:
            return False

        if has_apple_gpu_accelerator():
            var note = String(
                "Metal (Apple GPU) training is experimental. Set"
                " LLMM_USE_CPU=1 or build with -D LLMM_DISABLE_METAL=1 to"
                " fall back to CPU."
            )
            var note_log = Log()
            var note_fields: List[Field] = [text("text", note)]
            note_log.emit(
                "note",
                NORMAL,
                note_fields,
                pretty=note_log.style.dim("Note: " + note),
                plain="Note: " + note,
            )
            if world_size > 1:
                raise Error(
                    "multi-rank training (world_size="
                    + String(world_size)
                    + ") is not supported on Apple GPU (collectives require"
                    " NVIDIA). Re-run with WORLD_SIZE=1, set LLMM_USE_CPU=1,"
                    " or use an NVIDIA backend."
                )

        if plain_output():
            print("GPU detected — training on GPU.")
        if world_size == 1:
            _dispatch_world_size["gpu"](
                args,
                rank,
                world_size,
                Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]](),
            )
        else:
            # True N-device data parallelism: one host thread per rank, each
            # with its own DeviceContext(device_id=rank) (created inside
            # train()), coordinated through the same barrier/pointer-exchange
            # struct the CPU multi-rank path uses. The `rank` CLI/env value is
            # ignored here — all ranks live in this process.
            var coord_ptr = heap_alloc[CpuCoordinator](1)
            coord_ptr[] = CpuCoordinator(world_size)
            var rank_failed = heap_alloc[Int](world_size)
            for i in range(world_size):
                rank_failed[unsafe_offset=i] = 0

            def _run_rank(r: Int) {imm}:
                try:
                    _dispatch_world_size["gpu"](args, r, world_size, coord_ptr)
                except e:
                    print("Rank", r, "failed:", e)
                    rank_failed[unsafe_offset=r] = 1
                    # See the CPU path above: a rank that leaves without
                    # aborting hangs every peer on the next barrier.
                    coord_ptr[].abort()

            fp8_mutex_preseed()
            sync_parallelize(_run_rank, world_size)
            coord_ptr[].free()
            coord_ptr.unsafe_free()
            _raise_if_rank_failed(rank_failed, world_size)
        return True
    else:
        return False


def _raise_if_rank_failed(
    failed: Pointer[Int, MutUntrackedOrigin], world_size: Int
) raises:
    """After a threaded multi-rank run: frees `failed` and raises if any rank
    caught an error, so the process exits nonzero. The per-rank handlers only
    print and abort the coordinator; without this a W>1 run whose ranks all
    failed still exited 0, which made exit-code gates pass on a dead run."""
    var n = 0
    for r in range(world_size):
        n += failed[unsafe_offset=r]
    failed.unsafe_free()
    if n > 0:
        raise Error(String(n) + " of " + String(world_size) + " ranks failed")


def main() raises:
    var args = default_train_args()
    var rank = 0
    var world_size = 1
    if not _parse_train_args(args, rank, world_size):
        return

    # Resolve data glob patterns to concrete file lists ONCE, here on the main
    # thread, before any rank threads spawn. Globbing goes through CPython, and
    # doing that concurrently from the bare per-rank threads that multi-rank
    # training spawns crashes libpython (racing interpreter init). Each rank's
    # DataLoader then consumes the pre-resolved list with no Python interop.
    args.train_files = resolve_data_files(args.train_data_pattern)
    args.val_files = resolve_data_files(args.val_data_pattern)

    # Checkpointing setup, likewise hoisted to the main thread: create the
    # output dir once (in multi-rank mode even rank 0 runs on a worker
    # thread), and resolve the -y 1 resume step once so every rank resumes
    # from the same checkpoint.
    if args.checkpoint_every > 0 and args.output_log_dir != "":
        makedirs(args.output_log_dir, exist_ok=True)
    if args.resume == 1 and args.output_log_dir != "":
        args.resume_from_step = _find_max_step(args.output_log_dir)

    # The compact layout names the device in its header; the rank line only
    # carries information once there is more than one rank.
    if plain_output() or world_size > 1:
        print(
            "Rank:",
            rank,
            "World size:",
            world_size,
            "ZeRO stage:",
            args.zero_stage,
        )

    if getenv("LLMM_USE_CPU") != "" or not _try_gpu(args, rank, world_size):
        _dispatch_cpu(args, world_size)
