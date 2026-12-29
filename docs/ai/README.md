# docs/ai index

Reports from the AI-assisted work on this repo, one line each, grouped by topic.
Plans and per-round logs are kept as written; where a later document carries the
outcome, the older one says so in its first lines.

## Running logs

- [ai_assisted_optimizations_and_benchmarks.md](ai_assisted_optimizations_and_benchmarks.md): benchmark and kernel-profile log against llm.c and PyTorch, GB10 (the main performance record)
- [low_precision_gotchas.md](low_precision_gotchas.md): TF32, FP8 and NVFP4 campaigns: gotchas and changes
- [metal_port_gotchas_and_optimizations.md](metal_port_gotchas_and_optimizations.md): Apple Silicon (Metal) port: gotchas and optimizations

## Toolchain migrations

- [mojo_1_0_migration.md](mojo_1_0_migration.md): 1.0.0b3 nightly to Mojo 1.0.0 stable
- [tiletensor_migration.md](tiletensor_migration.md): Mojo 1.2.0 / MAX 26.7 and `LayoutTensor` to `TileTensor`
- [mojo_1_3_migration_plan.md](mojo_1_3_migration_plan.md): plan for Mojo 1.3.0 / MAX 26.8 and structured kernels (outcome: next entry)
- [mojo_1_3_migration.md](mojo_1_3_migration.md): Mojo 1.3.0 / MAX 26.8: what broke, what was adopted, what was verified
- [cleanup_pass_2026-12-26.md](cleanup_pass_2026-12-26.md): repo-wide cleanup after the Mojo 1.3 move: what was removed, fixed and left for the owner

## Structured kernels (`llmm/hal/`)

- [structured_kernels_hal_design.md](structured_kernels_hal_design.md): design: kernel inventory, hal interfaces, work split
- [structured_kernels_hal.md](structured_kernels_hal.md): the hal layer as built, per-backend status, Mac results
- [structured_kernels_flash_attention.md](structured_kernels_flash_attention.md): flash attention forward and backward on hal; GB10 default
- [structured_kernels_attention_gemm.md](structured_kernels_attention_gemm.md): attention batched GEMMs on `hal.gemm` vs cuBLAS; routing decision
- [structured_kernels_rowwise.md](structured_kernels_rowwise.md): layernorm, softmax, classifier, norm and optimizer kernels on hal reducers
- [structured_kernels_lowp.md](structured_kernels_lowp.md): fp8/fp4 transpose kernels on `hal.TransposeTile`
- [structured_kernels_cleanup.md](structured_kernels_cleanup.md): dead code, deprecation sweep, GPU trace hook, ctx/target guard

## Performance analysis

- [fp32_gap_analysis_static_2026-07-10.md](fp32_gap_analysis_static_2026-07-10.md): static analysis of the fp32 gap to llm.c (since closed)
- [fp32_parity_profile_2026-07-10.md](fp32_parity_profile_2026-07-10.md): ncu profile of the same gap
- [perf_hunt_profiles_2026-07-10.md](perf_hunt_profiles_2026-07-10.md): per-kernel comparison tables after TF32
- [perf_hunt_analysis_2026-07-10.md](perf_hunt_analysis_2026-07-10.md): ranked optimization plan from those profiles
- [gb10_roofline_analysis.md](gb10_roofline_analysis.md): which GPT-2 GEMMs can be compute-bound on a GB10, per precision
- [lowp_scaling_sweep_2026-07-10.md](lowp_scaling_sweep_2026-07-10.md): where FP8 / NVFP4 beat bf16 (width, not batch)
- [metal_beat_mlx_campaign_2026-07-11.md](metal_beat_mlx_campaign_2026-07-11.md): Metal attention work against MLX on an M4 Air at T=64
- [speedrun_techniques_research.md](speedrun_techniques_research.md): modded-nanogpt techniques triaged for FP8 / NVFP4 speed

## Low-precision training (FP8 / NVFP4)

- [fp8_training_design.md](fp8_training_design.md): FP8 mixed-precision training design
- [fp4_modular_support_research.md](fp4_modular_support_research.md): FP4 support in Mojo/MAX on a GB10 (research)
- [fp4_training_recipes_research.md](fp4_training_recipes_research.md): stable FP4 training recipes (research)
- [fp4_readiness_summary.md](fp4_readiness_summary.md): go/no-go summary of the two research notes
- [pytorch_precision_support.md](pytorch_precision_support.md): `--precision` in the PyTorch reference trainer
- [dry_consolidation_audit_2026-07-10.md](dry_consolidation_audit_2026-07-10.md): duplicate-code audit of the low-precision campaign
- [readability_pass_spec_2026-07-11.md](readability_pass_spec_2026-07-11.md): comment and naming fix spec for the fp8/fp4 code
- [v1_precision_table_retraction.md](v1_precision_table_retraction.md): retraction of the first six-arm precision comparison (replacement data: `v2_arm_results/`)

## Multi-GPU (ZeRO)

- [zero_world8_verification_2026-07-14.md](zero_world8_verification_2026-07-14.md): ZeRO stages 0-3 verified and repaired at world size 8
- [zero_multigpu_rewrite_2026-07-14.md](zero_multigpu_rewrite_2026-07-14.md): true 8-device data parallelism
- [zero_stage23_memory_optimizations_2026-07-14.md](zero_stage23_memory_optimizations_2026-07-14.md): stage-2/3 memory pass
- [zero_grad_bucketing_design_2026-07-14.md](zero_grad_bucketing_design_2026-07-14.md): bucketed backward gradient reduction
- [zero_stage3_param_streaming_2026-07-14.md](zero_stage3_param_streaming_2026-07-14.md): ZeRO-3 per-layer parameter streaming
- [hyperparam_tuning_8gpu_2026-07-14.md](hyperparam_tuning_8gpu_2026-07-14.md): flag recipe for the 8-GPU FineWeb run

### Tied-`wte` de-residency campaign

- [zero_wte_deresidency_campaign_2026-07-27.md](zero_wte_deresidency_campaign_2026-07-27.md): overview; start here
- [zero_lm_head_vocab_tiling_2026-07-27.md](zero_lm_head_vocab_tiling_2026-07-27.md): vocab-tiled LM head
- [zero_chunked_cross_entropy_2026-07-27.md](zero_chunked_cross_entropy_2026-07-27.md): chunked cross-entropy (no full logits tensor)
- [zero_row_sparse_wte_2026-07-27.md](zero_row_sparse_wte_2026-07-27.md): row-sparse `wte` gradients
- [zero_memory_accounting_2026-07-27.md](zero_memory_accounting_2026-07-27.md): exact memory accounting (why `nvidia-smi` cannot see 150 MiB)
- [vocab_parallel_lm_head_feasibility_2026-07-27.md](vocab_parallel_lm_head_feasibility_2026-07-27.md): vocab-parallel LM head, evaluated and rejected
- [wte_campaign_figures_2026-07-27.md](wte_campaign_figures_2026-07-27.md): the campaign's figures and what they do not show

## Optimizer and architecture (Muon, modded-nanogpt adoption)

- [muon_muonclip_implementation_plan.md](muon_muonclip_implementation_plan.md): Muon + QK-clip plan (landed; status in its header)
- [muon_muonclip_implementation_2026-10-29.md](muon_muonclip_implementation_2026-10-29.md): implementation report, phases 1-3
- [zero_sharded_muon_design_2026-10-30.md](zero_sharded_muon_design_2026-10-30.md): sharded Muon under ZeRO-1/2/3: design, slices, verification
- [muon_vs_adamw_124m_2026-10-29.md](muon_vs_adamw_124m_2026-10-29.md): Muon vs AdamW convergence at 124M
- [muon_hparam_sweep_124m_2026-10-30.md](muon_hparam_sweep_124m_2026-10-30.md): Muon hyperparameter sweep (300-step ranking)
- [modded_nanogpt_adoption_plan_2026-10-30.md](modded_nanogpt_adoption_plan_2026-10-30.md): work items W1-W9 (outcome: next entry)
- [modded_nanogpt_adoption_results_2026-10-30.md](modded_nanogpt_adoption_results_2026-10-30.md): campaign results, recommended recipe, three-seed and headline runs
- [w5_w6_zero_init_proj_and_relu2_2026-10-30.md](w5_w6_zero_init_proj_and_relu2_2026-10-30.md): zero-init projections and ReLU²
- [qk_norm_attn_scale_2026-10-30.md](qk_norm_attn_scale_2026-10-30.md): QK-norm and fixed attention scale
- [rotary_embeddings_w8_2026-10-30.md](rotary_embeddings_w8_2026-10-30.md): rotary position embeddings
- [untied_lm_head_design_2026-10-30.md](untied_lm_head_design_2026-10-30.md): untied LM head: design, slices and per-slice verification
- [fused_qk_rotary_norm_w10_2026-10-31.md](fused_qk_rotary_norm_w10_2026-10-31.md): fused rotary + QK-norm row kernels
- [arch_flags_and_safetensors_export_2026-11-02.md](arch_flags_and_safetensors_export_2026-11-02.md): architecture flag bits in checkpoints and the safetensors export

## Training runs

- [gpt2_124m_fineweb_training_run.md](gpt2_124m_fineweb_training_run.md): first from-scratch GPT-2 124M run on FineWeb-10B (single GB10)

## Bug write-ups

- [attention_stale_upper_triangle_generation_bug.md](attention_stale_upper_triangle_generation_bug.md): word-salad samples from stale causal-attention planes
- [bf16_backward_nan_upper_triangle_bug.md](bf16_backward_nan_upper_triangle_bug.md): bf16 backward NaN on sm_120
- [bf16_generation_misaligned_address_bug.md](bf16_generation_misaligned_address_bug.md): `CUDA_ERROR_MISALIGNED_ADDRESS` in bf16 generation
- [fp8_grad_gate_batch_dependence.md](fp8_grad_gate_batch_dependence.md): why `make verify-fp8-grads` went red with no code change (its batch was swapped), and the two-comparison gate with a fault-injection self-test that replaced it
- [bf16_gradient_norm_deficit.md](bf16_gradient_norm_deficit.md): why bf16 gradients of the pretrained checkpoint are about 3% short of fp32 (rounded `wte` against a shared hidden-state component, not a kernel bias), with the PyTorch comparison and per-tensor attribution
- [cpu_avx512_vmovaps_alignment_crash.md](cpu_avx512_vmovaps_alignment_crash.md): CPU custom-op SIGSEGV on AVX-512
- [dbias_scratch_overrun_silent_zero_bug.md](dbias_scratch_overrun_silent_zero_bug.md): bias gradients silently never written
- [dloss_seed_race_cpu_backward_bug.md](dloss_seed_race_cpu_backward_bug.md): dL/dloss seed race on the CPU backward
- [max_cpu_custom_op_crash_2026-07-24.md](max_cpu_custom_op_crash_2026-07-24.md): MAX CPU custom-op SIGSEGV under a concurrent trainer
- [metal_headout_unaligned_seqlen_bug.md](metal_headout_unaligned_seqlen_bug.md): Metal `headout4` garbage at unaligned `seq_len`
- [multirank_dataloader_glob_python_crash.md](multirank_dataloader_glob_python_crash.md): Python interop crashes on rank threads
- [sampler_softmax_underflow_eot_bug.md](sampler_softmax_underflow_eot_bug.md): `<|endoftext|>` runs from expf underflow in the sampler
- [test_zero_hang.md](test_zero_hang.md): intermittent `tests/test_zero.mojo` hang
- [verify_cpu_wrong_values_flake.md](verify_cpu_wrong_values_flake.md): intermittent `make verify-cpu` wrong values
- [wte_backward_cpu_channel_span_bug.md](wte_backward_cpu_channel_span_bug.md): `wte_backward_cpu` channel span taken from GPU warp geometry

### fp8 multi-rank NaN

- [fp8_multirank_nan_investigation.md](fp8_multirank_nan_investigation.md): consolidated record and conclusion; read this one
- Per-round reports, superseded by the above: [race analysis](fp8_multirank_race_2026-07-22.md), [fleet synthesis](fp8_nan_hunt_fleet_2026-07-22.md), [round 2](fp8_nan_hunt_round2_2026-07-22.md), [round 3](fp8_nan_hunt_round3_2026-07-22.md), [round 4](fp8_nan_solution_round4_2026-07-23.md)

## Test infrastructure

- [test_suite_repair_2026-07-11.md](test_suite_repair_2026-07-11.md): four independent test-suite failures and their fixes
- [pre_merge_smoke_subset.md](pre_merge_smoke_subset.md): `make smoke`: what it covers and what it does not

## Project

- [license_and_attribution_cleanup.md](license_and_attribution_cleanup.md): the MITNC-1.0 license change and the attribution rewrite of main's history
- [huggingface_model_license_rollout_2026-12-29.md](huggingface_model_license_rollout_2026-12-29.md): hosted model license files and card metadata, upstream terms, and unchanged weight hashes

## Data

- `data/`: logs and JSON behind the Muon and adoption figures
- `v2_arm_results/`: per-arm records behind the README precision table

## AI use statement

Written with AI assistance (AI coding tools; latest index update: Codex, GPT-6), directed by Evan Owen.
