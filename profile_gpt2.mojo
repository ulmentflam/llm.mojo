from std.os import getenv
from std.sys import argv, exit, has_accelerator
from max.gpu.host.info import is_cpu
from max.gpu.host import DeviceContext
from std.sys.info import CompilationTarget
from llmm.vendor import CPU_CTX_TARGET, GPU_CTX_TARGET
from std.time import global_perf_counter_ns


from llmm.memory import MutMemPtr, heap_alloc
from llmm.profiler import (
    TraceProfiler,
    thread_trace_path,
    thread_trace_begin,
    thread_trace_end,
    thread_trace_span,
    current_thread_id,
)

from train_gpt2 import GPT2, GPT2_DTYPE

# Convenience harness for profiling the CUDA/CPU kernels in the train_gpt2
# training step. This is the llm.mojo analogue of llm.c's profile_gpt2.cu: it
# builds the GPT-2 model, runs a single forward / backward / update iteration on
# synthetic data, and synchronizes — a tight, deterministic target for an
# external profiler.
#
# Build (see the Makefile `build-profile` target):
#
#     make build-profile
#
# Profile the GPU kernels with NVIDIA Nsight Compute (per-kernel metrics):
#
#     make profile-ncu          # ncu --set full + profile_gpt2.py table
#
# Profile the timeline with NVIDIA Nsight Systems:
#
#     make profile-nsys         # nsys timeline -> build/profile_gpt2.nsys-rep
#
# Emit a Perfetto trace of the high-level phases (forward/backward/update),
# loadable directly at https://ui.perfetto.dev:
#
#     make profile-trace        # writes build/profile_gpt2.perfetto-trace.json
#
# Tunables (env, all optional):
#   LLMM_PROFILE_LAYERS=N   transformer layers to run (default 1, like llm.c —
#                           one layer is representative and keeps the profile
#                           small; set to 12 for the full model)
#   LLMM_PROFILE_B=N        batch size (default 4)
#   LLMM_PROFILE_T=N        sequence length (default 1024)
#   LLMM_PROFILE_STEPS=N    iterations to run (default 1)
#   LLMM_PROFILE_TRACE=path Perfetto trace output (empty = no trace)


# Read an integer environment variable, falling back to `default` when unset.
def _env_int(name: String, default: Int) raises -> Int:
    var v = getenv(name)
    if v == "":
        return default
    return atol(v)


def run_profile[
    target: StaticString,
    CT: CompilationTarget,
](
    B: Int, T: Int, num_layers: Int, num_steps: Int, trace_path: String
) raises -> None:
    var ctx: DeviceContext[CT]
    comptime if is_cpu[target]():
        ctx = DeviceContext[CT](api="cpu")
    else:
        ctx = DeviceContext[CT]()

    # Build the GPT-2 124M model from the checkpoint matching the build dtype:
    # the bf16 build (-D LLMM_BF16) loads the bf16 weights, fp32 the fp32 ones.
    comptime use_bf16 = GPT2_DTYPE == DType.bfloat16
    comptime checkpoint = "gpt2_124M_bf16.bin" if use_bf16 else "gpt2_124M.bin"
    var model = GPT2[target, CT, 1](
        checkpoint,
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    # Trim the layer count for a fast, representative profile (mirrors llm.c's
    # `model.config.num_layers = 1`). Parameters for all layers stay resident —
    # only the forward/backward layer loop is shortened — so the optimizer step
    # still profiles over the full parameter set.
    if 0 < num_layers and num_layers < model.config.num_layer:
        model.config.num_layer = num_layers

    print("[profile] target:", target)
    print("[profile] batch size:", B)
    print("[profile] sequence length:", T)
    print("[profile] layers:", model.config.num_layer)
    print("[profile] steps:", num_steps)

    # Synthetic inputs/targets, exactly like profile_gpt2.cu: token i = i % V.
    var vocab_size = model.config.vocab_size
    var x = heap_alloc[Scalar[DType.int32]](B * T)
    var y = heap_alloc[Scalar[DType.int32]](B * T)
    for i in range(B * T):
        x[unsafe_offset=i] = Int32(i % vocab_size)
        y[unsafe_offset=i] = Int32(i % vocab_size)
    var x_ptr = rebind[MutMemPtr[DType.int32]](x)
    var y_ptr = rebind[MutMemPtr[DType.int32]](y)

    # High-level phase trace (single lane), written by our in-memory tracer to
    # LLMM_PROFILE_TRACE. Independent of the per-thread trace below.
    var prof = TraceProfiler(trace_path)
    prof.process_name(0, String("llm.mojo profile"))
    prof.thread_name(0, 0, String(target) + " step")

    # Per-thread trace (LLMM_THREAD_TRACE): the harness brackets the file and
    # writes the forward/backward/update phases on the main thread; the kernels'
    # traced_parallelize workers append their own spans on their OS-thread lanes.
    var tpath = thread_trace_path()
    thread_trace_begin(tpath)
    var main_tid = current_thread_id()

    for step in range(num_steps):
        var t0 = global_perf_counter_ns()
        model.forward(x_ptr, y_ptr, B, T)
        ctx.synchronize()
        var t1 = global_perf_counter_ns()

        model.backward()
        ctx.synchronize()
        var t2 = global_perf_counter_ns()

        # Gradient-norm reduction + clip scale, exactly as the real training
        # loop does (train_gpt2.mojo's main(), ~:3130-3143) and as llm.c's own
        # profile_gpt2.cu does (gpt2_calculate_grad_norm between backward and
        # update) — folded into the "update" timing bucket below so the
        # forward/backward numbers stay directly comparable to before.
        var grad_norm = model.calculate_grad_norm()
        var grad_clip = Float32(1.0)
        var grad_scale = (
            grad_clip / grad_norm if grad_norm > grad_clip else Float32(1.0)
        )

        model.update(
            UInt32(step + 1),
            Scalar[DType.float32](1e-4),
            grad_scale=grad_scale,
        )
        ctx.synchronize()
        var t3 = global_perf_counter_ns()

        thread_trace_span(tpath, String("forward"), t0, t1, main_tid)
        thread_trace_span(tpath, String("backward"), t1, t2, main_tid)
        thread_trace_span(tpath, String("update"), t2, t3, main_tid)

        var args = (
            '{"step":'
            + String(step)
            + ',"loss":'
            + String(model.mean_loss)
            + "}"
        )
        prof.complete("forward", "fwd", t0, t1, 0, 0, args)
        prof.complete("backward", "bwd", t1, t2, 0, 0, args)
        prof.complete("update", "opt", t2, t3, 0, 0, args)
        prof.complete("step", "step", t0, t3, 0, 0, args)

        print(
            "step "
            + String(step)
            + ": loss "
            + String(model.mean_loss)
            + " | forward: "
            + String(Float64(t1 - t0) / 1e9)
            + "s | backward: "
            + String(Float64(t2 - t1) / 1e9)
            + "s | update: "
            + String(Float64(t3 - t2) / 1e9)
            + "s"
        )

    thread_trace_end(tpath)
    prof.close()
    x.unsafe_free()
    y.unsafe_free()


def main() raises -> None:
    var args = argv()
    var target = String("gpu")
    if len(args) > 1:
        target = args[1]

    var B = _env_int("LLMM_PROFILE_B", 4)
    var T = _env_int("LLMM_PROFILE_T", 1024)
    var layers = _env_int("LLMM_PROFILE_LAYERS", 1)
    var steps = _env_int("LLMM_PROFILE_STEPS", 1)
    var trace_path = getenv("LLMM_PROFILE_TRACE")

    # bf16 is GPU-only (CPU stays fp32): the CPU backend can't lower masked
    # bf16 vector loads, and per project policy CPU training is fp32. So a bf16
    # build only ever instantiates the GPU path.
    # The "gpu" instantiations are comptime-guarded: the stdlib's GPU-arch
    # lookup fails the whole build on hosts with no accelerator.
    comptime if GPT2_DTYPE == DType.bfloat16:
        if target != "gpu":
            print("bf16 build supports only the GPU target (CPU stays fp32).")
            exit(1)
        comptime if has_accelerator():
            run_profile["gpu", GPU_CTX_TARGET](B, T, layers, steps, trace_path)
        else:
            print(
                "No accelerator detected on this host; GPU profiling"
                " unavailable."
            )
            exit(1)
    else:
        if target == "gpu":
            comptime if has_accelerator():
                run_profile["gpu", GPU_CTX_TARGET](
                    B, T, layers, steps, trace_path
                )
            else:
                print(
                    "No accelerator detected on this host; GPU profiling"
                    " unavailable."
                )
                exit(1)
        elif target == "cpu":
            run_profile["cpu", CPU_CTX_TARGET](B, T, layers, steps, trace_path)
        else:
            print("Unknown target:", target, "(expected 'cpu' or 'gpu')")
            exit(1)
