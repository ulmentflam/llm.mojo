# ===----------------------------------------------------------------------=== #
# dump_grads_gpt2.mojo — per-tensor gradient dump tool for cross-precision
# comparison (a per-tensor comparison catches regressions a flat atol over
# the whole gradient vector would hide).
#
# Loads the SAME fixed reference batch `test_gpt2.mojo` uses
# (gpt2_124M_debug_state.bin's B=4,T=64 x/y), runs exactly one forward+
# backward step, then dumps every one of the 16 named gradient tensors (17 with
# -D LLMM_UNTIED_HEAD=1: the extra `lm_head` file is the full [V_p, C] padded
# head gradient, and the untied checkpoint/debug state are loaded) to
# `<out_dir>/`, split per transformer layer for the 12 per-layer tensor
# classes (ln_1_gamma/beta, qkv_weight/bias, attn_proj_weight/bias,
# ln_2_gamma/beta, fc_weight/bias, proj_weight/bias -- L files each) and as a
# single file for the 4 global tensors (wte, wpe, ln_f_gamma, ln_f_beta) --
# L=12 for the 124M config, so 12*12 + 4 = 148 files. Always dumps as raw
# fp32 (bf16 host-cast to fp32) so the comparison script needs no per-build
# dtype awareness.
#
# Build this SAME file into both train configurations (`-D LLMM_PRECISION=fp8`
# and `-D LLMM_BF16=1`) and run each against a different `<out_dir>` -- the
# fp8 build's forward pass is also fp8 (the four per-block linears), so this
# compares the full fp8-fwd+fp8-bwd training step against the bf16
# reference, not an isolated backward-only delta. Compare the two
# directories with `tests/compare_grad_dumps.py`.
#
# The gate (`make verify-fp8-grads`) makes two comparisons, because one
# cannot do both jobs (docs/ai/fp8_grad_gate_batch_dependence.md):
#   backward   fp8 vs the same build with -D LLMM_FP8_FWD_ONLY=1. Both arms
#              run the identical fp8 forward, so every difference is the
#              backward GEMMs' quantization: tight and nearly batch-independent.
#   reference  fp8 vs bf16. The fp8 forward computes a slightly different
#              function, so small cancellation-heavy tensors (LayerNorm
#              gamma) differ by a batch-dependent amount; only robust
#              statistics are gated.
#
# Usage: dump_grads_gpt2 <out_dir> [T] [B] [tokens.bin]
# Env:   LLMM_DUMP_FAULT=site:role:layer:factor[:mismatch]  (fp8 builds) corrupt
#        one operand scale; see inject_scale_fault.
# ===----------------------------------------------------------------------=== #

from std.sys import argv
from std.os import getenv, makedirs
from std.os.path import exists

from max.gpu.host import DeviceBuffer, DeviceContext
from llmm.vendor import GPU_CTX_TARGET

from llmm.memory import MutMemPtr, heap_alloc
from llmm.io import write_buffer, read_and_copy
from llmm.lowp import FP8_SPEC, FP8_STATIC_SCALES
from llmm.amax import AmaxState

from train_gpt2 import (
    GPT2,
    Fp8State,
    Parameters,
    GPT2_DTYPE,
    PRECISION,
    UNTIED_HEAD,
)


def dump_tensor[
    dtype: DType
](
    ctx: DeviceContext, ptr: MutMemPtr[dtype], n: Int, path: String
) raises -> None:
    var host_buf = ctx.enqueue_create_host_buffer[dtype](n)
    ctx.enqueue_copy(
        dst_ptr=rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
            host_buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        src_ptr=rebind[Pointer[Scalar[dtype], ImmAnyOrigin]](
            ptr.as_unsafe_any_origin()
        ),
        size=n,
    )
    ctx.synchronize()

    var f32 = heap_alloc[Scalar[DType.float32]](n)
    for i in range(n):
        f32[unsafe_offset=i] = host_buf[i].cast[DType.float32]()

    var file = open(path, "w")
    write_buffer[DType.float32](
        file, rebind[MutMemPtr[DType.float32]](f32.as_unsafe_any_origin()), n
    )
    file^.close()
    f32.unsafe_free()
    _ = host_buf^


def dump_global[
    dtype: DType
](
    ctx: DeviceContext,
    ptr: MutMemPtr[dtype],
    n: Int,
    out_dir: String,
    name: String,
) raises -> None:
    dump_tensor(ctx, ptr, n, out_dir + "/" + name + ".bin")


def _zero_pad2(n: Int) -> String:
    if n < 10:
        return "0" + String(n)
    return String(n)


def dump_per_layer[
    dtype: DType
](
    ctx: DeviceContext,
    ptr: MutMemPtr[dtype],
    num_layer: Int,
    per_layer_n: Int,
    out_dir: String,
    name: String,
) raises -> None:
    for layer in range(num_layer):
        var layer_ptr = ptr.unsafe_offset(layer * per_layer_n)
        var path = out_dir + "/" + name + "_layer" + _zero_pad2(layer) + ".bin"
        dump_tensor(ctx, layer_ptr, per_layer_n, path)


def _read_scalar(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32]
) raises -> Float32:
    var host = ctx.enqueue_create_host_buffer[DType.float32](1)
    buf.enqueue_copy_to(host)
    ctx.synchronize()
    return host.unsafe_ptr()[unsafe_offset=0]


def _write_scalar(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32], val: Float32
) raises -> None:
    var host = ctx.enqueue_create_host_buffer[DType.float32](1)
    host.unsafe_ptr()[unsafe_offset=0] = val
    buf.enqueue_copy_from(host)
    ctx.synchronize()


def _fault_one(
    ctx: DeviceContext,
    state: AmaxState[FP8_SPEC],
    factor: Float32,
    mismatch: Bool,
) raises -> None:
    var old = _read_scalar(ctx, state.scale)
    var new = old * factor
    _write_scalar(ctx, state.scale, new)
    if not mismatch:
        _write_scalar(ctx, state.scale_inv, Float32(1.0) / new)
    print(
        "fault: scale "
        + String(old)
        + " -> "
        + String(new)
        + (" (scale_inv left stale)" if mismatch else "")
    )


def inject_scale_fault(
    ctx: DeviceContext, fp8_state: Fp8State, spec: String
) raises -> None:
    """Deliberately corrupt ONE fp8 operand scale, so the gradient gate can be
    shown to fail on a broken build (`make verify-fp8-grads-selftest`). A gate
    that has never been seen to fail proves nothing by passing.

    `spec` is `site:role:layer:factor[:mismatch]`, e.g. `fc:weight:3:16`:
      site    qkv | attn_proj | fc | proj
      role    input | weight | doutput
      layer   0-based transformer block
      factor  multiplies that operand's quantization scale. >1 saturates
              (everything above amax/factor clips to the format maximum) --
              what a stale delayed scale does when the tensor has grown.
              <1 is nearly harmless down to about 1/16: fp8 is floating
              point, so shifting a tensor down a few binades only costs
              precision once its small values reach the subnormals.
      mismatch  leave scale_inv at the old value, so the GEMM output is
              dequantized by the wrong factor (magnitude off by `factor`).
    """
    var parts = spec.split(":")
    if len(parts) < 4:
        raise Error(
            "LLMM_DUMP_FAULT wants site:role:layer:factor[:mismatch], got '"
            + spec
            + "'"
        )
    var site = String(parts[0])
    var role = String(parts[1])
    var layer = Int(atol(String(parts[2])))
    var factor = Float32(atof(String(parts[3])))
    var mismatch = len(parts) >= 5 and String(parts[4]) == "mismatch"
    var key = site + ":" + role
    if layer < 0 or layer >= len(fp8_state.qkv_input):
        raise Error("LLMM_DUMP_FAULT: layer out of range in '" + spec + "'")
    print("fault: " + spec)
    if key == "qkv:input":
        _fault_one(ctx, fp8_state.qkv_input[layer], factor, mismatch)
    elif key == "qkv:weight":
        _fault_one(ctx, fp8_state.qkv_weight[layer], factor, mismatch)
    elif key == "qkv:doutput":
        _fault_one(ctx, fp8_state.qkv_doutput[layer], factor, mismatch)
    elif key == "attn_proj:input":
        _fault_one(ctx, fp8_state.attn_proj_input[layer], factor, mismatch)
    elif key == "attn_proj:weight":
        _fault_one(ctx, fp8_state.attn_proj_weight[layer], factor, mismatch)
    elif key == "attn_proj:doutput":
        _fault_one(ctx, fp8_state.attn_proj_doutput[layer], factor, mismatch)
    elif key == "fc:input":
        _fault_one(ctx, fp8_state.fc_input[layer], factor, mismatch)
    elif key == "fc:weight":
        _fault_one(ctx, fp8_state.fc_weight[layer], factor, mismatch)
    elif key == "fc:doutput":
        _fault_one(ctx, fp8_state.fc_doutput[layer], factor, mismatch)
    elif key == "proj:input":
        _fault_one(ctx, fp8_state.proj_input[layer], factor, mismatch)
    elif key == "proj:weight":
        _fault_one(ctx, fp8_state.proj_weight[layer], factor, mismatch)
    elif key == "proj:doutput":
        _fault_one(ctx, fp8_state.proj_doutput[layer], factor, mismatch)
    else:
        raise Error("LLMM_DUMP_FAULT: unknown site:role in '" + spec + "'")


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: dump_grads_gpt2.mojo <out_dir>")
        return
    var out_dir = String(args[1])
    if not exists(out_dir):
        makedirs(out_dir)

    var ctx = DeviceContext()
    # Storage stays bf16 under fp8 (docs/ai/fp8_training_design.md §1.1), so
    # LLMM_PRECISION=fp8/bf16 builds must load the bf16 checkpoint
    # (EXPECTED_VERSION=5, train_gpt2.mojo); the plain fp32 build loads the
    # fp32 one (matches test_gpt2.mojo's own "gpt2_124M.bin" convention).
    comptime checkpoint = (
        "gpt2_124M_untied_bf16.bin" if GPT2_DTYPE
        == DType.bfloat16 else "gpt2_124M_untied.bin"
    ) if UNTIED_HEAD else (
        "gpt2_124M_bf16.bin" if GPT2_DTYPE
        == DType.bfloat16 else "gpt2_124M.bin"
    )
    comptime state_path = "gpt2_124M_untied_debug_state.bin" if UNTIED_HEAD else "gpt2_124M_debug_state.bin"
    var model = GPT2["gpu", GPU_CTX_TARGET, 1, False](
        checkpoint,
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    var C: Int = model.config.channels
    var L: Int = model.config.num_layer

    # Same fixed reference batch test_gpt2.mojo uses -- "identical step-1
    # data" across the fp8 and bf16 builds this tool is run against.
    var state_file = open(state_path, "r")
    var state_header = heap_alloc[Int32](256)
    read_and_copy[DType.int32](
        state_file,
        rebind[MutMemPtr[DType.int32]](state_header.as_unsafe_any_origin()),
        256,
    )
    var dB: Int = Int(state_header[unsafe_offset=2])
    var dT: Int = Int(state_header[unsafe_offset=3])
    var dbg_x = heap_alloc[SIMD[DType.int32, 1]](dB * dT)
    var dbg_y = heap_alloc[SIMD[DType.int32, 1]](dB * dT)
    read_and_copy[DType.int32](
        state_file,
        rebind[MutMemPtr[DType.int32]](dbg_x.as_unsafe_any_origin()),
        dB * dT,
    )
    read_and_copy[DType.int32](
        state_file,
        rebind[MutMemPtr[DType.int32]](dbg_y.as_unsafe_any_origin()),
        dB * dT,
    )
    state_file^.close()
    state_header.unsafe_free()

    # Optional argv override: <out_dir> [T] [B] [tokens.bin]. Default is the
    # fixed debug batch (dB=4, dT=64). A larger T (e.g. 1024) tiles the debug
    # tokens to fill B*T with valid in-range tokens -- lets this tool
    # reproduce shape-dependent kernel bugs the T=64 reference batch never
    # exercises. Tiled text is repetitive, so its loss and activations are
    # not those of real text; pass a token shard (llm.c format: 256 int32
    # header, then uint16 tokens) to take the first B*T+1 tokens of real text
    # instead. The static-scale gate needs this: its constants are calibrated
    # on tinyshakespeare at B=4, T=1024.
    var B: Int = dB
    var T: Int = dT
    if len(args) >= 3:
        T = Int(atol(String(args[2])))
    if len(args) >= 4:
        B = Int(atol(String(args[3])))
    var x = heap_alloc[SIMD[DType.int32, 1]](B * T)
    var y = heap_alloc[SIMD[DType.int32, 1]](B * T)
    if len(args) >= 5:
        var shard = open(String(args[4]), "r")
        var shard_header = heap_alloc[Int32](256)
        read_and_copy[DType.int32](
            shard,
            rebind[MutMemPtr[DType.int32]](shard_header.as_unsafe_any_origin()),
            256,
        )
        var ntok = Int(shard_header[unsafe_offset=2])
        shard_header.unsafe_free()
        if ntok < B * T + 1:
            raise Error(
                "token shard holds "
                + String(ntok)
                + " tokens, need "
                + String(B * T + 1)
            )
        # Tokens are uint16 on disk; read them as int16 and mask, because a
        # token id above 32767 (GPT-2's <|endoftext|> is 50256) reads back
        # negative.
        var tok = heap_alloc[SIMD[DType.int16, 1]](B * T + 1)
        read_and_copy[DType.int16](
            shard,
            rebind[MutMemPtr[DType.int16]](tok.as_unsafe_any_origin()),
            B * T + 1,
        )
        shard^.close()
        for i in range(B * T):
            x[unsafe_offset=i] = Int32(Int(tok[unsafe_offset=i]) & 0xFFFF)
            y[unsafe_offset=i] = Int32(Int(tok[unsafe_offset=i + 1]) & 0xFFFF)
        tok.unsafe_free()
    else:
        var ndbg = dB * dT
        for i in range(B * T):
            x[unsafe_offset=i] = dbg_x[unsafe_offset=i % ndbg]
            y[unsafe_offset=i] = dbg_y[unsafe_offset=i % ndbg]
    dbg_x.unsafe_free()
    dbg_y.unsafe_free()

    # Name the batch in the log. The gate's numbers depend on which tokens
    # it ran on (the tail of the per-tensor error moves by 0.2 in cosine
    # from one 256-token batch to the next), and the debug state is an
    # untracked file: a regenerated state with a different first batch
    # changes every number with no code change. FNV-1a over x then y.
    var fnv: UInt64 = 0xCBF29CE484222325
    for i in range(B * T):
        fnv = (fnv ^ UInt64(Int(x[unsafe_offset=i]))) * 0x100000001B3
    for i in range(B * T):
        fnv = (fnv ^ UInt64(Int(y[unsafe_offset=i]))) * 0x100000001B3
    print(
        "batch: B="
        + String(B)
        + " T="
        + String(T)
        + " x[0]="
        + String(Int(x[unsafe_offset=0]))
        + " fnv1a="
        + String(fnv)
    )

    # Fault injection for the gate's self-test (see inject_scale_fault).
    # Static scales are constants seeded at construction, so the fault goes
    # in before the forward and hits forward and backward alike. Dynamic
    # scales are recomputed inside the forward (input, weight) and inside
    # the backward (doutput), so the only window is between the two: an
    # input/weight fault there is what the backward's requantize reads, and
    # a doutput fault would be overwritten (rejected below).
    var fault = getenv("LLMM_DUMP_FAULT")
    comptime if PRECISION == "fp8":
        comptime if FP8_STATIC_SCALES:
            if fault != "":
                inject_scale_fault(ctx, model.fp8_state, fault)
    else:
        if fault != "":
            raise Error("LLMM_DUMP_FAULT needs an fp8 build")

    model.forward(
        rebind[MutMemPtr[DType.int32]](x),
        rebind[MutMemPtr[DType.int32]](y),
        B,
        T,
    )
    comptime if PRECISION == "fp8":
        comptime if not FP8_STATIC_SCALES:
            if fault != "":
                if ":doutput:" in fault:
                    raise Error(
                        "LLMM_DUMP_FAULT: a dynamic-scale build recomputes"
                        " doutput scales inside backward; fault input or"
                        " weight, or use the static-scale build"
                    )
                ctx.synchronize()
                inject_scale_fault(ctx, model.fp8_state, fault)
    model.zero_gradients()
    model.backward()
    ctx.synchronize()

    comptime n_files = 149 if UNTIED_HEAD else 148
    print("dumping " + String(n_files) + " gradient tensors to " + out_dir)

    # Global tensors (4).
    dump_global(
        ctx,
        model.grads.wte,
        model.param_sizes[Parameters.wte],
        out_dir,
        "wte",
    )
    dump_global(
        ctx,
        model.grads.wpe,
        model.param_sizes[Parameters.wpe],
        out_dir,
        "wpe",
    )
    dump_global(ctx, model.grads.ln_f_gamma, C, out_dir, "ln_f_gamma")
    dump_global(ctx, model.grads.ln_f_beta, C, out_dir, "ln_f_beta")
    comptime if UNTIED_HEAD:
        # The head's own gradient (head is trained, so _head_grad_ptr() is
        # grads.lm_head); the full padded [V_p, C] block.
        dump_global(
            ctx,
            model.grads.lm_head,
            model.param_sizes[Parameters.lm_head],
            out_dir,
            "lm_head",
        )

    # Per-layer tensors (12 * L).
    dump_per_layer(ctx, model.grads.ln_1_gamma, L, C, out_dir, "ln_1_gamma")
    dump_per_layer(ctx, model.grads.ln_1_beta, L, C, out_dir, "ln_1_beta")
    dump_per_layer(
        ctx, model.grads.qkv_weight, L, (3 * C) * C, out_dir, "qkv_weight"
    )
    dump_per_layer(ctx, model.grads.qkv_bias, L, 3 * C, out_dir, "qkv_bias")
    dump_per_layer(
        ctx,
        model.grads.attn_proj_weight,
        L,
        C * C,
        out_dir,
        "attn_proj_weight",
    )
    dump_per_layer(
        ctx, model.grads.attn_proj_bias, L, C, out_dir, "attn_proj_bias"
    )
    dump_per_layer(ctx, model.grads.ln_2_gamma, L, C, out_dir, "ln_2_gamma")
    dump_per_layer(ctx, model.grads.ln_2_beta, L, C, out_dir, "ln_2_beta")
    dump_per_layer(
        ctx, model.grads.fc_weight, L, (4 * C) * C, out_dir, "fc_weight"
    )
    dump_per_layer(ctx, model.grads.fc_bias, L, 4 * C, out_dir, "fc_bias")
    dump_per_layer(
        ctx, model.grads.proj_weight, L, C * (4 * C), out_dir, "proj_weight"
    )
    dump_per_layer(ctx, model.grads.proj_bias, L, C, out_dir, "proj_bias")

    print("done: loss=" + String(model.mean_loss))
