from extensibility import register
from llmm.hal.launch import grid_elems
from std.math import log
from extensibility import InputTensor
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from extensibility.managed_tensor_slice import (
    _MutableInputTensor as MutableInputTensor,
)
from max.gpu import block_dim, block_idx, thread_idx
from llmm.memory import ImmutKernelPtr, MutKernelPtr

from llmm.profiler import traced_parallelize
from llmm.vendor import ctx_target_name, as_input_tensor, as_mutable_tensor
from extensibility import Input, MutableInput, TileTensorable


# ===----------------------------------------------------------------------=== #
# Constants and Comptime Variables
# ===----------------------------------------------------------------------=== #

comptime CHUNK_SIZE = 4096

# ===----------------------------------------------------------------------=== #
# Cross-entropy Loss One-Hot Encoding Forward
# ===----------------------------------------------------------------------=== #


@always_inline
def _crossentropy_ohe_fwd[
    dtype: DType,
](
    idx: Int,
    losses_ptr: MutKernelPtr[DType.float32],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
) -> None:
    var target_idx = Int(targets_ptr[unsafe_offset=idx])
    # offset idx*Vp + target_idx; idx == b*T+t here
    # Int(vocab_size_padded) is load-bearing: without it the offset math
    # falls back to a deprecated implicit Int -> Int64 conversion.
    var prob = probs_ptr[
        unsafe_offset=idx * Int(vocab_size_padded) + target_idx
    ].cast[DType.float32]()
    losses_ptr[unsafe_offset=idx] = -log(prob)


def crossentropy_ohe_fwd_cpu[
    dtype: DType,
](
    losses_ptr: MutKernelPtr[DType.float32],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
) raises -> None:
    # NOTE: This function is uniquely different from the standard cross-entropy loss calculation.
    # Instead of neeeding to sum over the full vocabulary, we can just use the one-hot nature of
    # the probabilities to calculate the loss of the targets where softmax is 1.0 and the rest are 0.0.
    # This means we can calculate the loss in a single vectorized operation

    var num_chunks = Int((batch_size * seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE)

    def _chunk(c: Int) {imm}:
        var base = c * CHUNK_SIZE
        var total = Int(batch_size * seq_len)  # Our B * T
        var count = min(CHUNK_SIZE, total - base)

        # Target loads are scattered (one per row): no SIMD win; local idx == b*T+t
        for local in range(count):
            var idx = base + local
            _crossentropy_ohe_fwd[dtype](
                idx,
                losses_ptr,
                probs_ptr,
                targets_ptr,
                batch_size,
                seq_len,
                vocab_size_padded,
            )

    traced_parallelize["crossentropy_fwd"](_chunk, num_chunks)


def crossentropy_ohe_fwd_gpu[
    dtype: DType,
](
    losses_ptr: MutKernelPtr[DType.float32],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
) -> None:
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(batch_size * seq_len):
        _crossentropy_ohe_fwd[dtype](
            idx,
            losses_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
        )


def crossentropy_ohe_fwd[
    dtype: DType,
    target: StaticString,
](
    losses_ptr: MutKernelPtr[DType.float32],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
    ctx: DeviceContext,
) raises:
    comptime if is_cpu[target]():
        crossentropy_ohe_fwd_cpu[dtype](
            losses_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
        )
    elif is_gpu[target]():
        comptime BLOCK_SIZE = 256
        var dev_ctx = ctx
        # One GPU thread per (b, t) output — no SIMD width, so num_threads = B*T.
        var num_threads = Int(batch_size * seq_len)
        var num_blocks = grid_elems(num_threads, BLOCK_SIZE)

        comptime gpu_kernel = crossentropy_ohe_fwd_gpu[dtype]
        var compiled = dev_ctx.compile_function[gpu_kernel]()
        dev_ctx.enqueue_function(
            compiled,
            losses_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
            grid_dim=(num_blocks,),
            block_dim=(BLOCK_SIZE,),
        )
    else:
        raise Error("Invalid target")


@register("crossentropy_ohe_fwd")
struct CrossEntropyOHEFwd:
    @staticmethod
    def execute(
        losses_arg: Some[MutableInput & TileTensorable],
        probs_arg: Some[Input & TileTensorable],
        targets_arg: Some[Input & TileTensorable],
        # MAX binds runtime scalars to Scalar[...] params only (a plain Int
        # is rejected at graph load), hence Int64 shape args.
        batch_size: Int64,  # Our B
        seq_len: Int64,  # Our T
        vocab_size_padded: Int64,  # Our Vp
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(probs_arg).dtype
        var losses = as_mutable_tensor[DType.float32, 1](losses_arg)
        var probs = as_input_tensor[dtype, 1](probs_arg)
        var targets = as_input_tensor[DType.int32, 1](targets_arg)
        comptime target = ctx_target_name[ctx.target]()
        if losses.size() != Int(batch_size * seq_len):
            raise Error(
                "losses must have the same size as batch_size * seq_len"
            )
        if probs.size() != Int(batch_size * seq_len * vocab_size_padded):
            raise Error(
                "probs must have the same size as batch_size * seq_len *"
                " vocab_size_padded"
            )
        if targets.size() != Int(batch_size * seq_len):
            raise Error(
                "targets must have the same size as batch_size * seq_len"
            )
        crossentropy_ohe_fwd[dtype, target](
            losses.unsafe_ptr(),
            probs.unsafe_ptr(),
            targets.unsafe_ptr(),
            batch_size,
            seq_len,
            vocab_size_padded,
            ctx,
        )


# ===----------------------------------------------------------------------=== #
# Cross-entropy Loss One-Hot Encoding Backward
# ===----------------------------------------------------------------------=== #


@always_inline
def _crossentropy_ohe_bwd[
    dtype: DType,
](
    idx: Int,
    d_losses_ptr: ImmutKernelPtr[DType.float32],
    d_probs_ptr: MutKernelPtr[dtype],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp — only used as row stride here
) -> None:
    var target_idx = Int(targets_ptr[unsafe_offset=idx])
    var target_offset = idx * Int(vocab_size_padded) + target_idx
    var prob = probs_ptr[unsafe_offset=target_offset].cast[DType.float32]()
    var d_loss = d_losses_ptr[unsafe_offset=idx].cast[DType.float32]()
    var d_prob = -d_loss / prob
    d_probs_ptr[unsafe_offset=target_offset] = d_prob.cast[dtype]()


def crossentropy_ohe_bwd_cpu[
    dtype: DType,
](
    d_losses_ptr: ImmutKernelPtr[DType.float32],
    d_probs_ptr: MutKernelPtr[dtype],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
) raises -> None:
    var num_chunks = Int((batch_size * seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE)

    def _chunk(c: Int) {imm}:
        var base = c * CHUNK_SIZE
        var total = Int(batch_size * seq_len)
        var count = min(CHUNK_SIZE, total - base)

        for local in range(count):
            var idx = base + local
            _crossentropy_ohe_bwd[dtype](
                idx,
                d_losses_ptr,
                d_probs_ptr,
                probs_ptr,
                targets_ptr,
                batch_size,
                seq_len,
                vocab_size_padded,
            )

    traced_parallelize["crossentropy_bwd"](_chunk, num_chunks)


def crossentropy_ohe_bwd_gpu[
    dtype: DType,
](
    d_losses_ptr: ImmutKernelPtr[DType.float32],
    d_probs_ptr: MutKernelPtr[dtype],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
) -> None:
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(batch_size * seq_len):
        _crossentropy_ohe_bwd[dtype](
            idx,
            d_losses_ptr,
            d_probs_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
        )


def crossentropy_ohe_bwd[
    dtype: DType,
    target: StaticString,
](
    d_losses_ptr: ImmutKernelPtr[DType.float32],
    d_probs_ptr: MutKernelPtr[dtype],
    probs_ptr: ImmutKernelPtr[dtype],
    targets_ptr: ImmutKernelPtr[DType.int32],
    batch_size: Int64,  # Our B
    seq_len: Int64,  # Our T
    vocab_size_padded: Int64,  # Our Vp
    ctx: DeviceContext,
) raises:
    comptime if is_cpu[target]():
        crossentropy_ohe_bwd_cpu[dtype](
            d_losses_ptr,
            d_probs_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
        )
    elif is_gpu[target]():
        # Duplicated gpu dispatch code from the fwd op.
        comptime BLOCK_SIZE = 256
        var dev_ctx = ctx
        # One GPU thread per (b, t) output — no SIMD width, so num_threads = B*T.
        var num_threads = Int(batch_size * seq_len)
        var num_blocks = grid_elems(num_threads, BLOCK_SIZE)
        comptime gpu_kernel = crossentropy_ohe_bwd_gpu[dtype]
        var compiled = dev_ctx.compile_function[gpu_kernel]()
        dev_ctx.enqueue_function(
            compiled,
            d_losses_ptr,
            d_probs_ptr,
            probs_ptr,
            targets_ptr,
            batch_size,
            seq_len,
            vocab_size_padded,
            grid_dim=(num_blocks,),
            block_dim=(BLOCK_SIZE,),
        )
    else:
        raise Error("Invalid target")


@register("crossentropy_ohe_bwd")
struct CrossEntropyOHEBwd:
    @staticmethod
    def execute(
        d_losses_arg: Some[Input & TileTensorable],
        d_probs_arg: Some[MutableInput & TileTensorable],
        probs_arg: Some[Input & TileTensorable],
        targets_arg: Some[Input & TileTensorable],
        # MAX binds runtime scalars to Scalar[...] params only (a plain Int
        # is rejected at graph load), hence Int64 shape args.
        batch_size: Int64,  # Our B
        seq_len: Int64,  # Our T
        vocab_size_padded: Int64,  # Our Vp
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(d_probs_arg).dtype
        var d_losses = as_input_tensor[DType.float32, 1](d_losses_arg)
        var d_probs = as_mutable_tensor[dtype, 1](d_probs_arg)
        var probs = as_input_tensor[dtype, 1](probs_arg)
        var targets = as_input_tensor[DType.int32, 1](targets_arg)
        comptime target = ctx_target_name[ctx.target]()
        if d_losses.size() != Int(batch_size * seq_len):
            raise Error(
                "d_losses must have the same size as batch_size * seq_len"
            )
        if d_probs.size() != Int(batch_size * seq_len * vocab_size_padded):
            raise Error(
                "d_probs must have the same size as batch_size * seq_len *"
                " vocab_size_padded"
            )
        if probs.size() != Int(batch_size * seq_len * vocab_size_padded):
            raise Error(
                "probs must have the same size as batch_size * seq_len *"
                " vocab_size_padded"
            )
        if targets.size() != Int(batch_size * seq_len):
            raise Error(
                "targets must have the same size as batch_size * seq_len"
            )
        crossentropy_ohe_bwd[dtype, target](
            d_losses.unsafe_ptr(),
            d_probs.unsafe_ptr(),
            probs.unsafe_ptr(),
            targets.unsafe_ptr(),
            batch_size,
            seq_len,
            vocab_size_padded,
            ctx,
        )
