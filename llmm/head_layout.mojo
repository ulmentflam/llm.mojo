from std.algorithm import vectorize
from max.gpu.memory import CacheOperation, load as gpu_cache_load
from llmm.memory import ImmutKernelPtr, MutKernelPtr


# ===----------------------------------------------------------------------=== #
# Constants
# ===----------------------------------------------------------------------=== #

comptime UNROLL = 4


# ===----------------------------------------------------------------------=== #
# Head Layout Index Helpers
# ===----------------------------------------------------------------------=== #


@always_inline
def head_layout_flat_at_head_dim_zero(
    b: Int,
    h: Int,
    t: Int,
    seq_len: Int,
    num_heads: Int,
    head_dim: Int,
) -> Int:
    """Flat index of (b, h, t) with head_dim_offset = 0 in head layout."""
    return (
        b * num_heads * seq_len * head_dim
        + h * seq_len * head_dim
        + t * head_dim
    )


@always_inline
def token_layout_plane0_flat_at_head_dim_zero(
    b: Int,
    t: Int,
    h: Int,
    seq_len: Int,
    num_planes: Int,
    channels: Int,
    head_dim: Int,
) -> Int:
    """Flat index of (b, t, plane=0, h) with head_dim_offset = 0 in token layout.
    """
    return (
        b * seq_len * num_planes * channels
        + t * num_planes * channels
        + h * head_dim
    )


@always_inline
def decode_head_layout_flat_index(
    head_layout_flat_index: Int,
    head_dim: Int,
    seq_len: Int,
    num_heads: Int,
) -> Tuple[Int, Int, Int, Int]:
    """Invert head-layout flat index -> (b, h, t, head_dim_offset)."""
    var head_dim_offset = head_layout_flat_index % head_dim
    var flat_after_head_dim = head_layout_flat_index // head_dim
    var t = flat_after_head_dim % seq_len
    var flat_after_token = flat_after_head_dim // seq_len
    var h = flat_after_token % num_heads
    var b = flat_after_token // num_heads
    return (b, h, t, head_dim_offset)


@always_inline
def token_layout_plane0_flat_from_head_layout_flat(
    head_layout_flat_index: Int,
    head_dim: Int,
    seq_len: Int,
    num_heads: Int,
    num_planes: Int,
    channels: Int,
) -> Int:
    """Same element as head_layout_flat_index, indexed in token layout (plane 0).
    """
    var b, h, t, head_dim_offset = decode_head_layout_flat_index(
        head_layout_flat_index, head_dim, seq_len, num_heads
    )
    return (
        token_layout_plane0_flat_at_head_dim_zero(
            b, t, h, seq_len, num_planes, channels, head_dim
        )
        + head_dim_offset
    )


# ===----------------------------------------------------------------------=== #
# Copy helpers
# ===----------------------------------------------------------------------=== #


# Placeholder pointers for operands a comptime variant never touches (the
# unused `split` sources/destinations for a given `num_splits`, `qkv_ptr` /
# `rot_table` when qk_norm/rotary are off). Mojo 1.3 made `Pointer`
# non-nullable (`unsafe_from_address=0` aborts, and at compile time that abort
# fails the build), so these are `unsafe_dangling()` rather than address 0.
# `unsafe_dangling()` is a fixed per-dtype address, not 0, so an `Int(p) == 0`
# test no longer detects them: `split.mojo` skips a plane iff
# `is_placeholder_ptr(p)` (exact comparison against these helpers' value).
# Everything else never dereferences or tests them.
@always_inline
def null_mut_ptr[dtype: DType]() -> MutKernelPtr[dtype]:
    return MutKernelPtr[dtype].unsafe_dangling()


@always_inline
def null_immut_ptr[
    dtype: DType,
]() -> ImmutKernelPtr[dtype]:
    return ImmutKernelPtr[dtype].unsafe_dangling()


@always_inline
def is_placeholder_ptr[dtype: DType](p: MutKernelPtr[dtype]) -> Bool:
    return Int(p) == Int(null_mut_ptr[dtype]())


@always_inline
def is_placeholder_ptr[dtype: DType](p: ImmutKernelPtr[dtype]) -> Bool:
    return Int(p) == Int(null_immut_ptr[dtype]())


@always_inline
def layout_copy[
    dtype: DType,
    width: Int,
    backward: Bool,
    streaming: Bool = False,
](
    dst_ptr: MutKernelPtr[dtype],
    src_ptr: ImmutKernelPtr[dtype],
    dst_flat_index: Int,
    src_flat_index: Int,
) -> None:
    # `streaming` (item 4 experiment): llm.c's permute/unpermute use
    # __ldcs/__stcs ("this data is touched exactly once, don't pollute the
    # cache") on every load/store — this is a genuinely single-touch
    # permutation, so the streaming hint is a legitimate match. Mojo exposes
    # the load side via max.gpu.memory's `load[cache_policy=STREAMING]` and
    # the store side via UnsafePointer.store's `non_temporal=True` (maps to
    # `st.global.cs`). Both are only honored at >= 4-byte transactions (see
    # std/gpu/memory/memory.mojo's `_load_impl` width floor), so this is only
    # meaningful at width >= 2 for bf16 — at width=1 (2B) the load silently
    # falls back to a plain load, which is why width and streaming are
    # swept together, not compared at width=1.
    comptime if backward:
        comptime if streaming:
            (dst_ptr.unsafe_offset(src_flat_index)).unsafe_store[
                width=width, non_temporal=True
            ](
                gpu_cache_load[
                    width=width, cache_policy=CacheOperation.STREAMING
                ](src_ptr.unsafe_offset(dst_flat_index))
            )
        else:
            (dst_ptr.unsafe_offset(src_flat_index)).unsafe_store(
                (src_ptr.unsafe_offset(dst_flat_index)).unsafe_load[
                    width=width
                ]()
            )
    else:
        comptime if streaming:
            (dst_ptr.unsafe_offset(dst_flat_index)).unsafe_store[
                width=width, non_temporal=True
            ](
                gpu_cache_load[
                    width=width, cache_policy=CacheOperation.STREAMING
                ](src_ptr.unsafe_offset(src_flat_index))
            )
        else:
            (dst_ptr.unsafe_offset(dst_flat_index)).unsafe_store(
                (src_ptr.unsafe_offset(src_flat_index)).unsafe_load[
                    width=width
                ]()
            )


@always_inline
def vectorize_layout_copy[
    dtype: DType,
    width: Int,
    backward: Bool,
](
    dst_ptr: MutKernelPtr[dtype],
    src_ptr: ImmutKernelPtr[dtype],
    dst_flat_at_head_dim_zero: Int,
    src_flat_at_head_dim_zero: Int,
    head_dim: Int,
) -> None:
    # NOTE: This gets written fairly frequently for CPU passes.
    # We should consider making this even more generic with a wrapper function in the future.
    @always_inline
    def _simd[
        simd_w: Int
    ](
        head_dim_offset: Int,
    ) {
        dst_ptr, src_ptr, dst_flat_at_head_dim_zero, src_flat_at_head_dim_zero
    }:
        layout_copy[dtype, simd_w, backward](
            dst_ptr,
            src_ptr,
            dst_flat_at_head_dim_zero + head_dim_offset,
            src_flat_at_head_dim_zero + head_dim_offset,
        )

    vectorize[width, unroll_factor=UNROLL](head_dim, _simd)
