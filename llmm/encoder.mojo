from extensibility import register
from layout.layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from llmm.hal.launch import grid_elems, is_aligned
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from std.sys import simd_width_of, align_of
from max.gpu.host.info import is_cpu, is_gpu
from std.runtime import parallelism_level
from std.algorithm import vectorize
from max.gpu import block_dim, block_idx, thread_idx, WARP_SIZE
from max.gpu import barrier

from llmm.profiler import traced_parallelize
from llmm.memory import ImmutKernelPtr, MutKernelPtr
from llmm.vendor import ctx_target_name, as_input_tensor, as_mutable_tensor
from extensibility import Input, MutableInput, TileTensorable


# ===----------------------------------------------------------------------=== #
# Constants
# ===----------------------------------------------------------------------=== #


# Layout contract between the host bucket builder and the wte backward
# kernels. A bucket record is WTE_BUCKET_IDX_SIZE int32s (start index, size,
# token, channel group), and one bucket covers WTE_C_PER_WARP channels: one
# 32-lane warp, WTE_BWD_SIMD_WIDTH channels per lane. The builder slices
# channels by these and the kernels index with them, so they cannot drift.
comptime WTE_BUCKET_IDX_SIZE = 4
comptime WTE_BWD_SIMD_WIDTH = 4
comptime WTE_C_PER_WARP = 32 * WTE_BWD_SIMD_WIDTH

# Row-sparse wte tuning. Both constants come from a measured sweep of range
# count vs. collective wall time on 2x RTX PRO 6000 (see
# docs/ai/zero_row_sparse_wte_2026-07-27.md): the ZeRO collectives issue one
# driver-staged `enqueue_copy` per range per peer at a fixed ~15 us each, and
# sustain ~60 GB/s once ranges are large. 15 us of overhead buys ~900 KB of
# transfer, i.e. ~290 rows of 768 fp32 channels — so two runs separated by
# fewer than that many absent rows are cheaper gathered together than as two
# copies. 256 is that break-even, rounded down.
comptime ENC_MERGE_GAP_ROWS = 256
# Rows of the compact wte gradient held in the pool at once. The encoder
# backward walks its rows in chunks of this size, reduce-scattering each, so
# the pool is bounded by a CONSTANT rather than by B*T. That is what makes the
# saving shape-independent: at B=32,T=1024 the batch's distinct rows approach
# the whole 50304-row vocabulary and a B*T-sized bound would save nothing.
# 8192 rows x 768 channels x 4 B = 24 MiB, which puts the encoder bucket below
# the per-transformer-layer bucket (~28 MiB) so it stops being the floor.
comptime ENC_ROW_CHUNK_ROWS = 8192


# ===----------------------------------------------------------------------=== #
# Encoder Forward Helpers
# ===----------------------------------------------------------------------=== #


@always_inline
def _encoder_fwd_vector_slice[
    dtype: DType,
    width: Int,
    aligned: Bool = False,
    use_wpe: Bool = True,
](
    out_row_ptr: MutKernelPtr[dtype],
    wte_row_ptr: ImmutKernelPtr[dtype],
    wpe_row_ptr: ImmutKernelPtr[dtype],
    c: Int,
) -> None:
    # `aligned` is opt-in: the GPU caller's c = c_base + tid*width (c_base a
    # multiple of block_dim.x*width) plus row bases that are multiples of
    # `channels` (itself always a multiple of width) is provably
    # width-aligned; the CPU caller isn't re-proven here, so it keeps the
    # unaligned default.
    comptime if aligned:
        comptime align = align_of[SIMD[dtype, width]]()
        var wte_val = (wte_row_ptr.unsafe_offset(c)).unsafe_load[
            width=width, alignment=align
        ]()
        comptime if use_wpe:
            var wpe_val = (wpe_row_ptr.unsafe_offset(c)).unsafe_load[
                width=width, alignment=align
            ]()
            (out_row_ptr.unsafe_offset(c)).unsafe_store[
                width=width, alignment=align
            ](wte_val + wpe_val)
        else:
            (out_row_ptr.unsafe_offset(c)).unsafe_store[
                width=width, alignment=align
            ](wte_val)
    else:
        var wte_val = (wte_row_ptr.unsafe_offset(c)).unsafe_load[width=width]()
        comptime if use_wpe:
            var wpe_val = (wpe_row_ptr.unsafe_offset(c)).unsafe_load[
                width=width
            ]()
            (out_row_ptr.unsafe_offset(c)).unsafe_store(wte_val + wpe_val)
        else:
            (out_row_ptr.unsafe_offset(c)).unsafe_store(wte_val)


def encoder_fwd_cpu[
    dtype: DType,
    width: Int,
    use_wpe: Bool = True,
](
    out_ptr: MutKernelPtr[dtype],
    inp_ptr: ImmutKernelPtr[DType.int32],
    wte_ptr: ImmutKernelPtr[dtype],
    wpe_ptr: ImmutKernelPtr[dtype],
    batch_size: Int,
    seq_len: Int,
    channels: Int,
) raises -> None:
    var total_rows = batch_size * seq_len
    var max_workers = parallelism_level()
    var rows_per_worker = ceildiv(total_rows, max_workers)
    var num_workers = ceildiv(total_rows, rows_per_worker)

    def _worker(w: Int) {imm}:
        var base_row = w * rows_per_worker
        var count_row = min(rows_per_worker, total_rows - base_row)

        for local_row in range(count_row):
            var bt = base_row + local_row
            var t = bt % seq_len
            var ix = Int((inp_ptr.unsafe_offset(bt)).unsafe_load())

            var out_row = out_ptr.unsafe_offset(bt * channels)
            var wte_row = wte_ptr.unsafe_offset(ix * channels)
            var wpe_row = wpe_ptr.unsafe_offset(t * channels)

            @always_inline
            def _simd[simd_w: Int](c: Int) {out_row, wte_row, wpe_row}:
                _encoder_fwd_vector_slice[dtype, simd_w, use_wpe=use_wpe](
                    out_row, wte_row, wpe_row, c
                )

            vectorize[width, unroll_factor=4](channels, _simd)

    traced_parallelize["encoder_fwd"](_worker, num_workers)


@always_inline
def encoder_fwd_gpu_kernel[
    dtype: DType,
    width: Int,
    aligned: Bool = True,
    use_wpe: Bool = True,
](
    out_ptr: MutKernelPtr[dtype],
    inp_ptr: ImmutKernelPtr[DType.int32],
    wte_ptr: ImmutKernelPtr[dtype],
    wpe_ptr: ImmutKernelPtr[dtype],
    seq_len: Int,
    channels: Int,
) -> None:
    # `aligned` (comptime): True is the production fast path — requires
    # channels % width == 0 (checked on the host), which makes
    # bt*channels + c / ix*channels + c / t*channels + c provably
    # width-aligned. False (odd channels, e.g. the equivalence suite's 33)
    # can't make that guarantee since bt/ix/t*channels isn't a multiple of
    # width in general, so it falls back to one scalar element per thread —
    # see _encoder_fwd_vector_slice's docstring for the same proof shape.
    var bt = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t = bt % seq_len
    var ix = Int((inp_ptr.unsafe_offset(bt)).unsafe_load())

    comptime if aligned:
        var c_base = Int(block_idx.y) * Int(block_dim.x) * width
        var c = c_base + tid * width

        if c >= channels:
            return

        if c + width <= channels:
            _encoder_fwd_vector_slice[
                dtype, width, aligned=True, use_wpe=use_wpe
            ](
                out_ptr.unsafe_offset(bt * channels),
                wte_ptr.unsafe_offset(ix * channels),
                wpe_ptr.unsafe_offset(t * channels),
                c,
            )
        else:
            for i in range(c, channels):
                _encoder_fwd_vector_slice[dtype, 1, use_wpe=use_wpe](
                    out_ptr.unsafe_offset(bt * channels),
                    wte_ptr.unsafe_offset(ix * channels),
                    wpe_ptr.unsafe_offset(t * channels),
                    i,
                )
    else:
        var c = Int(block_idx.y) * Int(block_dim.x) + tid
        if c >= channels:
            return
        _encoder_fwd_vector_slice[dtype, 1, use_wpe=use_wpe](
            out_ptr.unsafe_offset(bt * channels),
            wte_ptr.unsafe_offset(ix * channels),
            wpe_ptr.unsafe_offset(t * channels),
            c,
        )


def encoder_fwd_gpu[
    dtype: DType,
    width: Int = 4,
    aligned: Bool = True,
    use_wpe: Bool = True,
](
    out_ptr: MutKernelPtr[dtype],
    inp_ptr: ImmutKernelPtr[DType.int32],
    wte_ptr: ImmutKernelPtr[dtype],
    wpe_ptr: ImmutKernelPtr[dtype],
    seq_len_arg: Int64,
    channels_arg: Int64,
) -> None:
    var seq_len = Int(seq_len_arg)
    var channels = Int(channels_arg)
    encoder_fwd_gpu_kernel[dtype, width, aligned=aligned, use_wpe=use_wpe](
        out_ptr, inp_ptr, wte_ptr, wpe_ptr, seq_len, channels
    )


# ===----------------------------------------------------------------------=== #
# Encoder Forward Dispatcher
# ===----------------------------------------------------------------------=== #


def encoder_fwd[
    dtype: DType,
    target: StaticString,
    use_wpe: Bool = True,
](
    out_ptr: MutKernelPtr[dtype],
    inp_ptr: ImmutKernelPtr[DType.int32],
    wte_ptr: ImmutKernelPtr[dtype],
    wpe_ptr: ImmutKernelPtr[dtype],
    batch_size: Int,
    seq_len: Int,
    channels: Int,
    ctx: DeviceContext,
) raises:
    comptime if is_cpu[target]():
        comptime width = simd_width_of[dtype]()
        encoder_fwd_cpu[dtype, width, use_wpe=use_wpe](
            out_ptr,
            inp_ptr,
            wte_ptr,
            wpe_ptr,
            batch_size,
            seq_len,
            channels,
        )
    elif is_gpu[target]():
        comptime BLOCK_SIZE = 256
        comptime width = 4
        var device_ctx = ctx
        var grid_x = batch_size * seq_len

        # Dispatch aligned vs. scalar-fallback kernels at the host; see
        # encoder_fwd_gpu_kernel's docstring.
        if is_aligned[dtype, width](channels):
            var grid_y = grid_elems(channels, BLOCK_SIZE, width)
            comptime gpu_kernel = encoder_fwd_gpu[
                dtype, width, aligned=True, use_wpe=use_wpe
            ]
            var compiled = device_ctx.compile_function[gpu_kernel]()
            device_ctx.enqueue_function(
                compiled,
                out_ptr,
                inp_ptr,
                wte_ptr,
                wpe_ptr,
                Int64(seq_len),
                Int64(channels),
                grid_dim=(grid_x, grid_y),
                block_dim=(BLOCK_SIZE,),
            )
        else:
            var grid_y_u = grid_elems(channels, BLOCK_SIZE)
            comptime gpu_kernel_u = encoder_fwd_gpu[
                dtype, width, aligned=False, use_wpe=use_wpe
            ]
            var compiled_u = device_ctx.compile_function[gpu_kernel_u]()
            device_ctx.enqueue_function(
                compiled_u,
                out_ptr,
                inp_ptr,
                wte_ptr,
                wpe_ptr,
                Int64(seq_len),
                Int64(channels),
                grid_dim=(grid_x, grid_y_u),
                block_dim=(BLOCK_SIZE,),
            )
    else:
        raise Error("Invalid target")


@register("encoder_fwd")
struct EncoderFwd:
    @staticmethod
    def execute(
        output_arg: Some[MutableInput & TileTensorable],
        inp_arg: Some[Input & TileTensorable],
        wte_arg: Some[Input & TileTensorable],
        wpe_arg: Some[Input & TileTensorable],
        batch_size: Int64,
        seq_len: Int64,
        channels: Int64,
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output_arg).dtype
        var output = as_mutable_tensor[dtype, 3](output_arg)
        var inp = as_input_tensor[DType.int32, 2](inp_arg)
        var wte = as_input_tensor[dtype, 2](wte_arg)
        var wpe = as_input_tensor[dtype, 2](wpe_arg)
        comptime target = ctx_target_name[ctx.target]()
        if output.size() != Int(batch_size * seq_len * channels):
            raise Error("output size mismatch")
        if inp.size() != Int(batch_size * seq_len):
            raise Error("inp size mismatch")
        if wpe.size() != Int(seq_len * channels):
            raise Error("wpe size mismatch")

        encoder_fwd[dtype, target](
            output.unsafe_ptr(),
            inp.unsafe_ptr(),
            wte.unsafe_ptr(),
            wpe.unsafe_ptr(),
            Int(batch_size),
            Int(seq_len),
            Int(channels),
            ctx,
        )


# ===----------------------------------------------------------------------=== #
# Encoder Row Map (row-sparse wte)
# ===----------------------------------------------------------------------=== #
#
# `wte` is 147 MiB at GPT-2 scale (V_p=50304 x C=768) but one micro-step only
# ever touches the <= B*T rows named by the batch. The row map turns that
# observation into (a) a compact [n_rows, C] table the encoder reads/writes and
# (b) a list of flat `wte` sub-ranges the ZeRO collectives move, so ZeRO-2/3
# never has to materialize the dense tensor.
#
# The row set MUST be identical on every rank: `allgather_ranges` and
# `reducescatter_buckets` index peers' buffers at offsets taken from the
# caller's own range list. Divergent lists do not hang (the barrier counts
# still match); each rank silently reads the wrong rows of its peers, giving
# wrong gradients, which is why zero.mojo hashes the lists across ranks and
# raises on a mismatch. Ranks see different tokens, so the caller unions
# the per-rank presence bitmaps before calling `build_row_runs` — every
# function below is a pure, deterministic function of the *union* bitmap, which
# is what makes all ranks agree without further communication.


@always_inline
def bitmap_words(vocab_size: Int) -> Int:
    """Number of uint32 words in a `vocab_size`-bit presence bitmap."""
    return ceildiv(vocab_size, 32)


@always_inline
def _bitmap_test(bitmap_ptr: ImmutKernelPtr[DType.uint32], idx: Int) -> Bool:
    var word = bitmap_ptr.unsafe_load(idx >> 5)
    return ((word >> Scalar[DType.uint32](idx & 31)) & 1) != 0


def build_token_bitmap(
    inputs_ptr: ImmutKernelPtr[DType.int32],
    bitmap_ptr: MutKernelPtr[DType.uint32],
    total_positions: Int,
    vocab_size: Int,
) raises -> None:
    """Set one bit per distinct token id present in this rank's batch."""
    var words = bitmap_words(vocab_size)
    for w in range(words):
        bitmap_ptr.unsafe_store(w, Scalar[DType.uint32](0))
    for bt in range(total_positions):
        var token = Int(inputs_ptr.unsafe_load(bt))
        if token < 0 or token >= vocab_size:
            raise Error("encoder row map: token index out of range")
        var w = token >> 5
        bitmap_ptr.unsafe_store(
            w,
            bitmap_ptr.unsafe_load(w)
            | (Scalar[DType.uint32](1) << Scalar[DType.uint32](token & 31)),
        )


def build_row_runs(
    bitmap_ptr: ImmutKernelPtr[DType.uint32],
    row_of_token_ptr: MutKernelPtr[DType.int32],
    vocab_size: Int,
    max_rows: Int,
    merge_gap_rows: Int,
    mut run_first: List[Int],
    mut run_len: List[Int],
) raises -> Int:
    """Turn a (union) presence bitmap into coalesced `wte` row runs.

    Emits ascending, disjoint, non-adjacent runs `[run_first[k],
    run_first[k]+run_len[k])` of *global* row ids and fills `row_of_token_ptr`
    so that global row `t` inside run `k` maps to compact row
    `sum(run_len[:k]) + (t - run_first[k])`. Returns the total compact row
    count.

    Runs separated by a gap of at most `merge_gap_rows` absent rows are merged:
    each merge trades `gap*C` wasted elements for one fewer `enqueue_copy` in
    every collective, and the collectives' per-copy fixed cost dominates for
    small ranges. Merging is capped by the caller's `max_rows` capacity so the
    result always fits the pre-allocated compact buffers, and the left-to-right
    greedy pass is a pure function of the bitmap, so every rank derives the
    identical list.

    `row_of_token_ptr` is only written for rows covered by a run; entries for
    absent tokens keep stale values and must not be read.
    """
    run_first.clear()
    run_len.clear()

    var present = 0
    var i = 0
    var words = bitmap_words(vocab_size)
    while i < vocab_size:
        # Skip whole empty words cheaply; vocab is mostly absent per batch.
        if (i & 31) == 0:
            var w = i >> 5
            if w < words and bitmap_ptr.unsafe_load(w) == 0:
                i += 32
                continue
        if not _bitmap_test(bitmap_ptr, i):
            i += 1
            continue
        var start = i
        while i < vocab_size and _bitmap_test(bitmap_ptr, i):
            i += 1
        run_first.append(start)
        run_len.append(i - start)
        present += i - start

    if present > max_rows:
        raise Error("encoder row map: unique row count exceeds capacity")

    var budget = max_rows - present
    var merged_first = List[Int]()
    var merged_len = List[Int]()
    for k in range(len(run_first)):
        var last = len(merged_first) - 1
        if last >= 0:
            var gap = run_first[k] - (merged_first[last] + merged_len[last])
            if gap <= merge_gap_rows and gap <= budget:
                budget -= gap
                merged_len[last] = merged_len[last] + gap + run_len[k]
                continue
        merged_first.append(run_first[k])
        merged_len.append(run_len[k])

    var num_rows = 0
    for k in range(len(merged_first)):
        var first = merged_first[k]
        for j in range(merged_len[k]):
            row_of_token_ptr.unsafe_store(
                first + j, Scalar[DType.int32](num_rows + j)
            )
        num_rows += merged_len[k]

    run_first = merged_first^
    run_len = merged_len^
    return num_rows


# ===----------------------------------------------------------------------=== #
# Encoder Backward Bucket Builder
# ===----------------------------------------------------------------------=== #


def build_wte_buckets(
    inputs_ptr: ImmutKernelPtr[DType.int32],
    bucket_info_ptr: MutKernelPtr[DType.int32],
    workload_indices_ptr: MutKernelPtr[DType.int32],
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    channels: Int,
    bucket_info_capacity: Int,
    row_of_token_ptr: ImmutKernelPtr[DType.int32],
    use_row_map: Bool,
) raises -> Int:
    """
    Build scatter-add buckets for wte backward from the current token batch.

    With `use_row_map`, each bucket's destination row is the *compact* row
    `row_of_token_ptr[token]` rather than the global token id, so the backward
    kernels write a dense `[n_rows, C]` gradient instead of a `[V_p, C]` one.
    Nothing else changes: buckets are still emitted in ascending row order and
    still partition disjoint (row, channel-group) cells, so the reduction stays
    a plain load-add-store and remains bit-reproducible.
    """
    var total_positions = batch_size * seq_len
    var num_channel_groups = ceildiv(channels, WTE_C_PER_WARP)

    var counts = List[Int]()
    for _ in range(vocab_size):
        counts.append(0)

    for bt in range(total_positions):
        var token = Int(inputs_ptr.unsafe_load(bt))
        if token < 0 or token >= vocab_size:
            raise Error("encoder bucket build: token index out of range")
        counts[token] = counts[token] + 1

    var offsets = List[Int]()
    var cursor = 0
    for token in range(vocab_size):
        offsets.append(cursor)
        cursor += counts[token]

    var cursors = List[Int]()
    for token in range(vocab_size):
        cursors.append(offsets[token])

    for bt in range(total_positions):
        var token = Int(inputs_ptr.unsafe_load(bt))
        var idx = cursors[token]
        workload_indices_ptr.unsafe_store(idx, Scalar[DType.int32](bt))
        cursors[token] = idx + 1

    var num_buckets = 0
    for token in range(vocab_size):
        var size = counts[token]
        if size == 0:
            continue
        var start_idx = offsets[token]
        # Destination row: compact row under the row map, else the global
        # token id. `row_of_token` is monotonic in `token`, so buckets stay in
        # ascending row order either way.
        var dest_row = Scalar[DType.int32](token)
        if use_row_map:
            dest_row = row_of_token_ptr.unsafe_load(token)
        for g in range(num_channel_groups):
            if num_buckets >= bucket_info_capacity:
                raise Error(
                    "encoder bucket build: bucket_info capacity exceeded"
                )
            var base = num_buckets * WTE_BUCKET_IDX_SIZE
            bucket_info_ptr.unsafe_store(
                base + 0, Scalar[DType.int32](start_idx)
            )
            bucket_info_ptr.unsafe_store(base + 1, Scalar[DType.int32](size))
            bucket_info_ptr.unsafe_store(base + 2, dest_row)
            bucket_info_ptr.unsafe_store(base + 3, Scalar[DType.int32](g))
            num_buckets += 1

    return num_buckets


# ===----------------------------------------------------------------------=== #
# Encoder Backward Helpers
# ===----------------------------------------------------------------------=== #


@always_inline
def _accumulate_token_gradients[
    dtype: DType,
    width: Int,
    aligned: Bool = False,
](
    dout_ptr: ImmutKernelPtr[dtype],
    workload_indices_ptr: ImmutKernelPtr[DType.int32],
    start_idx: Int,
    bucket_size: Int,
    channels: Int,
    c: Int,
    start_item: Int,
    step_size: Int,
) -> SIMD[DType.float32, width]:
    # `aligned` opt-in: the GPU caller's c = channel_group*(WARP_SIZE*width) +
    # lane_id*width is provably width-aligned (channels is also always a
    # multiple of width), so bt*channels + c is too. The CPU caller isn't
    # re-proven here, so it keeps the unaligned default.
    var accum = SIMD[DType.float32, width](0.0)
    var item = start_item
    comptime if aligned:
        comptime align = align_of[SIMD[dtype, width]]()
        while item < bucket_size:
            var bt = Int(
                (
                    (
                        workload_indices_ptr.unsafe_offset(start_idx)
                    ).unsafe_offset(item)
                ).unsafe_load()
            )
            var dout_val = (
                ((dout_ptr.unsafe_offset(bt * channels)).unsafe_offset(c))
                .unsafe_load[width=width, alignment=align]()
                .cast[DType.float32]()
            )
            accum += dout_val
            item += step_size
    else:
        while item < bucket_size:
            var bt = Int(
                (
                    (
                        workload_indices_ptr.unsafe_offset(start_idx)
                    ).unsafe_offset(item)
                ).unsafe_load()
            )
            var dout_val = (
                ((dout_ptr.unsafe_offset(bt * channels)).unsafe_offset(c))
                .unsafe_load[width=width]()
                .cast[DType.float32]()
            )
            accum += dout_val
            item += step_size
    return accum


@always_inline
def _write_dwte_accumulation[
    dtype: DType,
    width: Int,
    aligned: Bool = False,
](
    dwte_ptr: MutKernelPtr[dtype],
    dwte_offset: Int,
    accum: SIMD[DType.float32, width],
) -> None:
    # `aligned` opt-in: the GPU caller's dwte_offset = token_idx*channels + c
    # is provably width-aligned (channels and c are both multiples of
    # width — see _accumulate_token_gradients); the CPU caller keeps the
    # unaligned default.
    comptime if aligned:
        comptime align = align_of[SIMD[dtype, width]]()
        var prev_dwte = (
            (dwte_ptr.unsafe_offset(dwte_offset))
            .unsafe_load[width=width, alignment=align]()
            .cast[DType.float32]()
        )
        (dwte_ptr.unsafe_offset(dwte_offset)).unsafe_store[
            width=width, alignment=align
        ]((prev_dwte + accum).cast[dtype]())
    else:
        var prev_dwte = (
            (dwte_ptr.unsafe_offset(dwte_offset))
            .unsafe_load[width=width]()
            .cast[DType.float32]()
        )
        (dwte_ptr.unsafe_offset(dwte_offset)).unsafe_store(
            (prev_dwte + accum).cast[dtype]()
        )


# ===----------------------------------------------------------------------=== #
# Encoder Backward
# ===----------------------------------------------------------------------=== #


def wte_backward_cpu[
    dtype: DType,
    width: Int,
    BUCKET_IDX_SIZE: Int = WTE_BUCKET_IDX_SIZE,
](
    dwte_ptr: MutKernelPtr[dtype],
    bucket_info_ptr: ImmutKernelPtr[DType.int32],
    workload_indices_ptr: ImmutKernelPtr[DType.int32],
    dout_ptr: ImmutKernelPtr[dtype],
    num_buckets: Int,
    channels: Int,
) raises -> None:
    if num_buckets <= 0:
        return
    var max_workers = parallelism_level()
    var buckets_per_worker = ceildiv(num_buckets, max_workers)
    var num_workers = ceildiv(num_buckets, buckets_per_worker)

    def _worker(w: Int) {imm}:
        var base = w * buckets_per_worker
        var count = min(buckets_per_worker, num_buckets - base)

        for local in range(count):
            var bucket_idx = base + local

            var info = (
                bucket_info_ptr.unsafe_offset(bucket_idx * BUCKET_IDX_SIZE)
            ).unsafe_load[width=BUCKET_IDX_SIZE]()
            var start_idx = Int(info[0])
            var size = Int(info[1])
            var token_idx = Int(info[2])
            var channel_group = Int(info[3])

            var c_per_warp = WTE_C_PER_WARP
            var c_base = channel_group * c_per_warp

            var c_end = min(c_base + c_per_warp, channels)
            var c_len = c_end - c_base

            if c_len > 0:

                @always_inline
                def _simd[
                    simd_w: Int
                ](c_offset: Int) {
                    dout_ptr,
                    workload_indices_ptr,
                    dwte_ptr,
                    start_idx,
                    size,
                    token_idx,
                    channels,
                    c_base,
                }:
                    var c = c_base + c_offset

                    var accum = _accumulate_token_gradients[dtype, simd_w](
                        dout_ptr,
                        workload_indices_ptr,
                        start_idx,
                        size,
                        channels,
                        c,
                        start_item=0,
                        step_size=1,
                    )

                    _write_dwte_accumulation[dtype, simd_w](
                        dwte_ptr,
                        token_idx * channels + c,
                        accum,
                    )

                vectorize[width, unroll_factor=4](c_len, _simd)

    traced_parallelize["wte_backward"](_worker, num_workers)


def wpe_backward_cpu[
    dtype: DType,
    width: Int,
](
    dwpe_ptr: MutKernelPtr[dtype],
    dout_ptr: ImmutKernelPtr[dtype],
    batch_size: Int,
    seq_len: Int,
    channels: Int,
) raises -> None:
    var max_workers = parallelism_level()
    var t_per_worker = ceildiv(seq_len, max_workers)
    var num_workers = ceildiv(seq_len, t_per_worker)

    def _worker(w: Int) {imm}:
        var base_t = w * t_per_worker
        var count_t = min(t_per_worker, seq_len - base_t)

        for local_t in range(count_t):
            var t = base_t + local_t
            var dwpe_row = dwpe_ptr.unsafe_offset(t * channels)

            @always_inline
            def _simd[
                simd_w: Int
            ](c: Int) {dwpe_row, dout_ptr, batch_size, seq_len, channels, t}:
                var accum = SIMD[DType.float32, simd_w](0.0)
                for b in range(batch_size):
                    var dout_val = (
                        (
                            dout_ptr.unsafe_offset(
                                (b * seq_len + t) * channels
                            ).unsafe_offset(c)
                        )
                        .unsafe_load[width=simd_w]()
                        .cast[DType.float32]()
                    )
                    accum += dout_val

                var prev_dwpe = (
                    (dwpe_row.unsafe_offset(c))
                    .unsafe_load[width=simd_w]()
                    .cast[DType.float32]()
                )
                (dwpe_row.unsafe_offset(c)).unsafe_store(
                    (prev_dwpe + accum).cast[dtype]()
                )

            vectorize[width, unroll_factor=4](channels, _simd)

    traced_parallelize["wpe_backward"](_worker, num_workers)


@always_inline
def wte_backward_gpu_kernel[
    dtype: DType,
    BLOCK_SIZE: Int,
    width: Int = 4,
    aligned: Bool = True,
](
    dwte_ptr: MutKernelPtr[dtype],
    bucket_info_ptr: ImmutKernelPtr[DType.int32],
    workload_indices_ptr: ImmutKernelPtr[DType.int32],
    dout_ptr: ImmutKernelPtr[dtype],
    channels_arg: Int64,
) -> None:
    var channels = Int(channels_arg)
    # `aligned` (comptime): True is the production fast path — requires
    # channels % width == 0 (checked on the host), which makes
    # bt*channels + c / token_idx*channels + c provably width-aligned. False
    # (odd channels, e.g. the equivalence suite's 33) forces the scalar,
    # per-element accumulate/write path for every channel group, not just
    # the true tail — see _accumulate_token_gradients's docstring for the
    # same proof shape.
    var bucket = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var warp_id = tid // WARP_SIZE
    var lane_id = tid % WARP_SIZE
    # The host builder grouped channels by WTE_C_PER_WARP (32 lanes x
    # WTE_BWD_SIMD_WIDTH); a kernel built at another width would read the
    # buckets with the wrong channel span.
    comptime assert width == WTE_BWD_SIMD_WIDTH, (
        "wte_backward_gpu_kernel: width must equal WTE_BWD_SIMD_WIDTH (the"
        " bucket builder's channel-group size is WTE_C_PER_WARP)"
    )
    var c_per_warp = WTE_C_PER_WARP

    var info = (
        bucket_info_ptr.unsafe_offset(bucket * WTE_BUCKET_IDX_SIZE)
    ).unsafe_load[width=WTE_BUCKET_IDX_SIZE]()
    var start_idx = Int(info[0])
    var bucket_size = Int(info[1])
    var token_idx = Int(info[2])
    var channel_group = Int(info[3])

    var c = channel_group * c_per_warp + lane_id * width
    # GOTCHA (Metal): barrier() requires EVERY thread in the threadgroup to
    # reach it — no thread may exit early. An early `return` before the
    # barrier (for c >= channels, or for warp_id >= bucket_size) gives wrong
    # results on Apple GPU, because those threads never reach the barrier; on
    # Nvidia the warp scheduler handles divergent exits before a barrier
    # without issue. So boolean flags (c_valid, active) gate the per-thread
    # work and every thread reaches the barrier(). Inactive threads do a
    # trivial zero-write to their shared-memory slot first; that slot is not
    # used by the reduction, so the result is bit-identical on both targets.
    var c_valid = c < channels
    var num_warps = BLOCK_SIZE // WARP_SIZE
    var active = warp_id < bucket_size

    comptime SMEM_SIZE = BLOCK_SIZE * width
    var accum_shared = stack_allocation[
        DType.float32, address_space=AddressSpace.shared
    ](row_major[SMEM_SIZE]())
    # GOTCHA (Metal): access shared memory via .unsafe_ptr() directly — do NOT
    # cast to AddressSpace.generic. A cast like
    #   rebind[MutKernelPtr[...]](
    #       accum_shared.unsafe_ptr().address_space_cast[generic]())
    # silently returns zeros on Apple GPU: Metal's address-space model keeps
    # threadgroup (shared) memory in a distinct address space and a generic cast
    # corrupts the pointer. Direct .unsafe_ptr() access keeps the pointer in
    # AddressSpace.shared, which Metal resolves correctly. On Nvidia CUDA
    # shared memory is addressable as generic, so both patterns compile
    # identically there.

    # All threads zero their slot first so inactive warps don't leave garbage.
    for k in range(width):
        accum_shared.unsafe_ptr()[unsafe_offset=tid * width + k] = 0.0

    if c_valid and active:
        comptime if aligned:
            if c + width <= channels:
                var accum = _accumulate_token_gradients[
                    dtype, width, aligned=True
                ](
                    dout_ptr,
                    workload_indices_ptr,
                    start_idx,
                    bucket_size,
                    channels,
                    c,
                    start_item=warp_id,
                    step_size=num_warps,
                )
                for k in range(width):
                    accum_shared.unsafe_ptr()[
                        unsafe_offset=tid * width + k
                    ] = accum[k]
            else:
                var accum = SIMD[DType.float32, width](0.0)
                var item = warp_id
                while item < bucket_size:
                    var bt = Int(
                        (
                            workload_indices_ptr.unsafe_offset(
                                start_idx
                            ).unsafe_offset(item)
                        ).unsafe_load()
                    )
                    for k in range(channels - c):
                        var val = dout_ptr[
                            unsafe_offset=bt * channels + c + k
                        ].cast[DType.float32]()
                        accum[k] += val
                    item += num_warps
                for k in range(width):
                    accum_shared.unsafe_ptr()[
                        unsafe_offset=tid * width + k
                    ] = accum[k]
        else:
            var accum = SIMD[DType.float32, width](0.0)
            var lanes = min(width, channels - c)
            var item = warp_id
            while item < bucket_size:
                var bt = Int(
                    (
                        workload_indices_ptr.unsafe_offset(
                            start_idx
                        ).unsafe_offset(item)
                    ).unsafe_load()
                )
                for k in range(lanes):
                    var val = dout_ptr[
                        unsafe_offset=bt * channels + c + k
                    ].cast[DType.float32]()
                    accum[k] += val
                item += num_warps
            for k in range(width):
                accum_shared.unsafe_ptr()[
                    unsafe_offset=tid * width + k
                ] = accum[k]

    barrier()

    if c_valid and warp_id == 0:
        var final_accum = SIMD[DType.float32, width](0.0)
        for w in range(num_warps):
            if w < bucket_size:
                var partner_tid = w * WARP_SIZE + lane_id
                var val = SIMD[DType.float32, width](0.0)
                for k in range(width):
                    val[k] = accum_shared.unsafe_ptr()[
                        unsafe_offset=partner_tid * width + k
                    ]
                final_accum += val

        comptime if aligned:
            if c + width <= channels:
                _write_dwte_accumulation[dtype, width, aligned=True](
                    dwte_ptr,
                    token_idx * channels + c,
                    final_accum,
                )
            else:
                for k in range(channels - c):
                    var prev_dwte = dwte_ptr[
                        unsafe_offset=token_idx * channels + c + k
                    ].cast[DType.float32]()
                    dwte_ptr[unsafe_offset=token_idx * channels + c + k] = (
                        prev_dwte + final_accum[k]
                    ).cast[dtype]()
        else:
            for k in range(min(width, channels - c)):
                var prev_dwte = dwte_ptr[
                    unsafe_offset=token_idx * channels + c + k
                ].cast[DType.float32]()
                dwte_ptr[unsafe_offset=token_idx * channels + c + k] = (
                    prev_dwte + final_accum[k]
                ).cast[dtype]()


@always_inline
def wpe_backward_gpu_kernel[
    dtype: DType,
    BLOCK_SIZE: Int,
    width: Int = 4,
    aligned: Bool = True,
](
    dwpe_ptr: MutKernelPtr[dtype],
    dout_ptr: ImmutKernelPtr[dtype],
    batch_size_arg: Int64,
    seq_len_arg: Int64,
    channels_arg: Int64,
) -> None:
    var batch_size = Int(batch_size_arg)
    var seq_len = Int(seq_len_arg)
    var channels = Int(channels_arg)
    # GPU-only kernel (no shared CPU helper): c = tile_base + tid*width is
    # provably width-aligned (tile_base a multiple of c_per_block=BLOCK_SIZE*
    # width). `aligned` (comptime): True additionally requires
    # channels % width == 0 (checked on the host), which makes both
    # (b*seq_len+t)*channels + c and t*channels + c provably aligned too.
    # False (odd channels, e.g. the equivalence suite's 33) falls back to a
    # fully scalar sweep — channels isn't a multiple of width there, so
    # t*channels + c isn't provably aligned even though c itself is.
    var t = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var c_per_block = BLOCK_SIZE * width
    comptime align = align_of[SIMD[dtype, width]]()

    comptime if aligned:
        for tile_base in range(0, channels, c_per_block):
            var c = tile_base + tid * width
            if c >= channels:
                break

            if c + width <= channels:
                var accum = SIMD[DType.float32, width](0.0)
                for b in range(batch_size):
                    var dout_val = (
                        (
                            dout_ptr.unsafe_offset(
                                (b * seq_len + t) * channels
                            ).unsafe_offset(c)
                        )
                        .unsafe_load[width=width, alignment=align]()
                        .cast[DType.float32]()
                    )
                    accum += dout_val

                var offset = t * channels + c
                var prev_dwpe = (
                    (dwpe_ptr.unsafe_offset(offset))
                    .unsafe_load[width=width, alignment=align]()
                    .cast[DType.float32]()
                )
                (dwpe_ptr.unsafe_offset(offset)).unsafe_store[
                    width=width, alignment=align
                ]((prev_dwpe + accum).cast[dtype]())
            else:
                for col in range(c, channels):
                    var accum = Scalar[DType.float32](0.0)
                    for b in range(batch_size):
                        var dout_val = dout_ptr[
                            unsafe_offset=(b * seq_len + t) * channels + col
                        ].cast[DType.float32]()
                        accum += dout_val

                    var offset = t * channels + col
                    var prev_dwpe = dwpe_ptr[unsafe_offset=offset].cast[
                        DType.float32
                    ]()
                    dwpe_ptr[unsafe_offset=offset] = (prev_dwpe + accum).cast[
                        dtype
                    ]()
    else:
        for tile_base in range(0, channels, BLOCK_SIZE):
            var col = tile_base + tid
            if col >= channels:
                break
            var accum = Scalar[DType.float32](0.0)
            for b in range(batch_size):
                var dout_val = dout_ptr[
                    unsafe_offset=(b * seq_len + t) * channels + col
                ].cast[DType.float32]()
                accum += dout_val

            var offset = t * channels + col
            var prev_dwpe = dwpe_ptr[unsafe_offset=offset].cast[DType.float32]()
            dwpe_ptr[unsafe_offset=offset] = (prev_dwpe + accum).cast[dtype]()


def encoder_bwd[
    dtype: DType,
    target: StaticString,
](
    dwte_ptr: MutKernelPtr[dtype],
    dwpe_ptr: MutKernelPtr[dtype],
    bucket_info_ptr: ImmutKernelPtr[DType.int32],
    workload_indices_ptr: ImmutKernelPtr[DType.int32],
    dout_ptr: ImmutKernelPtr[dtype],
    num_buckets: Int,
    batch_size: Int,
    seq_len: Int,
    channels: Int,
    ctx: DeviceContext,
    include_wpe: Bool = True,
) raises:
    # `include_wpe=False` computes only the wte half. The row-sparse encoder
    # backward calls this once per row-chunk, and dwpe does not depend on the
    # chunk at all — computing it every chunk would accumulate it N_chunks
    # times. Chunk 0 takes it; the rest skip it.
    comptime if is_cpu[target]():
        comptime width = simd_width_of[dtype]()
        # An empty bucket list is normal, not degenerate: the row-sparse
        # backward walks the UNION of every rank's rows, so a rank whose batch
        # contributed nothing to this chunk legitimately has zero buckets and
        # must still reach the collective with a zeroed pool. Guard it here the
        # way the GPU path below already does — `wte_backward_cpu` divides by a
        # worker count derived from `num_buckets`, so falling through with zero
        # divides by zero.
        if num_buckets > 0:
            wte_backward_cpu[dtype, width](
                dwte_ptr,
                bucket_info_ptr,
                workload_indices_ptr,
                dout_ptr,
                num_buckets,
                channels,
            )
        if include_wpe:
            wpe_backward_cpu[dtype, width](
                dwpe_ptr,
                dout_ptr,
                batch_size,
                seq_len,
                channels,
            )
    elif is_gpu[target]():
        comptime BLOCK_SIZE = 256
        # The wte kernel must run at the bucket builder's width; the wpe
        # kernel shares it.
        comptime width = WTE_BWD_SIMD_WIDTH
        var device_ctx = ctx
        # Dispatch aligned vs. scalar-fallback kernels at the host; see
        # wte_backward_gpu_kernel/wpe_backward_gpu_kernel's docstrings.
        var aligned = is_aligned[dtype, width](channels)

        if num_buckets > 0:
            if aligned:
                comptime wte_kernel = wte_backward_gpu_kernel[
                    dtype, BLOCK_SIZE, width, aligned=True
                ]
                var wte_compiled = device_ctx.compile_function[wte_kernel]()
                device_ctx.enqueue_function(
                    wte_compiled,
                    dwte_ptr,
                    bucket_info_ptr,
                    workload_indices_ptr,
                    dout_ptr,
                    Int64(channels),
                    grid_dim=(num_buckets,),
                    block_dim=(BLOCK_SIZE,),
                )
            else:
                comptime wte_kernel_u = wte_backward_gpu_kernel[
                    dtype, BLOCK_SIZE, width, aligned=False
                ]
                var wte_compiled_u = device_ctx.compile_function[wte_kernel_u]()
                device_ctx.enqueue_function(
                    wte_compiled_u,
                    dwte_ptr,
                    bucket_info_ptr,
                    workload_indices_ptr,
                    dout_ptr,
                    Int64(channels),
                    grid_dim=(num_buckets,),
                    block_dim=(BLOCK_SIZE,),
                )

        if seq_len > 0 and include_wpe:
            if aligned:
                comptime wpe_kernel = wpe_backward_gpu_kernel[
                    dtype, BLOCK_SIZE, width, aligned=True
                ]
                var wpe_compiled = device_ctx.compile_function[wpe_kernel]()
                device_ctx.enqueue_function(
                    wpe_compiled,
                    dwpe_ptr,
                    dout_ptr,
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    grid_dim=(seq_len,),
                    block_dim=(BLOCK_SIZE,),
                )
            else:
                comptime wpe_kernel_u = wpe_backward_gpu_kernel[
                    dtype, BLOCK_SIZE, width, aligned=False
                ]
                var wpe_compiled_u = device_ctx.compile_function[wpe_kernel_u]()
                device_ctx.enqueue_function(
                    wpe_compiled_u,
                    dwpe_ptr,
                    dout_ptr,
                    Int64(batch_size),
                    Int64(seq_len),
                    Int64(channels),
                    grid_dim=(seq_len,),
                    block_dim=(BLOCK_SIZE,),
                )
    else:
        raise Error("Invalid target")


@register("encoder_bwd")
struct EncoderBwd:
    @staticmethod
    def execute(
        dwte_arg: Some[MutableInput & TileTensorable],
        dwpe_arg: Some[MutableInput & TileTensorable],
        bucket_info_arg: Some[Input & TileTensorable],
        workload_indices_arg: Some[Input & TileTensorable],
        dout_arg: Some[Input & TileTensorable],
        num_buckets: Int64,
        batch_size: Int64,
        seq_len: Int64,
        channels: Int64,
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(dwte_arg).dtype
        var dwte = as_mutable_tensor[dtype, 2](dwte_arg)
        var dwpe = as_mutable_tensor[dtype, 2](dwpe_arg)
        var bucket_info = as_input_tensor[DType.int32, 2](bucket_info_arg)
        var workload_indices = as_input_tensor[DType.int32, 1](
            workload_indices_arg
        )
        var dout = as_input_tensor[dtype, 3](dout_arg)
        comptime target = ctx_target_name[ctx.target]()
        if dwte.size() != Int(dwte.shape()[0]) * Int(channels):
            raise Error("dwte size mismatch")
        if dwpe.size() != Int(seq_len * channels):
            raise Error("dwpe size mismatch")
        if bucket_info.size() != Int(num_buckets * 4):
            raise Error("bucket_info size mismatch")
        if dout.size() != Int(batch_size * seq_len * channels):
            raise Error("dout size mismatch")

        encoder_bwd[dtype, target](
            dwte.unsafe_ptr(),
            dwpe.unsafe_ptr(),
            bucket_info.unsafe_ptr(),
            workload_indices.unsafe_ptr(),
            dout.unsafe_ptr(),
            Int(num_buckets),
            Int(batch_size),
            Int(seq_len),
            Int(channels),
            ctx,
        )
