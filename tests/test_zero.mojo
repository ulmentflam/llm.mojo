from _gpu_test_common import HAS_TEST_GPU
from std.collections import Array

from llmm.vendor import CPU_CTX_TARGET
from max.gpu.host import DeviceContext
from std.sys.info import size_of
from llmm.vendor import has_nvidia_gpu_accelerator
from max.algorithm import sync_parallelize
from layout.layout import row_major


from llmm.zero import (
    ZeroContext,
    ShardedParameter,
    CpuCoordinator,
)


from std.testing import TestSuite, assert_almost_equal, assert_equal
from llmm.memory import heap_alloc


# ===----------------------------------------------------------------------=== #
# Single-rank tests (world_size=1)
# ===----------------------------------------------------------------------=== #


def test_single_cpu_allreduce() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var z_ctx = ZeroContext["cpu", 1, CPU_CTX_TARGET](
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    comptime DTYPE = DType.float32
    comptime size = 64

    var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)

    var host_in_ptr = host_in.unsafe_ptr()
    var host_out_ptr = host_out.unsafe_ptr()
    for i in range(size):
        host_in_ptr[unsafe_offset=i] = 4.2
        host_out_ptr[unsafe_offset=i] = 0.0

    var buf = ctx.enqueue_create_buffer[DTYPE](size)
    buf.enqueue_copy_from(host_in)
    ctx.synchronize()

    z_ctx.allreduce[DTYPE](
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        size,
    )
    ctx.synchronize()

    buf.enqueue_copy_to(host_out)
    ctx.synchronize()

    for i in range(size):
        assert_almost_equal[DTYPE](
            host_out_ptr[unsafe_offset=i], 4.2, atol=1e-6
        )


def test_single_cpu_reducescatter() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var z_ctx = ZeroContext["cpu", 1, CPU_CTX_TARGET](
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    comptime DTYPE = DType.float32
    comptime size = 64

    var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)

    var host_in_ptr = host_in.unsafe_ptr()
    var host_out_ptr = host_out.unsafe_ptr()
    for i in range(size):
        host_in_ptr[unsafe_offset=i] = 1.5
        host_out_ptr[unsafe_offset=i] = 0.0

    var in_buf = ctx.enqueue_create_buffer[DTYPE](size)
    var out_buf = ctx.enqueue_create_buffer[DTYPE](size)

    in_buf.enqueue_copy_from(host_in)
    out_buf.enqueue_copy_from(host_out)
    ctx.synchronize()

    z_ctx.reducescatter[DTYPE](
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            in_buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            out_buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        size,
    )
    ctx.synchronize()

    out_buf.enqueue_copy_to(host_out)
    ctx.synchronize()

    for i in range(size):
        assert_almost_equal[DTYPE](
            host_out_ptr[unsafe_offset=i], 1.5, atol=1e-6
        )


def test_single_cpu_allgather() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var z_ctx = ZeroContext["cpu", 1, CPU_CTX_TARGET](
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    comptime DTYPE = DType.float32
    comptime size = 32

    var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)

    var host_in_ptr = host_in.unsafe_ptr()
    var host_out_ptr = host_out.unsafe_ptr()
    for i in range(size):
        host_in_ptr[unsafe_offset=i] = 8.8
        host_out_ptr[unsafe_offset=i] = 0.0

    var buf = ctx.enqueue_create_buffer[DTYPE](size)
    buf.enqueue_copy_from(host_in)
    ctx.synchronize()

    z_ctx.allgather[DTYPE](
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        size,
    )
    ctx.synchronize()

    buf.enqueue_copy_to(host_out)
    ctx.synchronize()

    for i in range(size):
        assert_almost_equal[DTYPE](
            host_out_ptr[unsafe_offset=i], 8.8, atol=1e-6
        )


def test_sharded_parameter_gather_cpu() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    var z_ctx = ZeroContext["cpu", 1, CPU_CTX_TARGET](
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    comptime DTYPE = DType.float32
    comptime size = 64

    var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_in_ptr = host_in.unsafe_ptr()
    var host_out_ptr = host_out.unsafe_ptr()
    for i in range(size):
        host_in_ptr[unsafe_offset=i] = 7.5
        host_out_ptr[unsafe_offset=i] = 0.0

    var param = ShardedParameter[DTYPE, 1, "cpu"](size, ctx)
    param.sharded_buffer.enqueue_copy_from(host_in)
    ctx.synchronize()

    var all_sharded = Array[Pointer[Scalar[DTYPE], MutUntrackedOrigin], 1](
        uninitialized=True
    )
    all_sharded[0] = param.sharded_buffer.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    comptime in_layout = row_major(1, size)
    comptime out_layout = row_major(1, size)

    var full = param.gather[type_of(in_layout), type_of(out_layout)](
        z_ctx, all_sharded, in_layout, out_layout
    )

    full.enqueue_copy_to(host_out)
    ctx.synchronize()

    for i in range(size):
        assert_almost_equal[DTYPE](
            host_out_ptr[unsafe_offset=i], 7.5, atol=1e-6
        )


def _gpu_body_sharded_parameter_gather_gpu[on: Bool]() raises:
    if not has_nvidia_gpu_accelerator():
        return
    var ctx = DeviceContext()
    var z_ctx = ZeroContext[target="gpu"](
        rank=0,
        zero_stage=0,
        ctx=ctx,
    )

    comptime DTYPE = DType.float32
    comptime size = 64

    var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
    var host_in_ptr = host_in.unsafe_ptr()
    var host_out_ptr = host_out.unsafe_ptr()
    for i in range(size):
        host_in_ptr[unsafe_offset=i] = 9.9
        host_out_ptr[unsafe_offset=i] = 0.0

    var param = ShardedParameter[DTYPE, 1, "gpu"](size, ctx)
    param.sharded_buffer.enqueue_copy_from(host_in)
    ctx.synchronize()

    var all_sharded = Array[Pointer[Scalar[DTYPE], MutUntrackedOrigin], 1](
        uninitialized=True
    )
    all_sharded[0] = param.sharded_buffer.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    comptime in_layout = row_major(1, size)
    comptime out_layout = row_major(1, size)

    var full = param.gather[type_of(in_layout), type_of(out_layout)](
        z_ctx, all_sharded, in_layout, out_layout
    )

    full.enqueue_copy_to(host_out)
    ctx.synchronize()

    for i in range(size):
        assert_almost_equal[DTYPE](
            host_out_ptr[unsafe_offset=i], 9.9, atol=1e-6
        )


# ===----------------------------------------------------------------------=== #
# Multi-rank CPU tests using sync_parallelize
# ===----------------------------------------------------------------------=== #


def test_sharded_parameter_gather_gpu() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_sharded_parameter_gather_gpu[True]()
    else:
        print(
            "SKIP tests/test_zero.mojo::test_sharded_parameter_gather_gpu:"
            " needs an NVIDIA or Apple GPU"
        )


def test_rank_failure_aborts_peers_instead_of_hanging() raises:
    """A rank that leaves must break its peers out, not strand them forever.

    THIS IS A LIVENESS TEST, and it is the only one in the suite. Every other
    test here asserts a value; this one asserts that the process reaches the
    assertion at all. It exists because the failure it guards has no output:
    `CpuBarrier.wait` used to spin on `sched_yield` with no exit condition
    besides the arrival it was waiting for, so one rank raising turned into
    every peer spinning until something external killed the process. The
    originating error was a printed line nobody was reading; what you actually
    observed was a wedged job with idle devices and one hot core.

    That shape was live in production, not just in tests: both per-rank
    handlers in train_gpt2.mojo (the CPU and GPU multi-rank dispatch) caught
    the exception, printed "Rank N failed", and returned -- leaving the other
    six ranks of a 7-rank run rendezvousing with a cohort permanently one
    short.

    Rank 0 here fails deliberately and aborts. Ranks 1-3 must each raise out
    of `wait()` rather than spin. If this test regresses it does not fail --
    it hangs, and `make test-mojo` reports it as a per-file timeout.

    VALIDATED BOTH WAYS. With the fix: PASS in 0.241s. With both abort checks
    in `CpuBarrier.wait` neutered to `if False:` -- the flag still set, just
    ignored, i.e. the exact pre-fix behaviour -- the rebuilt binary never
    returns and had to be killed at a 120s cap. That is the whole point of
    the test: the regression it guards is not a wrong answer, it is no
    answer.
    """
    comptime WORLD_SIZE = 4
    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    # Per rank: 1 == returned normally, 2 == raised out of the barrier.
    var outcome = heap_alloc[Int](WORLD_SIZE)
    for r in range(WORLD_SIZE):
        outcome[unsafe_offset=r] = 0

    def _run_rank(rank: Int) {imm}:
        if rank == 0:
            # Stand-in for any real per-rank failure: a GPU context that will
            # not initialise, a kernel that fails to compile, an OOM.
            cpu_coord_ptr[].abort()
            outcome[unsafe_offset=0] = 1
            return
        try:
            cpu_coord_ptr[].barrier1[].wait()
            outcome[unsafe_offset=rank] = 1
        except:
            outcome[unsafe_offset=rank] = 2

    sync_parallelize(_run_rank, WORLD_SIZE)

    assert_equal(outcome[unsafe_offset=0], 1)
    for r in range(1, WORLD_SIZE):
        assert_equal(outcome[unsafe_offset=r], 2)

    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()
    outcome.unsafe_free()


def test_barrier_does_not_strand_parked_asyncrt_work() raises:
    """Second liveness test: every rank present, nobody aborts, still a hang.

    The shape of every `test_multi_cpu_*` rank body: shared CPU DeviceContext
    traffic, `ctx.synchronize()`, then the coordinator's barriers. Ranks are
    AsyncRT worker tasks. A rank whose synchronize completes a PEER's work
    gets that peer's wakeup queued on its own non-stealable local task list;
    if it then spins in `CpuBarrier.wait` without re-entering the runtime, the
    peer sleeps in synchronize forever and the barrier never fills. See
    `_pump_asyncrt_worker` in llmm/zero.mojo and docs/ai/test_zero_hang.md.

    The single-shot tests hit this in about 6% of runs, and only under
    load. Looping the pattern makes it near-certain. Built against the pre-fix
    llmm/zero.mojo, this test hung in 10/10 runs on an idle box (20 s cap).
    Fixed, the whole file takes about 1.4 s idle. Under heavy
    oversubscription it slows to tens of seconds, but it does not stall.

    FAILS LOUDLY INSTEAD OF HANGING. The pump depends on undocumented runtime
    behaviour (a worker waiting in `synchronize` drains its local task list),
    so a Mojo/MAX upgrade can break it without a compile error. The barriers
    here carry a 60 s timeout: a stranded rank's peer raises out of the
    barrier, its worker returns to the run loop and so delivers the parked
    wakeup, every rank exits, and the test fails naming
    docs/ai/test_zero_hang.md -- in about a minute, not at the 45-minute
    per-file timeout. Checked against a build with the pump removed: it
    failed this way rather than hanging.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime ITERS = 500
    # Far above any legitimate wait here (a whole loaded iteration is well
    # under a second), far below the per-file timeout.
    comptime BARRIER_TIMEOUT_NS = 60 * 1_000_000_000
    var failures = heap_alloc[Int](1)
    failures[] = 0

    for _ in range(ITERS):
        var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
        cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE, BARRIER_TIMEOUT_NS)

        def _run_rank(rank: Int) {imm}:
            try:
                var buf = ctx.enqueue_create_buffer[DType.float32](64)
                var host = ctx.enqueue_create_host_buffer[DType.float32](64)
                buf.enqueue_copy_from(host)
                buf.enqueue_fill(Float32(rank))
                ctx.synchronize()
                cpu_coord_ptr[].barrier1[].wait()
                cpu_coord_ptr[].barrier2[].wait()
            except e:
                print("rank", rank, "error:", e)
                failures[] = 1
                cpu_coord_ptr[].abort()

        sync_parallelize(_run_rank, WORLD_SIZE)
        cpu_coord_ptr[].free()
        cpu_coord_ptr.unsafe_free()
        if failures[] != 0:
            failures.unsafe_free()
            raise Error(
                "a rank failed or timed out in the barrier; see the rank"
                " errors above and docs/ai/test_zero_hang.md"
            )
    failures.unsafe_free()


def test_multi_cpu_allreduce() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime size = 64

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    var rank_inputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)
    var rank_outputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)

    for r in range(WORLD_SIZE):
        for i in range(size):
            rank_inputs[unsafe_offset=r * size + i] = Float32(r + 1)
            rank_outputs[unsafe_offset=r * size + i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=0,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            var input_ptr = rank_inputs.unsafe_offset(rank * size)
            var output_ptr = rank_outputs.unsafe_offset(rank * size)

            var buf = ctx.enqueue_create_buffer[DTYPE](size)
            var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
            for j in range(size):
                host_in.unsafe_ptr()[unsafe_offset=j] = input_ptr[
                    unsafe_offset=j
                ]
            buf.enqueue_copy_from(host_in)
            ctx.synchronize()

            z_ctx.allreduce[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                size,
            )
            ctx.synchronize()

            var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
            buf.enqueue_copy_to(host_out)
            ctx.synchronize()

            for j in range(size):
                output_ptr[unsafe_offset=j] = host_out.unsafe_ptr()[
                    unsafe_offset=j
                ]

        except e:
            print("allreduce rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for i in range(size):
            assert_almost_equal[DTYPE](
                rank_outputs[unsafe_offset=r * size + i], 10.0, atol=1e-6
            )

    rank_inputs.unsafe_free()
    rank_outputs.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_cpu_reducescatter() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime size = 64
    comptime sharded_size = size // WORLD_SIZE

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    var rank_inputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)
    var rank_outputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * sharded_size)

    for r in range(WORLD_SIZE):
        for i in range(size):
            rank_inputs[unsafe_offset=r * size + i] = Float32(r + 1)
        for i in range(sharded_size):
            rank_outputs[unsafe_offset=r * sharded_size + i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=0,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            var input_ptr = rank_inputs.unsafe_offset(rank * size)
            var output_ptr = rank_outputs.unsafe_offset(rank * sharded_size)

            var in_buf = ctx.enqueue_create_buffer[DTYPE](size)
            var out_buf = ctx.enqueue_create_buffer[DTYPE](sharded_size)

            var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
            for j in range(size):
                host_in.unsafe_ptr()[unsafe_offset=j] = input_ptr[
                    unsafe_offset=j
                ]
            in_buf.enqueue_copy_from(host_in)
            ctx.synchronize()

            z_ctx.reducescatter[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    in_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    out_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                sharded_size,
            )
            ctx.synchronize()

            var host_out = ctx.enqueue_create_host_buffer[DTYPE](sharded_size)
            out_buf.enqueue_copy_to(host_out)
            ctx.synchronize()

            for j in range(sharded_size):
                output_ptr[unsafe_offset=j] = host_out.unsafe_ptr()[
                    unsafe_offset=j
                ]

        except e:
            print("reducescatter rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for i in range(sharded_size):
            assert_almost_equal[DTYPE](
                rank_outputs[unsafe_offset=r * sharded_size + i],
                10.0,
                atol=1e-6,
            )

    rank_inputs.unsafe_free()
    rank_outputs.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_cpu_reducescatter_inplace() raises:
    """In-place reduce-scatter (the ZeRO-2/3 gradient path): rank r's OWN slice
    [r*shard, (r+1)*shard) of its full buffer is overwritten with the cross-rank
    sum; every other slice keeps this rank's local value. This is what lets the
    optimizer read its reduced gradient shard from grads_memory + rank*shard
    without a separate shard buffer.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime size = 64
    comptime sharded_size = size // WORLD_SIZE

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    # Each rank's full buffer holds the constant (r+1) everywhere.
    var rank_bufs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)
    for r in range(WORLD_SIZE):
        for i in range(size):
            rank_bufs[unsafe_offset=r * size + i] = Float32(r + 1)

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=2,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            var host_ptr = rank_bufs.unsafe_offset(rank * size)
            var buf = ctx.enqueue_create_buffer[DTYPE](size)
            var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
            for j in range(size):
                host_in.unsafe_ptr()[unsafe_offset=j] = host_ptr[
                    unsafe_offset=j
                ]
            buf.enqueue_copy_from(host_in)
            ctx.synchronize()

            z_ctx.reducescatter_inplace[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                size,
            )
            ctx.synchronize()

            var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
            buf.enqueue_copy_to(host_out)
            ctx.synchronize()
            for j in range(size):
                host_ptr[unsafe_offset=j] = host_out.unsafe_ptr()[
                    unsafe_offset=j
                ]

        except e:
            print("reducescatter_inplace rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    # Sum over ranks of (r+1) == 1+2+3+4 == 10.
    for r in range(WORLD_SIZE):
        for k in range(WORLD_SIZE):
            var expected = Float32(10.0) if k == r else Float32(r + 1)
            for i in range(sharded_size):
                assert_almost_equal[DTYPE](
                    rank_bufs[unsafe_offset=r * size + k * sharded_size + i],
                    expected,
                    atol=1e-6,
                )

    rank_bufs.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_cpu_reducescatter_buckets() raises:
    """Bucketed reduce-scatter (the ZeRO-2/3 backward-bucketing path): buckets
    living contiguously in a per-rank pool but destined for SCATTERED global
    flat ranges are cross-rank summed and land, per element, in the owning
    rank's shard accumulator. Mirrors the tensor-major GPT-2 layout, where a
    layer's gradient tensors sit at far-apart flat offsets but are produced
    together into one pool.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime opt = 16
    comptime padded = opt * WORLD_SIZE  # 64

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    # Two buckets: bucket 0 -> flat [0,16) (rank 0's shard), bucket 1 ->
    # flat [40,56) (spans ranks 2 and 3). The pool holds them back to back.
    # A third bucket -> flat [16,20) (start of rank 1's shard).
    comptime B0_LEN = 16
    comptime B1_LEN = 16
    comptime B2_LEN = 4
    comptime POOL = B0_LEN + B1_LEN + B2_LEN
    var dest = List[Int]()
    dest.append(0)
    dest.append(40)
    dest.append(16)
    var poff = List[Int]()
    poff.append(0)
    poff.append(B0_LEN)
    poff.append(B0_LEN + B1_LEN)
    var lens = List[Int]()
    lens.append(B0_LEN)
    lens.append(B1_LEN)
    lens.append(B2_LEN)

    var rank_shards = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * opt)
    for i in range(WORLD_SIZE * opt):
        rank_shards[unsafe_offset=i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank, zero_stage=2, ctx=ctx, cpu_coord=cpu_coord_ptr
            )
            var pool = ctx.enqueue_create_buffer[DTYPE](POOL)
            var host_pool = ctx.enqueue_create_host_buffer[DTYPE](POOL)
            # pool element value == (rank+1) * (global_flat_index + 1)
            for b in range(len(dest)):
                for j in range(lens[b]):
                    host_pool.unsafe_ptr()[unsafe_offset=poff[b] + j] = Float32(
                        (rank + 1) * (dest[b] + j + 1)
                    )
            pool.enqueue_copy_from(host_pool)
            var shard = ctx.enqueue_create_buffer[DTYPE](opt)
            shard.enqueue_fill(Float32(0.0))
            ctx.synchronize()

            z_ctx.reducescatter_buckets[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    pool.unsafe_ptr().as_unsafe_any_origin()
                ),
                dest,
                poff,
                lens,
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    shard.unsafe_ptr().as_unsafe_any_origin()
                ),
                opt,
            )
            ctx.synchronize()
            var host_shard = ctx.enqueue_create_host_buffer[DTYPE](opt)
            shard.enqueue_copy_to(host_shard)
            ctx.synchronize()
            for j in range(opt):
                rank_shards[
                    unsafe_offset=rank * opt + j
                ] = host_shard.unsafe_ptr()[unsafe_offset=j]
        except e:
            print("reducescatter_buckets rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    # Expected: for each global flat index f covered by a bucket, the owning
    # rank's shard[f - r*opt] == sum_k (k+1)*(f+1) == 10*(f+1). Uncovered
    # indices stay 0. Covered flats: [0,16), [16,20), [40,56).
    def _covered(f: Int) {imm} -> Bool:
        return (f < 20) or (f >= 40 and f < 56)

    for r in range(WORLD_SIZE):
        for j in range(opt):
            var f = r * opt + j
            var expected = Float32(10 * (f + 1)) if _covered(f) else Float32(
                0.0
            )
            assert_almost_equal[DTYPE](
                rank_shards[unsafe_offset=r * opt + j], expected, atol=1e-4
            )

    rank_shards.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_cpu_allgather() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime sharded_size = 16
    comptime size = sharded_size * WORLD_SIZE

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    var rank_inputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * sharded_size)
    var rank_outputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)

    for r in range(WORLD_SIZE):
        for i in range(sharded_size):
            rank_inputs[unsafe_offset=r * sharded_size + i] = Float32(r + 1)
        for i in range(size):
            rank_outputs[unsafe_offset=r * size + i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=0,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            var input_ptr = rank_inputs.unsafe_offset(rank * sharded_size)
            var output_ptr = rank_outputs.unsafe_offset(rank * size)

            var buf = ctx.enqueue_create_buffer[DTYPE](size)
            var host_in = ctx.enqueue_create_host_buffer[DTYPE](size)
            for j in range(size):
                host_in.unsafe_ptr()[unsafe_offset=j] = 0.0
            var offset = rank * sharded_size
            for j in range(sharded_size):
                host_in.unsafe_ptr()[unsafe_offset=offset + j] = input_ptr[
                    unsafe_offset=j
                ]

            buf.enqueue_copy_from(host_in)
            ctx.synchronize()

            z_ctx.allgather[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                sharded_size,
            )
            ctx.synchronize()

            var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
            buf.enqueue_copy_to(host_out)
            ctx.synchronize()

            for j in range(size):
                output_ptr[unsafe_offset=j] = host_out.unsafe_ptr()[
                    unsafe_offset=j
                ]

        except e:
            print("allgather rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for k in range(WORLD_SIZE):
            var offset = k * sharded_size
            for i in range(sharded_size):
                if (
                    abs(
                        Float64(
                            rank_outputs[unsafe_offset=r * size + offset + i]
                        )
                        - Float64(k + 1)
                    )
                    > 1e-6
                ):
                    print(
                        "ALLGATHER MISMATCH at rank",
                        r,
                        "k",
                        k,
                        "index",
                        offset + i,
                        "got",
                        rank_outputs[unsafe_offset=r * size + offset + i],
                        "expected",
                        Float32(k + 1),
                    )
                assert_almost_equal[DTYPE](
                    rank_outputs[unsafe_offset=r * size + offset + i],
                    Float32(k + 1),
                    atol=1e-6,
                )

    rank_inputs.unsafe_free()
    rank_outputs.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_sharded_parameter_gather_cpu() raises:
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime size = 64
    comptime sharded_size = size // WORLD_SIZE

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    var rank_inputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * sharded_size)
    var rank_outputs = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)

    for r in range(WORLD_SIZE):
        for i in range(sharded_size):
            rank_inputs[unsafe_offset=r * sharded_size + i] = Float32(r + 1)
        for i in range(size):
            rank_outputs[unsafe_offset=r * size + i] = 0.0

    var shared_ptrs = heap_alloc[Pointer[Scalar[DTYPE], MutUntrackedOrigin]](
        WORLD_SIZE
    )

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=0,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            var input_ptr = rank_inputs.unsafe_offset(rank * sharded_size)
            var output_ptr = rank_outputs.unsafe_offset(rank * size)

            var host_in = ctx.enqueue_create_host_buffer[DTYPE](sharded_size)
            for j in range(sharded_size):
                host_in.unsafe_ptr()[unsafe_offset=j] = input_ptr[
                    unsafe_offset=j
                ]

            var param = ShardedParameter[DTYPE, WORLD_SIZE, "cpu"](size, ctx)
            param.sharded_buffer.enqueue_copy_from(host_in)
            ctx.synchronize()

            shared_ptrs[
                unsafe_offset=rank
            ] = param.sharded_buffer.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            z_ctx.cpu_coordinator_ptr.value()[].barrier2[].wait()

            var all_sharded = Array[
                Pointer[Scalar[DTYPE], MutUntrackedOrigin], WORLD_SIZE
            ](uninitialized=True)
            for k in range(WORLD_SIZE):
                all_sharded[k] = shared_ptrs[unsafe_offset=k]

            comptime in_layout = row_major(1, sharded_size)
            comptime out_layout = row_major(1, size)

            var full = param.gather[type_of(in_layout), type_of(out_layout)](
                z_ctx, all_sharded, in_layout, out_layout
            )

            var host_out = ctx.enqueue_create_host_buffer[DTYPE](size)
            full.enqueue_copy_to(host_out)
            ctx.synchronize()

            for j in range(size):
                output_ptr[unsafe_offset=j] = host_out.unsafe_ptr()[
                    unsafe_offset=j
                ]

        except e:
            print("sharded parameter gather rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for k in range(WORLD_SIZE):
            var offset = k * sharded_size
            for i in range(sharded_size):
                assert_almost_equal[DTYPE](
                    rank_outputs[unsafe_offset=r * size + offset + i],
                    Float32(k + 1),
                    atol=1e-6,
                )

    shared_ptrs.unsafe_free()
    rank_inputs.unsafe_free()
    rank_outputs.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


# ===----------------------------------------------------------------------=== #
# Multi-rank GPU tests (staged-copy collectives; 2 NVIDIA GPUs required)
# ===----------------------------------------------------------------------=== #


# Every `return False` here announces itself. test_multi_gpu_collectives is
# the ONLY test in the repo that drives the real GPU collectives (allreduce,
# reducescatter, allgather, reducescatter_buckets), so when it opts out the
# suite still reports 13/13 PASS while the collectives went completely
# untested. A silent skip therefore manufactures a false green: on a 1-GPU
# box a fully green test_zero.mojo proves nothing about ZeRO's cross-rank
# paths. The skip stays a skip (single-GPU boxes are legitimate), but it can
# no longer be mistaken for coverage: main() marks the test SKIPPED through
# `TestSuite.skip`, so the summary line reports it as skipped instead of
# passed, and this banner names the reason for anyone reading full output.
def _gpu_multirank_available[on: Bool](need: Int) raises -> Bool:
    if not has_nvidia_gpu_accelerator():
        print(
            "SKIP tests/test_zero.mojo::test_multi_gpu_collectives: no NVIDIA"
            " GPU accelerator - GPU collectives NOT exercised"
        )
        return False
    if DeviceContext.number_of_devices() < need:
        print(
            (
                "SKIP tests/test_zero.mojo::test_multi_gpu_collectives:"
                " requires >="
                + String(need)
                + " GPUs, found"
            ),
            DeviceContext.number_of_devices(),
            "- GPU collectives NOT exercised",
        )
        return False
    # A driver-faulted GPU ("GPU requires reset") can shrink the usable
    # ordinal range below number_of_devices(); probe both devices for real.
    try:
        for d in range(need):
            var c = DeviceContext(device_id=d)
            var b = c.enqueue_create_buffer[DType.float32](4)
            b.enqueue_fill(Float32(0.0))
            c.synchronize()
        return True
    except:
        print(
            "SKIP tests/test_zero.mojo::test_multi_gpu_collectives: device"
            " probe failed (driver-faulted GPU?) - GPU collectives NOT"
            " exercised"
        )
        return False


def _run_gpu_collectives[WORLD_SIZE: Int]() raises:
    """Drive all three staged-copy GPU collectives end to end at N ranks.

    Exercises per-rank DeviceContext(device_id=rank), coordinator pointer
    exchange, cross-device staged copies, and the fp32-accumulate add
    kernel — allreduce, reducescatter, and allgather sequentially inside
    ONE rank-thread session. A single combined test (not three) on
    purpose: every extra GPU test pays a full CUDA context-init per rank,
    which on a degraded driver (e.g. a co-resident faulted GPU) runs into
    minutes and pushed this file past make test-mojo's 600 s per-file
    timeout when the ops were separate tests.
    """
    comptime DTYPE = DType.float32
    comptime shard = 64
    comptime size = shard * WORLD_SIZE
    # Rank r contributes (r+1) to every sum, so a reduced element is
    # sum_{r=1..N} r times the per-index factor. This used to be the
    # literal 3, which is 1+2 -- N=2 baked into every expectation.
    comptime RANK_SUM = WORLD_SIZE * (WORLD_SIZE + 1) // 2

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    # Per-op snapshots, indexed [rank*len + j]:
    #   ar_out    — full buffer after allreduce
    #   rs_shard  — shard output after reducescatter
    #   ag_out    — full buffer after allgather
    var ar_out = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)
    var rs_shard = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * shard)
    var rs_ip_out = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)
    var rsb_shard = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * shard)
    var ag_out = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * size)

    # reducescatter_buckets legs: two buckets in a contiguous pool mapping to
    # SCATTERED global flat ranges — bucket A -> flat [0,32) (rank 0's shard),
    # bucket B -> flat [48,80) (spans rank 0's tail and rank 1's head). This is
    # the ZeRO-2/3 backward-bucketing path; it exercises the staged-copy GPU
    # reduce with a partial bucket/shard overlap. Pool value == (r+1)*(f+1).
    comptime BA_LEN = 32
    comptime BB_LEN = 32
    comptime BPOOL = BA_LEN + BB_LEN
    var bdest = List[Int]()
    bdest.append(0)
    bdest.append(48)
    var bpoff = List[Int]()
    bpoff.append(0)
    bpoff.append(BA_LEN)
    var blens = List[Int]()
    blens.append(BA_LEN)
    blens.append(BB_LEN)

    def _run_rank(rank: Int) {imm}:
        try:
            var ctx = DeviceContext(device_id=rank)
            var z_ctx = ZeroContext["gpu", WORLD_SIZE](
                rank=rank,
                zero_stage=1,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )
            z_ctx.ensure_comm_setup(shard * size_of[Scalar[DTYPE]]())

            var host = ctx.enqueue_create_host_buffer[DTYPE](size)
            var host_s = ctx.enqueue_create_host_buffer[DTYPE](shard)
            var buf = ctx.enqueue_create_buffer[DTYPE](size)
            var shard_buf = ctx.enqueue_create_buffer[DTYPE](shard)
            var buf_ptr = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                buf.unsafe_ptr().as_unsafe_any_origin()
            )
            var shard_ptr = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                shard_buf.unsafe_ptr().as_unsafe_any_origin()
            )

            # ---- allreduce: rank r's element j = (r+1)*(j+1) ----
            for j in range(size):
                host[j] = Float32((rank + 1) * (j + 1))
            buf.enqueue_copy_from(host)
            ctx.synchronize()
            z_ctx.allreduce[DTYPE](buf_ptr, size)
            buf.enqueue_copy_to(host)
            ctx.synchronize()
            for j in range(size):
                ar_out[unsafe_offset=rank * size + j] = host[j]

            # ---- reducescatter: same inputs, shard output ----
            for j in range(size):
                host[j] = Float32((rank + 1) * (j + 1))
            buf.enqueue_copy_from(host)
            shard_buf.enqueue_fill(Float32(0.0))
            ctx.synchronize()
            z_ctx.reducescatter[DTYPE](buf_ptr, shard_ptr, shard)
            shard_buf.enqueue_copy_to(host_s)
            ctx.synchronize()
            for j in range(shard):
                rs_shard[unsafe_offset=rank * shard + j] = host_s[j]

            # ---- reducescatter_inplace: same inputs, reduced in place ----
            for j in range(size):
                host[j] = Float32((rank + 1) * (j + 1))
            buf.enqueue_copy_from(host)
            ctx.synchronize()
            z_ctx.reducescatter_inplace[DTYPE](buf_ptr, size)
            buf.enqueue_copy_to(host)
            ctx.synchronize()
            for j in range(size):
                rs_ip_out[unsafe_offset=rank * size + j] = host[j]

            # ---- reducescatter_buckets: scattered buckets in a pool -> shard --
            var bpool = ctx.enqueue_create_buffer[DTYPE](BPOOL)
            var bpool_host = ctx.enqueue_create_host_buffer[DTYPE](BPOOL)
            for b in range(len(bdest)):
                for j in range(blens[b]):
                    bpool_host[bpoff[b] + j] = Float32(
                        (rank + 1) * (bdest[b] + j + 1)
                    )
            bpool.enqueue_copy_from(bpool_host)
            var bshard = ctx.enqueue_create_buffer[DTYPE](shard)
            bshard.enqueue_fill(Float32(0.0))
            ctx.synchronize()
            z_ctx.reducescatter_buckets[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    bpool.unsafe_ptr().as_unsafe_any_origin()
                ),
                bdest,
                bpoff,
                blens,
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    bshard.unsafe_ptr().as_unsafe_any_origin()
                ),
                shard,
            )
            bshard.enqueue_copy_to(host_s)
            ctx.synchronize()
            for j in range(shard):
                rsb_shard[unsafe_offset=rank * shard + j] = host_s[j]

            # ---- allgather: only my slice is mine; the other is zeroed so
            # stale data can't fake a pass ----
            for j in range(size):
                host[j] = Float32(0.0)
            var off = rank * shard
            for j in range(shard):
                host[off + j] = Float32((rank + 1) * 1000 + j)
            buf.enqueue_copy_from(host)
            ctx.synchronize()
            z_ctx.allgather[DTYPE](buf_ptr, shard)
            buf.enqueue_copy_to(host)
            ctx.synchronize()
            for j in range(size):
                ag_out[unsafe_offset=rank * size + j] = host[j]
        except e:
            print("multi-gpu rank", rank, "error:", e)
            # Without this the surviving ranks spin on the next barrier until
            # the harness timeout kills them, and the real failure -- printed
            # above, seconds in -- reads as "this test takes 45 minutes".
            cpu_coord_ptr[].abort()

    sync_parallelize(_run_rank, WORLD_SIZE)

    # allreduce: every rank's full buffer[j] == 3*(j+1)  (sum of r+1).
    for r in range(WORLD_SIZE):
        for j in range(size):
            assert_almost_equal[DTYPE](
                ar_out[unsafe_offset=r * size + j],
                Float32(RANK_SUM * (j + 1)),
                atol=1e-5,
            )
    # reducescatter: rank r's shard[j] == 3*(r*shard + j + 1).
    for r in range(WORLD_SIZE):
        for j in range(shard):
            assert_almost_equal[DTYPE](
                rs_shard[unsafe_offset=r * shard + j],
                Float32(RANK_SUM * (r * shard + j + 1)),
                atol=1e-5,
            )
    # reducescatter_inplace: rank r's OWN slice r holds the reduced sum
    # 3*(global_index+1); every other slice k keeps rank r's local input
    # (r+1)*(global_index+1).
    for r in range(WORLD_SIZE):
        for k in range(WORLD_SIZE):
            for j in range(shard):
                var gidx = k * shard + j
                var expected = Float32(
                    RANK_SUM * (gidx + 1)
                ) if k == r else Float32((r + 1) * (gidx + 1))
                assert_almost_equal[DTYPE](
                    rs_ip_out[unsafe_offset=r * size + gidx],
                    expected,
                    atol=1e-5,
                )
    # allgather: every rank's slice k == rank k's staged shard values.
    for r in range(WORLD_SIZE):
        for k in range(WORLD_SIZE):
            for j in range(shard):
                assert_almost_equal[DTYPE](
                    ag_out[unsafe_offset=r * size + k * shard + j],
                    Float32((k + 1) * 1000 + j),
                    atol=1e-5,
                )
    # reducescatter_buckets: for each global flat f covered by a bucket, the
    # owning rank's shard[f - r*shard] == sum_k (k+1)*(f+1) == 3*(f+1);
    # uncovered indices stay 0. Covered flats: [0,32) and [48,80).
    for r in range(WORLD_SIZE):
        for j in range(shard):
            var f = r * shard + j
            var covered = (f < 32) or (f >= 48 and f < 80)
            var expected = Float32(RANK_SUM * (f + 1)) if covered else Float32(
                0.0
            )
            assert_almost_equal[DTYPE](
                rsb_shard[unsafe_offset=r * shard + j], expected, atol=1e-5
            )

    ar_out.unsafe_free()
    rs_shard.unsafe_free()
    rs_ip_out.unsafe_free()
    rsb_shard.unsafe_free()
    ag_out.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def _gpu_body_multi_gpu_collectives[on: Bool]() raises:
    """GPU collectives at N=3 -- the smallest world size that is not degenerate.

    Every staged-copy collective walks its peers as `(self.rank + step) %
    Self.N` (llmm/zero.mojo: allreduce, reducescatter, reducescatter_inplace,
    _reducescatter_buckets_gpu, allgather -- six sites). At N=2 each rank has
    exactly one peer and `% 2` is indistinguishable from `% Self.N`, so a
    hardcoded modulus, an off-by-one in the step range, or a peer computed as
    `(rank + step - 1) % N` all produce identical behaviour and pass. N=3 is
    the first world size where a rank has two distinct peers in a defined
    order, so wraparound has somewhere to go wrong. Production runs at 7.

    Every one of those six sites is inside `comptime if
    has_nvidia_gpu_accelerator()`, so the WORLD_SIZE=4 tests elsewhere in this
    file cannot cover them -- those exercise the separate CPU path.

    N=3 ONLY, DELIBERATELY. This briefly ran at both N=2 and N=3, and the N=2
    instantiation was removed as redundant: `ZeroContext` guards every
    collective with `comptime if Self.N >= 2` and special-cases nothing at
    N == 2, so N=3 reaches the same branches plus the peer arithmetic N=2
    cannot distinguish. Keeping it cost a second full instantiation of this
    function -- `ZeroContext["gpu", N]` and all five collectives, again -- and
    `ZeroContext`'s world size is a compile-time struct parameter
    (`struct ZeroContext[target: StaticString, N: Int = 1]`), so two world
    sizes genuinely means two copies of the generated code. There is no
    runtime-parameterized version of this test to fold them into without
    changing production.

    The cost was not marginal: with both instantiations `mojo run` spent 18+
    minutes compiling this one file, against 1-9 seconds for every other test
    file in the suite. One instantiation puts it back where it started while
    strictly improving coverage over the original N=2-only test.

    The trade: a box with exactly 2 GPUs now skips GPU collective coverage
    entirely, where it used to run at N=2. That is the right call here --
    an N=2 run is the degenerate case this test exists to stop trusting --
    but it does mean "green on a 2-GPU box" says nothing about the
    collectives, and `_gpu_multirank_available` says so out loud when it
    skips.

    RANK r RUNS ON DEVICE ORDINAL r. On a box with a card that answers a
    light probe but wedges under real multi-rank load, that walks straight
    onto it: on workstation-max, whose GPU 1 has crashing GSP firmware, this
    file runs in 3 s across three healthy cards and HANGS past the 2700 s
    per-file cap when device 1 is in the set. The probe below cannot see it
    coming -- allocating a buffer and synchronising is exactly the kind of
    light touch that card survives. Name the healthy cards via
    `make test TEST_CUDA_VISIBLE_DEVICES=<uuids>`; CUDA renumbers ordinals
    into whatever that lists. Use UUIDs, not ordinals, because CUDA silently
    renumbers around a faulted GPU.

    VALIDATED AGAINST THE BUG. Rewriting all six sites to `% 2` (identical
    behaviour at N=2, wrong from N=3 up) and rebuilding: the N=2 test still
    passes and this one never returns -- it HANGS. With the wrong modulus a
    rank waits on a peer that never stages its data, so the failure surfaces
    as a deadlock rather than an assertion. Killed after 21 minutes; under
    `make test-mojo` it would surface as the 2700 s per-file timeout, which is
    a failure and is caught, but is worth knowing in advance so nobody
    mistakes it for a flake or a slow box. `llmm/zero.mojo` was restored and
    verified byte-identical to HEAD afterwards.
    """
    if not _gpu_multirank_available[True](3):
        return
    _run_gpu_collectives[3]()


def test_multi_gpu_collectives() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_multi_gpu_collectives[True]()
    else:
        print(
            "SKIP tests/test_zero.mojo::test_multi_gpu_collectives: needs an"
            " NVIDIA or Apple GPU"
        )


def test_multi_cpu_allgather_ranges() raises:
    """Gather arbitrary flat sub-ranges (the ZeRO-3 per-layer parameter-
    streaming primitive `allgather_ranges`) of a sharded vector from every rank's
    persistent shard into a local window. The conceptual full vector holds
    value == index; rank r owns [r*shard, (r+1)*shard). Two requested ranges
    deliberately straddle shard boundaries so the cross-rank staged pulls are
    exercised. Every rank must reconstruct the same window == the full vector's
    values at those indices.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime shard = 16
    # Two ranges: [8,24) spans shards 0-1; [30,50) spans shards 1-3.
    comptime lenA = 16
    comptime lenB = 20
    comptime win = lenA + lenB

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    var rank_windows = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * win)
    for i in range(WORLD_SIZE * win):
        rank_windows[unsafe_offset=i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=3,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )

            # This rank's persistent shard: value == global index.
            var shard_buf = ctx.enqueue_create_buffer[DTYPE](shard)
            var host_shard = ctx.enqueue_create_host_buffer[DTYPE](shard)
            for j in range(shard):
                host_shard.unsafe_ptr()[unsafe_offset=j] = Float32(
                    rank * shard + j
                )
            shard_buf.enqueue_copy_from(host_shard)
            ctx.synchronize()

            var win_buf = ctx.enqueue_create_buffer[DTYPE](win)
            var dst_offsets = List[Int]()
            dst_offsets.append(0)
            dst_offsets.append(lenA)
            var flat_starts = List[Int]()
            flat_starts.append(8)
            flat_starts.append(30)
            var lengths = List[Int]()
            lengths.append(lenA)
            lengths.append(lenB)

            z_ctx.allgather_ranges[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    shard_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                shard,
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    win_buf.unsafe_ptr().as_unsafe_any_origin()
                ),
                dst_offsets,
                flat_starts,
                lengths,
            )
            ctx.synchronize()

            var host_win = ctx.enqueue_create_host_buffer[DTYPE](win)
            win_buf.enqueue_copy_to(host_win)
            ctx.synchronize()
            for j in range(win):
                rank_windows[
                    unsafe_offset=rank * win + j
                ] = host_win.unsafe_ptr()[unsafe_offset=j]
        except e:
            print("allgather_ranges rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    # Every rank's window == full-vector values at [8,24) then [30,50).
    for r in range(WORLD_SIZE):
        for j in range(lenA):
            assert_almost_equal[DTYPE](
                rank_windows[unsafe_offset=r * win + j],
                Float32(8 + j),
                atol=1e-6,
            )
        for j in range(lenB):
            assert_almost_equal[DTYPE](
                rank_windows[unsafe_offset=r * win + lenA + j],
                Float32(30 + j),
                atol=1e-6,
            )

    rank_windows.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_allgather_ranges_no_coordinator_gathers_own_shard_only() raises:
    """Sequential-rank harness (N > 1, no coordinator): `allgather_ranges` can
    only see its own shard, so it must copy just the intersection of each
    range with [rank*shard, (rank+1)*shard). It used to treat the local shard
    as the whole vector (`shard_base[flat_start + j]`), reading out of bounds
    and overwriting window slots that belong to other ranks.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime shard = 16
    comptime lenA = 16  # [8, 24): rank 1 owns [16, 24)
    comptime lenB = 20  # [30, 50): rank 1 owns [30, 32)
    comptime win = lenA + lenB
    comptime SENTINEL = Float32(-1.0)

    var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
        rank=1, zero_stage=3, ctx=ctx
    )
    var shard_buf = ctx.enqueue_create_buffer[DTYPE](shard)
    var host_shard = ctx.enqueue_create_host_buffer[DTYPE](shard)
    for j in range(shard):
        host_shard.unsafe_ptr()[unsafe_offset=j] = Float32(shard + j)
    shard_buf.enqueue_copy_from(host_shard)
    var win_buf = ctx.enqueue_create_buffer[DTYPE](win)
    var host_win = ctx.enqueue_create_host_buffer[DTYPE](win)
    for j in range(win):
        host_win.unsafe_ptr()[unsafe_offset=j] = SENTINEL
    win_buf.enqueue_copy_from(host_win)
    ctx.synchronize()

    var dst_offsets: List[Int] = [0, lenA]
    var flat_starts: List[Int] = [8, 30]
    var lengths: List[Int] = [lenA, lenB]
    z_ctx.allgather_ranges[DTYPE](
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            shard_buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        shard,
        rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
            win_buf.unsafe_ptr().as_unsafe_any_origin()
        ),
        dst_offsets,
        flat_starts,
        lengths,
    )
    win_buf.enqueue_copy_to(host_win)
    ctx.synchronize()
    var w = host_win.unsafe_ptr()
    for j in range(win):
        var expect = SENTINEL
        if j >= 8 and j < lenA:  # global 16..23
            expect = Float32(8 + j)
        elif j >= lenA and j < lenA + 2:  # global 30, 31
            expect = Float32(30 + (j - lenA))
        assert_equal(w[unsafe_offset=j], expect)


def test_allgather_ranges_self_range_is_identity() raises:
    """Gathering a rank's own range into the buffer that holds the shard
    (ZeRO-1/2 propagation: `shard_base = params + rank*opt`, `dst_base =
    params`) is a src == dst copy; it is skipped and the data is untouched.
    Covers N == 1 and the no-coordinator N > 1 harness.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime DTYPE = DType.float32
    comptime shard = 16

    # N == 1: whole vector at offset 0, dst == shard_base.
    var z1 = ZeroContext["cpu", 1, CPU_CTX_TARGET](
        rank=0, zero_stage=1, ctx=ctx
    )
    var buf1 = ctx.enqueue_create_buffer[DTYPE](shard)
    var h1 = ctx.enqueue_create_host_buffer[DTYPE](shard)
    for j in range(shard):
        h1.unsafe_ptr()[unsafe_offset=j] = Float32(100 + j)
    buf1.enqueue_copy_from(h1)
    ctx.synchronize()
    var p1 = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
        buf1.unsafe_ptr().as_unsafe_any_origin()
    )
    var offs1: List[Int] = [4]
    var starts1: List[Int] = [4]
    var lens1: List[Int] = [8]
    z1.allgather_ranges[DTYPE](p1, shard, p1, offs1, starts1, lens1)

    # N == 4, rank 2, no coordinator: params buffer holds the full vector and
    # the shard is its slice [2*shard, 3*shard); the gather targets params.
    comptime N = 4
    var z4 = ZeroContext["cpu", N, CPU_CTX_TARGET](
        rank=2, zero_stage=1, ctx=ctx
    )
    var full = ctx.enqueue_create_buffer[DTYPE](N * shard)
    var h4 = ctx.enqueue_create_host_buffer[DTYPE](N * shard)
    for j in range(N * shard):
        h4.unsafe_ptr()[unsafe_offset=j] = Float32(j)
    full.enqueue_copy_from(h4)
    ctx.synchronize()
    var base = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
        full.unsafe_ptr().as_unsafe_any_origin()
    )
    var offs4: List[Int] = [2 * shard, 0]
    var starts4: List[Int] = [2 * shard, 0]
    var lens4: List[Int] = [shard, N * shard]
    z4.allgather_ranges[DTYPE](
        base.unsafe_offset(2 * shard), shard, base, offs4, starts4, lens4
    )
    ctx.synchronize()

    buf1.enqueue_copy_to(h1)
    full.enqueue_copy_to(h4)
    ctx.synchronize()
    for j in range(shard):
        assert_equal(h1.unsafe_ptr()[unsafe_offset=j], Float32(100 + j))
    for j in range(N * shard):
        assert_equal(h4.unsafe_ptr()[unsafe_offset=j], Float32(j))


def test_multi_cpu_allgather_ranges_dst_aliases_shard() raises:
    """Threaded (coordinator) alias case, the ZeRO-1 AdamW propagation layout:
    every rank holds the FULL vector buffer, its shard is the slice
    `base + rank*shard`, and the gather destination is `base` itself. The own
    slice is a src == dst copy (skipped; a CPU self-copy is byte-identical
    either way, so this checks the result, not the skip); peers' slices are
    pulled. Elements outside every requested range keep their sentinel.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime shard = 16
    comptime total = shard * WORLD_SIZE

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)
    var results = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * total)
    for i in range(WORLD_SIZE * total):
        results[unsafe_offset=i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank, zero_stage=1, ctx=ctx, cpu_coord=cpu_coord_ptr
            )
            var buf = ctx.enqueue_create_buffer[DTYPE](total)
            var host = ctx.enqueue_create_host_buffer[DTYPE](total)
            for f in range(total):
                var mine = f >= rank * shard and f < (rank + 1) * shard
                host.unsafe_ptr()[unsafe_offset=f] = Float32(
                    f
                ) if mine else Float32(-1.0)
            buf.enqueue_copy_from(host)
            ctx.synchronize()
            var base = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                buf.unsafe_ptr().as_unsafe_any_origin()
            )
            # Two "AdamW-like" ranges; [40, 44) is left out.
            var starts: List[Int] = [0, 44]
            var lens: List[Int] = [40, total - 44]
            z_ctx.allgather_ranges[DTYPE](
                base.unsafe_offset(rank * shard),
                shard,
                base,
                starts,
                starts,
                lens,
            )
            ctx.synchronize()
            buf.enqueue_copy_to(host)
            ctx.synchronize()
            for f in range(total):
                results[unsafe_offset=rank * total + f] = host.unsafe_ptr()[
                    unsafe_offset=f
                ]
        except e:
            print("allgather_ranges alias rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for f in range(total):
            var in_range = f < 40 or f >= 44
            var mine = f >= r * shard and f < (r + 1) * shard
            var expected = Float32(f) if (in_range or mine) else Float32(-1.0)
            assert_equal(results[unsafe_offset=r * total + f], expected)

    results.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_multi_cpu_reducescatter_buckets_owner_space() raises:
    """`reducescatter_buckets` into an owner space: shard size S differs from
    the flat optimizer shard (here S = 24 vs opt = 16) and every bucket lies
    wholly inside one owner's shard, at its `owner*S + local_off` index. The
    sharded-Muon gradient path (ZeRO-2/3) reduces into exactly this layout.
    Padding between a rank's last slot and S must stay zero.
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime DTYPE = DType.float32
    comptime S = 24

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)

    # (dest owner_idx, len): owner 0 holds [0,10) and [10,18); owner 1 holds
    # [24,31); owner 2 holds [51,60); owner 3 holds [72,96) (a full shard).
    var dest: List[Int] = [0, 10, 24, 51, 72]
    var lens: List[Int] = [10, 8, 7, 9, 24]
    var poff = List[Int]()
    var pool_total = 0
    for b in range(len(dest)):
        poff.append(pool_total)
        pool_total += lens[b]

    var rank_shards = heap_alloc[Scalar[DTYPE]](WORLD_SIZE * S)
    for i in range(WORLD_SIZE * S):
        rank_shards[unsafe_offset=i] = 0.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank, zero_stage=2, ctx=ctx, cpu_coord=cpu_coord_ptr
            )
            var pool = ctx.enqueue_create_buffer[DTYPE](pool_total)
            var host_pool = ctx.enqueue_create_host_buffer[DTYPE](pool_total)
            for b in range(len(dest)):
                for j in range(lens[b]):
                    host_pool.unsafe_ptr()[unsafe_offset=poff[b] + j] = Float32(
                        (rank + 1) * (dest[b] + j + 1)
                    )
            pool.enqueue_copy_from(host_pool)
            var shard = ctx.enqueue_create_buffer[DTYPE](S)
            shard.enqueue_fill(Float32(0.0))
            ctx.synchronize()
            z_ctx.reducescatter_buckets[DTYPE](
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    pool.unsafe_ptr().as_unsafe_any_origin()
                ),
                dest,
                poff,
                lens,
                rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
                    shard.unsafe_ptr().as_unsafe_any_origin()
                ),
                S,
            )
            ctx.synchronize()
            var host_shard = ctx.enqueue_create_host_buffer[DTYPE](S)
            shard.enqueue_copy_to(host_shard)
            ctx.synchronize()
            for j in range(S):
                rank_shards[
                    unsafe_offset=rank * S + j
                ] = host_shard.unsafe_ptr()[unsafe_offset=j]
        except e:
            print("reducescatter_buckets owner-space rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    # Covered owner indices sum (rank+1)*(f+1) over 4 ranks == 10*(f+1).
    for r in range(WORLD_SIZE):
        for j in range(S):
            var f = r * S + j
            var covered = False
            for b in range(len(dest)):
                if f >= dest[b] and f < dest[b] + lens[b]:
                    covered = True
            var expected = Float32(10 * (f + 1)) if covered else Float32(0.0)
            assert_almost_equal[DTYPE](
                rank_shards[unsafe_offset=r * S + j], expected, atol=1e-4
            )

    rank_shards.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_reducescatter_buckets_scratch_and_bounds_checks() raises:
    """`reducescatter_buckets` validates host-side, before any barrier:
    a bucket outside the padded vector raises (CPU path; it used to be dropped
    silently), and the GPU staging check `_check_scratch` raises with a clear
    message when the comm scratch is smaller than a bucket-shard overlap `S`
    (a CPU ZeroContext never ran ensure_comm_setup, so its scratch is empty).
    """
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime DTYPE = DType.float32
    comptime N = 2
    comptime opt = 8
    var z = ZeroContext["cpu", N, CPU_CTX_TARGET](rank=0, zero_stage=2, ctx=ctx)
    var pool = ctx.enqueue_create_buffer[DTYPE](32)
    var shard_buf = ctx.enqueue_create_buffer[DTYPE](opt)
    var pool_p = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
        pool.unsafe_ptr().as_unsafe_any_origin()
    )
    var shard_p = rebind[Pointer[Scalar[DTYPE], MutAnyOrigin]](
        shard_buf.unsafe_ptr().as_unsafe_any_origin()
    )

    # In-range bucket straddling the shard boundary is fine.
    var ok_dest: List[Int] = [4]
    var ok_off: List[Int] = [0]
    var ok_len: List[Int] = [8]
    z.reducescatter_buckets[DTYPE](
        pool_p, ok_dest, ok_off, ok_len, shard_p, opt
    )

    # Bucket running past N*opt = 16 must raise.
    var bad_dest: List[Int] = [12]
    var bad_len: List[Int] = [8]
    var raised_bounds = False
    try:
        z.reducescatter_buckets[DTYPE](
            pool_p, bad_dest, ok_off, bad_len, shard_p, opt
        )
    except e:
        raised_bounds = "outside the padded vector" in String(e)
    assert_equal(raised_bounds, True)

    # Scratch check: needs S * 4 bytes, scratch has none.
    var raised_scratch = False
    try:
        z._check_scratch[DTYPE](opt)
    except e:
        raised_scratch = "comm scratch too small" in String(e)
    assert_equal(raised_scratch, True)


def test_multi_cpu_allreduce_max_host() raises:
    """`allreduce_max_host` at threaded W=4: elementwise max of per-rank host
    vectors, identical on every rank, `src` untouched (QK-clip global S_max)."""
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime WORLD_SIZE = 4
    comptime size = 24

    var cpu_coord_ptr = heap_alloc[CpuCoordinator](1)
    cpu_coord_ptr[] = CpuCoordinator(WORLD_SIZE)
    var srcs = heap_alloc[Scalar[DType.float32]](WORLD_SIZE * size)
    var dsts = heap_alloc[Scalar[DType.float32]](WORLD_SIZE * size)

    # Element i is maximal on rank (i * 3) % WORLD_SIZE; others are smaller and
    # one element is negative on all ranks (max must not clamp at 0).
    def _val(r: Int, i: Int) -> Float32:
        if i == 5:
            return -Float32(10 + r)
        if r == (i * 3) % WORLD_SIZE:
            return Float32(100 + i)
        return Float32(r * 2 + i % 7) * 0.5

    for r in range(WORLD_SIZE):
        for i in range(size):
            srcs[unsafe_offset=r * size + i] = _val(r, i)
            dsts[unsafe_offset=r * size + i] = -999.0

    def _run_rank(rank: Int) {imm}:
        try:
            var z_ctx = ZeroContext["cpu", WORLD_SIZE, CPU_CTX_TARGET](
                rank=rank,
                zero_stage=0,
                ctx=ctx,
                cpu_coord=cpu_coord_ptr,
            )
            z_ctx.allreduce_max_host[DType.float32](
                rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
                    srcs.unsafe_offset(rank * size)
                ),
                rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](
                    dsts.unsafe_offset(rank * size)
                ),
                size,
            )
        except e:
            print("allreduce_max_host rank error:", e)

    sync_parallelize(_run_rank, WORLD_SIZE)

    for r in range(WORLD_SIZE):
        for i in range(size):
            var want = _val(0, i)
            for q in range(1, WORLD_SIZE):
                want = max(want, _val(q, i))
            assert_equal(dsts[unsafe_offset=r * size + i], want)
            assert_equal(srcs[unsafe_offset=r * size + i], _val(r, i))

    srcs.unsafe_free()
    dsts.unsafe_free()
    cpu_coord_ptr[].free()
    cpu_coord_ptr.unsafe_free()


def test_allreduce_max_host_no_coordinator_is_copy() raises:
    """N > 1 without a coordinator (sequential-rank harness): the max over the
    one rank that exists is a copy, and `src` is left untouched."""
    var ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
    comptime size = 9
    var z_ctx = ZeroContext["cpu", 4, CPU_CTX_TARGET](
        rank=2, zero_stage=1, ctx=ctx
    )
    var src = heap_alloc[Scalar[DType.float32]](size)
    var dst = heap_alloc[Scalar[DType.float32]](size)
    for i in range(size):
        src[unsafe_offset=i] = Float32(i) - 3.5
        dst[unsafe_offset=i] = 77.0
    z_ctx.allreduce_max_host[DType.float32](
        rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](src),
        rebind[Pointer[Scalar[DType.float32], MutAnyOrigin]](dst),
        size,
    )
    for i in range(size):
        assert_equal(dst[unsafe_offset=i], Float32(i) - 3.5)
        assert_equal(src[unsafe_offset=i], Float32(i) - 3.5)
    src.unsafe_free()
    dst.unsafe_free()


def main() raises:
    # Probe BEFORE building the suite: `_gpu_multirank_available` can raise,
    # and a TestSuite must be consumed by `run()` on every path, so it must
    # not be live across a raising call.
    var multirank_ok = False
    comptime if HAS_TEST_GPU:
        multirank_ok = _gpu_multirank_available[True](3)

    var suite = TestSuite.discover_tests[__functions_in_module()]()

    # Mark the GPU-collectives test SKIPPED, rather than letting it return
    # early and be counted as a pass.
    #
    # Printing a banner (as this file did previously) helps a human reading the
    # full output and does nothing for the far more common case: someone
    # reading the last line, or a script scraping it. That line used to say
    # `13 tests run: 13 passed , 0 failed , 0 skipped` on a one-GPU box -- and
    # `0 skipped` was simply false. This is the only test in the repo that
    # drives real GPU allreduce / reducescatter / allgather /
    # reducescatter_buckets, so a green summary there meant "ZeRO's cross-rank
    # paths were never touched", which is exactly the false green the banner
    # was meant to kill.
    #
    # `TestSuite.skip[f]()` takes the test function as a compile-time parameter
    # and must be called on the suite instance before `run()`, so the decision
    # has to live here in main() rather than inside the test body.
    if not multirank_ok:
        suite.skip[test_multi_gpu_collectives]()

    suite^.run()
