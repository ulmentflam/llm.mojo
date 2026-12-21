from std.atomic import Atomic
from std.sys import CompilationTarget
from std.sys.info import size_of
from std.ffi import external_call
from std.math import ceildiv
from comm import Signal, MAX_GPUS
from comm.allgather import allgather
from std.collections import Array
from max.gpu import block_dim, block_idx, thread_idx
from layout import TileTensor, TensorLayout
from max.gpu.host.info import is_cpu
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from llmm.vendor import (
    has_nvidia_gpu_accelerator,
    CPU_CTX_TARGET,
    GPU_CTX_TARGET,
)
from llmm.memory import heap_alloc
from std.time import perf_counter_ns


# ===----------------------------------------------------------------------=== #
# CPU Collective Synchronization and Messaging
# ===----------------------------------------------------------------------=== #


struct SpinLock:
    var locked: Atomic[Int32]

    def __init__(out self):
        self.locked = Atomic[Int32](0)

    def lock(mut self) -> None:
        while True:
            var expected = Scalar[DType.int32](0)
            if self.locked.compare_exchange(expected, 1):
                break
            _ = external_call["sched_yield", Int32]()

    def unlock(mut self) -> None:
        self.locked.store(0)


struct CpuBarrier:
    """N-thread rendezvous with an abort path.

    THE ABORT FLAG IS NOT OPTIONAL BOOKKEEPING. Without it, one rank failing
    converts into every other rank hanging forever, which is strictly worse
    than the original error: the failure that started it is a printed line
    nobody is reading, and what you observe is a wedged process with idle
    devices and one spinning core. That is exactly how it presented -- a
    multi-GPU test appeared to "take 45 minutes" when in fact one rank had
    raised in its first seconds and its peers were spinning on `wait()` until
    the harness timeout killed them.

    Any rank that is about to stop participating MUST call `abort()` (see
    `CpuCoordinator.abort`). Every waiter then raises instead of spinning, so
    an N-rank failure surfaces as N errors and a non-zero exit rather than
    silence.

    A waiting rank also pumps the AsyncRT run loop while it spins (see
    `_pump_asyncrt_worker`): ranks are runtime tasks, and a spinning one can
    otherwise strand a peer's wakeup on its own private task list -- a hang
    with every rank present and nobody aborted.

    `timeout_ns` (0 = wait forever, the production default) turns a wait that
    outlives it into an error. It exists for the liveness tests: if a Mojo/MAX
    upgrade changes the runtime behaviour the pump relies on, they fail within
    a minute naming the cause, instead of hanging to the 45-minute per-file
    `make test-mojo` timeout. Production leaves it off because a legitimate
    barrier wait (a peer writing a checkpoint, running eval) has no bound.
    """

    var counter: Int
    var generation: Atomic[Int32]
    var num_threads: Int
    var lock: SpinLock
    # Sticky: once set it is never cleared. A barrier whose cohort has lost a
    # member cannot become usable again -- the missing arrival is missing for
    # every future generation too.
    var aborted: Atomic[Int32]
    var timeout_ns: Int

    def __init__(out self, num_threads: Int, timeout_ns: Int = 0):
        self.counter = 0
        self.generation = Atomic[Int32](0)
        self.num_threads = num_threads
        self.lock = SpinLock()
        self.aborted = Atomic[Int32](0)
        self.timeout_ns = timeout_ns

    def abort(mut self) -> None:
        """Release every current and future waiter with an error."""
        self.aborted.store(1)

    def wait(mut self) raises -> None:
        if self.num_threads <= 1:
            return

        # Checked before arriving as well as inside the spin: a rank that
        # aborts before its peer even reaches the barrier must still stop that
        # peer, otherwise the peer arrives, waits, and spins on a cohort that
        # is already one short.
        if self.aborted.load() != 0:
            raise Error(
                "CpuBarrier: a peer rank aborted before this barrier"
                " completed. The originating failure was reported by that"
                " rank; this error only means it never arrived."
            )

        self.lock.lock()
        var gen = self.generation.load()
        self.counter += 1
        if self.counter == self.num_threads:
            self.counter = 0
            self.generation.store(gen + 1)
            self.lock.unlock()
        else:
            self.lock.unlock()
            var spins = 0
            var pump_ctx = Optional[DeviceContext[CPU_CTX_TARGET]]()
            var start_ns = perf_counter_ns() if self.timeout_ns > 0 else 0
            while self.generation.load() == gen:
                if self.aborted.load() != 0:
                    raise Error(
                        "CpuBarrier: a peer rank aborted while this rank was"
                        " waiting. The originating failure was reported by"
                        " that rank; this error only means it never arrived."
                    )
                # Pump on the FIRST iteration and periodically after: see
                # `_pump_asyncrt_worker`. Pumping only once is not enough --
                # the pump can itself run a task whose completion parks a
                # peer's continuation on this worker again (measured: an
                # entry-only pump still hangs 5/5).
                if spins % _BARRIER_PUMP_PERIOD == 0:
                    if not pump_ctx:
                        # One private CPU context per wait, so the pump's
                        # no-op never queues behind anyone else's stream work.
                        pump_ctx = DeviceContext[CPU_CTX_TARGET](api="cpu")
                    _pump_asyncrt_worker(pump_ctx.value())
                    if (
                        self.timeout_ns > 0
                        and Int(perf_counter_ns() - start_ns) > self.timeout_ns
                    ):
                        raise Error(
                            "CpuBarrier: timed out after ",
                            self.timeout_ns // 1_000_000_000,
                            (
                                "s with every rank accounted for but the cohort"
                                " incomplete. If peers are parked in"
                                " DeviceContext.synchronize(), the AsyncRT pump"
                                " in CpuBarrier.wait no longer drains parked"
                                " work -- likely a Mojo/MAX runtime change; see"
                                " docs/ai/test_zero_hang.md."
                            ),
                        )
                spins += 1
                _ = external_call["sched_yield", Int32]()


# How many spin iterations a waiting rank makes between AsyncRT pumps. Each
# pump enqueues a no-op task and may wake an idle worker, so pumping every
# iteration would turn every barrier wait into a wake storm; 32 sched_yields is
# well under a millisecond on an idle box.
comptime _BARRIER_PUMP_PERIOD = 32


# Upper bound on no-op round trips per pump. Only reached when the no-op keeps
# being picked up by some other worker -- or always, from a thread that is not
# an AsyncRT worker (whose await never runs tasks itself).
comptime _BARRIER_PUMP_MAX_TRIES = 8


def _pump_asyncrt_worker(pump_ctx: DeviceContext) raises:
    """Run this AsyncRT worker's parked tasks before spinning on.

    WHY A BARRIER HAS TO DO THIS. Ranks are AsyncRT tasks, not OS threads:
    `sync_parallelize` runs each rank on a runtime worker (in every hung
    process captured, rank i sat on worker "Thread i"). AsyncRT assumes a
    task never blocks, and `CpuBarrier.wait` blocks. That alone would be fine,
    except for one runtime detail: when a worker completes an async value,
    the value's waiters are queued on THAT worker's private local task list
    (`AsyncValue::runWaiterLater` -> `addLocalTask`), which no other worker
    can steal and which the owner only drains when it re-enters the runtime's
    run loop. `ctx.synchronize()` returns as soon as its own value is ready,
    leaving those waiters parked. So (the stacks show the outcome; the
    exact op that does the parking is inferred from the runtime source):

      rank A's synchronize runs the shared CPU stream's next op, which
      completes rank B's work; B's wakeup is parked on A's local list; A's
      synchronize returns; A spins here; B blocks in its synchronize forever
      waiting for a wakeup only A can deliver; A waits for B forever.

    That is the intermittent test_zero hang: one worker spinning in
    `CpuBarrier.wait`, the other ranks parked in `AsyncRT_DeviceContext_
    synchronize`, every other worker asleep. Load only changes who runs
    which op, i.e. how often the parking happens to land on a spinner.

    THE PUMP. Enqueue a no-op host task on a private CPU `DeviceContext`
    (`enqueue_cpu_function`) and `synchronize()` on it. A worker that waits
    on a not-yet-ready value donates itself to the run loop, which drains its
    local list (then its affinity list -- where nested `parallelize` items
    for this worker index wait) before anything else. The no-op is not pinned
    to a worker: in a probe (see the doc) it landed like `_run`'s
    global-queue task (the DeviceContext C++ is not in our checkout, so that
    is measured, not read), so the waiting worker can always run it itself if
    nobody else does. Not `enqueue_cpu_range`: its item 0 is pinned to worker
    0 (measured: from ranks 1-3 it ran on rank 0's thread every time), so a
    pump from worker k would wait on whatever worker 0 is doing.

    One wait is not proof of a drain, though. An idle worker can steal the
    no-op and finish it before this thread reaches the wait, which then
    returns at once without touching the local list. So the no-op records
    which thread ran it; if it was THIS thread, the run loop was entered and
    the local list drained first, otherwise retry, up to
    `_BARRIER_PUMP_MAX_TRIES`. In practice the no-op almost never runs here
    (measured ~0.5% from inside 4 ranks, for this and for the earlier
    `_run`-based pump alike), so a pump almost always makes all 8 round trips,
    a few microseconds each. The check is cheap insurance, not the mechanism.

    PUBLIC API ONLY, ON PURPOSE. The first version of this fix called the
    private `std.runtime._asyncrt._run` (the stdlib marks Mojo async as
    unstable, and the compiler warns on `async def`). `enqueue_cpu_function`
    and `synchronize` are public MAX `DeviceContext` API, and the probe
    showed the same scheduling behaviour. What neither version makes public
    is the RUNTIME BEHAVIOUR it relies on: that a worker waiting in
    `synchronize` re-enters the run loop and drains its local list first. If
    an upgrade changes that, this compiles and silently stops working. The
    guard is `test_barrier_does_not_strand_parked_asyncrt_work` in
    tests/test_zero.mojo, which uses `CpuBarrier.timeout_ns` to fail with a
    message pointing here rather than hang. See docs/ai/test_zero_hang.md.
    """
    var me = external_call["pthread_self", UInt]()
    var ran_on = heap_alloc[UInt](1)
    for _ in range(_BARRIER_PUMP_MAX_TRIES):
        ran_on[] = 0

        def _record_thread() {imm}:
            ran_on[] = external_call["pthread_self", UInt]()

        pump_ctx.enqueue_cpu_function(_record_thread)
        pump_ctx.synchronize()
        if ran_on[] == me:
            break
    ran_on.unsafe_free()


struct CpuCoordinator:
    """Host-thread coordinator for N ranks living in one process.

    Despite the name it coordinates both CPU-rank and GPU-rank threads: the
    barriers and pointer-exchange slots are pure host constructs, and for the
    multi-GPU path `shared_inputs`/`shared_outputs` carry *device* pointer
    addresses (each rank registers its own device buffer, peers read the
    address and pull via cross-device staged copies).
    """

    var barrier1: Pointer[CpuBarrier, MutUntrackedOrigin]
    var barrier2: Pointer[CpuBarrier, MutUntrackedOrigin]
    var shared_inputs: Pointer[
        Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    var shared_outputs: Pointer[
        Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    # One Float64 slot per rank for host-side scalar reductions (loss
    # averaging, global grad-norm partial sums across shards).
    var shared_scalars: Pointer[Float64, MutUntrackedOrigin]

    def __init__(out self, num_threads: Int, barrier_timeout_ns: Int = 0):
        """`barrier_timeout_ns`: see `CpuBarrier.timeout_ns` (tests only)."""
        self.barrier1 = heap_alloc[CpuBarrier](1)
        self.barrier1[] = CpuBarrier(num_threads, barrier_timeout_ns)
        self.barrier2 = heap_alloc[CpuBarrier](1)
        self.barrier2[] = CpuBarrier(num_threads, barrier_timeout_ns)
        self.shared_inputs = heap_alloc[Pointer[UInt8, MutUntrackedOrigin]](
            num_threads
        )
        self.shared_outputs = heap_alloc[Pointer[UInt8, MutUntrackedOrigin]](
            num_threads
        )
        self.shared_scalars = heap_alloc[Float64](num_threads)

    def abort(self) -> None:
        """Stop every rank waiting on this coordinator, with an error.

        Call this from a rank that is about to stop participating -- the
        `except` arm of a per-rank worker, most importantly. A rank that
        prints its failure and returns leaves its peers rendezvousing with a
        cohort that is permanently one short, so they spin until something
        external kills them. Both barriers are aborted because a rank can be
        lost between them.
        """
        self.barrier1[].abort()
        self.barrier2[].abort()

    def free(self) -> None:
        self.barrier1.unsafe_free()
        self.barrier2.unsafe_free()
        self.shared_inputs.unsafe_free()
        self.shared_outputs.unsafe_free()
        self.shared_scalars.unsafe_free()


@always_inline
def _register_and_sync[
    dtype: DType, in_origin: Origin, out_origin: Origin
](
    rank: Int,
    cpu_coordinator_ptr: Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]],
    input_ptr: Pointer[Scalar[dtype], in_origin],
    output_ptr: Pointer[Scalar[dtype], out_origin],
) raises -> Pointer[CpuCoordinator, MutUntrackedOrigin]:
    if not cpu_coordinator_ptr:
        raise Error(
            "ZeroContext: cpu_coordinator_ptr must be provided for world_size >"
            " 1 on CPU"
        )
    var coord_ptr = cpu_coordinator_ptr.value()
    coord_ptr[].shared_inputs[unsafe_offset=rank] = rebind[
        Pointer[UInt8, MutUntrackedOrigin]
    ](input_ptr)
    coord_ptr[].shared_outputs[unsafe_offset=rank] = rebind[
        Pointer[UInt8, MutUntrackedOrigin]
    ](output_ptr)
    coord_ptr[].barrier1[].wait()
    return coord_ptr


def _allreduce_cpu[
    dtype: DType
](
    rank: Int,
    world_size: Int,
    size: Int,
    coord_ptr: Pointer[CpuCoordinator, MutUntrackedOrigin],
) raises:
    var sharded = size // world_size
    var output_shard = rebind[Pointer[Scalar[dtype], MutUntrackedOrigin]](
        coord_ptr[].shared_outputs[unsafe_offset=rank]
    )
    var offset = rank * sharded
    _reducescatter_cpu[dtype](
        rank,
        world_size,
        sharded,
        (output_shard.unsafe_offset(offset)).as_unsafe_any_origin(),
        coord_ptr,
    )

    coord_ptr[].barrier2[].wait()
    _allgather_cpu[dtype](rank, world_size, sharded, coord_ptr)
    coord_ptr[].barrier1[].wait()


@always_inline
def _reducescatter_cpu[
    dtype: DType
](
    rank: Int,
    world_size: Int,
    sharded_size: Int,
    output_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
    coord_ptr: Pointer[CpuCoordinator, MutUntrackedOrigin],
):
    var offset = rank * sharded_size
    for j in range(sharded_size):
        var sum_val = Scalar[dtype](0.0)
        for k in range(world_size):
            var k_input_ptr = rebind[
                Pointer[Scalar[dtype], MutUntrackedOrigin]
            ](coord_ptr[].shared_inputs[unsafe_offset=k])
            sum_val += k_input_ptr[unsafe_offset=offset + j]
        output_ptr[unsafe_offset=j] = sum_val


@always_inline
def _allgather_cpu[
    dtype: DType
](
    rank: Int,
    world_size: Int,
    sharded_size: Int,
    coord_ptr: Pointer[CpuCoordinator, MutUntrackedOrigin],
):
    var offset = rank * sharded_size
    for k in range(world_size):
        var k_output_ptr = rebind[Pointer[Scalar[dtype], MutUntrackedOrigin]](
            coord_ptr[].shared_outputs[unsafe_offset=k]
        )
        var my_input_ptr = rebind[Pointer[Scalar[dtype], MutUntrackedOrigin]](
            coord_ptr[].shared_inputs[unsafe_offset=rank]
        )
        for j in range(sharded_size):
            k_output_ptr[unsafe_offset=offset + j] = my_input_ptr[
                unsafe_offset=offset + j
            ]


# ===----------------------------------------------------------------------=== #
# GPU staged-copy collective kernel
# ===----------------------------------------------------------------------=== #


def _add_inplace_gpu[
    dtype: DType
](
    dst: Pointer[Scalar[dtype], MutAnyOrigin],
    src: Pointer[Scalar[dtype], ImmutAnyOrigin],
    size_arg: Int64,
) -> None:
    """Accumulate `src` into `dst` elementwise in fp32 (bf16-safe)."""
    var size = Int(size_arg)
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < size:
        var s = (dst.unsafe_offset(idx)).unsafe_load().cast[DType.float32]() + (
            src.unsafe_offset(idx)
        ).unsafe_load().cast[DType.float32]()
        (dst.unsafe_offset(idx)).unsafe_store(s.cast[dtype]())


comptime _ADD_BLOCK = 256


# ===----------------------------------------------------------------------=== #
# ZeRO Context
# ===----------------------------------------------------------------------=== #


struct ZeroContext[
    target: StaticString,
    N: Int = 1,
    CT: CompilationTarget = GPU_CTX_TARGET,
]:
    """Per-rank collective context.

    CPU (N >= 2): ranks are host threads; collectives are memcpy loops
    synchronized by the shared CpuCoordinator barriers.

    NVIDIA GPU (N >= 2): ranks are host threads, one DeviceContext per GPU
    (device_id == rank). The GPUs on the target box expose no CUDA P2P
    mappings (DeviceContext.can_access == False even though nvidia-smi
    reports P2P "OK"), so Modular's `comm` kernels — which hard-require P2P
    — are unusable; the collectives are instead hand-rolled as
    reduce-scatter + all-gather over driver-staged cross-device copies:

      * each rank registers its device pointer in the shared coordinator,
      * peers wrap the registered addresses in non-owning DeviceBuffer views
        (with a peer DeviceContext handle) and pull slices via
        ctx.enqueue_copy(dst_buf=..., src_buf=...), which the driver routes
        without P2P mappings,
      * partial sums accumulate through a per-rank scratch shard buffer with
        a small fp32-accumulate add kernel (_add_inplace_gpu).

    Traffic per rank is 2*(N-1)/N of the buffer per allreduce — same as a
    ring — vs. N*(N-1) for comm's naive all-pull fallback (which also
    crashes on cross-device raw-pointer copies on this toolchain).

    Measured throughput (reproduce with `make benchmark-collectives`, which
    builds and runs bench_collectives.mojo; pin GPUs by UUID via
    BENCH_COLL_GPUS):

      WORLD_SIZE=2, fp32, workstation-max, min-of-10 after 3 warmup:
        allreduce     474.8 MiB buffer -> 23.65 ms, 21.05 GB/s per rank
        reducescatter 474.8 MiB buffer -> 12.37 ms, 20.13 GB/s per rank
        allgather     474.8 MiB buffer -> 11.60 ms, 21.47 GB/s per rank
      Per-rank bandwidth plateaus near ~21 GB/s above ~24 MiB and falls off
      sharply below ~6 MiB (0.75 MiB: ~6.7 GB/s), i.e. small collectives are
      latency-bound, not bandwidth-bound.

    An earlier revision of this docstring claimed "~75 GB/s aggregate on the
    8-GPU fp32 GPT-2 gradient (~92 ms)". That figure is UNVERIFIED — it had no
    harness behind it and no one has reproduced it. It is not contradicted
    either: it implies ~9.4 GB/s per rank at N=8, and per-rank bandwidth is
    expected to fall as N grows (more peers contending for the same staged
    copies), so ~21 GB/s at N=2 is consistent with it without confirming it.

    It also cannot be re-measured on this box. Physical GPU index 1 is dead
    hardware (GSP faults at idle; RMA-grade), so **this machine has 7 usable
    GPUs, not 8** — do not go looking for the N=8 configuration, it no longer
    exists here. Settling the original claim needs a genuinely 8-GPU machine:
    `make benchmark-collectives BENCH_COLL_WORLD=8 BENCH_COLL_GPUS=<8 uuids>`.
    For a world-size trend on this box, N=2 through N=7 is available.

    signal_buffer remains only because the (P2P-only, unusable here)
    comm-based ShardedParameter.gather path reads it; it is a 1-byte dummy.
    """

    var rank: Int
    var zero_stage: Int
    var ctx: DeviceContext[Self.CT]
    var signal_buffer: DeviceBuffer[DType.uint8]
    var cpu_coordinator_ptr: Optional[
        Pointer[CpuCoordinator, MutUntrackedOrigin]
    ]
    # Multi-GPU staged-copy state (empty / 1-byte until ensure_comm_setup runs
    # on an NVIDIA GPU target with N >= 2).
    var peer_ctxs: List[DeviceContext[Self.CT]]
    var comm_scratch: DeviceBuffer[DType.uint8]
    # Second scratch region: `reducescatter_buckets` stages peer pulls into
    # comm_scratch2 while accumulating in comm_scratch. Same size as
    # comm_scratch; a 1-byte dummy until ensure_comm_setup runs.
    var comm_scratch2: DeviceBuffer[DType.uint8]
    var comm_scratch_bytes: Int

    def __init__(
        out self,
        rank: Int,
        zero_stage: Int,
        ctx: DeviceContext[Self.CT],
        cpu_coord: Optional[
            Pointer[CpuCoordinator, MutUntrackedOrigin]
        ] = Optional[Pointer[CpuCoordinator, MutUntrackedOrigin]](),
    ) raises:
        self.rank = rank
        self.zero_stage = zero_stage
        self.ctx = ctx
        self.cpu_coordinator_ptr = cpu_coord
        self.peer_ctxs = List[DeviceContext[Self.CT]]()
        self.comm_scratch_bytes = 0
        # 1-byte placeholders. ensure_comm_setup sizes comm_scratch for real
        # multi-GPU use; signal_buffer is a dummy on every path now (see the
        # struct docstring — the P2P comm kernels are unusable on this box,
        # and every collective early-returns for N == 1 without touching it).
        self.signal_buffer = ctx.enqueue_create_buffer[DType.uint8](1)
        self.comm_scratch = ctx.enqueue_create_buffer[DType.uint8](1)
        self.comm_scratch2 = ctx.enqueue_create_buffer[DType.uint8](1)

    def ensure_comm_setup(mut self, max_shard_bytes: Int) raises:
        """Size the staged-copy scratch shard and build peer DeviceContext
        handles. Must be called (with the largest per-rank shard size in
        bytes) before any GPU collective at N >= 2; a no-op elsewhere.
        """
        comptime if not is_cpu[Self.target]() and Self.N >= 2:
            comptime if has_nvidia_gpu_accelerator():
                if not self.cpu_coordinator_ptr:
                    raise Error(
                        "ZeroContext: a shared CpuCoordinator is required for"
                        " multi-GPU collectives (world_size >= 2)"
                    )
                if self.comm_scratch_bytes < max_shard_bytes:
                    self.comm_scratch = self.ctx.enqueue_create_buffer[
                        DType.uint8
                    ](max_shard_bytes)
                    self.comm_scratch2 = self.ctx.enqueue_create_buffer[
                        DType.uint8
                    ](max_shard_bytes)
                    self.comm_scratch_bytes = max_shard_bytes
                    self.ctx.synchronize()
                if len(self.peer_ctxs) == 0:
                    for i in range(Self.N):
                        self.peer_ctxs.append(
                            DeviceContext[Self.CT](device_id=i)
                        )
            else:
                raise Error(
                    "Multi-GPU collectives require Nvidia GPUs; not supported"
                    " on this hardware"
                )

    def allreduce_scalar(self, v: Float64) raises -> Float64:
        """Sum a host-side scalar across all ranks (any target). Returns v
        unchanged for N == 1 / missing coordinator."""
        if Self.N == 1 or not self.cpu_coordinator_ptr:
            return v
        var coord_ptr = self.cpu_coordinator_ptr.value()
        coord_ptr[].shared_scalars[unsafe_offset=self.rank] = v
        coord_ptr[].barrier1[].wait()
        var total = Float64(0.0)
        for i in range(Self.N):
            total += coord_ptr[].shared_scalars[unsafe_offset=i]
        coord_ptr[].barrier2[].wait()
        return total

    def assert_ranges_agree(
        self,
        what: StaticString,
        dest_starts: List[Int],
        pool_offsets: List[Int],
        lengths: List[Int],
    ) raises:
        """Enforce the identical-range-lists invariant of the bucketed
        collectives.

        `reducescatter_buckets` and `allgather_ranges` both require every rank
        to pass the same `(dest_starts, pool_offsets, lengths)`. Until now that
        was documented but unchecked, and violating it does NOT hang: both
        barriers sit outside the per-range loop, so barrier counts still match.
        Instead each rank indexes its PEERS' buffers at offsets taken from its
        OWN list, silently reading the wrong rows — wrong gradients, no crash,
        and any test that only asserts "it ran" stays green.

        That is a live trap for any caller whose ranges are derived from data
        rather than from the static parameter layout (the encoder's row map is
        the first such caller). So: hash the lists, sum the hashes across ranks
        with the existing host-side scalar reduce, and check the sum equals
        N x my own hash — which holds iff every rank hashed the same lists.
        Two host barriers, no device work.

        The verdict MUST be identical on every rank. The obvious test —
        "does the sum equal N times MY hash?" — is not: a rank whose hash
        happens to equal the mean passes while the others fail. At N=2 that
        cannot happen (a disagreement puts the mean strictly between the two,
        so both fail), but at N=3 with hashes 4/5/6 the middle rank passes,
        walks into the collective, and spins on a barrier its peers already
        abandoned by raising. That would turn silent corruption into a hang,
        which is worse than the error it promises.

        So the check is made symmetric: reduce both sum(h) and sum(h^2), which
        every rank receives identically, and use the equality case of
        Cauchy-Schwarz — N*sum(h^2) == sum(h)^2 iff every h is equal. Same
        inputs on every rank, therefore same verdict, therefore all ranks raise
        together and none is left waiting.

        The hash is kept to 20 bits so that both h^2 summed over N (<= 8) and
        sum(h)^2 stay well inside Float64's 53-bit exact integer range, making
        the comparison exact rather than approximate.
        """
        if Self.N == 1 or not self.cpu_coordinator_ptr:
            return
        var h = UInt64(len(lengths))
        for i in range(len(lengths)):
            h = (h * 1000003 + UInt64(dest_starts[i])) & 0xFFFFF
            h = (h * 1000003 + UInt64(pool_offsets[i])) & 0xFFFFF
            h = (h * 1000003 + UInt64(lengths[i])) & 0xFFFFF
        var mine = Float64(h)
        var sum_h = self.allreduce_scalar(mine)
        var sum_h2 = self.allreduce_scalar(mine * mine)
        if Float64(Self.N) * sum_h2 != sum_h * sum_h:
            raise Error(
                String(
                    "ZeroContext.",
                    what,
                    (
                        ": ranks disagree on the bucket range list. Every rank"
                        " must pass identical (dest_starts, pool_offsets,"
                        " lengths); divergent lists silently read peer buffers"
                        " at the wrong offsets instead of failing. Rank "
                    ),
                    self.rank,
                    " hashed ",
                    h,
                    " over ",
                    len(lengths),
                    " ranges.",
                )
            )

    def allreduce_or_host[
        dtype: DType
    ](
        self,
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        size: Int,
    ) raises:
        """Bitwise-OR reduce a small HOST-resident array across all ranks.

        Unlike the other array collectives this one is host-side on *every*
        target, including GPU builds: ranks are threads in one process
        (see `CpuCoordinator`), so peers' host buffers are directly
        addressable and no device staging is involved. It exists for the
        encoder's per-batch row map, where every rank must agree on the exact
        same set of `wte` rows before calling `allgather_ranges` /
        `reducescatter_buckets` — those collectives require identical range
        lists on all ranks, and each rank sees a different token batch.

        `src` is this rank's presence bitmap and is never written, so peers may
        read it concurrently; the union lands in `dst` (a distinct buffer). For
        N == 1 or a missing coordinator (the sequential-rank equivalence
        harness) this degenerates to a copy, which is the correct union of the
        one rank that exists.
        """
        if Self.N == 1 or not self.cpu_coordinator_ptr:
            for i in range(size):
                dst[unsafe_offset=i] = src[unsafe_offset=i]
            return
        var coord_ptr = _register_and_sync[dtype, MutAnyOrigin, MutAnyOrigin](
            self.rank, self.cpu_coordinator_ptr, src, src
        )
        for i in range(size):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
        for p in range(Self.N):
            if p == self.rank:
                continue
            var peer = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                coord_ptr[]
                .shared_inputs[unsafe_offset=p]
                .unsafe_bitcast[Scalar[dtype]]()
                .as_unsafe_any_origin()
            )
            for i in range(size):
                dst[unsafe_offset=i] |= peer[unsafe_offset=i]
        # Hold every rank's `src` alive until all peers have finished reading
        # it, mirroring the trailing barrier of the other collectives.
        coord_ptr[].barrier2[].wait()

    def allreduce_max_host[
        dtype: DType
    ](
        self,
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        size: Int,
    ) raises:
        """Elementwise-max reduce a small HOST-resident array across ranks.

        Same shape and contract as `allreduce_or_host` (host-side on every
        target, `src` never written, result in the distinct buffer `dst`, a
        plain copy for N == 1 or a missing coordinator), with `max` in place
        of `|`. It exists for QK-clip: each rank sees different data, so the
        per-(layer, head) attention-logit maxima must be reduced to the global
        S_max before any rank rescales Q/K, or the replicas diverge. One call
        replaces the 2 x L*NH barriers of reducing each head with
        `allreduce_scalar`.
        """
        if Self.N == 1 or not self.cpu_coordinator_ptr:
            for i in range(size):
                dst[unsafe_offset=i] = src[unsafe_offset=i]
            return
        var coord_ptr = _register_and_sync[dtype, MutAnyOrigin, MutAnyOrigin](
            self.rank, self.cpu_coordinator_ptr, src, src
        )
        for i in range(size):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
        for p in range(Self.N):
            if p == self.rank:
                continue
            var peer = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                coord_ptr[]
                .shared_inputs[unsafe_offset=p]
                .unsafe_bitcast[Scalar[dtype]]()
                .as_unsafe_any_origin()
            )
            for i in range(size):
                dst[unsafe_offset=i] = max(
                    dst[unsafe_offset=i], peer[unsafe_offset=i]
                )
        coord_ptr[].barrier2[].wait()

    @always_inline
    def _check_scratch[dtype: DType](self, shard_elems: Int) raises:
        if self.comm_scratch_bytes < shard_elems * size_of[Scalar[dtype]]():
            raise Error(
                "ZeroContext: comm scratch too small — call"
                " ensure_comm_setup(max_shard_bytes) before GPU collectives"
            )

    def _bucket_overlap_max(
        self, dest_starts: List[Int], lengths: List[Int], opt: Int
    ) raises -> Int:
        """Host-side validation shared by every `reducescatter_buckets` path.

        Raises if a bucket's global flat range leaves the padded vector
        `[0, N*opt)` (the collective would otherwise silently drop the
        out-of-range tail), and returns the largest bucket-shard overlap `S`
        any bucket has with ANY rank's shard, which bounds what the GPU path
        must stage through `comm_scratch`. Runs BEFORE any barrier so every
        rank raises (identical lists) instead of stranding peers
        mid-collective. The max is over all ranks, not just this one, so the
        scratch check's verdict is rank-invariant: with a per-rank max one rank
        could raise while a peer with a smaller overlap walked into the
        barrier and hung.
        """
        var worst = 0
        for b in range(len(dest_starts)):
            var d = dest_starts[b]
            if d < 0 or d + lengths[b] > Self.N * opt:
                raise Error(
                    "ZeroContext.reducescatter_buckets: bucket "
                    + String(b)
                    + " flat range ["
                    + String(d)
                    + ", "
                    + String(d + lengths[b])
                    + ") lies outside the padded vector [0, "
                    + String(Self.N * opt)
                    + ")"
                )
            for p in range(Self.N):
                var lo = p * opt
                var hi = lo + opt
                worst = max(worst, min(d + lengths[b], hi) - max(d, lo))
        return worst

    def signal_ptr(self) -> Pointer[Signal, MutUntrackedOrigin]:
        return rebind[Pointer[Signal, MutUntrackedOrigin]](
            self.signal_buffer.unsafe_ptr()
        )

    def get_rank_sigs_any(
        self,
    ) -> Array[Pointer[Signal, MutAnyOrigin], MAX_GPUS]:
        var rank_sigs_any = Array[Pointer[Signal, MutAnyOrigin], MAX_GPUS](
            uninitialized=True
        )
        for i in range(MAX_GPUS):
            rank_sigs_any[i] = (
                self.signal_ptr().unsafe_offset(i)
            ).as_unsafe_any_origin()
        return rank_sigs_any^

    def allreduce[
        dtype: DType
    ](self, ptr: Pointer[Scalar[dtype], MutAnyOrigin], size: Int,) raises:
        comptime if is_cpu[Self.target]():
            if Self.N == 1:
                return
            if not self.cpu_coordinator_ptr:
                return
            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](
                self.rank,
                self.cpu_coordinator_ptr,
                ptr,
                ptr,
            )
            _allreduce_cpu[dtype](self.rank, Self.N, size, coord_ptr)
            coord_ptr[].barrier2[].wait()
        else:
            # Staged-copy allreduce = in-place reduce-scatter + all-gather.
            # See the struct docstring for why comm's P2P kernels are not used.
            # In-place is safe by slice-disjointness: in phase 1 rank r only
            # writes its own buffer's slice [r*shard, (r+1)*shard) while peers
            # only read slice p (their own index) of r's buffer; in phase 2
            # rank r writes its slices p != r while peers read slice r.
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    var shard = size // Self.N
                    if shard * Self.N != size:
                        raise Error(
                            "ZeroContext.allreduce: size must be divisible by"
                            " N (pass the padded parameter count)"
                        )
                    self._check_scratch[dtype](shard)
                    var coord_ptr = _register_and_sync[
                        dtype, MutAnyOrigin, MutAnyOrigin
                    ](self.rank, self.cpu_coordinator_ptr, ptr, ptr)

                    # Phase 1: reduce every rank's slice[rank] into my
                    # slice[rank].
                    var scr = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                        self.comm_scratch.unsafe_ptr()
                        .unsafe_bitcast[Scalar[dtype]]()
                        .as_unsafe_any_origin()
                    )
                    comptime add_k = _add_inplace_gpu[dtype]
                    var compiled_add = self.ctx.compile_function[add_k]()
                    var my_slice = ptr.unsafe_offset(self.rank * shard)
                    for step in range(1, Self.N):
                        var p = (self.rank + step) % Self.N
                        var peer_base = rebind[
                            Pointer[Scalar[dtype], MutAnyOrigin]
                        ](
                            coord_ptr[]
                            .shared_inputs[unsafe_offset=p]
                            .unsafe_bitcast[Scalar[dtype]]()
                            .as_unsafe_any_origin()
                        )
                        var src_view = DeviceBuffer[dtype](
                            self.peer_ctxs[p],
                            peer_base.unsafe_offset(self.rank * shard),
                            shard,
                            owning=False,
                        )
                        var scr_view = DeviceBuffer[dtype](
                            self.ctx, scr, shard, owning=False
                        )
                        self.ctx.enqueue_copy(
                            dst_buf=scr_view, src_buf=src_view
                        )
                        self.ctx.enqueue_function(
                            compiled_add,
                            my_slice,
                            rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                                scr.as_unsafe_any_origin()
                            ),
                            Int64(shard),
                            grid_dim=(ceildiv(shard, _ADD_BLOCK), 1),
                            block_dim=(_ADD_BLOCK,),
                        )
                    self.ctx.synchronize()
                    coord_ptr[].barrier2[].wait()

                    # Phase 2: gather every peer's reduced slice[p].
                    for step in range(1, Self.N):
                        var p = (self.rank + step) % Self.N
                        var peer_base = rebind[
                            Pointer[Scalar[dtype], MutAnyOrigin]
                        ](
                            coord_ptr[]
                            .shared_inputs[unsafe_offset=p]
                            .unsafe_bitcast[Scalar[dtype]]()
                            .as_unsafe_any_origin()
                        )
                        var src_view = DeviceBuffer[dtype](
                            self.peer_ctxs[p],
                            peer_base.unsafe_offset(p * shard),
                            shard,
                            owning=False,
                        )
                        var dst_view = DeviceBuffer[dtype](
                            self.ctx,
                            ptr.unsafe_offset(p * shard),
                            shard,
                            owning=False,
                        )
                        self.ctx.enqueue_copy(
                            dst_buf=dst_view, src_buf=src_view
                        )
                    self.ctx.synchronize()
                    coord_ptr[].barrier1[].wait()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

    def reducescatter[
        dtype: DType
    ](
        self,
        input_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        output_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        sharded_size: Int,
    ) raises:
        comptime if is_cpu[Self.target]():
            if Self.N == 1:
                for j in range(sharded_size):
                    output_ptr[unsafe_offset=j] = input_ptr[unsafe_offset=j]
                return
            if not self.cpu_coordinator_ptr:
                return

            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](
                self.rank,
                self.cpu_coordinator_ptr,
                input_ptr,
                output_ptr,
            )
            _reducescatter_cpu[dtype](
                self.rank, Self.N, sharded_size, output_ptr, coord_ptr
            )
            coord_ptr[].barrier2[].wait()
        else:
            # Staged-copy reduce-scatter: each rank pulls slice
            # [rank*shard, (rank+1)*shard) of every peer's full input buffer
            # (length N*shard — callers pass the padded parameter count) and
            # accumulates into its own separate shard output buffer. Nobody
            # writes any input buffer, so concurrent peer reads are safe.
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    var shard = sharded_size
                    self._check_scratch[dtype](shard)
                    var coord_ptr = _register_and_sync[
                        dtype, MutAnyOrigin, MutAnyOrigin
                    ](
                        self.rank,
                        self.cpu_coordinator_ptr,
                        input_ptr,
                        output_ptr,
                    )

                    # Own slice seeds the accumulator (same-device copy).
                    self.ctx.enqueue_copy(
                        dst_ptr=output_ptr,
                        src_ptr=rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                            (
                                input_ptr.unsafe_offset(self.rank * shard)
                            ).as_unsafe_any_origin()
                        ),
                        size=shard,
                    )
                    var scr = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                        self.comm_scratch.unsafe_ptr()
                        .unsafe_bitcast[Scalar[dtype]]()
                        .as_unsafe_any_origin()
                    )
                    comptime add_k = _add_inplace_gpu[dtype]
                    var compiled_add = self.ctx.compile_function[add_k]()
                    for step in range(1, Self.N):
                        var p = (self.rank + step) % Self.N
                        var peer_base = rebind[
                            Pointer[Scalar[dtype], MutAnyOrigin]
                        ](
                            coord_ptr[]
                            .shared_inputs[unsafe_offset=p]
                            .unsafe_bitcast[Scalar[dtype]]()
                            .as_unsafe_any_origin()
                        )
                        var src_view = DeviceBuffer[dtype](
                            self.peer_ctxs[p],
                            peer_base.unsafe_offset(self.rank * shard),
                            shard,
                            owning=False,
                        )
                        var scr_view = DeviceBuffer[dtype](
                            self.ctx, scr, shard, owning=False
                        )
                        self.ctx.enqueue_copy(
                            dst_buf=scr_view, src_buf=src_view
                        )
                        self.ctx.enqueue_function(
                            compiled_add,
                            output_ptr,
                            rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                                scr.as_unsafe_any_origin()
                            ),
                            Int64(shard),
                            grid_dim=(ceildiv(shard, _ADD_BLOCK), 1),
                            block_dim=(_ADD_BLOCK,),
                        )
                    self.ctx.synchronize()
                    coord_ptr[].barrier2[].wait()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

    def reducescatter_inplace[
        dtype: DType
    ](self, ptr: Pointer[Scalar[dtype], MutAnyOrigin], size: Int,) raises:
        """In-place reduce-scatter: rank r's shard [r*shard, (r+1)*shard) of
        `ptr` is overwritten with the cross-rank SUM of that slice; every other
        slice is left holding this rank's local (unreduced) contribution.

        This is exactly `allreduce`'s phase 1 without the follow-up all-gather.
        The optimizer for ZeRO-2/3 then reads its reduced gradient shard
        directly from `ptr + rank*shard` (identical addressing to ZeRO-1's
        post-allreduce read), so no separate shard buffer is needed. `size` is
        the padded parameter count (divisible by N); shard = size // N.

        In-place is safe by slice-disjointness: rank r writes only slice r while
        every peer p reads only slice p of r's buffer (untouched by r), and r's
        own read of slice r precedes its write per element.
        """
        comptime if is_cpu[Self.target]():
            if Self.N == 1 or not self.cpu_coordinator_ptr:
                return
            var shard = size // Self.N
            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](self.rank, self.cpu_coordinator_ptr, ptr, ptr)
            _reducescatter_cpu[dtype](
                self.rank,
                Self.N,
                shard,
                (ptr.unsafe_offset(self.rank * shard)).as_unsafe_any_origin(),
                coord_ptr,
            )
            coord_ptr[].barrier2[].wait()
        else:
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    var shard = size // Self.N
                    if shard * Self.N != size:
                        raise Error(
                            "ZeroContext.reducescatter_inplace: size must be"
                            " divisible by N (pass the padded parameter count)"
                        )
                    self._check_scratch[dtype](shard)
                    var coord_ptr = _register_and_sync[
                        dtype, MutAnyOrigin, MutAnyOrigin
                    ](self.rank, self.cpu_coordinator_ptr, ptr, ptr)

                    var scr = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                        self.comm_scratch.unsafe_ptr()
                        .unsafe_bitcast[Scalar[dtype]]()
                        .as_unsafe_any_origin()
                    )
                    comptime add_k = _add_inplace_gpu[dtype]
                    var compiled_add = self.ctx.compile_function[add_k]()
                    var my_slice = ptr.unsafe_offset(self.rank * shard)
                    for step in range(1, Self.N):
                        var p = (self.rank + step) % Self.N
                        var peer_base = rebind[
                            Pointer[Scalar[dtype], MutAnyOrigin]
                        ](
                            coord_ptr[]
                            .shared_inputs[unsafe_offset=p]
                            .unsafe_bitcast[Scalar[dtype]]()
                            .as_unsafe_any_origin()
                        )
                        var src_view = DeviceBuffer[dtype](
                            self.peer_ctxs[p],
                            peer_base.unsafe_offset(self.rank * shard),
                            shard,
                            owning=False,
                        )
                        var scr_view = DeviceBuffer[dtype](
                            self.ctx, scr, shard, owning=False
                        )
                        self.ctx.enqueue_copy(
                            dst_buf=scr_view, src_buf=src_view
                        )
                        self.ctx.enqueue_function(
                            compiled_add,
                            my_slice,
                            rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                                scr.as_unsafe_any_origin()
                            ),
                            Int64(shard),
                            grid_dim=(ceildiv(shard, _ADD_BLOCK), 1),
                            block_dim=(_ADD_BLOCK,),
                        )
                    self.ctx.synchronize()
                    coord_ptr[].barrier2[].wait()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

    def reducescatter_buckets[
        dtype: DType
    ](
        self,
        pool_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        dest_starts: List[Int],
        pool_offsets: List[Int],
        lengths: List[Int],
        shard_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        opt: Int,
    ) raises:
        """Bucketed reduce-scatter for ZeRO-2/3 backward gradient bucketing.

        `pool_ptr` holds one or more contiguous gradient *buckets* this rank
        produced during backward. Bucket b lives at `pool_ptr[pool_offsets[b] :
        +lengths[b]]` and its elements map to the **global padded parameter
        flat range** `[dest_starts[b], dest_starts[b] + lengths[b])`.

        For every global flat index f covered by a bucket, the reduced value is
        the SUM over ranks of that bucket element. Index f is owned by rank
        `f // opt`; only the owning rank keeps it, **accumulating** into
        `shard_ptr[f - owner*opt]` (`+=`). The caller zeroes `shard_ptr` once
        at the first micro-step, so across a gradient-accumulation loop the
        shard ends up holding sum-over-(ranks, micro-steps) — exactly what the
        sharded AdamW step consumes, at O(bucket + shard) peak instead of
        O(full model) gradient residency.

        All ranks call this with identical `dest_starts/pool_offsets/lengths`
        for the same set of buckets, so the barriers below keep every peer's
        pool alive across the cross-rank reads and let each rank recycle its
        pool for the next bucket after the call returns.
        """
        self.assert_ranges_agree(
            "reducescatter_buckets", dest_starts, pool_offsets, lengths
        )
        var max_overlap = self._bucket_overlap_max(dest_starts, lengths, opt)
        comptime if is_cpu[Self.target]():
            if Self.N == 1:
                # Single rank: the whole vector is this rank's shard (opt ==
                # padded), so each bucket accumulates straight into shard[dest].
                for b in range(len(dest_starts)):
                    var d = dest_starts[b]
                    var po = pool_offsets[b]
                    for j in range(lengths[b]):
                        shard_ptr[unsafe_offset=d + j] += pool_ptr[
                            unsafe_offset=po + j
                        ]
                return
            if not self.cpu_coordinator_ptr:
                # N > 1 with no coordinator (the sequential-rank equivalence
                # harness): no peers to sum, so deposit only THIS rank's local
                # bucket contribution into the slice that overlaps its shard.
                # The harness scales the shard by N afterward to model the
                # all-identical-rank reduce (see test_zero_equivalence).
                var lo = self.rank * opt
                var hi = lo + opt
                for b in range(len(dest_starts)):
                    var d = dest_starts[b]
                    var po = pool_offsets[b]
                    var f0 = max(d, lo)
                    var f1 = min(d + lengths[b], hi)
                    for f in range(f0, f1):
                        shard_ptr[unsafe_offset=f - lo] += pool_ptr[
                            unsafe_offset=po + (f - d)
                        ]
                return
            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](self.rank, self.cpu_coordinator_ptr, pool_ptr, shard_ptr)
            var lo = self.rank * opt
            var hi = lo + opt
            for b in range(len(dest_starts)):
                var d = dest_starts[b]
                var po = pool_offsets[b]
                var ln = lengths[b]
                # Intersection of this bucket's flat range with my shard.
                var f0 = max(d, lo)
                var f1 = min(d + ln, hi)
                for f in range(f0, f1):
                    var sum_val = Scalar[dtype](0.0)
                    for k in range(Self.N):
                        var k_pool = rebind[
                            Pointer[Scalar[dtype], MutUntrackedOrigin]
                        ](coord_ptr[].shared_inputs[unsafe_offset=k])
                        sum_val += k_pool[unsafe_offset=po + (f - d)]
                    shard_ptr[unsafe_offset=f - lo] += sum_val
            coord_ptr[].barrier2[].wait()
        else:
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    self._reducescatter_buckets_gpu[dtype](
                        pool_ptr,
                        dest_starts,
                        pool_offsets,
                        lengths,
                        shard_ptr,
                        opt,
                        max_overlap,
                    )
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

    def _reducescatter_buckets_gpu[
        dtype: DType
    ](
        self,
        pool_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        dest_starts: List[Int],
        pool_offsets: List[Int],
        lengths: List[Int],
        shard_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        opt: Int,
        max_overlap: Int,
    ) raises:
        """Staged-copy GPU path for `reducescatter_buckets`.

        Per bucket, each rank reduces only the slice that overlaps its own
        shard: seed a scratch with its own pool sub-range, pull+add every
        peer's matching sub-range, then add the reduced slice into its shard
        accumulator. Two scratch regions (accumulator + peer staging) live in
        `comm_scratch` (sized to `opt` >= any bucket-shard overlap; a second
        `comm_scratch2` of the same size stages peer pulls).
        """
        var lo = self.rank * opt
        var hi = lo + opt
        # Host-side, before any barrier: every rank has identical lists and
        # scratch sizes, so all raise together rather than stranding peers.
        self._check_scratch[dtype](max_overlap)
        # Flush this rank's pool writes (the backward kernels that filled the
        # bucket were enqueued on self.ctx before this call) BEFORE the host
        # barrier1 inside _register_and_sync, so that once every rank passes
        # that barrier each peer's pool is GPU-complete and safe to pull. Unlike
        # allreduce/reducescatter_inplace — which the caller invokes only after
        # backward()'s trailing synchronize — reducescatter_buckets runs INLINE
        # during backward (once per layer), so its inputs are not yet flushed.
        self.ctx.synchronize()
        var coord_ptr = _register_and_sync[dtype, MutAnyOrigin, MutAnyOrigin](
            self.rank, self.cpu_coordinator_ptr, pool_ptr, shard_ptr
        )

        var acc = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
            self.comm_scratch.unsafe_ptr()
            .unsafe_bitcast[Scalar[dtype]]()
            .as_unsafe_any_origin()
        )
        var stg = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
            self.comm_scratch2.unsafe_ptr()
            .unsafe_bitcast[Scalar[dtype]]()
            .as_unsafe_any_origin()
        )
        comptime add_k = _add_inplace_gpu[dtype]
        var compiled_add = self.ctx.compile_function[add_k]()

        for b in range(len(dest_starts)):
            var d = dest_starts[b]
            var po = pool_offsets[b]
            var ln = lengths[b]
            var f0 = max(d, lo)
            var f1 = min(d + ln, hi)
            if f1 <= f0:
                continue
            var seg = f1 - f0
            var my_pool_off = po + (f0 - d)
            # Seed accumulator with my own pool slice (same-device copy).
            self.ctx.enqueue_copy(
                dst_ptr=acc,
                src_ptr=rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                    (pool_ptr.unsafe_offset(my_pool_off)).as_unsafe_any_origin()
                ),
                size=seg,
            )
            for step in range(1, Self.N):
                var p = (self.rank + step) % Self.N
                var peer_base = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                    coord_ptr[]
                    .shared_inputs[unsafe_offset=p]
                    .unsafe_bitcast[Scalar[dtype]]()
                    .as_unsafe_any_origin()
                )
                var src_view = DeviceBuffer[dtype](
                    self.peer_ctxs[p],
                    peer_base.unsafe_offset(my_pool_off),
                    seg,
                    owning=False,
                )
                var stg_view = DeviceBuffer[dtype](
                    self.ctx, stg, seg, owning=False
                )
                self.ctx.enqueue_copy(dst_buf=stg_view, src_buf=src_view)
                self.ctx.enqueue_function(
                    compiled_add,
                    acc,
                    rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                        stg.as_unsafe_any_origin()
                    ),
                    Int64(seg),
                    grid_dim=(ceildiv(seg, _ADD_BLOCK), 1),
                    block_dim=(_ADD_BLOCK,),
                )
            # Accumulate the reduced slice into my shard: shard[f0-lo] += acc.
            self.ctx.enqueue_function(
                compiled_add,
                shard_ptr.unsafe_offset((f0 - lo)),
                rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                    acc.as_unsafe_any_origin()
                ),
                Int64(seg),
                grid_dim=(ceildiv(seg, _ADD_BLOCK), 1),
                block_dim=(_ADD_BLOCK,),
            )
        self.ctx.synchronize()
        coord_ptr[].barrier2[].wait()

    def allgather[
        dtype: DType
    ](
        self,
        ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        sharded_size: Int,
    ) raises:
        comptime if is_cpu[Self.target]():
            if Self.N == 1:
                return
            if not self.cpu_coordinator_ptr:
                return

            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](
                self.rank,
                self.cpu_coordinator_ptr,
                ptr,
                ptr,
            )
            _allgather_cpu[dtype](self.rank, Self.N, sharded_size, coord_ptr)
            coord_ptr[].barrier2[].wait()
        else:
            # Staged-copy all-gather: rank r's shard already sits at
            # ptr + r*shard of its own full buffer; pull every peer p's slice
            # [p*shard, (p+1)*shard) from p's buffer into mine. Rank r never
            # writes its own slice r (peers read exactly that slice), so
            # concurrent pulls are safe.
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    var shard = sharded_size
                    var coord_ptr = _register_and_sync[
                        dtype, MutAnyOrigin, MutAnyOrigin
                    ](self.rank, self.cpu_coordinator_ptr, ptr, ptr)
                    for step in range(1, Self.N):
                        var p = (self.rank + step) % Self.N
                        var peer_base = rebind[
                            Pointer[Scalar[dtype], MutAnyOrigin]
                        ](
                            coord_ptr[]
                            .shared_inputs[unsafe_offset=p]
                            .unsafe_bitcast[Scalar[dtype]]()
                            .as_unsafe_any_origin()
                        )
                        var src_view = DeviceBuffer[dtype](
                            self.peer_ctxs[p],
                            peer_base.unsafe_offset(p * shard),
                            shard,
                            owning=False,
                        )
                        var dst_view = DeviceBuffer[dtype](
                            self.ctx,
                            ptr.unsafe_offset(p * shard),
                            shard,
                            owning=False,
                        )
                        self.ctx.enqueue_copy(
                            dst_buf=dst_view, src_buf=src_view
                        )
                    self.ctx.synchronize()
                    coord_ptr[].barrier2[].wait()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

    def allgather_ranges[
        dtype: DType
    ](
        self,
        shard_base: Pointer[Scalar[dtype], MutAnyOrigin],
        shard_size: Int,
        dst_base: Pointer[Scalar[dtype], MutAnyOrigin],
        dst_offsets: List[Int],
        flat_starts: List[Int],
        lengths: List[Int],
    ) raises:
        """Gather arbitrary flat sub-ranges of the *conceptual full* parameter
        vector out of the per-rank persistent shards into a local window.

        This is the primitive behind ZeRO-3 per-layer parameter streaming. The
        full vector is sharded so that rank r owns indices
        `[r*shard_size, (r+1)*shard_size)`, stored at local offset 0 of its
        `shard_base` buffer. Every rank calls this collective with the SAME
        `(dst_offsets, flat_starts, lengths)` lists (they describe the tensor
        slices of the layer being streamed); each rank fills its OWN `dst_base`
        window — range i lands at `dst_base + dst_offsets[i]` and covers
        `[flat_starts[i], flat_starts[i]+lengths[i])` of the full vector.

        For each requested range and each rank p, the intersection with p's
        shard is copied from p's shard (a same-device copy when p is me, a
        driver-staged cross-device pull otherwise, mirroring `allgather`). No
        shard is ever written, so concurrent peer reads are safe; a trailing
        barrier orders this gather against the next collective's slot reuse.
        """
        self.assert_ranges_agree(
            "allgather_ranges", dst_offsets, flat_starts, lengths
        )
        var count = len(lengths)
        comptime if is_cpu[Self.target]():
            if Self.N == 1:
                # Single rank owns the whole vector at local offset 0.
                for i in range(count):
                    var fs = flat_starts[i]
                    var d = dst_base.unsafe_offset(dst_offsets[i])
                    if Int(d) == Int(shard_base.unsafe_offset(fs)):
                        continue  # in-place: identity, nothing to copy
                    for j in range(lengths[i]):
                        d[unsafe_offset=j] = shard_base[unsafe_offset=fs + j]
                return
            if not self.cpu_coordinator_ptr:
                # N > 1 with no coordinator (the sequential-rank equivalence
                # harness): only THIS rank's shard is addressable, so copy
                # just the intersection of each range with
                # [rank*shard_size, (rank+1)*shard_size), the same rule
                # reducescatter_buckets uses in its no-coordinator branch.
                # (This used to treat the local shard as the whole vector and
                # read out of bounds.)
                var my_lo = self.rank * shard_size
                var my_hi = my_lo + shard_size
                for i in range(count):
                    var fs = flat_starts[i]
                    var lo = max(fs, my_lo)
                    var hi = min(fs + lengths[i], my_hi)
                    if hi <= lo:
                        continue
                    var d = dst_base.unsafe_offset(dst_offsets[i] + (lo - fs))
                    var src = shard_base.unsafe_offset(lo - my_lo)
                    if Int(d) == Int(src):
                        continue  # own shard already sits at the destination
                    for j in range(hi - lo):
                        d[unsafe_offset=j] = src[unsafe_offset=j]
                return
            var coord_ptr = _register_and_sync[
                dtype, MutAnyOrigin, MutAnyOrigin
            ](self.rank, self.cpu_coordinator_ptr, shard_base, shard_base)
            for i in range(count):
                var fs = flat_starts[i]
                var ln = lengths[i]
                var d = dst_base.unsafe_offset(dst_offsets[i])
                for p in range(Self.N):
                    var lo = max(fs, p * shard_size)
                    var hi = min(fs + ln, (p + 1) * shard_size)
                    if hi <= lo:
                        continue
                    var peer = rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
                        coord_ptr[]
                        .shared_inputs[unsafe_offset=p]
                        .unsafe_bitcast[Scalar[dtype]]()
                        .as_unsafe_any_origin()
                    )
                    var d_off = lo - fs
                    var s_off = lo - p * shard_size
                    if Int(d.unsafe_offset(d_off)) == Int(
                        peer.unsafe_offset(s_off)
                    ):
                        continue  # own shard already at the destination
                    for j in range(hi - lo):
                        d[unsafe_offset=d_off + j] = peer[
                            unsafe_offset=s_off + j
                        ]
            coord_ptr[].barrier2[].wait()
        else:
            comptime if Self.N >= 2:
                comptime if has_nvidia_gpu_accelerator():
                    var coord_ptr = _register_and_sync[
                        dtype, MutAnyOrigin, MutAnyOrigin
                    ](
                        self.rank,
                        self.cpu_coordinator_ptr,
                        shard_base,
                        shard_base,
                    )
                    for i in range(count):
                        var fs = flat_starts[i]
                        var ln = lengths[i]
                        for p in range(Self.N):
                            var lo = max(fs, p * shard_size)
                            var hi = min(fs + ln, (p + 1) * shard_size)
                            if hi <= lo:
                                continue
                            var n = hi - lo
                            var d = (
                                dst_base.unsafe_offset(dst_offsets[i])
                            ).unsafe_offset((lo - fs))
                            if p == self.rank:
                                if Int(d) == Int(
                                    shard_base.unsafe_offset(
                                        (lo - p * shard_size)
                                    )
                                ):
                                    # Own shard already at the destination
                                    # (params_memory case): a src == dst
                                    # memcpy is formally undefined; skip.
                                    continue
                                self.ctx.enqueue_copy(
                                    dst_ptr=d,
                                    src_ptr=rebind[
                                        Pointer[Scalar[dtype], ImmutAnyOrigin]
                                    ](
                                        (
                                            shard_base.unsafe_offset(
                                                (lo - p * shard_size)
                                            )
                                        ).as_unsafe_any_origin()
                                    ),
                                    size=n,
                                )
                            else:
                                var peer_base = rebind[
                                    Pointer[Scalar[dtype], MutAnyOrigin]
                                ](
                                    coord_ptr[]
                                    .shared_inputs[unsafe_offset=p]
                                    .unsafe_bitcast[Scalar[dtype]]()
                                    .as_unsafe_any_origin()
                                )
                                var src_view = DeviceBuffer[dtype](
                                    self.peer_ctxs[p],
                                    peer_base.unsafe_offset(
                                        (lo - p * shard_size)
                                    ),
                                    n,
                                    owning=False,
                                )
                                var dst_view = DeviceBuffer[dtype](
                                    self.ctx, d, n, owning=False
                                )
                                self.ctx.enqueue_copy(
                                    dst_buf=dst_view, src_buf=src_view
                                )
                    self.ctx.synchronize()
                    coord_ptr[].barrier2[].wait()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )
            else:
                # N == 1 GPU: own buffer holds the whole vector at offset 0.
                for i in range(count):
                    if Int(dst_base.unsafe_offset(dst_offsets[i])) == Int(
                        shard_base.unsafe_offset(flat_starts[i])
                    ):
                        continue  # in-place: identity
                    self.ctx.enqueue_copy(
                        dst_ptr=dst_base.unsafe_offset(dst_offsets[i]),
                        src_ptr=rebind[Pointer[Scalar[dtype], ImmutAnyOrigin]](
                            (
                                shard_base.unsafe_offset(flat_starts[i])
                            ).as_unsafe_any_origin()
                        ),
                        size=lengths[i],
                    )
                self.ctx.synchronize()

    def comm_bytes(self) -> Int:
        """Exact device bytes held by this rank's collective scratch buffers.

        `comm_scratch` / `comm_scratch2` are the staged-copy landing zones sized
        by `ensure_comm_setup` (1-byte dummies before that runs, and on CPU /
        N == 1 builds); `signal_buffer` is a 1-byte dummy kept only for the
        unused comm-based gather path. All three are `uint8`, so the element
        count is already the byte count. Read off the live buffers so this stays
        exact if the scratch sizing changes. Used by the trainer's
        LLMM_MEM_REPORT accounting; see `GPT2.memory_report_json`.
        """
        return (
            len(self.comm_scratch)
            + len(self.comm_scratch2)
            + len(self.signal_buffer)
        )


# ===----------------------------------------------------------------------=== #
# ShardedParameter for Zero-3 Sharding & Offload
# ===----------------------------------------------------------------------=== #


struct ShardedParameter[
    dtype: DType, N_GPUS: Int, target: StaticString, offload: Bool = False
]:
    var sharded_buffer: DeviceBuffer[Self.dtype]
    var host_sharded_buffer: HostBuffer[Self.dtype]
    var size: Int
    var sharded_size: Int

    def __init__(out self, size: Int, ctx: DeviceContext) raises:
        self.size = size
        self.sharded_size = size // Self.N_GPUS

        comptime if Self.target == "cpu":
            self.sharded_buffer = ctx.enqueue_create_buffer[Self.dtype](
                self.sharded_size
            )
            self.host_sharded_buffer = ctx.enqueue_create_host_buffer[
                Self.dtype
            ](1)
        else:
            self.sharded_buffer = ctx.enqueue_create_buffer[Self.dtype](
                self.sharded_size
            )
            comptime if Self.offload:
                self.host_sharded_buffer = ctx.enqueue_create_host_buffer[
                    Self.dtype
                ](self.sharded_size)
            else:
                self.host_sharded_buffer = ctx.enqueue_create_host_buffer[
                    Self.dtype
                ](1)

    @always_inline
    def load_to_gpu(self, ctx: DeviceContext) raises -> None:
        comptime if Self.offload and not is_cpu[Self.target]():
            self.sharded_buffer.enqueue_copy_from(self.host_sharded_buffer)
            ctx.synchronize()

    @always_inline
    def offload_to_cpu(self, ctx: DeviceContext) raises -> None:
        comptime if Self.offload and not is_cpu[Self.target]():
            self.sharded_buffer.enqueue_copy_to(self.host_sharded_buffer)
            ctx.synchronize()

    def gather[
        in_layout: TensorLayout, out_layout: TensorLayout
    ](
        self,
        zero_ctx: ZeroContext[Self.target, Self.N_GPUS, _],
        all_sharded_buffers: Array[
            Pointer[Scalar[Self.dtype], MutUntrackedOrigin], Self.N_GPUS
        ],
        in_tensor_layout: in_layout,
        out_tensor_layout: out_layout,
    ) raises -> DeviceBuffer[Self.dtype]:
        var full_buffer = zero_ctx.ctx.enqueue_create_buffer[Self.dtype](
            self.size
        )

        comptime if is_cpu[Self.target]():
            if Self.N_GPUS == 1:
                var dest_ptr = full_buffer.unsafe_ptr()
                var src_ptr = all_sharded_buffers[0]
                for j in range(self.size):
                    dest_ptr[unsafe_offset=j] = src_ptr[unsafe_offset=j]
                return full_buffer
            if not zero_ctx.cpu_coordinator_ptr:
                return full_buffer
            var coord_ptr = _register_and_sync[
                Self.dtype, MutUntrackedOrigin, MutUntrackedOrigin
            ](
                zero_ctx.rank,
                zero_ctx.cpu_coordinator_ptr,
                all_sharded_buffers[zero_ctx.rank],
                full_buffer.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )

            var offset = zero_ctx.rank * self.sharded_size
            for k in range(Self.N_GPUS):
                var k_output_ptr = rebind[
                    Pointer[Scalar[Self.dtype], MutUntrackedOrigin]
                ](coord_ptr[].shared_outputs[unsafe_offset=k])
                var my_input_ptr = rebind[
                    Pointer[Scalar[Self.dtype], MutUntrackedOrigin]
                ](coord_ptr[].shared_inputs[unsafe_offset=zero_ctx.rank])
                for j in range(self.sharded_size):
                    k_output_ptr[unsafe_offset=offset + j] = my_input_ptr[
                        unsafe_offset=j
                    ]
            coord_ptr[].barrier2[].wait()
        else:
            comptime if Self.N_GPUS == 1:
                var dest_ptr = rebind[
                    Pointer[Scalar[Self.dtype], MutAnyOrigin]
                ](full_buffer.unsafe_ptr().as_unsafe_any_origin())
                var src_ptr = rebind[
                    Pointer[Scalar[Self.dtype], ImmutAnyOrigin]
                ](all_sharded_buffers[0].as_unsafe_any_origin())
                zero_ctx.ctx.enqueue_copy(
                    dst_ptr=dest_ptr,
                    src_ptr=src_ptr,
                    size=self.size,
                )
                zero_ctx.ctx.synchronize()
            else:
                # Same CUDA P2P requirement — raises on non-NVIDIA for N_GPUS>=2.
                comptime if has_nvidia_gpu_accelerator():
                    var input_tensors = Array[
                        TileTensor[Self.dtype, in_layout, ImmutAnyOrigin],
                        Self.N_GPUS,
                    ](uninitialized=True)

                    var out_tile = TileTensor(
                        Span[Scalar[Self.dtype], MutAnyOrigin](
                            unsafe_ptr=rebind[
                                Pointer[Scalar[Self.dtype], MutAnyOrigin]
                            ](full_buffer.unsafe_ptr().as_unsafe_any_origin()),
                            length=self.size,
                        ),
                        out_tensor_layout,
                    )

                    # MAX 26.6's allgather takes every device's output slots,
                    # laid out [device * N_GPUS + source], and this rank only
                    # writes its own slice. Each slot names this rank's
                    # out_tile, as the single-slice API did before.
                    var output_tensors = Array[
                        TileTensor[Self.dtype, out_layout, MutAnyOrigin],
                        Self.N_GPUS * Self.N_GPUS,
                    ](uninitialized=True)
                    for i in range(Self.N_GPUS * Self.N_GPUS):
                        output_tensors[i] = out_tile

                    for i in range(Self.N_GPUS):
                        input_tensors[i] = TileTensor(
                            Span[Scalar[Self.dtype], ImmutAnyOrigin](
                                unsafe_ptr=rebind[
                                    Pointer[Scalar[Self.dtype], ImmutAnyOrigin]
                                ](
                                    all_sharded_buffers[
                                        i
                                    ].as_unsafe_any_origin()
                                ),
                                length=self.sharded_size,
                            ),
                            in_tensor_layout,
                        )

                    var rank_sigs_any = Array[
                        Pointer[Signal, MutAnyOrigin], Self.N_GPUS
                    ](uninitialized=True)
                    for i in range(Self.N_GPUS):
                        rank_sigs_any[i] = (
                            zero_ctx.signal_ptr().unsafe_offset(i)
                        ).as_unsafe_any_origin()

                    allgather[
                        Self.dtype,
                        Self.N_GPUS,
                        in_layout,
                        ImmutAnyOrigin,
                        out_layout,
                        MutAnyOrigin,
                    ](
                        input_tensors,
                        output_tensors,
                        rank_sigs_any,
                        zero_ctx.ctx,
                        my_rank=zero_ctx.rank,
                    )
                    zero_ctx.ctx.synchronize()
                else:
                    raise Error(
                        "Multi-GPU collectives require Nvidia GPUs; not"
                        " supported on this hardware"
                    )

        return full_buffer
