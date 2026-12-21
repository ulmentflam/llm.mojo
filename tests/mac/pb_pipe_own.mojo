# Mac probe pb_pipe_own (from C0 probe b3): our OWN PipelineBackend (shared-memory atomic counters, no mbarrier, no
# s_sleep) plugged into structured_kernels' ProducerConsumerPipeline, run on sm_121.
# A hang (no probe= line before the script timeout) is reported as status=hang by
# scripts/mac_probes.sh. This is the shape of the hal Metal pipeline backend. -D TRACE=1 prints the phase
# values the pipeline hands the backend.
from structured_kernels.pipeline import ProducerConsumerPipeline
from structured_kernels.pipeline_backend import PipelineBackend
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu import thread_idx, barrier, WARP_SIZE
from std.memory import Pointer, stack_allocation
from std.atomic import Atomic, Ordering
from std.sys import is_defined
from std.sys.info import _accelerator_arch, is_apple_gpu

comptime NUM_STAGES = 2 if is_defined["TRACE"]() else 4
comptime ITERS = 5 if is_defined["TRACE"]() else 256
# Metal (pre-Metal-4 deployment) rejects release/acquire atomics: relaxed there, and the
# hal Metal backend must pair it with a threadgroup fence (open item, see design doc).
# `-D ACQREL=1` forces release/acquire (Metal 4); without it Apple uses relaxed.
comptime ACQREL = is_defined["ACQREL"]() or not is_apple_gpu()
comptime ARRIVE_ORD = Ordering.release if ACQREL else Ordering.relaxed
comptime WAIT_ORD = Ordering.acquire if ACQREL else Ordering.relaxed
# The verdict line is printed from host code, where is_apple_gpu() is always False, so
# ACQREL above reads True there even for the relaxed kernel. Name the ordering from the
# host's view of the accelerator instead ("metal:..." by default, "apple-mN-metal4" when
# --target-accelerator is given), mirroring the kernel-side rule.
comptime _HOST_TARGETS_APPLE = _accelerator_arch().startswith(
    "metal"
) or _accelerator_arch().startswith("apple")
comptime ORD_NAME = (
    "acqrel" if is_defined["ACQREL"]() or not _HOST_TARGETS_APPLE else "relaxed"
)
comptime CtrPtr = Pointer[
    Int32, MutUntrackedOrigin, address_space=AddressSpace.shared
]


struct SmemCounterBackend[producer_arrivals: Int32, consumer_arrivals: Int32](
    PipelineBackend, TrivialRegisterPassable
):
    comptime BarrierStorage = Int32
    comptime Handle = CtrPtr
    var full: CtrPtr
    var empty: CtrPtr

    @staticmethod
    def __init__[num_stages: Int](ptr: CtrPtr) -> Self:
        return Self(full=ptr, empty=ptr.unsafe_offset(num_stages))

    def __init__(out self, *, full: CtrPtr, empty: CtrPtr):
        self.full = full
        self.empty = empty

    @staticmethod
    def storage_elems[num_stages: Int]() -> Int:
        return 2 * num_stages

    def init_barriers[
        num_stages: Int
    ](self, producer_arrive_count: Int32, consumer_arrive_count: Int32):
        for i in range(num_stages):
            self.full[unsafe_offset=i] = 0
            self.empty[unsafe_offset=i] = 0

    @always_inline
    def _count(self, p: CtrPtr) -> Int32:
        return Atomic[Int32].load[ordering=WAIT_ORD](p)

    def try_full(self, stage: UInt32, phase: UInt32) -> Bool:
        return (
            self._count(self.full.unsafe_offset(Int(stage)))
            >= Int32(phase + 1) * Self.producer_arrivals
        )

    def try_empty(self, stage: UInt32, phase: UInt32) -> Bool:
        # Measured (-D TRACE=1): the pipeline hands the producer phase = lap + 1 (mbarrier
        # parity convention, lap 0 must pass on a fresh slot) and the consumer phase = lap.
        return (
            self._count(self.empty.unsafe_offset(Int(stage)))
            >= (Int32(phase) - 1) * Self.consumer_arrivals
        )

    def wait_full[
        ticks: Optional[UInt32] = None
    ](self, stage: UInt32, phase: UInt32):
        comptime if is_defined["TRACE"]():
            print(
                "wait_full stage",
                stage,
                "phase",
                phase,
                "ok",
                self.try_full(stage, phase),
            )
            return
        while not self.try_full(stage, phase):
            pass

    def wait_empty[
        ticks: Optional[UInt32] = None
    ](self, stage: UInt32, phase: UInt32):
        comptime if is_defined["TRACE"]():
            print(
                "wait_empty stage",
                stage,
                "phase",
                phase,
                "ok",
                self.try_empty(stage, phase),
            )
            return
        while not self.try_empty(stage, phase):
            pass

    def arrive_full(self, stage: UInt32):
        _ = Atomic[Int32].fetch_add[ordering=ARRIVE_ORD](
            self.full.unsafe_offset(Int(stage)), 1
        )

    def arrive_empty(self, stage: UInt32):
        _ = Atomic[Int32].fetch_add[ordering=ARRIVE_ORD](
            self.empty.unsafe_offset(Int(stage)), 1
        )

    def full_handle(self, stage: UInt32) -> Self.Handle:
        return self.full.unsafe_offset(Int(stage))

    def empty_handle(self, stage: UInt32) -> Self.Handle:
        return self.empty.unsafe_offset(Int(stage))


comptime BK = SmemCounterBackend[Int32(WARP_SIZE), Int32(WARP_SIZE)]


def pipe_kernel(out_ptr: Pointer[Int32, MutAnyOrigin]):
    var bars = stack_allocation[
        2 * NUM_STAGES, DType.int32, address_space=AddressSpace.shared
    ]()
    var ring = stack_allocation[
        NUM_STAGES * WARP_SIZE, DType.int32, address_space=AddressSpace.shared
    ]()
    var pipe = ProducerConsumerPipeline[NUM_STAGES, BK](bars)
    var t = Int(thread_idx.x)
    var lane = t % WARP_SIZE
    if t == 0:
        pipe.init_mbars(Int32(WARP_SIZE), Int32(WARP_SIZE))
    barrier()
    if t < WARP_SIZE:
        for it in range(ITERS):
            var stage = pipe.acquire_producer()
            var s = Int(stage.index())
            ring[unsafe_offset=s * WARP_SIZE + lane] = Int32(
                it * WARP_SIZE + lane
            )
            pipe.backend.arrive_full(stage.index())
            stage^.release()
    else:
        var acc = Int32(0)
        for _ in range(ITERS):
            var stage = pipe.acquire_consumer()
            var s = Int(stage.index())
            acc += ring[unsafe_offset=s * WARP_SIZE + lane]
            stage^.release()
        out_ptr[unsafe_offset=lane] = acc


def main() raises:
    var ctx = DeviceContext()
    var o_d = ctx.enqueue_create_buffer[DType.int32](WARP_SIZE)
    var o_h = ctx.enqueue_create_host_buffer[DType.int32](WARP_SIZE)
    var k = ctx.compile_function[pipe_kernel]()
    ctx.enqueue_function(
        k, o_d.unsafe_ptr(), grid_dim=1, block_dim=2 * WARP_SIZE
    )
    ctx.enqueue_copy(o_h, o_d)
    ctx.synchronize()
    var bad = 0
    for lane in range(WARP_SIZE):
        var want = Int32(0)
        for it in range(ITERS):
            want += Int32(it * WARP_SIZE + lane)
        if o_h[lane] != want:
            bad += 1
    print(
        "probe=pb_pipe_own_"
        + ORD_NAME
        + " status="
        + ("pass" if bad == 0 else "fail")
        + " detail=bad_lanes="
        + String(bad)
        + " lane0="
        + String(o_h[0])
    )
