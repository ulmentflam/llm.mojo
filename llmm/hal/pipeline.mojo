# ===----------------------------------------------------------------------=== #
# hal.pipeline: producer/consumer stage ring over SMEM.
#
# NVIDIA: structured_kernels' ProducerConsumerPipeline over NvidiaMbarBackend
#   (mbarrier.init/arrive/try_wait.parity).
# Metal 4 / portable: our SmemCounterBackend (int32 counters in SMEM, no
#   mbarrier, no s_sleep). Exact on GB10 and on an M4 Max (Metal 4) with
#   release/acquire; relaxed ordering is wrong on Apple (pb_pipe_own_relaxed
#   is an expected failure). AmdCounterBackend does not compile on NVIDIA
#   (LLVM cannot select llvm.amdgcn.s.sleep), so it is not used.
# CPU: no pipeline. CPU recipes run producer and consumer steps inline.
#
# Phase convention (shown by tests/mac/pb_pipe_own.mojo -D TRACE=1, pinned by
# tests/test_hal_pipeline.mojo):
# ProducerConsumerPipeline hands the producer phase = lap + 1 and the
# consumer phase = lap.
#
# Metal has no forward-progress guarantee between simdgroups, and no async
# copy to overlap, so recipes keep stages=1 + barrier() there by default
# (`DEFAULT_STAGES`). The counter backend stays available for experiments.
#
# Why this abstraction. A producer/consumer ring is how NVIDIA overlaps
# cp.async loads with `mma.sync`, and the bookkeeping (stage index, phase
# flips, who waits on whom) is the part that goes wrong. Modular's
# `ProducerConsumerPipeline` already does that bookkeeping over a pluggable
# `PipelineBackend`, so the hal supplies only the backends.
#
# - NVIDIA uses `NvidiaMbarBackend`: hardware mbarriers (`mbarrier.arrive`,
#   `try_wait.parity`).
# - Metal gets our own `SmemCounterBackend`: mbarriers do not exist there,
#   and Modular's `AmdCounterBackend` does not compile on NVIDIA (LLVM cannot
#   select `llvm.amdgcn.s.sleep`), so it is no portable fallback. Our
#   full/empty counters only ever increase and are compared against (phase
#   +/- 1) times the arrival count, so there is no flag to reset between
#   laps.
# - Why release/acquire ordering in the SMEM-counter backend (Metal; NVIDIA
#   uses hardware mbarriers, which carry their own ordering): relaxed ordering
#   fails on Apple (`pb_pipe_own_relaxed`, 32/32 lanes), and no
#   threadgroup-fence intrinsic was found in the MAX API to fix it.
#   Release/acquire needs a Metal 4 deployment target.
# - Why Metal defaults to stages=1 plus `barrier()`: with no async copy there
#   is nothing to overlap, and Apple gives no forward-progress guarantee
#   between simdgroups, so one spinning on another can hang.
# - Why the phase convention is pinned in a test: it was found by tracing,
#   not documented, so a Modular update could change it silently.
# ===----------------------------------------------------------------------=== #

from max.gpu.memory import AddressSpace
from std.atomic import Atomic, Ordering
from std.sys.info import is_apple_gpu, is_nvidia_gpu
from structured_kernels.pipeline import ProducerConsumerPipeline
from structured_kernels.pipeline_backend import (
    NvidiaMbarBackend,
    PipelineBackend,
)

from .target import Device

# Memory ordering of the SMEM-counter protocol (Metal backend): release/acquire.
# Apple needs a Metal 4 deployment target for that, which the compile gate
# `--target-accelerator apple-m4-metal4` provides (plain `metal:4` does not).
comptime ARRIVE_ORD = Ordering.release
comptime WAIT_ORD = Ordering.acquire

comptime CtrPtr = Pointer[
    Int32, MutUntrackedOrigin, address_space=AddressSpace.shared
]

# Stages a recipe should use by default: >1 only where there is an async copy
# to overlap with the MMA (NVIDIA).
comptime DEFAULT_STAGES = 2 if is_nvidia_gpu() else 1


struct SmemCounterBackend[producer_arrivals: Int32, consumer_arrivals: Int32](
    PipelineBackend, TrivialRegisterPassable
):
    """full[s] / empty[s] are monotonically increasing arrival counters.

    wait_full(stage, phase):  spin until full[stage]  >= (phase + 1) * producer_arrivals
    wait_empty(stage, phase): spin until empty[stage] >= (phase - 1) * consumer_arrivals
    Arrivals are release fetch_adds, waits are acquire loads (NVIDIA; Metal 4).
    """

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
        return (
            self._count(self.empty.unsafe_offset(Int(stage)))
            >= (Int32(phase) - 1) * Self.consumer_arrivals
        )

    def wait_full[
        ticks: Optional[UInt32] = None
    ](self, stage: UInt32, phase: UInt32):
        while not self.try_full(stage, phase):
            pass

    def wait_empty[
        ticks: Optional[UInt32] = None
    ](self, stage: UInt32, phase: UInt32):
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


comptime CounterPipeline[
    stages: Int, P: Int32, C: Int32
] = ProducerConsumerPipeline[stages, SmemCounterBackend[P, C]]
"""Portable pipeline: works on every GPU target (Metal 4, and NVIDIA)."""

comptime MbarPipeline[stages: Int] = ProducerConsumerPipeline[
    stages, NvidiaMbarBackend[stages]
]
"""NVIDIA-only pipeline (mbarrier). Does not compile for Metal."""

comptime USE_MBAR = is_nvidia_gpu()
"""True where the mbarrier pipeline exists. Mojo cannot alias a *type* on a
target condition and still call methods on it (the alias stays unfolded until
instantiation), so a recipe that wants both writes
`comptime if USE_MBAR: <body with MbarPipeline> else: <body with CounterPipeline>`,
or is written once, generic over `B: PipelineBackend`, and called with either
backend from that `comptime if`. Recipes that are happy with the portable
backend use `CounterPipeline` alone."""


@always_inline
def make_mbar_pipeline[
    stages: Int
](producers: Int32, consumers: Int32) -> MbarPipeline[stages]:
    """NVIDIA only. Allocate the SMEM mbarriers, init them from thread 0 and
    `barrier()`. Every thread of the block must call this together."""
    from layout.tma_async import SharedMemBarrier
    from max.gpu import barrier, thread_idx
    from std.memory import stack_allocation

    var bars = stack_allocation[
        2 * stages, SharedMemBarrier, address_space=AddressSpace.shared
    ]()
    var pipe = MbarPipeline[stages](bars)
    if thread_idx.x == 0:
        pipe.init_mbars(producers, consumers)
    barrier()
    return pipe


@always_inline
def make_counter_pipeline[
    stages: Int, P: Int32, C: Int32
]() -> CounterPipeline[stages, P, C]:
    """Portable (Metal 4 and NVIDIA). Allocate the SMEM counters, zero them from
    thread 0 and `barrier()`. Every thread of the block must call this together.
    """
    from max.gpu import barrier, thread_idx
    from std.memory import stack_allocation

    var ctrs = stack_allocation[
        2 * stages, DType.int32, address_space=AddressSpace.shared
    ]()
    var pipe = CounterPipeline[stages, P, C](ctrs)
    if thread_idx.x == 0:
        pipe.init_mbars(P, C)
    barrier()
    return pipe
