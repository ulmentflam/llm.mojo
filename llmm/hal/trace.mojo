# ===----------------------------------------------------------------------=== #
# hal.trace: zero-cost-when-off per-kernel device tracing.
#
# Kernels take a `trace: KernelTrace` argument and call `trace_event`. With
# the default build `KernelTrace` is `NullTrace`, a zero-field struct: it adds
# 0 bytes of kernel-argument ABI and `trace_event` compiles to nothing (the
# `comptime if` is on a parse-time define, not on the target). With
# `-D LLMM_TRACE_GPU=1` it is `GmemTrace`, one UInt64 pointer, filled with
# `%globaltimer` nanoseconds on NVIDIA. On Metal there is no device timer yet,
# so events record 0 there and the host should not enable it.
#
# Why this abstraction. `llmm/profiler.mojo` times CPU work only, and GPU
# phase timing was synchronize plus wall clock, so there was no per-kernel
# device timeline.
#
# - Why `NullTrace` as the default: a zero-field struct adds no kernel
#   argument and `trace_event` compiles away, so ordinary builds pay nothing
#   and keep the same kernel ABI.
# - Why the switch is a parse-time define (`-D LLMM_TRACE_GPU=1`) rather than
#   a target check: tracing is a per-build choice, not a per-backend one.
# - Timestamps are `%globaltimer` nanoseconds; Metal has no device timer yet,
#   so events record 0 there.
# ===----------------------------------------------------------------------=== #

from std.sys import inlined_assembly, is_defined
from std.sys.info import is_nvidia_gpu
from structured_kernels.trace_buf import GmemTrace, NullTrace, TraceBuf

comptime TRACE_GPU = is_defined["LLMM_TRACE_GPU"]()
comptime KernelTrace = GmemTrace if TRACE_GPU else NullTrace


@always_inline
def device_time_ns() -> UInt64:
    """Nanosecond device clock: `%globaltimer` on NVIDIA, 0 elsewhere."""
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "mov.u64 $0, %globaltimer;",
            UInt64,
            constraints="=l",
            has_side_effect=True,
        ]()
    else:
        return 0


@always_inline
def trace_event[T: TraceBuf](trace: T, slot: Int, tag: UInt64 = 0):
    """Record (timestamp ^ tag) at `trace[slot]`. A no-op for NullTrace."""
    comptime if TRACE_GPU:
        trace.store(slot, device_time_ns() ^ tag)
