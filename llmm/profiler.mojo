from std.os import getenv

from std.sys import is_defined
from std.ffi import external_call
from std.time import global_perf_counter_ns
from max.algorithm import sync_parallelize
from max.gpu import block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from structured_kernels.trace_buf import GmemTrace, NullTrace, TraceBuf
from llmm.hal.trace import KernelTrace, TRACE_GPU as GPU_TRACE_ON, trace_event
from llmm.memory import heap_alloc


# Per-thread CPU trace, written directly as Perfetto/Chrome-trace JSON.
#
# We tried Mojo's native std.runtime.tracing (the LLVM TimeTraceProfiler that
# Modular uses internally): it captures per-thread spans correctly, but the MAX
# runtime only flushes them when its last DeviceContext is destroyed, and the
# GPT2 model leaks a context reference, so the trace never gets written. This
# mechanism sidesteps that entirely — it has no dependency on the MAX profiler,
# works in a compiled binary (no `mojo run` needed), and is cross-platform
# (pthread_self + plain file writes, so macOS and Linux alike, unlike nsys).
#
# The output file is an array of "X" (complete) events that the harness brackets
# with `[` ... `trace_end ]` (see thread_trace_begin/end). Each event carries the
# worker's real OS thread id (pthread_self) as `tid`, so the ~20 CPU worker
# threads land on their own lanes in https://ui.perfetto.dev.


@always_inline
def thread_trace_path() -> String:
    """The per-thread trace output path, or "" when tracing is disabled."""
    return getenv("LLMM_THREAD_TRACE")


def thread_trace_begin(path: String) raises:
    """Truncate the trace file and open the JSON event array. No-op if path="".
    """
    if path == "":
        return
    var f = open(path, "w")
    f.write("[\n")
    f^.close()


def thread_trace_end(path: String) raises:
    """Close the JSON array. The final no-comma metadata event terminates the
    comma-separated span entries cleanly, yielding a valid document."""
    if path == "":
        return
    var f = open(path, "a")
    f.write('{"name":"trace_end","ph":"M","pid":0,"tid":0,"args":{}}\n]\n')
    f^.close()


@always_inline
def _trace_event(
    name: String, start_ns: UInt64, end_ns: UInt64, tid: UInt64
) -> String:
    return (
        '{"name":"'
        + _json_escape(name)
        + '","ph":"X","ts":'
        + String(Float64(start_ns) / 1000.0)
        + ',"dur":'
        + String(Float64(end_ns - start_ns) / 1000.0)
        + ',"pid":0,"tid":'
        + String(tid)
        + "},\n"
    )


def thread_trace_span(
    path: String, name: String, start_ns: UInt64, end_ns: UInt64, tid: UInt64
) raises:
    """Append a single span (e.g. a harness phase on the main thread)."""
    if path == "":
        return
    var f = open(path, "a")
    f.write(_trace_event(name, start_ns, end_ns, tid))
    f^.close()


@always_inline
def current_thread_id() -> UInt64:
    return UInt64(external_call["pthread_self", UInt]())


# Drop-in replacement for `sync_parallelize` that records, per worker, the OS
# thread it ran on and its wall-clock span, then appends one Perfetto event per
# worker to LLMM_THREAD_TRACE.
#
# The instrumentation is gated at COMPILE TIME on the `LLMM_TRACE` define: unless
# the binary is built with `-D LLMM_TRACE=1`, the whole tracing path (the getenv,
# the allocations, the timing, the file I/O) is comptime-eliminated and this is
# *exactly* `sync_parallelize(work_fn, n)`, provably zero overhead. Regular
# train/test builds therefore pay nothing; only the profiling binary opts in.
# Within a tracing build it is additionally runtime-gated by LLMM_THREAD_TRACE,
# so a profiling binary run without that env var still just does the work.
@always_inline
def traced_parallelize[
    label: StaticString,
    F: def(Int) raises -> None,
](work_fn: F, num_workers: Int) raises -> None:
    # Mojo 1.3 removed `capturing` and `@parameter` closures: a closure is a
    # value with an explicit capture list (`def _worker(w: Int) {imm}:`), so
    # the body is a runtime argument here, as it is for `sync_parallelize`.
    comptime if not is_defined["LLMM_TRACE"]():
        sync_parallelize(work_fn, num_workers)
    else:
        var path = getenv("LLMM_THREAD_TRACE")
        if path == "":
            sync_parallelize(work_fn, num_workers)
            return

        var starts = heap_alloc[UInt64](num_workers)
        var ends = heap_alloc[UInt64](num_workers)
        var tids = heap_alloc[UInt64](num_workers)

        def _timed_worker(i: Int) raises {imm}:
            tids[unsafe_offset=i] = current_thread_id()
            starts[unsafe_offset=i] = global_perf_counter_ns()
            work_fn(i)
            ends[unsafe_offset=i] = global_perf_counter_ns()

        sync_parallelize(_timed_worker, num_workers)

        # Appended from the calling (main) thread after the barrier, so the file
        # is written sequentially — no cross-thread contention on the handle.
        var f = open(path, "a")
        for i in range(num_workers):
            f.write(
                _trace_event(
                    String(label),
                    starts[unsafe_offset=i],
                    ends[unsafe_offset=i],
                    tids[unsafe_offset=i],
                )
            )
        f^.close()

        starts.unsafe_free()
        ends.unsafe_free()
        tids.unsafe_free()


# Escape the characters that are not legal inside a JSON string literal. Trace
# names/categories are normally plain identifiers, but args values may contain
# arbitrary text, so guard the few characters that would corrupt the document.
def _json_escape(s: String) -> String:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


# A single in-process tracer that emits the Chrome Trace Event Format
# (https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU).
# The resulting JSON loads directly in the Perfetto UI (https://ui.perfetto.dev)
# or chrome://tracing — no conversion step — which is what makes it a portable,
# "modular" profiling artifact: anything that can call `complete()` produces a
# timeline Perfetto can render.
#
# Constructed with an empty path the tracer is a no-op (`enabled == False`), so
# callers can wrap hot loops unconditionally and pay nothing unless a trace path
# is requested (e.g. via LLMM_PROFILE_TRACE).
struct TraceProfiler(Movable):
    var enabled: Bool
    var path: String
    var body: String  # accumulated "traceEvents" entries, comma-separated
    var n_events: Int
    var has_t0: Bool
    var t0_ns: UInt64
    # The GPU lane (device `globaltimer`, a different clock from the host
    # `global_perf_counter_ns`) has its own origin; see `complete(gpu_clock=)`.
    var has_gpu_t0: Bool
    var gpu_t0_ns: UInt64
    var gpu_lane_named: Bool

    def __init__(out self, path: String):
        self.path = path
        self.enabled = path != ""
        self.body = String("")
        self.n_events = 0
        self.has_t0 = False
        self.t0_ns = 0
        self.has_gpu_t0 = False
        self.gpu_t0_ns = 0
        self.gpu_lane_named = False

    def _append(mut self, frag: String):
        if self.n_events > 0:
            self.body += ","
        self.body += frag
        self.n_events += 1

    # Record a complete ("X") event spanning [start_ns, end_ns]. Timestamps are
    # raw nanoseconds from `global_perf_counter_ns()`; they are rebased to the
    # first event and emitted in microseconds (the trace format's unit) so the
    # values stay small and keep full float precision. `gpu_clock=True` marks
    # device `globaltimer` stamps: they are rebased to the GPU origin, not
    # the host t0 (the two clocks are unrelated, so sharing one origin wraps).
    def complete(
        mut self,
        name: String,
        cat: String,
        start_ns: UInt64,
        end_ns: UInt64,
        pid: Int = 0,
        tid: Int = 0,
        args: String = "",
        gpu_clock: Bool = False,
    ):
        if not self.enabled:
            return
        var base: UInt64
        if gpu_clock:
            if not self.has_gpu_t0:
                self.gpu_t0_ns = start_ns
                self.has_gpu_t0 = True
            base = self.gpu_t0_ns
        else:
            if not self.has_t0:
                self.t0_ns = start_ns
                self.has_t0 = True
            base = self.t0_ns
        # Signed: a later batch can start before the origin (blocks of one
        # launch need not begin in index order); UInt64 subtraction would wrap.
        var ts_us = Float64(Int64(start_ns) - Int64(base)) / 1000.0
        var dur_us = Float64(end_ns - start_ns) / 1000.0
        var frag = (
            '{"name":"'
            + _json_escape(name)
            + '","cat":"'
            + _json_escape(cat)
            + '","ph":"X","ts":'
            + String(ts_us)
            + ',"dur":'
            + String(dur_us)
            + ',"pid":'
            + String(pid)
            + ',"tid":'
            + String(tid)
        )
        if args != "":
            frag += ',"args":' + args
        frag += "}"
        self._append(frag)

    # Name a process lane in the Perfetto timeline (metadata "M" event).
    def process_name(mut self, pid: Int, name: String):
        if not self.enabled:
            return
        self._append(
            '{"name":"process_name","ph":"M","pid":'
            + String(pid)
            + ',"args":{"name":"'
            + _json_escape(name)
            + '"}}'
        )

    # Name a thread/track lane in the Perfetto timeline (metadata "M" event).
    def thread_name(mut self, pid: Int, tid: Int, name: String):
        if not self.enabled:
            return
        self._append(
            '{"name":"thread_name","ph":"M","pid":'
            + String(pid)
            + ',"tid":'
            + String(tid)
            + ',"args":{"name":"'
            + _json_escape(name)
            + '"}}'
        )

    # Serialize the accumulated events to the output path. A no-op when disabled.
    def close(mut self) raises:
        if not self.enabled:
            return
        var doc = (
            '{"traceEvents":['
            + self.body
            + '],"displayTimeUnit":"ns",'
            + '"metadata":{"tool":"llm.mojo"}}'
        )
        var f = open(self.path, "w")
        f.write(doc)
        f^.close()
        print(
            "[profiler] wrote "
            + String(self.n_events)
            + " events to "
            + self.path
            + " (open in https://ui.perfetto.dev)"
        )


# ===----------------------------------------------------------------------=== #
# Per-kernel GPU tracing
# ===----------------------------------------------------------------------=== #
#
# (KernelTrace / trace_event / the globaltimer read live in llmm/hal/trace.mojo.)
# A kernel that wants device-side timing takes one extra argument,
# `trace: KernelTrace`, and brackets its body with `gpu_trace_begin(trace)` /
# `gpu_trace_end(trace)`. Without `-D LLMM_TRACE_GPU=1`, `KernelTrace` is
# `NullTrace`: zero-sized (no kernel-ABI bytes) and its calls sit under a
# `comptime if`, so the PTX is byte-identical to the kernel without the
# argument (proved in docs/ai/structured_kernels_cleanup.md with a PTX diff).
# With the define, `GmemTrace` points at a device buffer of two UInt64 slots
# per block (blocks of a 2-D/3-D grid are linearised x-fastest) holding the
# begin and end `globaltimer` (NVIDIA only; Metal has no timer, so there the
# stamps stay 0 and `emit` skips them, producing no events).
#
# Host side: build a `GpuKernelTrace` per launch, pass `.kernel_arg()` to the
# kernel, then `.emit(...)` after the launch to append one Perfetto "X" event
# per block to a `TraceProfiler` (lane pid=1, tid=block). `globaltimer` and the
# host `global_perf_counter_ns` are different clocks, so the GPU lane has its
# own origin (the profiler's `gpu_t0_ns`, the earliest block start of the first
# emitted launch) rather than being aligned with the CPU lanes.

comptime GPU_TRACE_SLOTS_PER_BLOCK = 2


@always_inline
def _linear_block_id() -> Int:
    """Row-major block index over the whole grid, x fastest:
    x + grid.x * (y + grid.y * z), in [0, grid.x*grid.y*grid.z). Using block_idx.x
    alone would make blocks (0,0) and (0,1) of a 2-D grid share slots."""
    return Int(
        block_idx.x + grid_dim.x * (block_idx.y + grid_dim.y * block_idx.z)
    )


@always_inline
def _is_trace_writer() -> Bool:
    """True for exactly one thread per block, so a 2-D/3-D block does not have
    several threads racing on the same slot."""
    return thread_idx.x == 0 and thread_idx.y == 0 and thread_idx.z == 0


@always_inline
def gpu_trace_begin[TraceBufT: TraceBuf](trace: TraceBufT):
    """Stamp this block's begin time (one writer per block: thread (0,0,0))."""
    comptime if GPU_TRACE_ON:
        if _is_trace_writer():
            trace_event(trace, _linear_block_id() * GPU_TRACE_SLOTS_PER_BLOCK)


@always_inline
def gpu_trace_end[TraceBufT: TraceBuf](trace: TraceBufT):
    """Stamp this block's end time (one writer per block: thread (0,0,0))."""
    comptime if GPU_TRACE_ON:
        if _is_trace_writer():
            trace_event(
                trace, _linear_block_id() * GPU_TRACE_SLOTS_PER_BLOCK + 1
            )


struct GpuKernelTrace(Movable):
    """Host owner of one launch's trace slots. Allocates nothing unless built
    with `-D LLMM_TRACE_GPU=1`. `num_blocks` must be the TOTAL block count of the
    traced launch (grid.x * grid.y * grid.z), not just grid.x."""

    var num_blocks: Int
    var buf: Optional[DeviceBuffer[DType.uint64]]

    def __init__(out self, ctx: DeviceContext, num_blocks: Int) raises:
        self.num_blocks = num_blocks
        self.buf = None
        comptime if GPU_TRACE_ON:
            var b = ctx.enqueue_create_buffer[DType.uint64](
                num_blocks * GPU_TRACE_SLOTS_PER_BLOCK
            )
            ctx.enqueue_memset(b, UInt64(0))
            self.buf = b^

    def kernel_arg(self) -> KernelTrace:
        comptime if GPU_TRACE_ON:
            return GmemTrace(
                rebind[Pointer[UInt64, MutUntrackedOrigin]](
                    self.buf.value().unsafe_ptr()
                )
            )
        else:
            return NullTrace()

    def emit(
        self,
        ctx: DeviceContext,
        mut prof: TraceProfiler,
        name: String,
        pid: Int = 1,
    ) raises -> Int:
        """Synchronise, read the slots back and append one event per block that
        recorded both stamps. Returns the number of events (0 when off)."""
        comptime if not GPU_TRACE_ON:
            return 0
        else:
            ctx.synchronize()
            var n = self.num_blocks * GPU_TRACE_SLOTS_PER_BLOCK
            var host = ctx.enqueue_create_host_buffer[DType.uint64](n)
            ctx.enqueue_copy(host, self.buf.value())
            ctx.synchronize()
            var emitted = 0
            if prof.enabled and not prof.gpu_lane_named:
                prof.gpu_lane_named = True
                prof.process_name(pid, "GPU kernels (globaltimer)")
            if prof.enabled and not prof.has_gpu_t0:
                # Origin = the earliest block start, not the first block in
                # index order, so every block of this launch has ts >= 0.
                var first = UInt64(0)
                for blk in range(self.num_blocks):
                    var t0 = host[blk * GPU_TRACE_SLOTS_PER_BLOCK]
                    var t1 = host[blk * GPU_TRACE_SLOTS_PER_BLOCK + 1]
                    if t0 == 0 or t1 < t0:
                        continue
                    if first == 0 or t0 < first:
                        first = t0
                if first != 0:
                    prof.gpu_t0_ns = first
                    prof.has_gpu_t0 = True
            for blk in range(self.num_blocks):
                var t0 = host[blk * GPU_TRACE_SLOTS_PER_BLOCK]
                var t1 = host[blk * GPU_TRACE_SLOTS_PER_BLOCK + 1]
                if t0 == 0 or t1 < t0:
                    continue
                prof.complete(
                    name, "gpu", t0, t1, pid=pid, tid=blk, gpu_clock=True
                )
                emitted += 1
            return emitted
