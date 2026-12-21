"""Unit test for hal.trace: NullTrace is zero-sized (kernel ABI unchanged when tracing is off)."""

from llmm.hal.trace import KernelTrace, TRACE_GPU, device_time_ns, trace_event
from std.sys import size_of
from std.testing import assert_equal, assert_true, TestSuite


def test_null_trace_is_zero_sized_by_default() raises:
    comptime if not TRACE_GPU:
        assert_equal(size_of[KernelTrace](), 0)
    else:
        assert_equal(size_of[KernelTrace](), 8)


def test_trace_event_on_host_is_harmless() raises:
    comptime if not TRACE_GPU:
        var t = KernelTrace()
        trace_event(t, 0, 1)
    assert_true(device_time_ns() == 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
