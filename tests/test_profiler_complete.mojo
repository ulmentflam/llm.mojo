# ===----------------------------------------------------------------------=== #
# TraceProfiler.complete: timestamps are signed offsets from the lane's origin.
# Blocks of one kernel launch need not start in index order, so an event can
# start BEFORE the origin (the first event seen); the old UInt64 subtraction
# wrapped that to ~1.8e13 us. CPU-only: no GPU is involved.
# ===----------------------------------------------------------------------=== #

from std.tempfile import mkdtemp
from std.testing import assert_equal, assert_true, TestSuite

from llmm.profiler import TraceProfiler


def _ts_values(body: String) raises -> List[Float64]:
    var out = List[Float64]()
    var parts = body.split('"ts":')
    for i in range(1, len(parts)):
        out.append(atof(String(parts[i].split(",")[0])))
    return out^


def test_decreasing_starts_do_not_wrap() raises:
    var prof = TraceProfiler(mkdtemp(prefix="llmm_prof_test_") + "/trace.json")
    # globaltimer-scale stamps, strictly decreasing: every event after the first
    # starts before the origin.
    var base = UInt64(5_000_000_000_000)
    for i in range(4):
        var s = base - UInt64(i) * 2000
        prof.complete("k", "gpu", s, s + 500, tid=i, gpu_clock=True)
    var ts = _ts_values(prof.body)
    assert_equal(len(ts), 4)
    assert_equal(ts[0], 0.0)
    for i in range(1, 4):
        assert_equal(ts[i], -Float64(i) * 2.0)


def test_host_lane_signed_too() raises:
    var prof = TraceProfiler(mkdtemp(prefix="llmm_prof_test_") + "/trace.json")
    prof.complete("a", "cpu", 10_000, 11_000)
    prof.complete("b", "cpu", 4_000, 5_000)
    var ts = _ts_values(prof.body)
    assert_equal(ts[0], 0.0)
    assert_equal(ts[1], -6.0)
    for v in ts:
        assert_true(v > -1.0e6 and v < 1.0e6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
