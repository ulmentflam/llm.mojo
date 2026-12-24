"""Unit tests for llmm/hal/launch.mojo (host-side launch geometry)."""

from llmm.hal.launch import DeviceInfo, grid_elems, grid_rows, is_aligned
from llmm.vendor import has_nvidia_gpu_accelerator, has_apple_gpu_accelerator
from std.testing import assert_equal, assert_true, TestSuite

from _gpu_test_common import HAS_TEST_GPU, shared_gpu_ctx


def test_grid_rows_caps_at_overprovision() raises:
    var info = DeviceInfo.cpu(8)
    assert_equal(grid_rows(info, 1000), 256)  # 32 * 8
    assert_equal(grid_rows(info, 100), 100)
    assert_equal(grid_rows(info, 0), 1)
    assert_equal(grid_rows(info, 1000, 3), 24)


def test_grid_elems() raises:
    assert_equal(grid_elems(1000, 256, 4), 1)
    assert_equal(grid_elems(1025, 256, 4), 2)
    assert_equal(grid_elems(0, 256, 4), 1)
    assert_equal(grid_elems(10, 256), 1)


def test_is_aligned() raises:
    assert_true(is_aligned[DType.float32, 4](768, 3072))
    assert_true(not is_aligned[DType.float32, 4](768, 3074))
    assert_true(is_aligned[DType.bfloat16, 8]())


def test_cpu_device_info() raises:
    var info = DeviceInfo.cpu(4)
    assert_equal(info.warp, 1)
    assert_equal(info.max_smem, 0)


def _gpu_body_gpu_device_info[on: Bool]() raises:
    if has_nvidia_gpu_accelerator() or has_apple_gpu_accelerator():
        var info = DeviceInfo.get(shared_gpu_ctx())
        assert_true(info.num_sm >= 1, String("num_sm ", info.num_sm))
        assert_true(info.max_smem >= 32 * 1024)
        assert_equal(info.warp, 32)


def test_gpu_device_info() raises:
    comptime if HAS_TEST_GPU:
        _gpu_body_gpu_device_info[True]()
    else:
        print(
            "SKIP tests/test_hal_launch.mojo::test_gpu_device_info: needs an"
            " NVIDIA or Apple GPU"
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
