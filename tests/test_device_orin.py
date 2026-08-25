"""Regression tests for Jetson AGX Orin (sm_87) NVML quirks.

On AGX Orin (uniform LPDDR5, no discrete memory-clock domain) NVML raises
NVMLError_NotSupported for memory-bus-width, NVML_CLOCK_MEM and
NVML_CLOCK_SM queries. These tests pin the expected non-crashing values.
"""

import math

import pytest
import torch

import humming.utils.device as device


class _FakeHandle:
    pass


class FakeNVML:
    """Minimal pynvml stand-in where capability is sm_87 and every
    clock/bus-width query raises NVMLError_NotSupported (as on AGX Orin)."""

    NVMLError_Uninitialized = type("NVMLError_Uninitialized", (Exception,), {})
    NVMLError_FunctionNotFound = type("NVMLError_FunctionNotFound", (Exception,), {})
    NVMLError_NotSupported = type("NVMLError_NotSupported", (Exception,), {})
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2

    def __init__(self, capability=(8, 7), name="NVIDIA Jetson AGX Orin"):
        self._capability = capability
        self._name = name

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlInit(self):
        return None

    def nvmlDeviceGetHandleByIndex(self, index):
        return _FakeHandle()

    def nvmlDeviceGetCudaComputeCapability(self, handle):
        return self._capability

    def nvmlDeviceGetName(self, handle):
        return self._name

    def nvmlDeviceGetMemoryBusWidth(self, handle):
        raise FakeNVML.NVMLError_NotSupported("Not Supported")

    def nvmlDeviceGetMaxClockInfo(self, handle, clock):
        raise FakeNVML.NVMLError_NotSupported("Not Supported")


@pytest.fixture(autouse=True)
def _orin_env(monkeypatch):
    monkeypatch.setattr(device, "pynvml", FakeNVML())

    # device.py reads torch-reported clocks on the SM-clock fallback:
    class Props:
        clock_rate = 1300000  # kHz -> 1300 MHz, real AGX Orin GPU max
        multi_processor_count = 16

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: Props())
    monkeypatch.setattr(device, "_ensure_nvml_initialized", lambda: None)
    # fresh decode for each test so lru_cache does not leak mocks
    device.calculate_gpu_bandwidth.cache_clear()
    device.estimate_tensorcore_max_tops.cache_clear()
    device._get_device_num_sms.cache_clear()


def test_calculate_gpu_bandwidth_orin_does_not_raise():
    assert device.calculate_gpu_bandwidth(0) == 204.8


def test_calculate_gpu_bandwidth_gb10_precedent_unchanged(monkeypatch):
    monkeypatch.setattr(device, "pynvml", FakeNVML(capability=(12, 1)))
    assert device.calculate_gpu_bandwidth(0) == 273.0


def test_estimate_tensorcore_max_tops_orin_falls_back_to_torch():
    tops = device.estimate_tensorcore_max_tops(0)
    # 16 SM * 2048 ops/sm/clock * 1300 MHz / 1e6 * 0.9
    assert math.isclose(tops, 16 * 2048 * 1300 / 1e6 * 0.9, rel_tol=1e-9)
