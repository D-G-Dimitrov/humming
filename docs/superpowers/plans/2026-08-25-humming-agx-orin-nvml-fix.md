# Humming-kernels AGX Orin (sm_87) NVML fix — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop humming-kernels crashing with `pynvml.NVMLError_NotSupported` during vLLM NVFP4 MoE model load on Jetson AGX Orin (sm_87), and deliver two ready-to-run base images (stock + wtdcode) with the fixed humming so the user can validate the `vllm serve` run himself.

**Architecture:** AGX Orin has unified LPDDR5 memory and no discrete memory-clock domain, so NVML queries for memory-bus width, memory clock, SM clock, and memory info all raise `NVMLError_NotSupported`. Fix `humming/utils/device.py` in two spots: (1) hardcode the known 204.8 GB/s peak for `(8,7)` in `calculate_gpu_bandwidth` (mirroring the existing `(12,1)` DGX-Spark branch, PR #49), and (2) fall back to `torch.cuda.get_device_properties(...).clock_rate` when the `NVML_CLOCK_SM` query raises `NotSupported` in `estimate_tensorcore_max_tops`. Then build a `0.1.14.dev1` wheel on jetson-222, upload to local devpi `jp7/cu132`, build two images with it baked in (`vllm-openai-humfix:0.1.14.dev1` from the stock base, `vllm-dsv4-humfix:0.1.14.dev1` from the wtdcode base), and run only programmatic (unit/probe) tests — the user runs the model serve himself.

**Tech Stack:** Python, pynvml / nvidia-ml-py, PyTorch (CUDA), Triton, vLLM 0.27.1, Docker on Jetson (aarch64), local devpi pip index.

**Spec:** This is a bug fix; no separate spec. Diagnosis verified on-device. The deployment must NOT touch the running `official-vllm` container — all work uses fresh containers/images.

## Global Constraints

- Device: `jetson-222` only (do not edit/stop the running `official-vllm` container `6d14f958009b`; it serves the same model with marlin kernels and works).
- Base image T1: `vllm/vllm-openai:latest-ubuntu2404` (stock 0.27.1 `6e448d0e`).
- Base image T2: `vllm:0.27.1-r39.2.tegra-aarch64-cp312-cu132-24.04-wtdcode.dsv4.v3` (bundles humming-kernels 0.1.10).
- Fix version uploaded to devpi: `0.1.14.dev1` (PEP 440) at `http://192.168.1.222:3141/jp7/cu132`.
- Wheel must install on `cp312-aarch64`; humming is a pure-python Triton package, so `py3-none-any` is fine.
- Repo branch: create `fix/agx-orin-nvml-bandwidth` off `main` (`a81c45e`); ship the fix + test as clean commits; do NOT include the plan doc in any upstream PR.
- The `(12, 1)` DGX-Spark behavior must remain byte-identical (regression-guarded by tests).
- **The agent must NOT run `vllm serve` or load the model in any task** — the user runs the model serve himself in the produced images. Agent runs only programmatic (unit/mock/probe) tests that never initialize a vLLM engine or mount a model on GPU. The user's serve command (for reference, used by him): the Nemotron 30B-A3B NVFP4 command with `--quantization modelopt_fp4 --moe-backend humming --linear-backend humming` (plus `dspark` speculator etc.).

---

### Task 0: Branch + preflight on jetson-222

**Files:** none (ops)

**Interfaces:** nothing consumed; establishes the working tree both sides.

- [ ] **Step 1: Create the feature branch (Mac)**

```bash
cd /Users/mitaka/Projects/PyCharm/humming
git switch -c fix/agx-orin-nvml-bandwidth   # from main @ a81c45e
```

- [ ] **Step 2: Verify the two base images and model cache exist on jetson-222**

```bash
ssh jetson-222 'docker images | grep -E "vllm-openai|wtdcode.dsv4.v3"; ls ~/jetson-containers/data/models/huggingface | grep Nemotron'
```

Expected: both image lines + `models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`.

- [ ] **Step 3: Confirm devpi `jp7/cu132` reachable and index URL shape**

```bash
ssh jetson-222 'curl -s -o /dev/null -w "%{http_code}\n" http://192.168.1.222:3141/jp7/cu132/'
ssh jetson-222 'curl -s http://localhost:3141/jp7/cu132/+simple/humming-kernels/ | grep -c whl'
```

Expected: `200` and `>=1`. Also check host can install `twine` (internet OK): `ssh jetson-222 'python3.12 -m pip download --no-deps -d /tmp/twine_test twine >/dev/null 2>&1 && echo PYPIOK'`.

---

### Task 1: Write the failing regression test

**Files:**

- Create: `tests/test_device_orin.py`

**Interfaces:**

- Consumes: `humming.utils.device` — `calculate_gpu_bandwidth(gpu_index)`, `estimate_tensorcore_max_tops(gpu_index)`, module-level `pynvml`, `_ensure_nvml_initialized`.
- Produces: test-only; no API.

- [ ] **Step 1: Create the test (full content)**

```python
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
```

- [ ] **Step 2: Confirm the GB10 precedent and absence of the `(8, 7)` branch in current source**

```bash
cd /Users/mitaka/Projects/PyCharm/humming && grep -n "(12, 1)\|(8, 7)" humming/utils/device.py
```

Expected: `(12, 1)` present before the `gpu_name` block; no `(8, 7)` yet.

---

### Task 2: Implement the fix in `humming/utils/device.py`

**Files:**

- Modify: `humming/utils/device.py` (function `calculate_gpu_bandwidth`, function `estimate_tensorcore_max_tops`)

**Interfaces:**

- Consumes: existing module state.
- Produces: unchanged signatures; new values for sm_87.

- [ ] **Step 1: Add `(8, 7)` branch to `calculate_gpu_bandwidth`** — insert immediately after the `(12, 1)` block:

```python
    if (major, minor) == (8, 7):
        # Jetson AGX Orin (sm_87): unified LPDDR5 memory shared with the CPU
        # and no discrete memory-clock domain, so both
        # nvmlDeviceGetMemoryBusWidth and NVML_CLOCK_MEM raise
        # NVML_ERROR_NOT_SUPPORTED, same class of issue as GB10 above.
        # Use the platform's known memory bandwidth instead.
        return 204.8  # AGX Orin 64 GB theoretical peak GB/s
```

- [ ] **Step 2: Add NVML_SM-clock fallback to `estimate_tensorcore_max_tops`** — wrap the clock query:

```python
    try:
        max_clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
    except pynvml.NVMLError_NotSupported:
        # Jetson/Tegra don't expose SM-clock queries through NVML (they
        # raise NVML_ERROR_NOT_SUPPORTED). Fall back to torch-reported
        # max clock (kHz), which works on these platforms.
        max_clock_mhz = torch.cuda.get_device_properties(gpu_index).clock_rate / 1000
```

- [ ] **Step 3: Syntax-check locally (no torch on the Mac, so compile-only)**

```bash
cd /Users/mitaka/Projects/PyCharm/humming && python3 -m py_compile humming/utils/device.py tests/test_device_orin.py && echo COMPILE_OK
```

---

### Task 3: rsync the fixed source to jetson-222

**Files:** none (copy)

**Interfaces:** places the fixed repo on the host for wheel build / test mounts.

- [ ] **Step 1: rsync repo to host scratch dir**

```bash
rsync -avz --exclude .git --exclude docs/superpowers /Users/mitaka/Projects/PyCharm/humming/ jetson-222:~/humming-fix/
```

- [ ] **Step 2: confirm the fixed hunks arrived**

```bash
ssh jetson-222 'grep -n "(8, 7)\|get_device_properties(gpu_index)" ~/humming-fix/humming/utils/device.py'
```

Expected: both lines present.

---

### Task 4: Build the fixed wheel and publish to devpi

**Files:** none (build artifact)

**Interfaces:** produces `humming_kernels-0.1.14.dev1-py3-none-any.whl` on devpi.

- [ ] **Step 1: Build wheel on jetson-222 (aarch64, cp312)**

```bash
ssh jetson-222 'cd ~/humming-fix && \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.1.14.dev1 python3.12 -m pip wheel --no-deps -w /tmp/hw . 2>&1 | tail -3 && \
  ls -l /tmp/hw/ && unzip -l /tmp/hw/*.whl | grep -c "humming/utils/device.py"'
```

Expected: `humming_kernels-0.1.14.dev1-py3-none-any.whl`, and grep count `>=1`.

- [ ] **Step 2: Install twine on host and upload (ask user for devpi `jp7` password if `~/.pypirc` absent)**

```bash
ssh jetson-222 'python3.12 -m pip install -q twine && (cat ~/.pypirc 2>/dev/null || echo NO_PYPIERC)'
```

If `NO_PYPIERC`, ask the user for the `jp7` devpi password, then:

```bash
ssh jetson-222 'python3.12 -m twine upload --repository-url http://localhost:3141/jp7/ -u jp7 -p <PW> /tmp/hw/*.whl 2>&1 | tail -3'
```

- [ ] **Step 3: Confirm on the index**

```bash
ssh jetson-222 'curl -s http://localhost:3141/jp7/cu132/+simple/humming-kernels/ | grep -o "0\.1\.14\.dev1[^\"<]*" | sort -u'
```

Expected: the new wheel filename listed.

---

### Task 5: Run the programmatic tests on-device (no model, no vLLM engine)

**Files:** none (test run)

**Interfaces:** consumes fixed wheel from devpi (or the Task 6 image).

- [ ] **Step 1: Fresh scratch container from stock base — install fixed wheel + pytest, run unit tests**

```bash
ssh jetson-222 'docker run --rm -d --name hum-test1 \
  -v /home/mitaka/humming-fix/tests:/tests \
  --entrypoint bash vllm/vllm-openai:latest-ubuntu2404 -c \
  "pip install -q --index-url http://192.168.1.222:3141/jp7/cu132/ --trusted-host 192.168.1.222 --no-deps humming-kernels==0.1.14.dev1 && pip install -q pytest && cd / && python -m pytest /tests/test_device_orin.py -v" 2>&1 | tail -12'
```

Expected: 3 tests PASS, 0 FAILED. Clean up (`docker rm -f hum-test1`).

- [ ] **Step 2: Functional probe — the two previously-crashing functions from the fixed image (calls NVML/torch only; no model, no engine)**

```bash
ssh jetson-222 'docker run --rm --gpus all --entrypoint bash \
  vllm-openai-humfix:0.1.14.dev1 -c "python3 -c \"import humming.utils.device as d; print(\\'bw=\\', d.calculate_gpu_bandwidth(0)); print(\\'tops=\\', d.estimate_tensorcore_max_tops(0))\"" 2>&1 | tail -3'
```

Expected: `bw= 204.8` and `tops= ~38.34`; no `NVMLError_NotSupported`. (Run after Task 6 builds the image.)

---

### Task 6: Build fixed image from Test-1 base (stock) — `vllm-openai-humfix:0.1.14.dev1`

**Files:** `~/humming-fix/dockerfiles/Dockerfile.humfix-stock` on jetson-222 (temp)

**Interfaces:** produces a runnable stock-base image with humming 0.1.14.dev1. The user runs `vllm serve` in it (out of scope for the agent).

- [ ] **Step 1: Write the Dockerfile**

```bash
ssh jetson-222 'mkdir -p ~/humming-fix/dockerfiles && cat > ~/humming-fix/dockerfiles/Dockerfile.humfix-stock <<"EOF"
FROM vllm/vllm-openai:latest-ubuntu2404
RUN pip install --no-cache-dir \
      --index-url http://192.168.1.222:3141/jp7/cu132/ \
      --trusted-host 192.168.1.222 \
      --no-deps humming-kernels==0.1.14.dev1
EOF'
```

- [ ] **Step 2: Build the image**

```bash
ssh jetson-222 'docker build --network=host -t vllm-openai-humfix:0.1.14.dev1 -f ~/humming-fix/dockerfiles/Dockerfile.humfix-stock ~/humming-fix 2>&1 | tail -3'
```

Expected: build succeeds (pip install only), `docker images | grep humfix` lists it.

- [ ] **Step 3: Verify the baked-in version (import-only; no model, no serve)**

```bash
ssh jetson-222 'docker run --rm vllm-openai-humfix:0.1.14.dev1 bash -lc "python3 -c \"from importlib.metadata import version; assert version(\\'humming-kernels\\')==\\'0.1.14.dev1\\'; print(\\'humfix OK\\', version(\\'humming-kernels\\'))\""'
```

Expected: `humfix OK 0.1.14.dev1`.

---

### Task 7: Build fixed image from Test-2 base (wtdcode dsv4.v3) — `vllm-dsv4-humfix:0.1.14.dev1`

**Files:** `~/humming-fix/dockerfiles/Dockerfile.humfix-dsv4` on jetson-222 (temp)

**Interfaces:** produces a runnable wtdcode-base image with humming upgraded to 0.1.14.dev1. The user runs `vllm serve` in it (out of scope for the agent).

- [ ] **Step 1: Write the Dockerfile (base bundles 0.1.10; upgrade in place, keep every other dep)**

```bash
ssh jetson-222 'mkdir -p ~/humming-fix/dockerfiles && cat > ~/humming-fix/dockerfiles/Dockerfile.humfix-dsv4 <<"EOF"
FROM vllm:0.27.1-r39.2.tegra-aarch64-cp312-cu132-24.04-wtdcode.dsv4.v3
RUN pip install --no-cache-dir \
      --index-url http://192.168.1.222:3141/jp7/cu132/ \
      --trusted-host 192.168.1.222 \
      --upgrade --no-deps humming-kernels==0.1.14.dev1
EOF'
```

- [ ] **Step 2: Build and verify the baked-in version (import-only)**

```bash
ssh jetson-222 'docker build --network=host -t vllm-dsv4-humfix:0.1.14.dev1 -f ~/humming-fix/dockerfiles/Dockerfile.humfix-dsv4 ~/humming-fix 2>&1 | tail -3'
ssh jetson-222 'docker run --rm vllm-dsv4-humfix:0.1.14.dev1 bash -lc "python3 -c \"from importlib.metadata import version; assert version(\\'humming-kernels\\')==\\'0.1.14.dev1\\'; print(\\'humfix OK\\', version(\\'humming-kernels\\'))\""'
```

Expected: image builds; prints `humfix OK 0.1.14.dev1`.

---

### Task 8: Repo hygiene + review handoff

**Files:** committed `humming/utils/device.py`, `tests/test_device_orin.py`

**Interfaces:** none.

- [ ] **Step 1: Commit the fix + test**

```bash
cd /Users/mitaka/Projects/PyCharm/humming
git add humming/utils/device.py tests/test_device_orin.py
git commit -m "fix: handle NVMLError NotSupported on Jetson AGX Orin (sm_87)

calculate_gpu_bandwidth hardcodes the 204.8 GB/s peak for (8,7) like the
existing (12,1) DGX-Spark branch; estimate_tensorcore_max_tops falls back
to torch-reported SM clock when NVML_CLOCK_SM raises NotSupported."
```

- [ ] **Step 2: Confirm diff is minimal**

```bash
git show --stat HEAD && git show HEAD -- humming/utils/device.py
```

- [ ] **Step 3: Run code review (code-review skill) on `HEAD` vs `main`; record findings. Pushing the branch / opening PRs (to `origin` and upstream `inclusionAI/humming`) are offered as follow-ups the user decides.**

---

## Self-Review

1. **Spec coverage:** Global constraints (don't touch official-vllm — all work uses fresh containers; both base images built as runnable deliverables — Tasks 6/7; fixed version 0.1.14.dev1 on jp7/cu132 — Task 4; `(12,1)` unregressed — Task 1 test; **no `vllm serve`/model load by the agent** — all serve testing is the user's) all map to tasks.
2. **Placeholder scan:** the only user-secret reference is the devpi `jp7` password, explicitly flagged to ask, not assumed.
3. **Type/consistency:** `calculate_gpu_bandwidth(0)==204.8` (Task 1/5) and `estimate_tensorcore_max_tops(0)` fallback → `clock_rate/1000` (Task 2) match; image tags consistent across Tasks 5-7.
