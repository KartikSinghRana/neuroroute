"""GPU telemetry: NVML snapshots, a 10 Hz power-integrating energy meter, and Ollama /api/ps."""
from __future__ import annotations

import threading
import time
from typing import Any

import httpx

try:
    import pynvml  # provided by nvidia-ml-py

    pynvml.nvmlInit()
    _HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    NVML_OK = True
except Exception:  # pragma: no cover - depends on driver
    pynvml = None
    _HANDLE = None
    NVML_OK = False


def power_w() -> float | None:
    """Current board power draw in watts, or None if unsupported."""
    if not NVML_OK:
        return None
    try:
        return pynvml.nvmlDeviceGetPowerUsage(_HANDLE) / 1000.0
    except Exception:
        return None


POWER_OK = power_w() is not None


def gpu_snapshot() -> dict[str, Any]:
    """VRAM, utilisation, power and temperature for GPU 0."""
    if not NVML_OK:
        return {"available": False}
    snap: dict[str, Any] = {"available": True}
    try:
        snap["name"] = pynvml.nvmlDeviceGetName(_HANDLE)
        if isinstance(snap["name"], bytes):
            snap["name"] = snap["name"].decode()
        mem = pynvml.nvmlDeviceGetMemoryInfo(_HANDLE)
        snap["vram_used_mb"] = round(mem.used / 2**20)
        snap["vram_total_mb"] = round(mem.total / 2**20)
        util = pynvml.nvmlDeviceGetUtilizationRates(_HANDLE)
        snap["util_pct"] = util.gpu
        snap["power_w"] = power_w()
        snap["temp_c"] = pynvml.nvmlDeviceGetTemperature(_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
    except Exception as e:  # pragma: no cover
        snap["error"] = str(e)
    return snap


class EnergyMeter:
    """Integrate GPU power at ~10 Hz while active. `joules` is None if power is unsupported.

    Under concurrent load the reading covers *all* GPU work in the window, which is why the
    cost model is calibrated in a sequential single-stream pass.
    """

    def __init__(self, hz: float = 10.0):
        self.dt = 1.0 / hz
        self.joules: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        total = 0.0
        last_t = time.perf_counter()
        last_p = power_w() or 0.0
        while not self._stop.wait(self.dt):
            p = power_w()
            t = time.perf_counter()
            if p is None:
                continue
            total += 0.5 * (p + last_p) * (t - last_t)  # trapezoid
            last_t, last_p = t, p
        p = power_w()
        t = time.perf_counter()
        if p is not None:
            total += 0.5 * (p + last_p) * (t - last_t)
        self.joules = total

    def __enter__(self) -> "EnergyMeter":
        if POWER_OK:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)


def ollama_ps(host: str) -> list[dict[str, Any]]:
    """Loaded models with size and fraction on GPU (from GET /api/ps)."""
    try:
        r = httpx.get(f"{host}/api/ps", timeout=3)
        r.raise_for_status()
    except Exception:
        return []
    out = []
    for m in r.json().get("models", []):
        size = m.get("size", 0) or 0
        vram = m.get("size_vram", 0) or 0
        out.append({
            "name": m.get("name"),
            "size_mb": round(size / 2**20),
            "vram_mb": round(vram / 2**20),
            "gpu_pct": round(100 * vram / size, 1) if size else 0.0,
            "context_length": m.get("context_length"),
        })
    return out
