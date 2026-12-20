"""Per-split GPU controls. Only an explicit request changes the device clock."""
from __future__ import annotations

import csv
import ctypes as ct
import math
import os
import statistics
import threading
import time
import warnings
from contextlib import contextmanager

import torch


def _pci_id(device):
    # CUDA ordinals can be remapped by CUDA_VISIBLE_DEVICES. Never assume NVML 0.
    cuda = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    handle = ct.c_int()
    bus = ct.create_string_buffer(32)
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ct.byref(handle), ordinal)
            or cuda.cuDeviceGetPCIBusId(bus, len(bus), handle)):
        raise RuntimeError(f"Cannot map CUDA device {ordinal} to a PCI bus")
    return bus.value.decode("ascii")


class NvidiaDevice:
    """Use the driver's NVML library without requiring an extra Python package."""

    def __init__(self, device):
        self.pci_id = _pci_id(device)
        self.lib = ct.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        self.call("nvmlInit_v2")
        try:
            self.call("nvmlDeviceGetHandleByPciBusId_v2", self.pci_id.encode("ascii"),
                      ct.byref(self.handle))
        except BaseException:
            self.close()
            raise

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            self.lib.nvmlErrorString.restype = ct.c_char_p
            detail = self.lib.nvmlErrorString(rc)
            raise RuntimeError(f"{name} failed ({rc}): {detail!r}")

    def lock(self, low, high):
        # Check that the reset API exists before changing device-wide state.
        getattr(self.lib, "nvmlDeviceResetGpuLockedClocks")
        self.call("nvmlDeviceSetGpuLockedClocks", self.handle, low, high)

    def reset(self):
        self.call("nvmlDeviceResetGpuLockedClocks", self.handle)

    def close(self):
        self.call("nvmlShutdown")

    def sample(self):
        def read(name, *args, kind=ct.c_uint):
            value = kind()
            fn = getattr(self.lib, name, None)
            if fn and fn(self.handle, *args, ct.byref(value)) == 0:
                return value.value
            return None

        return dict(
            core_mhz=read("nvmlDeviceGetClockInfo", 0),
            memory_mhz=read("nvmlDeviceGetClockInfo", 2),
            temperature_c=read("nvmlDeviceGetTemperature", 0),
            power_mw=read("nvmlDeviceGetPowerUsage"),
            clock_event_mask=read("nvmlDeviceGetCurrentClocksThrottleReasons",
                                  kind=ct.c_ulonglong),
        )


class Trace:
    def __init__(self, gpu, interval):
        self.gpu = gpu
        self.interval = interval
        self.phase = "screening"
        self.rows = []
        self.stop = threading.Event()
        self.start = time.monotonic()
        self.error = None

    def collect(self):
        try:
            while not self.stop.is_set():
                self.rows.append(dict(elapsed_s=round(time.monotonic() - self.start, 6),
                                      phase=self.phase, **self.gpu.sample()))
                self.stop.wait(self.interval)
        except Exception as exc:
            self.error = str(exc)

    def save(self, folder, report, requested):
        report["monitor_error"] = self.error
        if self.rows:
            with (folder / "gpu_telemetry.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        measured = [r for r in self.rows if r["phase"] in ("inference", "solves")]
        clocks = [r["core_mhz"] for r in measured if r["core_mhz"] is not None]
        temps = [r["temperature_c"] for r in measured if r["temperature_c"] is not None]
        masks = [r["clock_event_mask"] for r in measured if r["clock_event_mask"] is not None]
        report.update(
            measurement_samples=len(measured), valid_clock_samples=len(clocks),
            min_core_mhz=min(clocks, default=None), max_core_mhz=max(clocks, default=None),
            median_core_mhz=statistics.median(clocks) if clocks else None,
            max_temperature_c=max(temps, default=None),
            thermal_event_samples=sum(bool(m & 0x60) for m in masks) if masks else None,
        )
        if requested:
            outside = sum(not requested[0] <= x <= requested[1] for x in clocks)
            report["out_of_range_samples"] = outside
            report["sampled_range_verified"] = bool(
                clocks and len(clocks) == len(measured) and not outside and not self.error
            )
            if not report["sampled_range_verified"]:
                warnings.warn("Requested GPU clock range was not verified throughout measurement. "
                              "Check run.json and gpu_telemetry.csv before comparing timings.")
        print(f"[GPU] Measured core range {report['min_core_mhz']} to "
              f"{report['max_core_mhz']} MHz over {len(clocks)} samples, "
              f"thermal events {report['thermal_event_samples']}", flush=True)
        if self.error:
            warnings.warn(f"GPU monitoring failed: {self.error}")


@contextmanager
def gpu_session(device, requested, interval, folder):
    """Manage a single clock policy across screening, warm-up and all candidates."""
    if requested is not None and not (
        isinstance(requested, (tuple, list)) and len(requested) == 2
        and all(type(x) is int for x in requested) and 0 < requested[0] <= requested[1] < 2**31
    ):
        raise ValueError("gpu_clock_mhz must be null or [positive min, max] in MHz")
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("gpu_monitor_interval_s must be positive and finite")
    report = dict(requested_core_mhz=requested, lock_applied=False,
                  reset_to_default=False, monitor_interval_s=interval)
    if device.type != "cuda":
        if requested:
            raise RuntimeError("A GPU clock range was requested for a CPU experiment")
        report["policy"] = "cpu"
        yield report, None
        return
    report.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                  policy="locked" if requested else "unchanged")
    try:
        gpu = NvidiaDevice(device)
    except (OSError, AttributeError, RuntimeError) as exc:
        if requested:
            raise RuntimeError("Cannot enforce the requested GPU clock range") from exc
        report["monitor_error"] = str(exc)
        warnings.warn(f"GPU monitoring unavailable: {exc}")
        yield report, None
        return
    trace = Trace(gpu, interval)
    thread = threading.Thread(target=trace.collect, daemon=True)
    try:
        report["pci_bus_id"] = gpu.pci_id
        if requested:
            gpu.lock(*requested)
            report["lock_applied"] = True
        print(f"[GPU] {report['gpu']} on {gpu.pci_id}, core MHz: {requested or 'unchanged'}",
              flush=True)
        thread.start()
        yield report, trace
    finally:
        try:
            trace.stop.set()
            if thread.ident is not None:
                thread.join()
        finally:
            try:
                if report["lock_applied"]:
                    gpu.reset()
                    report["reset_to_default"] = True
                    print("[GPU] Core clock reset to driver defaults", flush=True)
            finally:
                gpu.close()
    trace.save(folder, report, requested)
