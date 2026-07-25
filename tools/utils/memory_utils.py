from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass


def query_gpu_memory_used_mb(device_index: int = 0) -> float:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={device_index}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return float(output.strip().splitlines()[0])


@dataclass
class GpuMemorySample:
    baseline_mb: float
    peak_mb: float

    @property
    def peak_delta_mb(self) -> float:
        return max(0.0, self.peak_mb - self.baseline_mb)


class GpuMemorySampler:
    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.02) -> None:
        self.device_index = device_index
        self.poll_interval_s = poll_interval_s
        self._baseline_mb = 0.0
        self._peak_mb = 0.0
        self._error: Exception | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._baseline_mb = query_gpu_memory_used_mb(self.device_index)
        self._peak_mb = self._baseline_mb
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used_mb = query_gpu_memory_used_mb(self.device_index)
            except Exception as exc:  # pragma: no cover - best-effort observer
                self._error = exc
                break
            if used_mb > self._peak_mb:
                self._peak_mb = used_mb
            time.sleep(self.poll_interval_s)

    def stop(self) -> GpuMemorySample:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._error is not None:
            raise self._error
        try:
            final_mb = query_gpu_memory_used_mb(self.device_index)
            if final_mb > self._peak_mb:
                self._peak_mb = final_mb
        except Exception:
            pass
        return GpuMemorySample(baseline_mb=self._baseline_mb, peak_mb=self._peak_mb)
