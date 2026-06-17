# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight host CPU / GPU snapshots for experiment loggers (Comet, W&B, etc.)."""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Dict, Optional


def collect_host_metrics(metric_prefix: str = "host") -> Dict[str, float]:
    """Single-point sample of CPU RAM and per-GPU utilization / memory (best-effort)."""
    metrics: Dict[str, float] = {}
    metrics.update(_collect_cpu_metrics(metric_prefix))
    metrics.update(_collect_gpu_metrics(metric_prefix))
    return metrics


def collect_host_metrics_sampled(
    metric_prefix: str = "host",
    interval_sec: float = 2.0,
    num_samples: int = 5,
) -> Dict[str, float]:
    """Blocking multi-sample GPU util (mean/max/min/p95/idle_frac). For short windows only."""
    history: Dict[int, list[float]] = {}
    for i in range(max(1, num_samples)):
        _append_gpu_util_snapshot(history)
        if i + 1 < num_samples:
            time.sleep(max(0.1, interval_sec))
    metrics = _aggregate_gpu_util_history(history, metric_prefix)
    metrics[f"{metric_prefix}/sample_interval_sec"] = float(interval_sec)
    metrics[f"{metric_prefix}/sample_wall_sec"] = float(interval_sec * max(0, num_samples - 1))
    return metrics


class GpuUtilSampler:
    """Background nvidia-smi polling; aggregate when stopped."""

    def __init__(self, metric_prefix: str, interval_sec: float = 2.0):
        self.metric_prefix = metric_prefix
        self.interval_sec = max(0.5, float(interval_sec))
        self._stop = threading.Event()
        self._history: Dict[int, list[float]] = {}
        self._thread: Optional[threading.Thread] = None
        self._started_at: float = 0.0

    def start(self) -> None:
        self._started_at = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="GpuUtilSampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        _append_gpu_util_snapshot(self._history)
        while not self._stop.wait(self.interval_sec):
            _append_gpu_util_snapshot(self._history)

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_sec + 10.0)
        _append_gpu_util_snapshot(self._history)
        metrics = _aggregate_gpu_util_history(self._history, self.metric_prefix)
        metrics[f"{self.metric_prefix}/sample_interval_sec"] = self.interval_sec
        metrics[f"{self.metric_prefix}/sample_wall_sec"] = time.monotonic() - self._started_at
        return metrics


def _append_gpu_util_snapshot(history: Dict[int, list[float]]) -> None:
    for idx, util in _query_gpu_utilization().items():
        history.setdefault(idx, []).append(util)


def _query_gpu_utilization() -> Dict[int, float]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return {}

    out: Dict[int, float] = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        out[int(parts[0])] = float(parts[1])
    return out


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _aggregate_gpu_util_history(history: Dict[int, list[float]], metric_prefix: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    all_utils: list[float] = []
    max_samples = 0

    for idx, values in sorted(history.items()):
        if not values:
            continue
        max_samples = max(max_samples, len(values))
        s = sorted(values)
        mean = sum(values) / len(values)
        out[f"{metric_prefix}/gpu_{idx}_util_mean"] = mean
        out[f"{metric_prefix}/gpu_{idx}_util_max"] = max(values)
        out[f"{metric_prefix}/gpu_{idx}_util_min"] = min(values)
        out[f"{metric_prefix}/gpu_{idx}_util_p95"] = _percentile(s, 0.95)
        out[f"{metric_prefix}/gpu_{idx}_idle_frac"] = sum(1 for v in values if v < 5.0) / len(values)
        all_utils.extend(values)

    if all_utils:
        s_all = sorted(all_utils)
        out[f"{metric_prefix}/gpu_util_percent_mean"] = sum(all_utils) / len(all_utils)
        out[f"{metric_prefix}/gpu_util_percent_max"] = max(all_utils)
        out[f"{metric_prefix}/gpu_util_percent_min"] = min(all_utils)
        out[f"{metric_prefix}/gpu_util_percent_p95"] = _percentile(s_all, 0.95)

    out[f"{metric_prefix}/samples"] = float(max_samples)
    return out


def _collect_cpu_metrics(metric_prefix: str) -> Dict[str, float]:
    try:
        import psutil
    except ImportError:
        return {}

    vm = psutil.virtual_memory()
    cpu_percent = psutil.cpu_percent(interval=None)
    load1, load5, load15 = psutil.getloadavg()
    return {
        f"{metric_prefix}/cpu_percent": float(cpu_percent),
        f"{metric_prefix}/ram_used_gb": vm.used / (1024**3),
        f"{metric_prefix}/ram_percent": float(vm.percent),
        f"{metric_prefix}/load1": float(load1),
        f"{metric_prefix}/load5": float(load5),
        f"{metric_prefix}/load15": float(load15),
    }


def _collect_gpu_metrics(metric_prefix: str) -> Dict[str, float]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return {}

    utils: list[float] = []
    mem_used_gb: list[float] = []
    per_gpu: Dict[str, float] = {}

    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx, util, mem_used, mem_total = parts
        util_f = float(util)
        used_gb = float(mem_used) / 1024.0
        pct = 100.0 * float(mem_used) / max(float(mem_total), 1.0)
        utils.append(util_f)
        mem_used_gb.append(used_gb)
        per_gpu[f"{metric_prefix}/gpu_{idx}_util_percent"] = util_f
        per_gpu[f"{metric_prefix}/gpu_{idx}_mem_used_gb"] = used_gb
        per_gpu[f"{metric_prefix}/gpu_{idx}_mem_percent"] = pct

    if not utils:
        return {}

    out: Dict[str, float] = dict(per_gpu)
    out[f"{metric_prefix}/gpu_util_percent_mean"] = sum(utils) / len(utils)
    out[f"{metric_prefix}/gpu_util_percent_max"] = max(utils)
    out[f"{metric_prefix}/gpu_mem_used_gb_mean"] = sum(mem_used_gb) / len(mem_used_gb)
    out[f"{metric_prefix}/gpu_mem_used_gb_max"] = max(mem_used_gb)
    return out
