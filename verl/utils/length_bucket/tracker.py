# Copyright 2025
#
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TaskLengthStats:
    count: int = 0
    ema_response_len: float = 0.0
    mean_response_len: float = 0.0
    m2_response_len: float = 0.0
    last_response_len: float = 0.0
    max_response_len: float = 0.0
    min_response_len: float = math.inf
    last_update_step: int = 0
    last_group_spread: float = 0.0

    @property
    def std_response_len(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.m2_response_len / (self.count - 1))

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if math.isinf(data["min_response_len"]):
            data["min_response_len"] = None
        data["std_response_len"] = self.std_response_len
        return data

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> TaskLengthStats:
        min_len = data.get("min_response_len")
        if min_len is None:
            min_len = math.inf
        return cls(
            count=int(data.get("count", 0)),
            ema_response_len=float(data.get("ema_response_len", 0.0)),
            mean_response_len=float(data.get("mean_response_len", 0.0)),
            m2_response_len=float(data.get("m2_response_len", 0.0)),
            last_response_len=float(data.get("last_response_len", 0.0)),
            max_response_len=float(data.get("max_response_len", 0.0)),
            min_response_len=float(min_len),
            last_update_step=int(data.get("last_update_step", 0)),
            last_group_spread=float(data.get("last_group_spread", 0.0)),
        )


class TaskResponseLengthTracker:
    """Track per-task response length statistics with EMA and Welford std."""

    def __init__(
        self,
        ema_alpha: float = 0.1,
        default_len: float | None = None,
        min_count_for_bucket: int = 1,
    ):
        self.ema_alpha = ema_alpha
        self.default_len = default_len
        self.min_count_for_bucket = min_count_for_bucket
        self.stats: dict[str, TaskLengthStats] = {}
        self.global_mean_response_len: float | None = default_len
        self.total_updates = 0
        self.ignored_aborted_updates = 0

    def get_expected_len(self, task_id: str) -> float:
        stats = self.stats.get(str(task_id))
        if stats is not None and stats.count >= self.min_count_for_bucket:
            return stats.ema_response_len
        if self.global_mean_response_len is not None:
            return self.global_mean_response_len
        if self.default_len is not None:
            return self.default_len
        return 0.0

    def is_cold_start(self, task_id: str) -> bool:
        stats = self.stats.get(str(task_id))
        return stats is None or stats.count < self.min_count_for_bucket

    def update(self, task_id: str, response_lens: list[float], step: int = 0) -> bool:
        valid = [float(x) for x in response_lens if float(x) > 0]
        if not valid:
            self.ignored_aborted_updates += 1
            return False

        task_id = str(task_id)
        new_len = sum(valid) / len(valid)
        group_spread = max(valid) - min(valid)

        stats = self.stats.get(task_id)
        if stats is None:
            stats = TaskLengthStats()
            self.stats[task_id] = stats

        stats.count += 1
        if stats.count == 1:
            stats.ema_response_len = new_len
            stats.mean_response_len = new_len
            stats.m2_response_len = 0.0
            stats.min_response_len = new_len
            stats.max_response_len = new_len
        else:
            stats.ema_response_len = (1.0 - self.ema_alpha) * stats.ema_response_len + self.ema_alpha * new_len
            delta = new_len - stats.mean_response_len
            stats.mean_response_len += delta / stats.count
            delta2 = new_len - stats.mean_response_len
            stats.m2_response_len += delta * delta2
            stats.min_response_len = min(stats.min_response_len, min(valid))
            stats.max_response_len = max(stats.max_response_len, max(valid))

        stats.last_response_len = new_len
        stats.last_group_spread = group_spread
        stats.last_update_step = step
        self.total_updates += 1

        if self.global_mean_response_len is None:
            self.global_mean_response_len = new_len
        else:
            self.global_mean_response_len = (
                (1.0 - self.ema_alpha) * self.global_mean_response_len + self.ema_alpha * new_len
            )
        return True

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ema_alpha": self.ema_alpha,
            "default_len": self.default_len,
            "min_count_for_bucket": self.min_count_for_bucket,
            "global_mean_response_len": self.global_mean_response_len,
            "total_updates": self.total_updates,
            "ignored_aborted_updates": self.ignored_aborted_updates,
            "tasks": {tid: st.to_json_dict() for tid, st in self.stats.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.global_mean_response_len = payload.get("global_mean_response_len", self.default_len)
        self.total_updates = int(payload.get("total_updates", 0))
        self.ignored_aborted_updates = int(payload.get("ignored_aborted_updates", 0))
        self.stats = {
            tid: TaskLengthStats.from_json_dict(data) for tid, data in payload.get("tasks", {}).items()
        }
