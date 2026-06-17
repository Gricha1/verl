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

"""Shared rollout/train phase marker for external GPU profilers (Comet, etc.)."""

from __future__ import annotations

import os
from typing import Optional

_PHASE_TO_INDICATOR = {
    "rollout": 100.0,
    "train": 50.0,
    "both": 75.0,
    "idle": 0.0,
}


def phase_file_path() -> str:
    return os.environ.get(
        "VERL_GPU_PHASE_FILE",
        f"/tmp/verl_gpu_phase_{os.environ.get('USER', 'default')}",
    )


def set_gpu_phase(phase: str) -> None:
    """Write current training phase for gpu_profiler_comet.py."""
    path = phase_file_path()
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(phase.strip().lower())
    except OSError:
        pass


def read_gpu_phase() -> Optional[str]:
    path = phase_file_path()
    try:
        with open(path, encoding="utf-8") as f:
            value = f.read().strip().lower()
            return value or None
    except OSError:
        return None


def phase_to_indicator(phase: Optional[str]) -> Optional[float]:
    if phase is None:
        return None
    if phase in _PHASE_TO_INDICATOR:
        return _PHASE_TO_INDICATOR[phase]
    try:
        return float(phase)
    except ValueError:
        return None
