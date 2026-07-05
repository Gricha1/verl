# Copyright 2025
#
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

from typing import Any

import numpy as np

from verl.utils.length_bucket.tracker import TaskResponseLengthTracker


def _safe_std(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values))


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_length_bucket_tracker_metrics(
    tracker: TaskResponseLengthTracker,
    dataset_size: int,
) -> dict[str, float]:
    emas = np.asarray([s.ema_response_len for s in tracker.stats.values()], dtype=np.float64)
    if emas.size == 0:
        return {
            "length_bucket/task_stats_count": 0.0,
            "length_bucket/task_stats_coverage_ratio": 0.0,
            "length_bucket/task_response_len_ema_mean": float("nan"),
            "length_bucket/task_response_len_ema_std": float("nan"),
            "length_bucket/task_response_len_ema_min": float("nan"),
            "length_bucket/task_response_len_ema_max": float("nan"),
            "length_bucket/ignored_aborted_fraction": 0.0,
        }

    ignored_total = tracker.ignored_aborted_updates
    denom = max(tracker.total_updates + ignored_total, 1)
    return {
        "length_bucket/task_stats_count": float(len(tracker.stats)),
        "length_bucket/task_stats_coverage_ratio": float(len(tracker.stats) / max(dataset_size, 1)),
        "length_bucket/task_response_len_ema_mean": float(np.mean(emas)),
        "length_bucket/task_response_len_ema_std": _safe_std(emas),
        "length_bucket/task_response_len_ema_min": float(np.min(emas)),
        "length_bucket/task_response_len_ema_max": float(np.max(emas)),
        "length_bucket/ignored_aborted_fraction": float(ignored_total / denom),
    }


def compute_length_bucket_batch_metrics(
    task_ids: Any,
    expected_lens: Any | None,
    actual_lens: Any,
    *,
    metric_prefix: str = "length_bucket",
) -> dict[str, float]:
    actual = np.asarray(actual_lens, dtype=np.float64).reshape(-1)
    valid = actual > 0
    actual = actual[valid]
    if actual.size == 0:
        return {}

    metrics: dict[str, float] = {
        f"{metric_prefix}/actual_response_len_batch_mean": float(np.mean(actual)),
        f"{metric_prefix}/actual_response_len_batch_std": _safe_std(actual),
        f"{metric_prefix}/actual_response_len_batch_spread": float(np.max(actual) - np.min(actual)),
    }

    if expected_lens is None:
        return metrics

    expected = np.asarray(expected_lens, dtype=np.float64).reshape(-1)[valid]
    if expected.size != actual.size:
        return metrics

    metrics[f"{metric_prefix}/expected_len_batch_mean"] = float(np.mean(expected))
    metrics[f"{metric_prefix}/expected_len_batch_std"] = _safe_std(expected)
    metrics[f"{metric_prefix}/expected_len_batch_min"] = float(np.min(expected))
    metrics[f"{metric_prefix}/expected_len_batch_max"] = float(np.max(expected))
    metrics[f"{metric_prefix}/expected_len_batch_spread"] = float(np.max(expected) - np.min(expected))
    mean_expected = float(np.mean(expected))
    cv = float(np.std(expected) / mean_expected) if mean_expected > 1e-8 else 0.0
    metrics[f"{metric_prefix}/expected_len_within_batch_cv"] = cv
    metrics[f"{metric_prefix}/expected_len_batch_cv"] = cv
    metrics[f"{metric_prefix}/actual_vs_expected_pearson"] = _safe_pearson(expected, actual)
    metrics[f"{metric_prefix}/actual_vs_expected_mae"] = float(np.mean(np.abs(actual - expected)))

    if task_ids is not None:
        task_ids = np.asarray(task_ids, dtype=object).reshape(-1)[valid]
        cold = sum(1 for tid in np.unique(task_ids) if tid is not None)
        metrics[f"{metric_prefix}/batch_unique_tasks"] = float(cold)

    return metrics


def compute_length_bucket_sampling_metrics(
    expected_lens: list[float],
    cold_start_flags: list[bool],
) -> dict[str, float]:
    arr = np.asarray(expected_lens, dtype=np.float64)
    if arr.size == 0:
        return {}
    cold_frac = float(np.mean(np.asarray(cold_start_flags, dtype=np.float64)))
    return {
        "length_bucket/expected_len_batch_mean": float(np.mean(arr)),
        "length_bucket/expected_len_batch_std": _safe_std(arr),
        "length_bucket/expected_len_batch_min": float(np.min(arr)),
        "length_bucket/expected_len_batch_max": float(np.max(arr)),
        "length_bucket/expected_len_batch_spread": float(np.max(arr) - np.min(arr)),
        "length_bucket/cold_start_fraction": cold_frac,
        "length_bucket/expected_len_within_batch_cv": (
            float(np.std(arr) / np.mean(arr)) if float(np.mean(arr)) > 1e-8 else 0.0
        ),
        "length_bucket/expected_len_batch_cv": (
            float(np.std(arr) / np.mean(arr)) if float(np.mean(arr)) > 1e-8 else 0.0
        ),
    }
