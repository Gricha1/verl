# Copyright 2025
#
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def _canonical_prompt_text(row_dict: dict[str, Any]) -> str:
    for key in ("raw_prompt", "prompt", "full_prompt"):
        if key in row_dict and row_dict[key] is not None:
            value = row_dict[key]
            if isinstance(value, list | dict):
                return json.dumps(value, sort_keys=True, ensure_ascii=False)
            return str(value)
    return ""


def extract_task_id_from_row(row_dict: dict[str, Any] | None) -> str:
    """Return a stable task id for a dataset row or batch item."""
    if not row_dict:
        return "unknown"

    for key in ("task_id", "uid", "problem_id"):
        if key in row_dict and row_dict[key] is not None:
            return str(row_dict[key])

    extra = row_dict.get("extra_info")
    if isinstance(extra, dict):
        for ek in ("uid", "problem_id", "index", "id"):
            if ek in extra and extra[ek] is not None:
                return str(extra[ek])

    if row_dict.get("index") is not None:
        return str(row_dict["index"])

    prompt_text = _canonical_prompt_text(row_dict)
    if prompt_text:
        return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]

    return "unknown"


def get_dataset_row(dataset: Any, idx: int) -> dict[str, Any]:
    if hasattr(dataset, "dataframe"):
        row = dataset.dataframe[idx]
        if hasattr(row, "to_dict"):
            return row.to_dict()
        return dict(row)
    return dataset[idx]


def _batch_size_from_dict(batch_dict: dict[str, Any]) -> int:
    for key in ("dummy_tensor", "index", "raw_prompt", "prompt"):
        if key in batch_dict:
            val = batch_dict[key]
            if hasattr(val, "__len__"):
                return len(val)
    for val in batch_dict.values():
        if hasattr(val, "__len__") and not isinstance(val, str):
            return len(val)
    raise ValueError("Cannot infer batch size from batch_dict")


def _row_from_batch_dict(batch_dict: dict[str, Any], idx: int) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, val in batch_dict.items():
        if isinstance(val, np.ndarray) and val.dtype == object:
            row[key] = val[idx]
        elif hasattr(val, "__getitem__") and not isinstance(val, str):
            try:
                row[key] = val[idx]
            except (TypeError, IndexError, KeyError):
                row[key] = val
        else:
            row[key] = val
    return row


def assign_task_ids_to_batch_dict(batch_dict: dict[str, Any]) -> dict[str, Any]:
    """Attach ``task_id`` array to a collated batch dict."""
    batch_size = _batch_size_from_dict(batch_dict)
    task_ids = [extract_task_id_from_row(_row_from_batch_dict(batch_dict, i)) for i in range(batch_size)]
    batch_dict["task_id"] = np.asarray(task_ids, dtype=object)
    return batch_dict
