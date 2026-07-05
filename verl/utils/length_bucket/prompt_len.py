# Copyright 2025
#
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

from typing import Any

from verl.utils.length_bucket.task_id import _canonical_prompt_text, get_dataset_row


def estimate_prompt_token_len(row: dict[str, Any], dataset: Any) -> float:
    """Estimate prompt length in tokens for bucketing."""
    tokenizer = getattr(dataset, "tokenizer", None)
    prompt_key = getattr(dataset, "prompt_key", "prompt")
    apply_kwargs = getattr(dataset, "apply_chat_template_kwargs", None) or {}

    if tokenizer is not None:
        messages = row.get(prompt_key) or row.get("raw_prompt")
        if messages is not None:
            try:
                from verl.utils.tokenizer import normalize_token_ids

                tokenized = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    **apply_kwargs,
                )
                return float(len(normalize_token_ids(tokenized)))
            except Exception:
                pass

    text = _canonical_prompt_text(row)
    if text:
        return max(float(len(text)) / 3.5, 1.0)
    return 1.0


def build_index_prompt_lens(dataset: Any) -> list[float]:
    lens: list[float] = []
    for idx in range(len(dataset)):
        row = get_dataset_row(dataset, idx)
        lens.append(estimate_prompt_token_len(row, dataset))
    return lens
