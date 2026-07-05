# Copyright 2025
#
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sized
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.utils.length_bucket.metrics import (
    compute_length_bucket_batch_metrics,
    compute_length_bucket_sampling_metrics,
    compute_length_bucket_tracker_metrics,
)
from verl.utils.length_bucket.prompt_len import build_index_prompt_lens
from verl.utils.length_bucket.task_id import extract_task_id_from_row, get_dataset_row
from verl.utils.length_bucket.tracker import TaskResponseLengthTracker


class LengthBucketSampler(AbstractCurriculumSampler):
    """Bucket training prompts by expected response length (EMA per task)."""

    def __init__(self, data_source: Sized, data_config: DictConfig):
        self.data_source = data_source
        self.data_config = data_config
        lb_cfg = data_config.get("length_bucket_sampler", {})
        if not isinstance(lb_cfg, DictConfig):
            lb_cfg = OmegaConf.create(lb_cfg or {})

        self.num_buckets = int(lb_cfg.get("num_buckets", 8))
        self.random_fraction = float(lb_cfg.get("random_fraction", 0.1))
        self.shuffle_within_bucket = bool(lb_cfg.get("shuffle_within_bucket", True))
        self.shuffle_buckets = bool(lb_cfg.get("shuffle_buckets", True))
        self.persist_stats = bool(lb_cfg.get("persist_stats", True))
        self.stats_path = lb_cfg.get("stats_path")
        self.rollout_n = int(lb_cfg.get("rollout_n", 1))
        self.batch_size = int(
            lb_cfg.get("batch_size")
            or data_config.get("gen_batch_size")
            or data_config.get("train_batch_size")
            or 1
        )
        self.bucket_by = str(lb_cfg.get("bucket_by", "hybrid")).lower()
        self.prompt_len_weight = float(lb_cfg.get("prompt_len_weight", 0.25))
        self.cold_start_strategy = str(lb_cfg.get("cold_start_strategy", "global_mean")).lower()

        seed = data_config.get("seed", 42)
        self.rng = np.random.RandomState(int(seed) if seed is not None else 42)

        self.tracker = TaskResponseLengthTracker(
            ema_alpha=float(lb_cfg.get("ema_alpha", 0.1)),
            default_len=lb_cfg.get("default_len"),
            min_count_for_bucket=int(lb_cfg.get("min_count_for_bucket", 1)),
        )
        if self.persist_stats and self.stats_path:
            self.tracker.load(self.stats_path)

        self.index_task_ids: list[str] = []
        for idx in range(len(data_source)):
            row = get_dataset_row(data_source, idx)
            self.index_task_ids.append(extract_task_id_from_row(row))

        print("[LengthBucketSampler] Computing prompt token lengths for bucketing...")
        self.index_prompt_lens = np.asarray(build_index_prompt_lens(data_source), dtype=np.float64)
        self.task_id_to_index = {tid: idx for idx, tid in enumerate(self.index_task_ids)}
        print(
            f"[LengthBucketSampler] prompt_len mean={self.index_prompt_lens.mean():.1f} "
            f"min={self.index_prompt_lens.min():.1f} max={self.index_prompt_lens.max():.1f} "
            f"bucket_by={self.bucket_by} prompt_weight={self.prompt_len_weight}"
        )

        self._last_sampling_metrics: dict[str, float] = {}
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.data_source)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def get_prompt_len(self, dataset_index: int) -> float:
        return float(self.index_prompt_lens[dataset_index])

    def get_expected_len(self, dataset_index: int) -> float:
        task_id = self.index_task_ids[dataset_index]
        if self.tracker.is_cold_start(task_id) and self.cold_start_strategy == "prompt_len":
            return self.get_prompt_len(dataset_index)
        return self.tracker.get_expected_len(task_id)

    def _bucket_scores_for_epoch(self) -> np.ndarray:
        n = len(self.data_source)
        response_scores = np.asarray([self.get_expected_len(i) for i in range(n)], dtype=np.float64)

        if self.bucket_by == "prompt":
            return self.index_prompt_lens.copy()
        if self.bucket_by == "response":
            return response_scores

        # hybrid: percentile ranks so prompt (~100-1500) and response (~1k-20k) are comparable
        response_rank = np.argsort(np.argsort(response_scores, kind="mergesort"), kind="mergesort").astype(np.float64)
        prompt_rank = np.argsort(np.argsort(self.index_prompt_lens, kind="mergesort"), kind="mergesort").astype(
            np.float64
        )
        if n > 1:
            response_rank /= n - 1
            prompt_rank /= n - 1
        w = np.clip(self.prompt_len_weight, 0.0, 1.0)
        return (1.0 - w) * response_rank + w * prompt_rank

    def is_cold_start(self, dataset_index: int) -> bool:
        return self.tracker.is_cold_start(self.index_task_ids[dataset_index])

    def _assign_bucket_ids(self, expected_lens: np.ndarray) -> np.ndarray:
        n = expected_lens.size
        if n == 0:
            return np.asarray([], dtype=np.int64)
        if self.num_buckets <= 1:
            return np.zeros(n, dtype=np.int64)

        quantiles = np.linspace(0.0, 1.0, self.num_buckets + 1)
        boundaries = np.quantile(expected_lens, quantiles)
        boundaries = np.unique(boundaries)
        if boundaries.size <= 1:
            return np.zeros(n, dtype=np.int64)

        # np.digitize returns 0..len(boundaries); clamp to num_buckets-1
        bucket_ids = np.digitize(expected_lens, boundaries[1:-1], right=False)
        return np.clip(bucket_ids, 0, max(self.num_buckets - 1, 0)).astype(np.int64)

    def _build_epoch_order(self) -> list[int]:
        n = len(self.data_source)
        bucket_scores = self._bucket_scores_for_epoch()
        bucket_ids = self._assign_bucket_ids(bucket_scores)

        buckets: dict[int, list[int]] = defaultdict(list)
        for idx, bucket_id in enumerate(bucket_ids):
            buckets[int(bucket_id)].append(idx)

        bucket_order = list(buckets.keys())
        if self.shuffle_buckets:
            self.rng.shuffle(bucket_order)

        ordered: list[int] = []
        cold_flags: list[bool] = []
        expected_selected: list[float] = []
        all_indices = np.arange(n)

        for bucket_id in bucket_order:
            indices = buckets[bucket_id]
            if self.shuffle_within_bucket:
                self.rng.shuffle(indices)
            # Keep dataloader batches inside one bucket (batch_size prompts per step).
            for start in range(0, len(indices), self.batch_size):
                chunk = indices[start : start + self.batch_size]
                if len(chunk) < self.batch_size:
                    continue
                for idx in chunk:
                    if self.random_fraction > 0 and self.rng.rand() < self.random_fraction:
                        chosen = int(self.rng.choice(all_indices))
                    else:
                        chosen = idx
                    ordered.append(chosen)
                    cold_flags.append(self.is_cold_start(chosen))
                    expected_selected.append(self.get_expected_len(chosen))

        sampling_metrics = compute_length_bucket_sampling_metrics(expected_selected, cold_flags)
        sampling_metrics["length_bucket/prompt_len_dataset_mean"] = float(np.mean(self.index_prompt_lens))
        sampling_metrics["length_bucket/bucket_by"] = float(
            {"response": 0.0, "prompt": 1.0, "hybrid": 2.0}.get(self.bucket_by, 2.0)
        )
        self._last_sampling_metrics = sampling_metrics
        return ordered

    def __iter__(self) -> Iterator[int]:
        for idx in self._build_epoch_order():
            yield idx

    def update(self, batch: DataProto) -> dict[str, float]:
        step = int(batch.meta_info.get("global_steps", batch.meta_info.get("training/global_step", 0)))
        return self.update_from_generated_batch(batch, step=step)

    def update_from_generated_batch(self, batch: DataProto, step: int = 0) -> dict[str, float]:
        from verl.trainer.ppo.ray_trainer import compute_response_mask

        if "response_mask" not in batch.batch:
            batch.batch["response_mask"] = compute_response_mask(batch)

        response_lens = batch.batch["response_mask"].sum(dim=-1).float().cpu().numpy()
        task_ids = batch.non_tensor_batch.get("task_id")
        if task_ids is None:
            return {}

        aborted = batch.non_tensor_batch.get("aborted")
        groups: dict[str, list[float]] = defaultdict(list)
        for i, task_id in enumerate(task_ids):
            rlen = float(response_lens[i])
            if rlen <= 0:
                continue
            if aborted is not None and bool(aborted[i]):
                self.tracker.ignored_aborted_updates += 1
                continue
            groups[str(task_id)].append(rlen)

        for task_id, lens in groups.items():
            self.tracker.update(task_id, lens, step=step)

        expected = np.asarray(
            [self.tracker.get_expected_len(str(tid)) for tid in task_ids],
            dtype=np.float64,
        )
        batch.non_tensor_batch["expected_response_len"] = expected

        metrics = compute_length_bucket_batch_metrics(task_ids, expected, response_lens)
        metrics.update(compute_length_bucket_tracker_metrics(self.tracker, len(self.data_source)))
        if self._last_sampling_metrics:
            metrics.update(self._last_sampling_metrics)
        return metrics

    def get_tracker_metrics(self) -> dict[str, float]:
        return compute_length_bucket_tracker_metrics(self.tracker, len(self.data_source))

    def save_stats(self, path: str | None = None) -> None:
        if not self.persist_stats:
            return
        out = path or self.stats_path
        if out:
            self.tracker.save(out)

    def load_stats(self, path: str | None = None) -> None:
        src = path or self.stats_path
        if src:
            self.tracker.load(src)

    def _dataset_index_for_batch_item(self, batch_dict: dict[str, Any], i: int) -> int | None:
        if "index" in batch_dict:
            return int(batch_dict["index"][i])
        task_id = str(batch_dict["task_id"][i])
        return self.task_id_to_index.get(task_id)

    def attach_expected_lens_to_batch_dict(self, batch_dict: dict[str, Any]) -> dict[str, Any]:
        task_ids = batch_dict.get("task_id")
        if task_ids is None:
            return batch_dict
        n = len(task_ids)
        expected = np.zeros(n, dtype=np.float64)
        prompt_lens = np.zeros(n, dtype=np.float64)
        for i in range(n):
            ds_idx = self._dataset_index_for_batch_item(batch_dict, i)
            if ds_idx is not None:
                expected[i] = self.get_expected_len(ds_idx)
                prompt_lens[i] = self.get_prompt_len(ds_idx)
            else:
                expected[i] = self.tracker.get_expected_len(str(task_ids[i]))
        batch_dict["expected_response_len"] = expected
        batch_dict["prompt_token_len"] = prompt_lens
        return batch_dict
