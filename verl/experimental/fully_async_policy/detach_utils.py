# Copyright 2025 Meituan Ltd. and/or its affiliates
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
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from verl import DataProto
from verl.utils.length_bucket.task_id import assign_task_ids_to_batch_dict
from verl.trainer.ppo.metric_utils import (
    compute_prompt_response_length_correlation,
    compute_rollout_length_tail_metrics,
    compute_rollout_time_barrier_metrics,
)
from verl.trainer.ppo.ray_trainer import compute_response_mask

_DEFAULT_AGENT_METRIC = {
    "generate_sequences": 0.0,
    "tool_calls": 0.0,
    "num_preempted": 0,
    "compute_score": 0.0,
}

# Per-gen-batch meta_info keys that must not survive into per-prompt buffer samples.
_PER_PROMPT_META_STRIP_KEYS = frozenset(
    {
        "timing",
        "reward_extra_keys",
        "global_token_num",
        "temperature",
        "validate",
    }
)


def _strip_per_prompt_meta_info(meta_info: dict) -> dict:
    return {k: v for k, v in meta_info.items() if k not in _PER_PROMPT_META_STRIP_KEYS}


def _normalize_agent_metrics(metrics: list | None, batch_size: int) -> list[dict[str, float]]:
    if batch_size <= 0:
        return []
    if not metrics:
        return [dict(_DEFAULT_AGENT_METRIC) for _ in range(batch_size)]

    normalized = []
    for item in metrics[:batch_size]:
        if isinstance(item, dict):
            normalized.append({**_DEFAULT_AGENT_METRIC, **item})
        else:
            normalized.append(dict(_DEFAULT_AGENT_METRIC))
    while len(normalized) < batch_size:
        normalized.append(dict(_DEFAULT_AGENT_METRIC))
    return normalized


def _ensure_rollout_batch_fields(batch: DataProto, global_step_default: int = 0) -> DataProto:
    """Fill fields that downstream assemble/trainer code expects."""
    batch_len = len(batch)
    for key, default in (
        ("min_global_steps", global_step_default),
        ("max_global_steps", global_step_default),
    ):
        if key not in batch.non_tensor_batch:
            batch.non_tensor_batch[key] = np.full(batch_len, default, dtype=object)

    metrics = batch.meta_info.get("metrics")
    batch.meta_info = _strip_per_prompt_meta_info(batch.meta_info)
    batch.meta_info["metrics"] = _normalize_agent_metrics(metrics, batch_len)
    return batch


@dataclass
class RolloutSample:
    """Enhanced rollout sample containing both original batch info and AgentLoopOutput"""

    # Original batch information
    full_batch: Any

    # Metadata
    sample_id: str
    epoch: int

    # Processing metadata
    rollout_status: dict[str, Any]


@dataclass
class ValidateMetrics:
    """Metrics for validation"""

    timing_raw: dict[str, Any]
    metrics: Optional[dict[str, Any]] = None
    val_generations: Optional[list[tuple]] = None
    val_figures: Optional[dict[str, Any]] = None


def prepare_single_generation_data(batch_dict, config) -> DataProto:
    """
    Similar to the logic of ray_trainer._prepare_generate_batch, but for a single sample.
    Separate the data used for generation from the original data.

    Returns:
        tuple: (original_batch_dict, gen_data_for_single_sample)
    """
    batch_dict = assign_task_ids_to_batch_dict(batch_dict)
    full_batch = DataProto.from_single_dict(batch_dict)

    batch_keys_to_pop = []
    non_tensor_batch_keys_to_pop = []

    existing_batch_keys = [k for k in batch_keys_to_pop if k in full_batch.batch.keys()]
    existing_non_tensor_keys = [k for k in non_tensor_batch_keys_to_pop if k in full_batch.non_tensor_batch.keys()]

    if existing_batch_keys or existing_non_tensor_keys:
        full_batch.pop(
            batch_keys=existing_batch_keys,
            non_tensor_batch_keys=existing_non_tensor_keys,
        )

    # Setting selected agent, that supports partial
    if not config.actor_rollout_ref.rollout.multi_turn.enable:
        full_batch.non_tensor_batch["agent_name"] = np.array(["single_turn_agent"] * len(full_batch), dtype=object)

    # Add global step count to generated data
    full_batch = full_batch.repeat(repeat_times=config.actor_rollout_ref.rollout.n, interleave=True)
    return full_batch


def split_batch_into_rollout_samples(
    generated_batch: DataProto,
    base_sample: RolloutSample,
    rollout_n: int,
    rollout_status: dict[str, Any],
) -> list[RolloutSample]:
    """Split a generated batch (N prompts x rollout_n trajectories) into per-prompt RolloutSamples."""
    num_prompts = len(generated_batch) // rollout_n
    if num_prompts * rollout_n != len(generated_batch):
        raise ValueError(
            f"Batch size {len(generated_batch)} is not divisible by rollout.n={rollout_n}"
        )

    if num_prompts == 1:
        generated_batch.non_tensor_batch["uid"] = np.array(
            [f"uid_{base_sample.sample_id}"] * len(generated_batch), dtype=object
        )
        _ensure_rollout_batch_fields(generated_batch)
        return [
            RolloutSample(
                full_batch=generated_batch,
                sample_id=base_sample.sample_id,
                epoch=base_sample.epoch,
                rollout_status=rollout_status,
            )
        ]

    all_metrics = generated_batch.meta_info.get("metrics")
    chunks = generated_batch.chunk(num_prompts)
    samples = []
    for i, chunk in enumerate(chunks):
        chunk_meta = _strip_per_prompt_meta_info(dict(chunk.meta_info))
        if all_metrics is not None:
            start = i * rollout_n
            end = start + rollout_n
            chunk_meta["metrics"] = all_metrics[start:end]
        chunk.meta_info = chunk_meta
        chunk.non_tensor_batch["uid"] = np.array(
            [f"uid_{base_sample.sample_id}_{i}"] * len(chunk), dtype=object
        )
        _ensure_rollout_batch_fields(chunk)
        samples.append(
            RolloutSample(
                full_batch=chunk,
                sample_id=f"{base_sample.sample_id}_{i}",
                epoch=base_sample.epoch,
                rollout_status=rollout_status,
            )
        )
    return samples


def addition_process(output: DataProto):
    """collect metirics"""
    metrics = output.meta_info.pop("metrics", None)
    metrics = _normalize_agent_metrics(metrics, len(output))
    processing_times_list = [item.get("generate_sequences", 0.0) for item in metrics]
    tool_calls_times_list = [item.get("tool_calls", 0.0) for item in metrics]
    output.non_tensor_batch["processing_times"] = np.array(processing_times_list, dtype=np.float64)
    output.non_tensor_batch["tool_calls_times"] = np.array(tool_calls_times_list, dtype=np.float64)
    # Drop per-gen-batch meta_info (e.g. timing) so DataProto.concat won't conflict.
    output.meta_info.clear()
    return output


def assemble_batch_from_rollout_samples(
    rollout_samples: list[RolloutSample], tokenizer, config, balance_batch=None
) -> DataProto:
    """
    Assemble gen_batch_output from RolloutSample objects
    Assembles batches from RolloutSample objects, similar to the _post_generate_batch logic in ray_trainer.

    Args:
        rollout_samples: List of RolloutSample objects
        tokenizer: Tokenizer instance
        config: Configuration object containing trainer settings
        balance_batch: Whether to balance the batch (simplified version)

    Returns:
        DataProto: Assembled gen_batch_output

    Raises:
        ValueError: If rollout_samples is empty
    """
    start_time = time.time()

    if not rollout_samples:
        raise ValueError("Empty rollout_samples provided for batch assembly")

    print(f"[BatchUtils] Assembling batch from {len(rollout_samples)} RolloutSample objects")

    rollout_samples_batch = []
    rollout_status = rollout_samples[0].rollout_status
    # Add a prefix to all rollout_status keys
    rollout_status = {f"fully_async/{key}": value for key, value in rollout_status.items()}

    for rs in rollout_samples:
        batch = addition_process(rs.full_batch)
        rollout_samples_batch.append(batch)
    final_batch = DataProto.concat(rollout_samples_batch)

    # Calculate response_mask (if not present)
    if "response_mask" not in final_batch.batch.keys():
        final_batch.batch["response_mask"] = compute_response_mask(final_batch)

    if balance_batch:
        balance_batch(final_batch, metrics={})

    # Calculate the global valid token number
    if "attention_mask" in final_batch.batch:
        final_batch.meta_info["global_token_num"] = torch.sum(final_batch.batch["attention_mask"], dim=-1).tolist()

    processing_times = final_batch.non_tensor_batch["processing_times"]
    tool_calls = final_batch.non_tensor_batch["tool_calls_times"]
    # Collect statistics
    processing_time_stats = {
        "processing_time/avg": np.mean(processing_times),
        "processing_time/max": np.max(processing_times),
        "processing_time/min": np.min(processing_times),
        "processing_time/tp50": np.percentile(processing_times, 50),
        "processing_time/tp99": np.percentile(processing_times, 99),
        "processing_time/tp95": np.percentile(processing_times, 95),
    }
    tool_calls_stats = {}
    if len(tool_calls) > 0:
        tool_calls_stats = {
            "timing_s/agent_loop/tool_calls/max": np.max(tool_calls),
            "timing_s/agent_loop/tool_calls/min": np.min(tool_calls),
            "timing_s/agent_loop/tool_calls/mean": np.mean(tool_calls),
        }
    processing_time_stats = {f"fully_async/{key}": value for key, value in processing_time_stats.items()}

    response_lengths = final_batch.batch["response_mask"].sum(dim=-1).float()
    resp_width = final_batch.batch["responses"].shape[-1]
    prompt_lengths = final_batch.batch["attention_mask"][:, :-resp_width].sum(dim=-1).float()
    rollout_tail_stats = compute_rollout_length_tail_metrics(response_lengths)
    rollout_tail_stats.update(compute_rollout_time_barrier_metrics(processing_times))
    rollout_tail_stats.update(
        compute_prompt_response_length_correlation(
            prompt_lengths,
            response_lengths,
            uids=final_batch.non_tensor_batch.get("uid"),
            metric_prefix="rollout",
        )
    )
    if "task_id" in final_batch.non_tensor_batch:
        from verl.utils.length_bucket.metrics import compute_length_bucket_batch_metrics

        rollout_tail_stats.update(
            compute_length_bucket_batch_metrics(
                final_batch.non_tensor_batch["task_id"],
                final_batch.non_tensor_batch.get("expected_response_len"),
                response_lengths.detach().cpu().numpy(),
            )
        )

    param_version_start = final_batch.non_tensor_batch.get(
        "min_global_steps", np.zeros(len(final_batch), dtype=object)
    )
    param_version_end = final_batch.non_tensor_batch.get(
        "max_global_steps", np.zeros(len(final_batch), dtype=object)
    )
    param_version_diff = [abs(a - b) for a, b in zip(param_version_end, param_version_start, strict=False)]
    num_diff0 = param_version_diff.count(0)
    partial_stats = {
        "fully_async/partial/total_partial_num": len(param_version_diff) - num_diff0,
        "fully_async/partial/partial_ratio": (len(param_version_diff) - num_diff0) / max(len(param_version_diff), 1),
        "fully_async/partial/max_partial_span": max(param_version_diff) if param_version_diff else 0,
    }
    # add meta_info
    trajectory_param_versions = param_version_end

    final_batch.meta_info.update(
        {
            "param_version_diversity": len(set(trajectory_param_versions)),
            "trajectory_param_versions": trajectory_param_versions,
            **processing_time_stats,
            **rollout_tail_stats,
            **rollout_status,
            **partial_stats,
            **tool_calls_stats,
        }
    )

    print(f"[BatchUtils] Batch assembly completed in {time.time() - start_time:.2f}s")

    return final_batch


class MetricsAggregator:
    """Metrics aggregator, used to combine metrics from multiple training steps"""

    def __init__(self, total_gpus: int):
        # Store all values ​​for each metric
        self.metric_values: dict[str, list[float]] = defaultdict(list)
        # Store the number of samples at each step for weighted averaging
        self.sample_counts: list[int] = []
        # Store the timestamp of each step for time-related calculations
        self.timestamps: list[float] = []
        # Step Count
        self.step_count = 0
        # total num gpus used
        self.total_gpus = total_gpus

        # Metric aggregation rule configuration
        self.aggregation_rules = self._init_aggregation_rules()

    def _init_aggregation_rules(self) -> dict[str, dict[str, list[str]]]:
        """Initialize metrics aggregation rules"""
        return {
            # Time-Based metrics, can add metrics here
            "time_sum": ["perf/time_per_step"],
            "min": ["timing_s/agent_loop/tool_calls/min"],
            "avg": ["timing_s/agent_loop/tool_calls/mean"],
            "max": ["timing_s/agent_loop/tool_calls/max"],
            "last": [
                "fully_async/count/total_generated_samples",
                "fully_async/count/stale_samples_processed",
                "fully_async/count/stale_trajectory_processed",
                "fully_async/count/current_param_version",
                "fully_async/count/dropped_stale_samples",
                "training/global_step",  # TODO change name to: total_step
            ],
        }

    def add_step_metrics(self, metrics: dict[str, Any], sample_count: int, timestamp: float = None):
        """Adding a single-step metrics"""
        if timestamp is None:
            timestamp = time.time()

        self.sample_counts.append(sample_count)
        self.timestamps.append(timestamp)
        self.step_count += 1

        # Store all metrics values
        for key, value in metrics.items():
            if isinstance(value, int | float | np.number):
                self.metric_values[key].append(float(value))
            elif isinstance(value, torch.Tensor):
                self.metric_values[key].append(float(value.item()))

    def _get_aggregation_type(self, metric_name: str) -> str:
        """Determine the aggregation type based on the metric name"""
        for agg_type, metric_list in self.aggregation_rules.items():
            if metric_name in metric_list:
                return agg_type

        metric_lower = metric_name.lower()
        if any(keyword in metric_lower for keyword in ["timing_s/"]):
            return "time_sum"
        if any(keyword in metric_lower for keyword in ["mean", "avg", "average"]):
            return "avg"
        if any(keyword in metric_lower for keyword in ["max", "maximum"]):
            return "max"
        if any(keyword in metric_lower for keyword in ["min", "minimum"]):
            return "min"
        if any(keyword in metric_lower for keyword in ["sum", "total"]):
            return "sum"
        if any(keyword in metric_lower for keyword in ["weighted_avg"]):
            return "weighted_avg"

        return "avg"

    def _aggregate_single_metric(self, metric_name: str, values: list[float]) -> float:
        """Aggregating a single metric"""
        if not values:
            return 0.0

        agg_type = self._get_aggregation_type(metric_name)

        if agg_type == "last":
            return values[-1]

        elif agg_type == "weighted_avg":
            # Weighted average
            if len(values) != len(self.sample_counts):
                # If the lengths do not match, use a simple average
                return sum(values) / len(values)

            total_samples = sum(self.sample_counts)
            if total_samples == 0:
                return sum(values) / len(values)

            weighted_sum = sum(v * c for v, c in zip(values, self.sample_counts, strict=False))
            return weighted_sum / total_samples

        elif agg_type == "sum" or agg_type == "time_sum":
            return sum(values)

        elif agg_type == "avg":
            return sum(values) / len(values)

        elif agg_type == "max":
            return max(values)

        elif agg_type == "min":
            return min(values)

        else:
            # Default average
            return sum(values) / len(values)

    def get_aggregated_metrics(self) -> dict[str, Any]:
        """aggregated metrics"""
        t = time.time()
        if self.step_count == 0:
            return {}

        aggregated = {}

        # Aggregate all metrics
        for metric_name, values in self.metric_values.items():
            aggregated[metric_name] = self._aggregate_single_metric(metric_name, values)

        # Aggregate special metrics
        aggregated = self._special_metrics_aggergate(aggregated)

        print(f"aggregated metrics done. cost {time.time() - t:.4f} seconds.")

        return aggregated

    def _special_metrics_aggergate(self, aggregated: dict[str, Any]) -> dict[str, Any]:
        """calculate special metrics"""

        # global_seqlen/minmax_diff
        if "global_seqlen/minmax_diff" in aggregated.keys():
            aggregated["global_seqlen/minmax_diff"] = aggregated["global_seqlen/max"] - aggregated["global_seqlen/min"]

        # perf/throughput
        REQUIRED_PERF_KEYS = {"perf/throughput", "perf/total_num_tokens", "perf/time_per_step"}
        if REQUIRED_PERF_KEYS.issubset(aggregated):
            aggregated["perf/throughput"] = aggregated["perf/total_num_tokens"] / (
                aggregated["perf/time_per_step"] * self.total_gpus
            )

        # trainer/idle_ratio
        if "timing_s/gen" in aggregated.keys() and "timing_s/step" in aggregated.keys():
            aggregated["fully_async/trainer/idle_ratio"] = aggregated["timing_s/gen"] / aggregated["timing_s/step"]

        return aggregated

    def reset(self):
        """Reset Aggregator"""
        self.metric_values.clear()
        self.sample_counts.clear()
        self.timestamps.clear()
        self.step_count = 0

    def get_current_stats(self) -> dict[str, Any]:
        """Get statistics about the current aggregation state (for debugging)"""
        return {
            "step_count": self.step_count,
            "metric_count": len(self.metric_values),
            "total_samples": sum(self.sample_counts),
            "metric_names": list(self.metric_values.keys()),
        }


def is_generation_cancelled(exc: BaseException) -> bool:
    """Return True if the exception is from abort_all_requests during param sync."""
    if isinstance(exc, asyncio.CancelledError):
        return True
    cause = exc.__cause__
    if cause is not None and is_generation_cancelled(cause):
        return True
    try:
        from ray.exceptions import RayTaskError, TaskCancelledError

        if isinstance(exc, TaskCancelledError):
            return True
        if isinstance(exc, RayTaskError) and exc.cause is not None and is_generation_cancelled(exc.cause):
            return True
    except ImportError:
        pass
    return type(exc).__name__ in ("CancelledError", "TaskCancelledError")


def task_exception_handler(task: asyncio.Task):
    """Handle task exceptions and log them"""
    try:
        task.result()
    except asyncio.CancelledError:
        pass  # Task was cancelled, this is expected
    except Exception as e:
        if is_generation_cancelled(e):
            print(f"Task {task.get_name()} cancelled during param sync (expected)")
            return
        print(f"Task {task.get_name()} failed with exception: {e}")
        raise e


def safe_create_task(coro, name: str, task_set: set = None):
    """Safely create a task with exception handling

    Args:
        coro: The coroutine to run
        name: Name for the task
        task_set: Optional set to add the task to

    Returns:
        The created asyncio.Task
    """
    task = asyncio.create_task(coro, name=name)
    task.add_done_callback(task_exception_handler)
    if task_set is not None:
        task_set.add(task)
    return task
