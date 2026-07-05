# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Metrics related to the PPO trainer.
"""

import logging
from collections import defaultdict
from functools import partial
from typing import Any, Callable

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.import_utils import deprecated

logger = logging.getLogger(__name__)


@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: dict[str, list[Any]]) -> dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def _compute_response_info(batch: DataProto) -> dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.

    This is an internal helper function that extracts masks and lengths for prompts and responses.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.

    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    if "prompt_length" in batch.batch and "response_length" in batch.batch:
        return dict(
            prompt_length=batch.batch["prompt_length"],
            response_length=batch.batch["response_length"],
        )

    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_rollout_length_tail_metrics(lengths: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Proxy long-tail token waste from response length spread in one rollout batch."""
    if isinstance(lengths, torch.Tensor):
        lengths = lengths.detach().float().cpu().numpy()
    else:
        lengths = np.asarray(lengths, dtype=np.float64)

    batch_size = int(lengths.size)
    nan_metrics = {
        "rollout/response_len_mean": float("nan"),
        "rollout/response_len_max": float("nan"),
        "rollout/response_len_p95": float("nan"),
        "rollout/length_capacity_tokens": float("nan"),
        "rollout/length_generated_ratio": float("nan"),
        "rollout/length_not_generated_ratio": float("nan"),
        "rollout/length_tail_waste_ratio": float("nan"),
        "rollout/length_tail_waste_tokens": float("nan"),
        "rollout/length_p95_over_mean": float("nan"),
        "rollout/length_max_over_mean": float("nan"),
    }
    if batch_size == 0:
        return nan_metrics

    sum_len = float(np.sum(lengths))
    mean_len = sum_len / batch_size
    max_len = float(np.max(lengths))
    p95 = float(np.percentile(lengths, 95))
    capacity_len = max_len * batch_size
    generated_ratio = sum_len / max(capacity_len, 1.0)
    not_generated_ratio = 1.0 - generated_ratio
    mean_denom = max(mean_len, 1e-8)

    return {
        "rollout/response_len_mean": mean_len,
        "rollout/response_len_max": max_len,
        "rollout/response_len_p95": p95,
        # Barrier model: N trajectories could each reach max_len → capacity = N * max_len.
        # generated_ratio = sum(lengths) / capacity; not_generated_ratio = 1 - that.
        "rollout/length_capacity_tokens": capacity_len,
        "rollout/length_generated_ratio": generated_ratio,
        "rollout/length_not_generated_ratio": not_generated_ratio,
        "rollout/length_tail_waste_ratio": not_generated_ratio,
        "rollout/length_tail_waste_tokens": capacity_len - sum_len,
        "rollout/length_p95_over_mean": p95 / mean_denom,
        "rollout/length_max_over_mean": max_len / mean_denom,
    }


def compute_rollout_length_tail_metrics_grouped(
    lengths: torch.Tensor | np.ndarray,
    group_ids: Any,
) -> dict[str, float]:
    """Waste ratio aggregated per prompt group (e.g. rollout.n trajectories per task)."""
    if isinstance(lengths, torch.Tensor):
        lengths = lengths.detach().float().cpu().numpy()
    else:
        lengths = np.asarray(lengths, dtype=np.float64)
    if group_ids is None or lengths.size == 0:
        return {
            "rollout/length_tail_waste_ratio_per_prompt": float("nan"),
            "rollout/length_tail_waste_tokens_per_prompt": float("nan"),
        }

    groups: dict[str, list[float]] = defaultdict(list)
    for length, gid in zip(lengths, np.asarray(group_ids, dtype=object).reshape(-1), strict=False):
        if float(length) > 0:
            groups[str(gid)].append(float(length))

    if not groups:
        return {
            "rollout/length_tail_waste_ratio_per_prompt": float("nan"),
            "rollout/length_tail_waste_tokens_per_prompt": float("nan"),
        }

    waste_tokens = 0.0
    capacity_tokens = 0.0
    for vals in groups.values():
        arr = np.asarray(vals, dtype=np.float64)
        max_len = float(np.max(arr))
        capacity_tokens += max_len * arr.size
        waste_tokens += max_len * arr.size - float(np.sum(arr))

    ratio = waste_tokens / max(capacity_tokens, 1.0)
    return {
        "rollout/length_tail_waste_ratio_per_prompt": ratio,
        "rollout/length_tail_waste_tokens_per_prompt": waste_tokens,
    }


def compute_prompt_response_length_correlation(
    prompt_lengths: torch.Tensor | np.ndarray,
    response_lengths: torch.Tensor | np.ndarray,
    uids: Any | None = None,
    *,
    metric_prefix: str = "rollout",
) -> dict[str, float]:
    """Pearson correlation between prompt length and response length.

    When ``uids`` are provided (e.g. GRPO groups with rollout.n>1), aggregates
    responses per prompt group and correlates prompt length with the per-group
    mean response length. Also reports within-group response length spread.
    """
    if isinstance(prompt_lengths, torch.Tensor):
        prompt_lengths = prompt_lengths.detach().float().cpu().numpy()
    else:
        prompt_lengths = np.asarray(prompt_lengths, dtype=np.float64)
    if isinstance(response_lengths, torch.Tensor):
        response_lengths = response_lengths.detach().float().cpu().numpy()
    else:
        response_lengths = np.asarray(response_lengths, dtype=np.float64)

    nan_metrics = {
        f"{metric_prefix}/prompt_len_mean": float("nan"),
        f"{metric_prefix}/prompt_len_max": float("nan"),
        f"{metric_prefix}/prompt_len_min": float("nan"),
        f"{metric_prefix}/prompt_response_len_pearson": float("nan"),
        f"{metric_prefix}/group_response_len/mean": float("nan"),
        f"{metric_prefix}/group_response_len/max": float("nan"),
        f"{metric_prefix}/group_response_len/min": float("nan"),
        f"{metric_prefix}/group_response_len/spread_mean": float("nan"),
        f"{metric_prefix}/group_response_len/spread_max": float("nan"),
        f"{metric_prefix}/group_count": float("nan"),
    }
    if prompt_lengths.size == 0 or response_lengths.size == 0 or prompt_lengths.size != response_lengths.size:
        return nan_metrics

    valid = response_lengths > 0
    prompt_lengths = prompt_lengths[valid]
    response_lengths = response_lengths[valid]
    if uids is not None:
        uids = np.asarray(uids, dtype=object)[valid]
    if prompt_lengths.size < 2:
        return nan_metrics

    if uids is None:
        prompt_std = float(np.std(prompt_lengths))
        response_std = float(np.std(response_lengths))
        if prompt_std < 1e-8 or response_std < 1e-8:
            pearson = float("nan")
        else:
            pearson = float(np.corrcoef(prompt_lengths, response_lengths)[0, 1])
        return {
            f"{metric_prefix}/prompt_len_mean": float(np.mean(prompt_lengths)),
            f"{metric_prefix}/prompt_len_max": float(np.max(prompt_lengths)),
            f"{metric_prefix}/prompt_len_min": float(np.min(prompt_lengths)),
            f"{metric_prefix}/prompt_response_len_pearson": pearson,
            f"{metric_prefix}/group_response_len/mean": float(np.mean(response_lengths)),
            f"{metric_prefix}/group_response_len/max": float(np.max(response_lengths)),
            f"{metric_prefix}/group_response_len/min": float(np.min(response_lengths)),
            f"{metric_prefix}/group_response_len/spread_mean": 0.0,
            f"{metric_prefix}/group_response_len/spread_max": 0.0,
            f"{metric_prefix}/group_count": float(prompt_lengths.size),
        }

    groups: dict[Any, list[float]] = defaultdict(list)
    group_prompt: dict[Any, float] = {}
    for prompt_len, response_len, uid in zip(prompt_lengths, response_lengths, uids, strict=False):
        groups[uid].append(float(response_len))
        group_prompt[uid] = float(prompt_len)

    group_prompt_lens: list[float] = []
    group_resp_means: list[float] = []
    group_resp_maxs: list[float] = []
    group_resp_mins: list[float] = []
    group_resp_spreads: list[float] = []
    for uid, resps in groups.items():
        resp_arr = np.asarray(resps, dtype=np.float64)
        group_prompt_lens.append(group_prompt[uid])
        group_resp_means.append(float(np.mean(resp_arr)))
        group_resp_maxs.append(float(np.max(resp_arr)))
        group_resp_mins.append(float(np.min(resp_arr)))
        group_resp_spreads.append(float(np.max(resp_arr) - np.min(resp_arr)))

    group_prompt_arr = np.asarray(group_prompt_lens, dtype=np.float64)
    group_resp_mean_arr = np.asarray(group_resp_means, dtype=np.float64)
    if group_prompt_arr.size < 2:
        pearson = float("nan")
    elif np.std(group_prompt_arr) < 1e-8 or np.std(group_resp_mean_arr) < 1e-8:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(group_prompt_arr, group_resp_mean_arr)[0, 1])

    return {
        f"{metric_prefix}/prompt_len_mean": float(np.mean(group_prompt_arr)),
        f"{metric_prefix}/prompt_len_max": float(np.max(group_prompt_arr)),
        f"{metric_prefix}/prompt_len_min": float(np.min(group_prompt_arr)),
        f"{metric_prefix}/prompt_response_len_pearson": pearson,
        f"{metric_prefix}/group_response_len/mean": float(np.mean(group_resp_means)),
        f"{metric_prefix}/group_response_len/max": float(np.mean(group_resp_maxs)),
        f"{metric_prefix}/group_response_len/min": float(np.mean(group_resp_mins)),
        f"{metric_prefix}/group_response_len/spread_mean": float(np.mean(group_resp_spreads)),
        f"{metric_prefix}/group_response_len/spread_max": float(np.max(group_resp_spreads)),
        f"{metric_prefix}/group_count": float(len(groups)),
    }


def build_prompt_response_length_scatter_figure(
    prompt_lengths: torch.Tensor | np.ndarray,
    response_lengths: torch.Tensor | np.ndarray,
    uids: Any | None = None,
    *,
    title: str = "Validation: prompt vs response length",
) -> Any | None:
    """Scatter plot of prompt length vs per-group response length (mean with min/max bars)."""
    if isinstance(prompt_lengths, torch.Tensor):
        prompt_lengths = prompt_lengths.detach().float().cpu().numpy()
    else:
        prompt_lengths = np.asarray(prompt_lengths, dtype=np.float64)
    if isinstance(response_lengths, torch.Tensor):
        response_lengths = response_lengths.detach().float().cpu().numpy()
    else:
        response_lengths = np.asarray(response_lengths, dtype=np.float64)

    valid = response_lengths > 0
    prompt_lengths = prompt_lengths[valid]
    response_lengths = response_lengths[valid]
    if uids is not None:
        uids = np.asarray(uids, dtype=object)[valid]
    if prompt_lengths.size == 0:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    if uids is None:
        group_prompt = prompt_lengths
        group_means = response_lengths
        group_mins = response_lengths
        group_maxs = response_lengths
    else:
        groups: dict[Any, list[float]] = defaultdict(list)
        group_prompt_map: dict[Any, float] = {}
        for prompt_len, response_len, uid in zip(prompt_lengths, response_lengths, uids, strict=False):
            groups[uid].append(float(response_len))
            group_prompt_map[uid] = float(prompt_len)
        group_prompt = np.asarray([group_prompt_map[uid] for uid in groups], dtype=np.float64)
        group_means = np.asarray([np.mean(vals) for vals in groups.values()], dtype=np.float64)
        group_mins = np.asarray([np.min(vals) for vals in groups.values()], dtype=np.float64)
        group_maxs = np.asarray([np.max(vals) for vals in groups.values()], dtype=np.float64)

    corr_metrics = compute_prompt_response_length_correlation(
        prompt_lengths, response_lengths, uids=uids, metric_prefix="tmp"
    )
    pearson = corr_metrics.get("tmp/prompt_response_len_pearson", float("nan"))

    fig, ax = plt.subplots(figsize=(7, 5))
    if uids is not None and prompt_lengths.size > group_prompt.size:
        ax.scatter(
            prompt_lengths,
            response_lengths,
            s=8,
            alpha=0.15,
            color="gray",
            label="trajectories",
        )
    yerr = np.vstack([group_means - group_mins, group_maxs - group_means])
    ax.errorbar(
        group_prompt,
        group_means,
        yerr=yerr,
        fmt="o",
        markersize=5,
        capsize=2,
        color="tab:blue",
        ecolor="tab:blue",
        alpha=0.85,
        label="per-prompt mean ± min/max",
    )
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Response length (tokens)")
    ax.set_title(f"{title}\npearson={pearson:.3f}, groups={len(group_prompt)}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def compute_rollout_time_barrier_metrics(times: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Proxy wall-clock long-tail waste from per-request rollout finish times."""
    if isinstance(times, torch.Tensor):
        times = times.detach().float().cpu().numpy()
    else:
        times = np.asarray(times, dtype=np.float64)

    batch_size = int(times.size)
    nan_metrics = {
        "rollout/time_barrier_waste_ratio": float("nan"),
        "rollout/time_barrier_waste_sec": float("nan"),
        "rollout/time_finish_mean": float("nan"),
        "rollout/time_finish_max": float("nan"),
    }
    if batch_size == 0:
        return nan_metrics

    sum_time = float(np.sum(times))
    mean_time = sum_time / batch_size
    max_time = float(np.max(times))
    denom = max(max_time, 1e-8)

    return {
        "rollout/time_barrier_waste_ratio": 1.0 - mean_time / denom,
        "rollout/time_barrier_waste_sec": max_time * batch_size - sum_time,
        "rollout/time_finish_mean": mean_time,
        "rollout/time_finish_max": max_time,
    }


def _compute_response_length_long_tail_metrics(
    response_length: torch.Tensor,
    non_aborted_mask: torch.Tensor,
    uids: Any | None = None,
) -> dict[str, float]:
    """Long-tail rollout stats from per-sample response token counts."""
    lengths = response_length[non_aborted_mask].float()
    if lengths.numel() == 0:
        return {
            "response_length/p95": float("nan"),
            "response_length/std": float("nan"),
            "response_length/max_over_mean": float("nan"),
            "response_length/cv": float("nan"),
            "response_length/slow_fraction": float("nan"),
            "response_length/per_prompt_max_mean": float("nan"),
            "response_length/per_prompt_spread_mean": float("nan"),
        }

    mean_len = torch.mean(lengths)
    std_len = torch.std(lengths, unbiased=False)
    p90 = torch.quantile(lengths, 0.9)
    max_len = torch.max(lengths)
    slow_fraction = torch.mean((lengths > p90).float())

    metrics = {
        "response_length/p95": torch.quantile(lengths, 0.95).detach().item(),
        "response_length/std": std_len.detach().item(),
        "response_length/max_over_mean": (max_len / mean_len.clamp(min=1.0)).detach().item(),
        "response_length/cv": (std_len / mean_len.clamp(min=1.0)).detach().item(),
        "response_length/slow_fraction": slow_fraction.detach().item(),
        "response_length/per_prompt_max_mean": float("nan"),
        "response_length/per_prompt_spread_mean": float("nan"),
    }

    if uids is not None:
        groups: dict[Any, list[float]] = defaultdict(list)
        for idx, uid in enumerate(uids):
            if non_aborted_mask[idx]:
                groups[uid].append(response_length[idx].item())
        if groups:
            per_prompt_max = [max(v) for v in groups.values()]
            per_prompt_spread = [max(v) - min(v) for v in groups.values() if len(v) > 1]
            metrics["response_length/per_prompt_max_mean"] = float(np.mean(per_prompt_max))
            if per_prompt_spread:
                metrics["response_length/per_prompt_spread_mean"] = float(np.mean(per_prompt_spread))

    return metrics


def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio, p95, std, cv, slow_fraction: Response length stats
            - response_length/per_prompt_max_mean: mean of max response length per prompt (GRPO groups)
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
            - num_turns/mean, max, min: Statistics about the number of multi-turn conversations
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_prompt_length = batch.batch["prompts"].shape[-1]
    max_response_length = batch.batch["responses"].shape[-1]

    response_mask = batch.batch["response_mask"].bool()

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    aborted_mask = (response_length == 0).bool()
    non_aborted_mask = ~aborted_mask

    non_aborted_sequence_score = sequence_score[non_aborted_mask]
    non_aborted_sequence_reward = sequence_reward[non_aborted_mask]

    if non_aborted_sequence_score.numel() > 0:
        score_mean = torch.mean(non_aborted_sequence_score).detach().item()
        score_max = torch.max(non_aborted_sequence_score).detach().item()
        score_min = torch.min(non_aborted_sequence_score).detach().item()
    else:
        logger.warning("All samples are aborted, returning default score metrics")
        score_mean = score_max = score_min = float("nan")

    if non_aborted_sequence_reward.numel() > 0:
        reward_mean = torch.mean(non_aborted_sequence_reward).detach().item()
        reward_max = torch.max(non_aborted_sequence_reward).detach().item()
        reward_min = torch.min(non_aborted_sequence_reward).detach().item()
    else:
        logger.warning("All samples are aborted, returning default reward metrics")
        reward_mean = reward_max = reward_min = float("nan")

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if valid_adv.numel() > 0:
        adv_mean = torch.mean(valid_adv).detach().item()
        adv_max = torch.max(valid_adv).detach().item()
        adv_min = torch.min(valid_adv).detach().item()
    else:
        logger.warning("Response mask is all False, returning default advantage metrics")
        adv_mean = adv_max = adv_min = float("nan")

    if valid_returns.numel() > 0:
        returns_mean = torch.mean(valid_returns).detach().item()
        returns_max = torch.max(valid_returns).detach().item()
        returns_min = torch.min(valid_returns).detach().item()
    else:
        logger.warning("Response mask is all False, returning default return metrics")
        returns_mean = returns_max = returns_min = float("nan")

    # Aborted samples and non-aborted response length statistics
    # response_length_non_aborted/*: statistics computed on non-aborted samples only
    aborted_ratio = torch.mean(aborted_mask.float()).detach().item()

    non_aborted_response_length = response_length[non_aborted_mask]
    if non_aborted_response_length.numel() > 0:
        non_aborted_response_length_mean = torch.mean(non_aborted_response_length).detach().item()
        non_aborted_response_length_max = torch.max(non_aborted_response_length).detach().item()
        non_aborted_response_length_min = torch.min(non_aborted_response_length).detach().item()
        non_aborted_response_length_clip_ratio = (
            torch.mean(torch.eq(non_aborted_response_length, max_response_length).float()).detach().item()
        )
    else:
        logger.warning("All samples are aborted, returning default response length metrics")
        non_aborted_response_length_mean = float("nan")
        non_aborted_response_length_max = float("nan")
        non_aborted_response_length_min = float("nan")
        non_aborted_response_length_clip_ratio = float("nan")

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        if valid_returns.numel() > 0 and valid_values.numel() > 0:
            return_diff_var = torch.var(valid_returns - valid_values)
            return_var = torch.var(valid_returns)
            critic_value_metrics = {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
        else:
            logger.warning("Response mask is all False, returning default value metrics")
            critic_value_metrics = {
                "critic/values/mean": float("nan"),
                "critic/values/max": float("nan"),
                "critic/values/min": float("nan"),
                # vf explained var
                "critic/vf_explained_var": float("nan"),
            }
    else:
        critic_value_metrics = {}

    metrics = {
        # score
        "critic/score/mean": score_mean,
        "critic/score/max": score_max,
        "critic/score/min": score_min,
        # reward
        "critic/rewards/mean": reward_mean,
        "critic/rewards/max": reward_max,
        "critic/rewards/min": reward_min,
        # adv
        "critic/advantages/mean": adv_mean,
        "critic/advantages/max": adv_max,
        "critic/advantages/min": adv_min,
        # returns
        "critic/returns/mean": returns_mean,
        "critic/returns/max": returns_max,
        "critic/returns/min": returns_min,
        **critic_value_metrics,
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
        .detach()
        .item(),
        # response length (non-aborted only)
        # These statistics exclude aborted samples to avoid skew from zeros
        "response_length_non_aborted/mean": non_aborted_response_length_mean,
        "response_length_non_aborted/max": non_aborted_response_length_max,
        "response_length_non_aborted/min": non_aborted_response_length_min,
        "response_length_non_aborted/clip_ratio": non_aborted_response_length_clip_ratio,
        # aborted ratio
        # Fraction of samples whose response length is zero
        "response/aborted_ratio": aborted_ratio,
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }

    uids = batch.non_tensor_batch.get("uid")
    metrics.update(
        compute_prompt_response_length_correlation(
            prompt_length, response_length, uids=uids, metric_prefix="prompt_response_len"
        )
    )
    metrics.update(
        compute_prompt_response_length_correlation(
            prompt_length, response_length, uids=uids, metric_prefix="rollout"
        )
    )
    metrics.update(
        _compute_response_length_long_tail_metrics(
            response_length=response_length,
            non_aborted_mask=non_aborted_mask,
            uids=uids,
        )
    )
    if non_aborted_mask.any():
        valid_lengths = response_length[non_aborted_mask]
        metrics.update(compute_rollout_length_tail_metrics(valid_lengths))
        group_ids = batch.non_tensor_batch.get("task_id")
        if group_ids is None:
            group_ids = uids
        group_mask = non_aborted_mask.detach().cpu().numpy()
        metrics.update(
            compute_rollout_length_tail_metrics_grouped(
                valid_lengths,
                np.asarray(group_ids, dtype=object).reshape(-1)[group_mask],
            )
        )

    expected_lens = batch.non_tensor_batch.get("expected_response_len")
    if expected_lens is not None:
        from verl.utils.length_bucket.metrics import compute_length_bucket_batch_metrics

        length_bucket_metrics = compute_length_bucket_batch_metrics(
            batch.non_tensor_batch.get("task_id"),
            expected_lens,
            response_length.detach().cpu().numpy(),
        )
        metrics.update(length_bucket_metrics)
        if "length_bucket/actual_vs_expected_pearson" in length_bucket_metrics:
            metrics["rollout/actual_vs_expected_pearson"] = length_bucket_metrics[
                "length_bucket/actual_vs_expected_pearson"
            ]
            metrics["rollout/actual_vs_expected_mae"] = length_bucket_metrics["length_bucket/actual_vs_expected_mae"]

    prompt_lens = batch.non_tensor_batch.get("prompt_token_len")
    if prompt_lens is not None:
        pl = np.asarray(prompt_lens, dtype=np.float64).reshape(-1)
        if pl.size > 0:
            metrics["length_bucket/prompt_len_batch_mean"] = float(np.mean(pl))
            metrics["length_bucket/prompt_len_batch_std"] = float(np.std(pl)) if pl.size > 1 else 0.0
            metrics["length_bucket/prompt_len_batch_min"] = float(np.min(pl))
            metrics["length_bucket/prompt_len_batch_max"] = float(np.max(pl))
            metrics["length_bucket/prompt_len_batch_spread"] = float(np.max(pl) - np.min(pl))
            mean_pl = float(np.mean(pl))
            metrics["length_bucket/prompt_len_batch_cv"] = (
                float(np.std(pl) / mean_pl) if mean_pl > 1e-8 else 0.0
            )
    elif "task_id" in batch.non_tensor_batch:
        from verl.utils.length_bucket.metrics import compute_length_bucket_batch_metrics

        metrics.update(
            compute_length_bucket_batch_metrics(
                batch.non_tensor_batch["task_id"],
                None,
                response_length.detach().cpu().numpy(),
            )
        )

    # multi-turn conversation
    if "__num_turns__" in batch.non_tensor_batch:
        num_turns = batch.non_tensor_batch["__num_turns__"]
        metrics["num_turns/min"] = num_turns.min()
        metrics["num_turns/max"] = num_turns.max()
        metrics["num_turns/mean"] = num_turns.mean()

    if "tool_call_counts" in batch.non_tensor_batch:
        tool_call_counts = batch.non_tensor_batch["tool_call_counts"]
        metrics["tool_call_counts/min"] = tool_call_counts.min()
        metrics["tool_call_counts/max"] = tool_call_counts.max()
        metrics["tool_call_counts/mean"] = tool_call_counts.mean()

    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: dict[str, float]) -> dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.

    This function calculates both raw timing metrics (in seconds) and per-token timing metrics
    (in milliseconds) for various processing stages like generation, reference computation,
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: dict[str, float], n_gpus: int) -> dict[str, Any]:
    """
    Computes throughput metrics for PPO training.

    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).

    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU

    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def compute_variance_proxy_metrics(batch: DataProto, gradient_norm: float = None) -> dict[str, float]:
    """
    Compute variance proxy metrics using the simplified expected squared norm approach.

    This metric provides a computationally efficient way to monitor gradient variance
    during training. It works for any advantage estimator as long as sum_pi_squared
    is available from the actor.

    Theory:
    - Full variance: Var(g̃) = E[||g̃||²] - ||g_true||²
    - Simplified proxy (when ||g_true||² ≈ 0): Var(g̃) ≈ E[||g̃||²]
    - Using W-score approximation: E[||g̃||²] ≈ E[A² × W(τ)]

    Where W(τ) = Σ_t[1 - 2π_t(y_t) + Σπ²] is the score-norm proxy.
    """
    metrics = {}

    # Check if we have the necessary data (sum_pi_squared is required for W-score)
    if "sum_pi_squared" not in batch.batch or "old_log_probs" not in batch.batch or "advantages" not in batch.batch:
        return metrics

    # Compute W(τ) = Σ_t[1 - 2π_t(y_t) + Σπ²]
    pi_t = torch.exp(batch.batch["old_log_probs"])
    w_per_timestep = 1 - 2 * pi_t + batch.batch["sum_pi_squared"]

    # Get response mask to only consider valid tokens
    response_mask = batch.batch["response_mask"]

    # Use pre-computed rollout IS weights from batch (for variance proxy consistency with training loss)
    # IS weights are computed centrally in ray_trainer.py to avoid duplication
    rollout_is_weights = None
    if "rollout_is_weights" in batch.batch:
        # Extract pre-computed IS weights from batch (already computed in trainer)
        rollout_is_weights = batch.batch["rollout_is_weights"]

        # Scale W by (rollout IS weight)² for optimal baseline under biased estimation
        w_per_timestep = w_per_timestep * (rollout_is_weights**2).detach()

        # Note: IS weight statistics and mismatch metrics are logged in ray_trainer.py

    # Get scalar advantages (mean over timesteps)
    advantages = batch.batch["advantages"]
    # Compute mean advantage per trajectory using masked_mean
    advantages_scalar = verl_F.masked_mean(advantages, response_mask, axis=-1)

    # Compute W values (sum over timesteps)
    w_values = verl_F.masked_sum(w_per_timestep, response_mask, axis=-1)

    # ====== COMPUTE VARIANCE PROXIES ======
    # Variance proxy should match the actual gradient computation:
    # - If IS weights were computed/applied: use them in variance proxy calculation
    # - Otherwise: compute on-policy variance proxy

    # ====== PROXY 1: Signal Strength ||ḡ||² ======
    # The squared norm of the mean gradient (provided from training loop)
    proxy1_signal_strength = gradient_norm**2 if gradient_norm is not None else None

    # ====== PROXY 2: Total Power E[||ĝ_τ||²] ======
    # Measures the average of squared gradient norms (Signal + Noise)
    if rollout_is_weights is not None:
        # Off-policy with IS correction applied: use clamped weights consistently with actual gradient computation
        rollout_is_weights_scalar = verl_F.masked_mean(rollout_is_weights, response_mask, axis=-1)
        # Recover original W (before IS correction was applied in line 657)
        # Clamp to avoid division by zero when IS weights are zero
        w_original = verl_F.masked_sum(
            w_per_timestep / torch.clamp((rollout_is_weights**2).detach(), min=1e-10), response_mask, axis=-1
        )
        # Clamp W to avoid negative values (which would cause NaN in sqrt)
        w_original = torch.clamp(w_original, min=0.0)
        # Proxy 2 for off-policy: E[ρ̄² × A² × W]
        proxy2_total_power = ((rollout_is_weights_scalar**2) * (advantages_scalar**2) * w_original).mean()

    else:
        # On-policy Proxy 2: E[A² × W]
        # Clamp W to avoid negative values (which would cause NaN in sqrt)
        w_values_clamped = torch.clamp(w_values, min=0.0)
        proxy2_total_power = (advantages_scalar**2 * w_values_clamped).mean()

    # ====== PROXY 3: Pure Noise - Variance of Mean Vector ======
    # Requires ||ḡ||² from actual batch gradient
    # Formula: (1/(N-1)) × (Proxy2 - Proxy1)
    proxy3_pure_noise = None
    if proxy1_signal_strength is not None:
        batch_size = advantages_scalar.shape[0]
        if batch_size > 1:
            proxy3_pure_noise = (1.0 / (batch_size - 1)) * (proxy2_total_power - proxy1_signal_strength)
            # Ensure non-negative (can be negative due to numerical errors)
            proxy3_pure_noise = max(
                0.0, proxy3_pure_noise.item() if torch.is_tensor(proxy3_pure_noise) else proxy3_pure_noise
            )

    # Decompose into components for analysis
    expected_a_squared = (advantages_scalar**2).mean()
    expected_w = w_values.mean()

    metrics.update(
        {
            # Proxy 1: Signal Strength ||ḡ||²
            "variance_proxy/proxy1_signal_strength": (
                proxy1_signal_strength if proxy1_signal_strength is not None else 0.0
            ),
            # Proxy 2: Total Power E[||ĝ_τ||²]
            "variance_proxy/proxy2_total_power": proxy2_total_power.detach().item(),
            # Proxy 3: Pure Noise - Variance of Mean Vector
            "variance_proxy/proxy3_pure_noise": proxy3_pure_noise if proxy3_pure_noise is not None else 0.0,
            # Component metrics for debugging
            "variance_proxy/expected_a_squared": expected_a_squared.detach().item(),
            "variance_proxy/expected_w": expected_w.detach().item(),
        }
    )

    return metrics


def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)
    data_np = np.array(data, dtype=object)
    n_data = len(data_np)

    # generate bootstrap indices, shape: (n_bootstrap, subset_size)
    bootstrap_idxs = np.random.choice(n_data, size=(n_bootstrap, subset_size), replace=True)

    # pre-allocate result array, shape: (n_fns, n_bootstrap)
    n_fns = len(reduce_fns)
    metric_results = np.empty((n_fns, n_bootstrap), dtype=np.float64)

    # compute metric results for each bootstrap sample
    for fn_idx, reduce_fn in enumerate(reduce_fns):
        # bootstrap sample and compute metric
        for boot_idx in range(n_bootstrap):
            sample = data_np[bootstrap_idxs[boot_idx]]
            metric_results[fn_idx, boot_idx] = reduce_fn(sample)

    # compute mean and std for each metric function
    result = [
        (float(np.mean(metric_results[fn_idx])), float(np.std(metric_results[fn_idx]))) for fn_idx in range(n_fns)
    ]
    return result


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(
    data_sources: list[str], sample_uids: list[str], infos_dict: dict[str, list[Any]], seed: int = 42
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.

    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.

    Args:
        data_sources: List of data source identifiers for each sample.
        sample_uids: List of sample uids corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }

        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)

    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_uids = ["uid1", "uid1", "uid2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_uids, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2uid2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        uid = sample_uids[sample_idx]
        var2vals = data_src2uid2var2vals[data_source][uid]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    np_mean = np.mean
    np_std = np.std
    reduce_fns_best_worst = [np.max, np.min]
    n_bootstrap = 1000

    # 2. cache ns list
    def gen_ns(n_resps: int) -> list[int]:
        if n_resps <= 1:
            return []
        ns = []
        n = 2
        while n < n_resps:
            ns.append(n)
            n *= 2
        ns.append(n_resps)
        return ns

    ns_cache = {}

    # 3. cache metric results
    data_src2uid2var2metric = {}

    # 4. flatten loop
    for data_source, uid2var2vals in data_src2uid2var2vals.items():
        # create uid dict
        uid_dict = data_src2uid2var2metric.setdefault(data_source, {})

        for uid, var2vals in uid2var2vals.items():
            pred_vals = var2vals.get("pred")
            has_pred = pred_vals is not None
            var_dict = uid_dict.setdefault(uid, {})

            for var_name, var_vals in var2vals.items():
                # skip empty or string values
                if not var_vals or isinstance(var_vals[0], str):
                    continue

                # compute mean and std
                n_resps = len(var_vals)
                metric = {f"mean@{n_resps}": float(np_mean(var_vals))}

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = float(np_std(var_vals))

                    # cache ns list
                    if n_resps not in ns_cache:
                        ns_cache[n_resps] = gen_ns(n_resps)
                    ns = ns_cache[n_resps]

                    # compute best/worst metrics
                    for n in ns:
                        # compute best/worst metrics
                        (bon_mean, bon_std), (won_mean, won_std) = bootstrap_metric(
                            data=var_vals,
                            subset_size=n,
                            reduce_fns=reduce_fns_best_worst,
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                        metric[f"best@{n}/mean"] = bon_mean
                        metric[f"best@{n}/std"] = bon_std
                        metric[f"worst@{n}/mean"] = won_mean
                        metric[f"worst@{n}/std"] = won_std

                        # compute maj metrics
                        if has_pred:
                            # create vote_data
                            vote_data = [
                                {"val": val, "pred": pred} for val, pred in zip(var_vals, pred_vals, strict=True)
                            ]
                            # compute maj metrics
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                n_bootstrap=n_bootstrap,
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"] = maj_n_mean
                            metric[f"maj@{n}/std"] = maj_n_std

                var_dict[var_name] = metric

    # Aggregate metrics across uids
    data_src2var2metric2uid_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, uid2var2metric in data_src2uid2var2metric.items():
        for uid, var2metric in uid2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2uid_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2uid_vals in data_src2var2metric2uid_vals.items():
        for var_name, metric2uid_vals in var2metric2uid_vals.items():
            for metric_name, uid_vals in metric2uid_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(uid_vals)
    return data_src2var2metric2val
