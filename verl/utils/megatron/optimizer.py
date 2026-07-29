# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

import torch
from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer import get_megatron_optimizer as get_megatron_optimizer_native
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

from verl.utils.logger import print_rank_0

# Verl-only keys (not part of mcore OptimizerConfig). Popped from override_optimizer_config.
_VERL_OPTIM_KEYS = frozenset(
    {
        "optimizer_impl",
        "bf16_stochastic_round",
        "optimizer_class",
    }
)


def _use_torchao_adam(override_config: dict) -> tuple[bool, bool]:
    """Return (enabled, bf16_stochastic_round) from verl override keys."""
    impl = override_config.get("optimizer_impl")
    enabled = impl in ("torchao.optim", "torchao") or override_config.get("optimizer_class") == "_AdamW"
    bf16_sr = bool(override_config.get("bf16_stochastic_round", True))
    return enabled, bf16_sr


def init_megatron_optim_config(
    optim_config: dict, use_distributed_optimizer: bool = True, fp16: bool = False
) -> OptimizerConfig:
    optim_args = {
        "optimizer": optim_config.optimizer,
        "lr": optim_config.lr,
        "min_lr": optim_config.min_lr,
        "clip_grad": optim_config.clip_grad,
        "weight_decay": optim_config.weight_decay,
        "use_distributed_optimizer": use_distributed_optimizer,
    }
    if fp16:
        optim_args.update(
            {
                "bf16": False,
                "fp16": True,
                "params_dtype": torch.float16,
                "initial_loss_scale": 32768,
                "min_loss_scale": 1,
                "use_precision_aware_optimizer": True,
                "store_param_remainders": False,
            }
        )
    else:  # bf16 mode
        optim_args.update(
            {
                "bf16": True,
                "params_dtype": torch.bfloat16,
            }
        )
    override_raw = optim_config.get("override_optimizer_config", {}) or {}
    # Plain mutable copy (OmegaConf DictConfig or dict)
    override_config = {k: v for k, v in override_raw.items()} if override_raw else {}
    use_torchao, bf16_sr = _use_torchao_adam(override_config)

    # Strip verl-only keys before building mcore OptimizerConfig
    for k in _VERL_OPTIM_KEYS:
        override_config.pop(k, None)

    if override_config:
        for k, v in override_config.items():
            if isinstance(v, str) and k.endswith("_dtype"):
                # Hydra/OmegaConf often passes "bfloat16" / "torch.bfloat16"
                name = v.replace("torch.", "")
                v = getattr(torch, name)
            optim_args[k] = v

    # Torchao path still needs precision-aware plumbing (decoupled_grad, no fp32 master).
    if use_torchao:
        optim_args.setdefault("use_precision_aware_optimizer", True)
        optim_args.setdefault("store_param_remainders", False)

    print_rank_0(f"optimizer config after override: {optim_args}")
    if use_torchao:
        print_rank_0(
            f"Using torchao _AdamW for Megatron (bf16_stochastic_round={bf16_sr}), "
            "matching FSDP optimizer numerics"
        )

    config = OptimizerConfig(**optim_args)
    # Stash verl flags on the config object for get_megatron_optimizer
    object.__setattr__(config, "_verl_use_torchao_adam", use_torchao)
    object.__setattr__(config, "_verl_bf16_stochastic_round", bf16_sr)
    return config


def get_megatron_optimizer(
    model,
    config: OptimizerConfig,
):
    use_torchao = getattr(config, "_verl_use_torchao_adam", False)
    if use_torchao:
        from verl.utils.megatron.torchao_adamw_megatron import make_torchao_adamw_class

        adam_cls = make_torchao_adamw_class(
            bf16_stochastic_round=getattr(config, "_verl_bf16_stochastic_round", True)
        )
        # mcore constructs Adam from megatron.core.optimizer.Adam and type-checks
        # against megatron.core.optimizer.distrib_optimizer.Adam — patch both.
        import megatron.core.optimizer as mopt
        import megatron.core.optimizer.distrib_optimizer as dopt

        mopt.Adam = adam_cls
        dopt.Adam = adam_cls

    return get_megatron_optimizer_native(
        config=config,
        model_chunks=model,
    )


def get_megatron_optimizer_param_scheduler(
    optimizer,
    config,
):
    """
    Get the optimizer parameter scheduler for Megatron.
    """
    lr_decay_steps = config.lr_decay_steps
    lr_warmup_steps = config.lr_warmup_steps
    if config.get("lr_decay_steps", None) is None:
        lr_decay_steps = config.total_training_steps
    # Fully-async init can reach here before total_training_steps is known (still -1).
    # Megatron requires lr_decay_steps > 0; use a placeholder so init succeeds.
    # Constant LR schedule is unaffected; non-constant schedules should set lr_decay_steps explicitly.
    if lr_decay_steps is None or lr_decay_steps <= 0:
        print_rank_0(
            f"Warning: lr_decay_steps={lr_decay_steps} invalid at Megatron LR scheduler init; "
            "using placeholder 1 (set actor.optim.lr_decay_steps / total_training_steps before init)"
        )
        lr_decay_steps = 1
    wsd_decay_steps = None
    if config.get("lr_wsd_decay_steps", None) is not None:
        wsd_decay_steps = config.lr_wsd_decay_steps
    if config.get("lr_warmup_steps_ratio", None) is not None and (
        config.get("lr_warmup_steps", None) is None or config.lr_warmup_steps <= 0
    ):
        lr_warmup_steps = int(config.lr_warmup_steps_ratio * lr_decay_steps)
    if lr_warmup_steps is None or lr_warmup_steps < 0:
        lr_warmup_steps = 0
    # Must be strictly less than lr_decay_steps (Megatron assert).
    if lr_warmup_steps >= lr_decay_steps:
        lr_warmup_steps = max(0, lr_decay_steps - 1)

    wd_incr_steps = config.total_training_steps
    if wd_incr_steps is None or wd_incr_steps <= 0:
        wd_incr_steps = lr_decay_steps

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=config.lr_warmup_init,
        max_lr=config.lr,
        min_lr=config.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=config.lr_decay_style,
        start_wd=config.weight_decay,
        end_wd=config.weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=config.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=config.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=(not config.use_checkpoint_opt_param_scheduler),
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=config.lr_wsd_decay_style,
    )

    return opt_param_scheduler


def get_megatron_last_lr(optimizer):
    """
    Get the last learning rate from the optimizer parameter scheduler.
    """
    return optimizer.param_groups[0]["lr"]
