# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Adapter so Megatron DistributedOptimizer can use torchao._AdamW with the same
# bf16 + stochastic-round update as the FSDP path (instead of TE FusedAdam).

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer
from torchao.optim.adam import _AdamW, single_param_adam


def make_torchao_adamw_class(*, bf16_stochastic_round: bool = True):
    """Build an Adam class that mcore can construct like TE FusedAdam."""

    class TorchAOAdamWForMegatron(Optimizer):
        """Drop-in for megatron.core.optimizer.Adam (TE FusedAdam).

        - Ignores TE-only kwargs (exp_avg_dtype, master_weights, ...).
        - Reads grads from ``decoupled_grad`` (precision-aware path) or ``.grad``.
        - Allows float ``lr`` (Megatron LR scheduler overwrites with float).
        - Uses torchao ``single_param_adam`` + optional bf16 stochastic round.
        """

        def __init__(
            self,
            params: Iterable,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 0.01,
            *,
            amsgrad: bool = False,
            # TE FusedAdam kwargs — accepted and ignored
            bias_correction: bool = True,
            adam_w_mode: bool = True,
            capturable: bool = False,
            master_weights: bool = False,
            master_weight_dtype: Any = None,
            exp_avg_dtype: Any = None,
            exp_avg_sq_dtype: Any = None,
            use_decoupled_grad: bool = False,
            store_param_remainders: bool = False,
            set_grad_none: Optional[bool] = None,
            **kwargs,
        ) -> None:
            del (
                bias_correction,
                adam_w_mode,
                capturable,
                master_weights,
                master_weight_dtype,
                exp_avg_dtype,
                exp_avg_sq_dtype,
                use_decoupled_grad,
                store_param_remainders,
                set_grad_none,
                kwargs,
            )
            if not 0.0 <= lr:
                raise ValueError(f"Invalid learning rate: {lr}")
            defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
            super().__init__(params, defaults)
            self.bf16_stochastic_round = bf16_stochastic_round
            self.is_adamw = True
            # Satisfy DistributedOptimizer / TE-shaped attributes if inspected.
            self.master_weights = False
            self.store_param_remainders = False

        def add_param_group(self, param_group: dict) -> None:
            super().add_param_group(param_group)

        def initialize_state(self, p: Tensor) -> None:
            """Called by mcore init_state_fn under precision-aware optimizer."""
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, device=p.device)
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)

        @staticmethod
        def _grad(p: Tensor) -> Optional[Tensor]:
            # Megatron precision-aware path writes .decoupled_grad (bf16 shard view).
            g = getattr(p, "decoupled_grad", None)
            if g is None:
                g = p.grad
            return g

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                lr = group["lr"]
                if not isinstance(lr, Tensor):
                    lr = torch.tensor(lr, dtype=torch.float32, device=group["params"][0].device)

                for p in group["params"]:
                    grad = self._grad(p)
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError("Sparse gradient is not supported")

                    state = self.state[p]
                    if len(state) == 0:
                        self.initialize_state(p)

                    state["step"] += 1

                    # Same math as torchao._AdamW; skip torch.compile for Megatron
                    # param views (compile is optional and can break on shards).
                    single_param_adam(
                        p.detach(),
                        grad,
                        state["step"],
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        state.get("max_exp_avg_sq", None),
                        lr,
                        group["betas"][0],
                        group["betas"][1],
                        group["weight_decay"],
                        group["eps"],
                        self.is_adamw,
                        self.bf16_stochastic_round and p.dtype is torch.bfloat16,
                    )

            return loss

    # Keep a stable name for isinstance / logs
    TorchAOAdamWForMegatron.__name__ = "TorchAOAdamWForMegatron"
    TorchAOAdamWForMegatron.__qualname__ = "TorchAOAdamWForMegatron"
    # Optional: expose underlying class for debugging
    TorchAOAdamWForMegatron._torchao_adamw = _AdamW
    return TorchAOAdamWForMegatron
