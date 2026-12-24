"""PPO policy that learns a residual on top of a frozen R2PO linear policy: action = clip(base(obs) + residual(obs))."""
from __future__ import annotations

from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor

from controllers.r2po.policy import LinearSwarmPolicy


class BaseLinear(torch.nn.Module):
    def __init__(self, index, weight, bias):
        super().__init__()
        self.register_buffer("index", torch.tensor(index, dtype=torch.long))
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(obs.index_select(-1, self.index) @ self.weight + self.bias, -1.0, 1.0)


class ResidualExtractor(MlpExtractor):
    def __init__(self, base: BaseLinear, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base = base
        self.latent_dim_pi += 3

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.policy_net(features), self.base(features)], dim=-1)


class ResidualHead(torch.nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.linear = torch.nn.Linear(latent_dim, 3)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.linear(latent[..., :-3]) + latent[..., -3:]


class ResidualPolicy(ActorCriticPolicy):
    def __init__(self, *args, base_index=(), base_weight=(), base_bias=(), **kwargs):
        self._base_args = (list(base_index), base_weight, base_bias)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = ResidualExtractor(BaseLinear(*self._base_args), self.features_dim,
                                               net_arch=self.net_arch, activation_fn=self.activation_fn,
                                               device=self.device)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = ResidualHead(self.mlp_extractor.latent_dim_pi - 3).to(self.device)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def actor_parameters(self):
        return [*self.mlp_extractor.policy_net.parameters(), *self.action_net.parameters(), self.log_std]


def base_policy_kwargs(base: Path) -> dict:
    base = Path(base)
    if base.is_dir():
        base = base / "best_model.json"
    p = LinearSwarmPolicy.load(base)
    return {"base_index": list(p.features), "base_weight": p.weight.tolist(), "base_bias": p.bias.tolist()}


class CriticWarmupCallback(BaseCallback):
    def __init__(self, rollouts: int):
        super().__init__()
        self.rollouts, self.done = int(rollouts), 0

    def _set(self, trainable: bool):
        for p in self.model.policy.actor_parameters():
            p.requires_grad_(trainable)

    def _on_training_start(self):
        self._set(self.rollouts <= 0)

    def _on_rollout_start(self):
        if self.done == self.rollouts:
            self._set(True)
        self.done += 1

    def _on_step(self) -> bool:
        return True
