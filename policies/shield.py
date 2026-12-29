from __future__ import annotations

import copy
import glob
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

SHIELD_DEFAULTS = {"coef": 1.0, "epochs": 2, "batch_size": 8192, "min_labels": 256, "max_shift": 0.02,
                   "probe": 8192, "learning_rate": 1.0e-4, "mask_weight": 1.0, "only_filter_off": False,
                   "off_support": False, "off_support_every": 4, "off_support_weight": 4.0}
AUTONOMY_DEFAULTS = {"enabled": True, "min_off": 0.3, "max_off": 0.9, "ref_collisions": 2.0, "ema": 0.9}


class ShieldPPO(PPO):
    shield_cfg = dict(SHIELD_DEFAULTS)

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "_shield_obs", "_shield_label", "_shield_mask", "_shield_use", "_shield_opt",
                "_shield_teacher", "_synth_obs", "_synth_label", "_synth_rng"]

    def configure_shield(self, cfg: dict | None):
        self.shield_cfg = {**SHIELD_DEFAULTS, **(cfg or {})}
        n, e = self.n_steps, self.env.num_envs
        self._shield_obs = np.zeros((n, e, self.observation_space.shape[0]), dtype=np.float32)
        self._shield_label = np.zeros((n, e, 3), dtype=np.float32)
        self._shield_mask = np.zeros((n, e), dtype=bool)
        self._shield_use = np.ones((n, e), dtype=bool)
        actor = [*self.policy.mlp_extractor.policy_net.parameters(), *self.policy.action_net.parameters()]
        self._shield_opt = torch.optim.Adam(actor, lr=float(self.shield_cfg["learning_rate"]))
        self._shield_teacher = None
        self._synth_obs, self._synth_label = [], []
        self._synth_rng = np.random.default_rng(0)

    def teacher_mean(self, obs: np.ndarray) -> np.ndarray:
        if self._shield_teacher is None:
            self._shield_teacher = copy.deepcopy(self.policy).requires_grad_(False)
        with torch.no_grad():
            return self._shield_teacher.get_distribution(
                torch.as_tensor(obs, device=self.device)).distribution.mean.cpu().numpy()

    def record_labels(self, step: int, obs: np.ndarray, label: np.ndarray, mask: np.ndarray, use: np.ndarray):
        self._shield_obs[step] = obs
        self._shield_label[step] = label
        self._shield_mask[step] = mask
        self._shield_use[step] = use

    def record_synthetic(self, obs: np.ndarray, label: np.ndarray, mask: np.ndarray):
        if mask.any():
            self._synth_obs.append(obs[mask])
            self._synth_label.append(label[mask])

    def train(self) -> None:
        super().train()
        self._distill()

    def _distill(self):
        cfg = self.shield_cfg
        use = self._shield_use.reshape(-1)
        mask = self._shield_mask.reshape(-1)[use]
        self.logger.record("shield/label_fraction", float(mask.mean()) if len(mask) else 0.0)
        self.logger.record("shield/imitated_fraction", float(use.mean()))
        if cfg["coef"] <= 0 or mask.sum() < cfg["min_labels"]:
            return
        all_obs = self._shield_obs.reshape(-1, self._shield_obs.shape[-1])
        o, l, w = all_obs[use], self._shield_label.reshape(-1, 3)[use], np.where(mask, float(cfg["mask_weight"]), 1.0)
        if self._synth_obs:
            so, sl = np.concatenate(self._synth_obs), np.concatenate(self._synth_label)
            self.logger.record("shield/off_support_labels", len(so))
            o, l = np.concatenate([o, so]), np.concatenate([l, sl])
            w = np.concatenate([w, np.full(len(so), float(cfg["off_support_weight"]))])
            self._synth_obs, self._synth_label = [], []
        obs = torch.as_tensor(o, device=self.device, dtype=torch.float32)
        label = torch.as_tensor(l, device=self.device, dtype=torch.float32)
        weight = torch.as_tensor(w, dtype=torch.float32, device=self.device)
        rng = np.random.default_rng(self.num_timesteps)
        probe = torch.as_tensor(all_obs[rng.choice(len(all_obs), min(int(cfg["probe"]), len(all_obs)), replace=False)],
                                device=self.device)
        self.policy.set_training_mode(True)
        with torch.no_grad():
            probe_ref = self.policy.get_distribution(probe).distribution.mean
        losses, before, shift, steps = [], None, 0.0, 0
        for _ in range(int(cfg["epochs"])):
            for idx in torch.randperm(len(obs), device=self.device).split(int(cfg["batch_size"])):
                mean = self.policy.get_distribution(obs[idx]).distribution.mean
                err = (weight[idx] * ((mean - label[idx]) ** 2).sum(-1)).mean()
                before = float(err) if before is None else before
                self._shield_opt.zero_grad()
                (cfg["coef"] * err).backward()
                torch.nn.utils.clip_grad_norm_(self._shield_opt.param_groups[0]["params"], self.max_grad_norm)
                self._shield_opt.step()
                losses.append(float(err))
                steps += 1
                with torch.no_grad():
                    shift = float(((self.policy.get_distribution(probe).distribution.mean - probe_ref) ** 2)
                                  .sum(-1).mean().sqrt())
                if shift > cfg["max_shift"]:
                    break
            if shift > cfg["max_shift"]:
                break
        self.logger.record("shield/imitation_error", before)
        self.logger.record("shield/imitation_error_after", losses[-1])
        self.logger.record("shield/mean_shift", shift)
        self.logger.record("shield/steps", steps)
        self.logger.record("shield/labels", int(mask.sum()))


class ShieldLabelCallback(BaseCallback):

    def _on_step(self) -> bool:
        obs = self.model._last_obs
        core = self.training_env.core
        label, mask = core.shield_label(self.model.teacher_mean(obs))
        use = np.repeat(core.pre_filter_off, core.N) if self.model.shield_cfg["only_filter_off"] else np.ones(mask.size, dtype=bool)
        self.model.record_labels(self.model.rollout_buffer.pos, obs, label.reshape(-1, 3), mask.reshape(-1), use)
        cfg = self.model.shield_cfg
        if cfg["off_support"] and self.model.rollout_buffer.pos % int(cfg["off_support_every"]) == 0:
            s_obs, state = core.near_collision_states(self.model._synth_rng)
            flat = s_obs.reshape(-1, s_obs.shape[-1]).astype(np.float32)
            s_label, s_mask = core.shield_label_at(self.model.teacher_mean(flat), *state)
            self.model.record_synthetic(flat, s_label.reshape(-1, 3).astype(np.float32), s_mask.reshape(-1))
        return True


class AutonomyCallback(BaseCallback):

    def __init__(self, cfg: dict | None):
        super().__init__()
        self.cfg = {**AUTONOMY_DEFAULTS, **(cfg or {})}
        self.ema = float(self.cfg["ref_collisions"])
        self.off, self.on = [], []

    def _on_training_start(self):
        self._apply()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            sw = info.get("swarm")
            if sw is not None:
                (self.off if sw.get("filter_off") else self.on).append(sw)
        return True

    def _on_rollout_end(self):
        c = self.cfg
        if self.off:
            col = float(np.mean([s["collisions"] for s in self.off]))
            self.ema = c["ema"] * self.ema + (1 - c["ema"]) * col
            self.logger.record("autonomy/filter_off_collisions", col)
            self.logger.record("autonomy/filter_off_safe_success", float(np.mean([s["safe_success"] for s in self.off])))
        if self.on:
            self.logger.record("autonomy/filter_on_intervention", float(np.mean([s["filter_intervention"] for s in self.on])))
            self.logger.record("autonomy/filter_on_safe_success", float(np.mean([s["safe_success"] for s in self.on])))
        self.off, self.on = [], []
        self._apply()

    def _apply(self):
        c = self.cfg
        if not c["enabled"]:
            return
        earned = float(np.clip(1.0 - self.ema / c["ref_collisions"], 0.0, 1.0))
        off_prob = c["min_off"] + (c["max_off"] - c["min_off"]) * earned
        self.training_env.core.cfg["collision_filter"]["off_prob"] = off_prob
        self.logger.record("autonomy/off_prob", off_prob)
        self.logger.record("autonomy/filter_off_collisions_ema", self.ema)


def resolve_init(pattern: str, seed: int, root: Path) -> Path:
    hits = sorted(glob.glob(str(root / pattern.format(seed=seed))))
    if not hits:
        raise FileNotFoundError(f"init_from matched nothing: {pattern.format(seed=seed)}")
    return Path(hits[-1])


def load_init_weights(model: PPO, path: Path):
    model.policy.load_state_dict(PPO.load(path, device=model.device).policy.state_dict())
