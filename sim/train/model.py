"""Compact Actor-Critic policy with strictly client-visible Actor (196 floats)
and optional CTDE Omni-Critic (196 + 16 privileged training-only floats).

Supported architectures:
- `mlp`: 2-layer LayerNorm+SiLU MLP (fast, zero recurrence overhead)
- `gru`: LayerNorm+SiLU encoder + GRU temporal memory (tracks 150-250ms RTT queue,
  flower recharge cycles, and AG phase/HP cues purely from client-visible obs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    CRITIC_EXTRA_DIM,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
)


def _ortho_init(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRU):
        for name, param in module.named_parameters():
            if "weight_ih" in name:
                nn.init.orthogonal_(param, gain=gain)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(param)


def masked_logits(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Apply boolean legality mask (`True` = legal) safely without all-masked NaNs."""
    if mask is None:
        return logits
    m = mask.to(dtype=torch.bool, device=logits.device)
    # Fallback: if an entire row is unmasked-dead (manual-reset terminal), allow index 0 to prevent NaN.
    any_valid = m.any(dim=-1, keepdim=True)
    if not torch.all(any_valid):
        safe = m.clone()
        safe[..., 0] = safe[..., 0] | (~any_valid.squeeze(-1))
        m = safe
    return torch.where(m, logits, torch.full_like(logits, -1e9))


def _run_gru_with_resets(
    gru: nn.GRU,
    x: torch.Tensor,
    h: torch.Tensor,
    prev_dones_seq: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused GRU across contiguous reset-free spans (bit-identical to per-step resets, 10-20x faster)."""
    if prev_dones_seq is None:
        return gru(x, h)
    T, B, _ = x.shape
    any_reset = prev_dones_seq.any(dim=1)
    reset_ts = torch.nonzero(any_reset, as_tuple=False).reshape(-1).tolist()
    if not reset_ts:
        return gru(x, h)
    outs = []
    cur = 0
    for rt in reset_ts:
        if rt > cur:
            y, h = gru(x[cur:rt], h)
            outs.append(y)
        reset_mask = (1.0 - prev_dones_seq[rt].to(dtype=x.dtype)).view(1, B, 1)
        h = h * reset_mask
        cur = rt
    if cur < T:
        y, h = gru(x[cur:T], h)
        outs.append(y)
    return torch.cat(outs, dim=0), h


class ActorNet(nn.Module):
    """Client-visible-only Actor (`OBS_DIM = 196` -> factored `move_17`, `verb_18`)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        move_actions: int = MOVE_ACTIONS,
        verb_actions: int = VERB_ACTIONS,
        hidden_dim: int = 256,
        arch: str = "gru",
    ) -> None:
        super().__init__()
        if arch not in ("mlp", "gru"):
            raise ValueError(f"Unsupported arch={arch!r}; expected 'mlp' or 'gru'")
        self.obs_dim = obs_dim
        self.move_actions = move_actions
        self.verb_actions = verb_actions
        self.hidden_dim = hidden_dim
        self.arch = arch

        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False) if arch == "gru" else None
        self.move_head = nn.Linear(hidden_dim, move_actions)
        self.verb_head = nn.Linear(hidden_dim, verb_actions)

        self.enc.apply(lambda m: _ortho_init(m, gain=np.sqrt(2.0)))
        if self.gru is not None:
            _ortho_init(self.gru, gain=1.0)
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.verb_head, gain=0.01)

    def init_hidden(self, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.gru is None:
            return None
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_step(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-step forward `[B, obs_dim]` -> `(move_logits [B, 17], verb_logits [B, 18], next_h)`."""
        x = self.enc(obs)
        next_h = None
        if self.gru is not None:
            if hidden is None:
                hidden = self.init_hidden(obs.shape[0], obs.device)
            out, next_h = self.gru(x.unsqueeze(0), hidden)
            x = out.squeeze(0)
        return self.move_head(x), self.verb_head(x), next_h

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        dones_seq: Optional[torch.Tensor] = None,
        init_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Sequence forward `[T, B, obs_dim]` with exact done-boundary hidden resets."""
        T, B, _ = obs_seq.shape
        x = self.enc(obs_seq.reshape(T * B, -1)).reshape(T, B, self.hidden_dim)
        if self.gru is None:
            return self.move_head(x), self.verb_head(x), None
        h = init_h if init_h is not None else self.init_hidden(B, obs_seq.device)
        out, next_h = _run_gru_with_resets(self.gru, x, h, dones_seq)
        return self.move_head(out), self.verb_head(out), next_h

    @torch.no_grad()
    def unbury_verb_biases(self, min_bias: float = -1.0) -> int:
        """Surgical logit unburying: clamp any deeply buried verb head bias back toward `min_bias`."""
        b = self.verb_head.bias
        mask = b < min_bias
        count = int(mask.sum().item())
        if count > 0:
            b.data = torch.where(mask, torch.full_like(b, min_bias), b.data)
        return count

    @torch.no_grad()
    def unbury_verb_logit_gaps(
        self,
        verb_logits: torch.Tensor,
        verb_masks: torch.Tensor,
        *,
        target_p90_gap: float = -3.2,
        trigger_p90_gap: float = -4.5,
        cap_max_gap: float = -1.5,
        max_boost: float = 4.5,
        min_legal_samples: int = 32,
        verbs: Optional[tuple[int, ...]] = None,
    ) -> dict[int, float]:
        """Raise deeply buried verb biases based on empirical p90 logit gap below the top legal verb,
        while capping the post-boost p99 gap at `cap_max_gap` (< 0) so no verb flips argmax in bulk
        or causes spam-firing during warmup/rollouts (using p99 avoids single-frame outlier paralysis).
        """
        vl = verb_logits.detach().to(dtype=torch.float32, device="cpu").reshape(-1, self.verb_actions)
        vm = verb_masks.detach().to(dtype=torch.bool, device="cpu").reshape(-1, self.verb_actions)
        vl_masked = torch.where(vm, vl, torch.full_like(vl, -1e9))
        top_legal = vl_masked.max(dim=-1).values
        boosts: dict[int, float] = {}
        indices = range(self.verb_actions) if verbs is None else verbs
        for v in indices:
            sel = vm[:, v]
            if int(sel.sum().item()) < min_legal_samples:
                continue
            gaps = vl[sel, v] - top_legal[sel]
            p90 = float(torch.quantile(gaps, 0.90).item())
            p99 = float(torch.quantile(gaps, 0.99).item())
            if p90 < trigger_p90_gap:
                raw_delta = min(float(max_boost), float(target_p90_gap) - p90)
                safe_delta = min(raw_delta, float(cap_max_gap) - p99)
                if safe_delta > 0.0:
                    self.verb_head.bias.data[v] += safe_delta
                    boosts[int(v)] = round(safe_delta, 3)
        return boosts


class OmniCriticNet(nn.Module):
    """Training-only CTDE Value Critic (`obs_196 + critic_extra_16` -> scalar `V(s)`).
    Completely decoupled from `ActorNet` and never used at inference/deployment."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        critic_extra_dim: int = CRITIC_EXTRA_DIM,
        hidden_dim: int = 256,
        arch: str = "gru",
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_extra_dim = critic_extra_dim
        self.hidden_dim = hidden_dim
        self.arch = arch
        in_dim = obs_dim + critic_extra_dim

        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False) if arch == "gru" else None
        self.val_head = nn.Linear(hidden_dim, 1)

        self.enc.apply(lambda m: _ortho_init(m, gain=np.sqrt(2.0)))
        if self.gru is not None:
            _ortho_init(self.gru, gain=1.0)
        _ortho_init(self.val_head, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.gru is None:
            return None
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_step(
        self,
        obs: torch.Tensor,
        critic_extra: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.enc(torch.cat([obs, critic_extra], dim=-1))
        next_h = None
        if self.gru is not None:
            if hidden is None:
                hidden = self.init_hidden(obs.shape[0], obs.device)
            out, next_h = self.gru(x.unsqueeze(0), hidden)
            x = out.squeeze(0)
        return self.val_head(x).squeeze(-1), next_h

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        extra_seq: torch.Tensor,
        prev_dones_seq: Optional[torch.Tensor] = None,
        init_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        T, B, _ = obs_seq.shape
        inp = torch.cat([obs_seq, extra_seq], dim=-1)
        x = self.enc(inp.reshape(T * B, -1)).reshape(T, B, self.hidden_dim)
        if self.gru is None:
            return self.val_head(x).squeeze(-1), None
        h = init_h if init_h is not None else self.init_hidden(B, obs_seq.device)
        out, next_h = _run_gru_with_resets(self.gru, x, h, prev_dones_seq)
        return self.val_head(out).squeeze(-1), next_h


class ActorCritic(nn.Module):
    """Combined Actor + CTDE Omni-Critic wrapper with strictly separated inference path."""

    def __init__(
        self,
        hidden_dim: int = 256,
        arch: str = "gru",
        obs_dim: int = OBS_DIM,
        critic_extra_dim: int = CRITIC_EXTRA_DIM,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.arch = arch
        self.actor = ActorNet(obs_dim=obs_dim, hidden_dim=hidden_dim, arch=arch)
        self.critic = OmniCriticNet(
            obs_dim=obs_dim,
            critic_extra_dim=critic_extra_dim,
            hidden_dim=hidden_dim,
            arch=arch,
        )

    @torch.no_grad()
    def act_probs(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        h_actor: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Strictly client-visible actor probabilities (NEVER reads critic_extra).
        Returns `(move_probs, verb_probs, next_h_actor, raw_verb_logits)`."""
        m_logits, v_logits, next_h = self.actor.forward_step(obs, h_actor)
        m_masked = masked_logits(m_logits, move_mask)
        v_masked = masked_logits(v_logits, verb_mask)
        return F.softmax(m_masked, dim=-1), F.softmax(v_masked, dim=-1), next_h, v_logits

    @torch.no_grad()
    def act_inference(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        h_actor: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Strictly client-visible actor inference (NEVER reads critic_extra).
        Returns `(move_act, verb_act, next_h_actor, raw_verb_logits)`."""
        m_logits, v_logits, next_h = self.actor.forward_step(obs, h_actor)
        m_masked = masked_logits(m_logits, move_mask)
        v_masked = masked_logits(v_logits, verb_mask)
        if deterministic:
            m_act = m_masked.argmax(dim=-1)
            v_act = v_masked.argmax(dim=-1)
        else:
            m_probs = F.softmax(m_masked, dim=-1)
            v_probs = F.softmax(v_masked, dim=-1)
            m_act = torch.multinomial(m_probs, 1).squeeze(-1)
            v_act = torch.multinomial(v_probs, 1).squeeze(-1)
        return m_act, v_act, next_h, v_logits

    @torch.no_grad()
    def rollout_step(
        self,
        obs: torch.Tensor,
        critic_extra: torch.Tensor,
        move_mask: torch.Tensor,
        verb_mask: torch.Tensor,
        h_actor: Optional[torch.Tensor],
        h_critic: Optional[torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Training rollout step: returns `(move_act, verb_act, logp, value, next_ha, next_hc)`."""
        m_logits, v_logits, next_ha = self.actor.forward_step(obs, h_actor)
        val, next_hc = self.critic.forward_step(obs, critic_extra, h_critic)

        m_masked = masked_logits(m_logits, move_mask)
        v_masked = masked_logits(v_logits, verb_mask)

        m_logp_all = F.log_softmax(m_masked, dim=-1)
        v_logp_all = F.log_softmax(v_masked, dim=-1)

        m_act = torch.multinomial(m_logp_all.exp(), 1).squeeze(-1)
        v_act = torch.multinomial(v_logp_all.exp(), 1).squeeze(-1)

        m_lp = m_logp_all.gather(-1, m_act.unsqueeze(-1)).squeeze(-1)
        v_lp = v_logp_all.gather(-1, v_act.unsqueeze(-1)).squeeze(-1)
        return m_act, v_act, m_lp + v_lp, val, next_ha, next_hc

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        extra_seq: torch.Tensor,
        prev_dones_seq: torch.Tensor,
        move_mask_seq: torch.Tensor,
        verb_mask_seq: torch.Tensor,
        move_act_seq: torch.Tensor,
        verb_act_seq: torch.Tensor,
        init_ha: Optional[torch.Tensor],
        init_hc: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate `[T, B, ...]` chunks for PPO update.
        Returns `(logp, ent_move, ent_verb, values, m_logp_all, v_logp_all)`."""
        m_logits, v_logits, _ = self.actor.forward_sequence(obs_seq, prev_dones_seq, init_ha)
        values, _ = self.critic.forward_sequence(obs_seq, extra_seq, prev_dones_seq, init_hc)

        m_masked = masked_logits(m_logits, move_mask_seq)
        v_masked = masked_logits(v_logits, verb_mask_seq)

        m_logp_all = F.log_softmax(m_masked, dim=-1)
        v_logp_all = F.log_softmax(v_masked, dim=-1)

        m_lp = m_logp_all.gather(-1, move_act_seq.long().unsqueeze(-1)).squeeze(-1)
        v_lp = v_logp_all.gather(-1, verb_act_seq.long().unsqueeze(-1)).squeeze(-1)

        # Masked entropy (zero probability for illegal actions contributes 0)
        m_probs = m_logp_all.exp()
        v_probs = v_logp_all.exp()
        ent_move = -(m_probs * torch.where(m_probs > 0, m_logp_all, torch.zeros_like(m_logp_all))).sum(dim=-1)
        ent_verb = -(v_probs * torch.where(v_probs > 0, v_logp_all, torch.zeros_like(v_logp_all))).sum(dim=-1)
        return m_lp + v_lp, ent_move, ent_verb, values, m_logp_all, v_logp_all


def _move_tensors_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_cpu(v) for v in obj)
    return obj


def save_checkpoint(
    path: Path | str,
    model: ActorCritic | ActorNet,
    metadata: Optional[dict[str, Any]] = None,
    training_state: Optional[dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, ActorCritic):
        actor_sd = _move_tensors_to_cpu(model.actor.state_dict())
        critic_sd = _move_tensors_to_cpu(model.critic.state_dict())
        arch = model.arch
        hidden_dim = model.hidden_dim
    else:
        actor_sd = _move_tensors_to_cpu(model.state_dict())
        critic_sd = None
        arch = model.arch
        hidden_dim = model.hidden_dim
    payload: dict[str, Any] = {
        "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
        "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT,
        "obs_dim": OBS_DIM,
        "critic_extra_dim": CRITIC_EXTRA_DIM,
        "move_actions": MOVE_ACTIONS,
        "verb_actions": VERB_ACTIONS,
        "arch": arch,
        "hidden_dim": hidden_dim,
        "actor_state_dict": actor_sd,
        "critic_state_dict": critic_sd,
        "metadata": metadata or {},
    }
    if training_state is not None:
        payload["training_state"] = _move_tensors_to_cpu(training_state)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
    load_critic: bool = True,
    allow_engine_fingerprint_mismatch: bool = False,
) -> tuple[ActorCritic, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("obs_schema_hash") != EXPECTED_OBS_SCHEMA_HASH:
        raise RuntimeError(
            f"Checkpoint {path} obs_schema_hash mismatch: "
            f"{ckpt.get('obs_schema_hash')} != {EXPECTED_OBS_SCHEMA_HASH:016x}"
        )
    if (not allow_engine_fingerprint_mismatch) and ckpt.get("engine_fingerprint") != EXPECTED_ENGINE_FINGERPRINT:
        raise RuntimeError(
            f"Checkpoint {path} engine_fingerprint mismatch: "
            f"{ckpt.get('engine_fingerprint')} != {EXPECTED_ENGINE_FINGERPRINT:016x}"
        )
    model = ActorCritic(
        hidden_dim=int(ckpt["hidden_dim"]),
        arch=str(ckpt["arch"]),
    )
    model.actor.load_state_dict(ckpt["actor_state_dict"])
    if load_critic and ckpt.get("critic_state_dict") is not None:
        model.critic.load_state_dict(ckpt["critic_state_dict"])
    return model.to(device), dict(ckpt.get("metadata") or {})


REQUIRED_RESUME_KEYS = (
    "update",
    "global_steps",
    "num_envs",
    "rollout_len",
    "cur_dmg_scale",
    "anneal_unlocked",
    "dmg_scale_end",
    "adaptive_anneal_win",
    "shadow_kill_bonus",
    "shadow_kill_cap",
    "exact_kit_frac",
    "tentacle_prox_pen",
    "tentacle_prox_radius",
    "torch_ag_pen",
    "light_in_light_pen",
    "overcraft_pen",
    "hp_loss_coef",
    "hp_heal_coef",
    "critic_warmup_updates",
    "allow_critic_only",
    "kl_init_coef",
    "kl_decay_frac",
    "lr",
    "lr_end",
    "ent_move_coef",
    "ent_verb_coef",
    "ent_end_mult",
    "actor_opt",
    "critic_opt",
)


def load_checkpoint_with_training_state(
    path: Path | str,
    device: torch.device | str = "cpu",
    require_full: bool = False,
) -> tuple[ActorCritic, dict[str, Any], Optional[dict[str, Any]]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("obs_schema_hash") != EXPECTED_OBS_SCHEMA_HASH:
        raise RuntimeError(
            f"Checkpoint {path} obs_schema_hash mismatch: "
            f"{ckpt.get('obs_schema_hash')} != {EXPECTED_OBS_SCHEMA_HASH:016x}"
        )
    if ckpt.get("engine_fingerprint") != EXPECTED_ENGINE_FINGERPRINT:
        raise RuntimeError(
            f"Checkpoint {path} engine_fingerprint mismatch: "
            f"{ckpt.get('engine_fingerprint')} != {EXPECTED_ENGINE_FINGERPRINT:016x}"
        )
    has_critic = ckpt.get("critic_state_dict") is not None
    ts = ckpt.get("training_state")
    if require_full:
        if not has_critic or not isinstance(ts, dict):
            raise ValueError(
                f"Checkpoint {path} lacks full critic/training_state required for --resume; "
                f"use --init-ckpt for a weights-only warm start."
            )
        missing = [k for k in REQUIRED_RESUME_KEYS if k not in ts]
        if missing:
            raise ValueError(
                f"Checkpoint {path} training_state is missing required keys {missing} for --resume; "
                f"use --init-ckpt for a weights-only warm start."
            )
    model = ActorCritic(
        hidden_dim=int(ckpt["hidden_dim"]),
        arch=str(ckpt["arch"]),
    )
    model.actor.load_state_dict(ckpt["actor_state_dict"])
    if has_critic:
        model.critic.load_state_dict(ckpt["critic_state_dict"])
    return model.to(device), dict(ckpt.get("metadata") or {}), (dict(ts) if isinstance(ts, dict) else None)
