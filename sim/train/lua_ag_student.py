"""Pure-Lua 5.1.4 `int8 RK` Ancient Guardian Student (`AGLuaStudent`), DAgger+KL Distillation,
and Fast GPU-Native QAT Outcome PPO (`15 Hz` / `105±35 ms` Proper Kit).

Architecture (`OBS_DIM = 196`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 18`):
- Actor (`AGLuaActor`): 2-layer `QLinear + LayerNorm + hard_silu` MLP (`196 -> enc_dim -> enc_dim`)
  + `HardGRUCellQ` (`enc_dim -> hidden_dim`, dense `gru_rank=0` or low-rank `gru_rank>0`)
  + `QLinear` factored heads (`move_17`, `verb_18`).
- Zero `math.exp` calls at inference; per-row symmetric `int8` STE fake-quantization (`fake_int8=True`)
  matching compiled DST Lua 5.1.4 `int8 RK` bytecode (`sim/train/ag_lua_runtime.lua`) to `~1e-7`.
- Training-only FP32 CTDE `OmniCriticNet` (`196 + 16` privileged floats, `hidden_dim=256`, omitted from Lua export).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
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
    OUTCOME_NAMES,
    TRAIN_SEED_BASE,
    VERB_ACTIONS,
)
from .env import ArenaVecEnv, SimConfigSpec
from .eval import export_policy_replay, run_behavior_runner
from .model import (
    ActorCritic,
    OmniCriticNet,
    _move_tensors_to_cpu,
    load_checkpoint,
    masked_logits,
)

OBS_SCHEMA_VERSION = "ag_v2"
AG_DAGGER_SEED_BASE = 7_000_000


# ---------------------------------------------------------------------------
# Lua-Exact Activations & Per-Row Symmetric `int8` STE Fake-Quantization
# ---------------------------------------------------------------------------


def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return (0.2 * x + 0.5).clamp(0.0, 1.0)


def hard_tanh(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-1.0, 1.0)


def hard_silu(x: torch.Tensor) -> torch.Tensor:
    return x * hard_sigmoid(x)


def quantize_rowwise_int8_tensors(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-row `int8` quantization: `q in [-127, 127]`, `scale > 0`."""
    w2d = w.detach().float().reshape(w.shape[0], -1)
    max_abs = w2d.abs().amax(dim=1)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.round(w2d / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(w.shape), scale


def fake_quant_rowwise_int8(w: torch.Tensor) -> torch.Tensor:
    """STE per-row symmetric `int8` fake quantization matching compiled Lua `int8 RK` bytecode."""
    q, scale = quantize_rowwise_int8_tensors(w)
    w_q = q.to(dtype=w.dtype) * scale.to(dtype=w.dtype).view(-1, *([1] * (w.ndim - 1)))
    return w + (w_q - w).detach()


class QLinear(nn.Linear):
    """Linear layer with optional per-row symmetric `int8` STE QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.fake_int8: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if self.fake_int8 else self.weight
        return F.linear(x, w, self.bias)


class HardGRUCellQ(nn.Module):
    """Dense (`gru_rank=0`) or Low-Rank (`gru_rank>0`) Hard-Gate GRU (`hard_sigmoid`, `hard_tanh`)."""

    def __init__(self, input_dim: int, hidden_dim: int, gru_rank: int = 0) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_rank = int(gru_rank)
        if self.gru_rank == 0:
            self.ih: Optional[QLinear] = QLinear(self.input_dim, 3 * self.hidden_dim, bias=True)
            self.hh: Optional[QLinear] = QLinear(self.hidden_dim, 3 * self.hidden_dim, bias=True)
            self.ih_v = self.ih_u = self.hh_v = self.hh_u = None
        else:
            self.ih = self.hh = None
            self.ih_v = QLinear(self.input_dim, self.gru_rank, bias=False)
            self.ih_u = QLinear(self.gru_rank, 3 * self.hidden_dim, bias=True)
            self.hh_v = QLinear(self.hidden_dim, self.gru_rank, bias=False)
            self.hh_u = QLinear(self.gru_rank, 3 * self.hidden_dim, bias=True)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.gru_rank == 0:
            assert self.ih is not None and self.hh is not None
            gi = self.ih(x)
            gh = self.hh(h)
        else:
            assert self.ih_v is not None and self.ih_u is not None
            assert self.hh_v is not None and self.hh_u is not None
            gi = self.ih_u(self.ih_v(x))
            gh = self.hh_u(self.hh_v(h))
        H = self.hidden_dim
        r = hard_sigmoid(gi[..., :H] + gh[..., :H])
        z = hard_sigmoid(gi[..., H : 2 * H] + gh[..., H : 2 * H])
        n = hard_tanh(gi[..., 2 * H :] + r * gh[..., 2 * H :])
        return (1.0 - z) * n + z * h

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        h: torch.Tensor,
        prev_dones_seq: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast math-equivalent sequence pass: pre-quantizes weights ONCE and fuses input GEMM."""
        T = x_seq.shape[0]
        H = self.hidden_dim
        if self.gru_rank == 0:
            assert self.ih is not None and self.hh is not None
            w_ih = fake_quant_rowwise_int8(self.ih.weight) if self.ih.fake_int8 else self.ih.weight
            w_hh = fake_quant_rowwise_int8(self.hh.weight) if self.hh.fake_int8 else self.hh.weight
            gi_all = F.linear(x_seq, w_ih, self.ih.bias)
            b_hh = self.hh.bias
            h_outs: list[torch.Tensor] = []
            for t in range(T):
                if prev_dones_seq is not None:
                    h = h * (1.0 - prev_dones_seq[t].to(dtype=h.dtype)).unsqueeze(-1)
                gi = gi_all[t]
                gh = F.linear(h, w_hh, b_hh)
                r = hard_sigmoid(gi[..., :H] + gh[..., :H])
                z = hard_sigmoid(gi[..., H : 2 * H] + gh[..., H : 2 * H])
                n = hard_tanh(gi[..., 2 * H :] + r * gh[..., 2 * H :])
                h = (1.0 - z) * n + z * h
                h_outs.append(h)
            return torch.stack(h_outs, dim=0), h

        assert self.ih_v is not None and self.ih_u is not None
        assert self.hh_v is not None and self.hh_u is not None
        w_ih_v = fake_quant_rowwise_int8(self.ih_v.weight) if self.ih_v.fake_int8 else self.ih_v.weight
        w_ih_u = fake_quant_rowwise_int8(self.ih_u.weight) if self.ih_u.fake_int8 else self.ih_u.weight
        w_hh_v = fake_quant_rowwise_int8(self.hh_v.weight) if self.hh_v.fake_int8 else self.hh_v.weight
        w_hh_u = fake_quant_rowwise_int8(self.hh_u.weight) if self.hh_u.fake_int8 else self.hh_u.weight
        gi_all = F.linear(F.linear(x_seq, w_ih_v, None), w_ih_u, self.ih_u.bias)
        b_hh_u = self.hh_u.bias
        h_outs_lr: list[torch.Tensor] = []
        for t in range(T):
            if prev_dones_seq is not None:
                h = h * (1.0 - prev_dones_seq[t].to(dtype=h.dtype)).unsqueeze(-1)
            gi = gi_all[t]
            gh = F.linear(F.linear(h, w_hh_v, None), w_hh_u, b_hh_u)
            r = hard_sigmoid(gi[..., :H] + gh[..., :H])
            z = hard_sigmoid(gi[..., H : 2 * H] + gh[..., H : 2 * H])
            n = hard_tanh(gi[..., 2 * H :] + r * gh[..., 2 * H :])
            h = (1.0 - z) * n + z * h
            h_outs_lr.append(h)
        return torch.stack(h_outs_lr, dim=0), h


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# AGLuaActor & AGLuaStudent (`ActorCritic`-compatible interface)
# ---------------------------------------------------------------------------


class AGLuaActor(nn.Module):
    """Strictly client-visible 196-float pure-Lua `int8 RK` AG Actor (`MLP + HardGRU`)."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        enc_dim: int = 128,
        hidden_dim: int = 128,
        gru_rank: int = 0,
        move_actions: int = MOVE_ACTIONS,
        verb_actions: int = VERB_ACTIONS,
    ) -> None:
        super().__init__()
        if obs_dim != OBS_DIM:
            raise ValueError(f"AGLuaActor requires obs_dim={OBS_DIM}, got {obs_dim}")
        if enc_dim <= 0 or hidden_dim <= 0 or gru_rank < 0:
            raise ValueError(f"Invalid dims enc_dim={enc_dim}, hidden_dim={hidden_dim}, gru_rank={gru_rank}")
        self.obs_dim = int(obs_dim)
        self.enc_dim = int(enc_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_rank = int(gru_rank)
        self.move_actions = int(move_actions)
        self.verb_actions = int(verb_actions)
        self.arch = "ag_lua_gru"

        self.enc1 = QLinear(self.obs_dim, self.enc_dim)
        self.ln1 = nn.LayerNorm(self.enc_dim, eps=1e-5)
        self.enc2 = QLinear(self.enc_dim, self.enc_dim)
        self.ln2 = nn.LayerNorm(self.enc_dim, eps=1e-5)
        self.gru_cell = HardGRUCellQ(self.enc_dim, self.hidden_dim, gru_rank=self.gru_rank)
        self.move_head = QLinear(self.hidden_dim, self.move_actions)
        self.verb_head = QLinear(self.hidden_dim, self.verb_actions)

        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.verb_head, gain=0.01)

    def set_fake_int8(self, enabled: bool) -> None:
        for mod in self.modules():
            if isinstance(mod, QLinear):
                mod.fake_int8 = bool(enabled)

    def is_fake_int8(self) -> bool:
        return bool(self.move_head.fake_int8)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def _encode_flat(self, obs_flat: torch.Tensor) -> torch.Tensor:
        x = hard_silu(self.ln1(self.enc1(obs_flat)))
        return hard_silu(self.ln2(self.enc2(x)))

    def forward_step(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._encode_flat(obs)
        if hidden is None:
            h_prev = torch.zeros((obs.shape[0], self.hidden_dim), dtype=torch.float32, device=obs.device)
        else:
            h_prev = hidden.squeeze(0).float()
        h_new = self.gru_cell(feat.float(), h_prev)
        return self.move_head(h_new).float(), self.verb_head(h_new).float(), h_new.unsqueeze(0)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        dones_seq: Optional[torch.Tensor] = None,
        init_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, B, _ = obs_seq.shape
        feat = self._encode_flat(obs_seq.reshape(T * B, self.obs_dim)).view(T, B, self.enc_dim).float()
        h0 = (
            init_h.squeeze(0).float()
            if init_h is not None
            else torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=obs_seq.device)
        )
        h_seq, h_end = self.gru_cell.forward_sequence(feat, h0, dones_seq)
        return self.move_head(h_seq).float(), self.verb_head(h_seq).float(), h_end.unsqueeze(0)

    @torch.no_grad()
    def unbury_verb_biases(self, min_bias: float = -1.5) -> int:
        b = self.verb_head.bias
        mask = b < min_bias
        count = int(mask.sum().item())
        if count > 0:
            b.data = torch.where(mask, torch.full_like(b, min_bias), b.data)
        return count


class AGLuaStudent(nn.Module):
    """Combined Pure-Lua `int8 RK` AG Actor + FP32 CTDE Omni-Critic (drop-in for `eval.py` & PPO)."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        enc_dim: int = 128,
        hidden_dim: int = 128,
        gru_rank: int = 0,
        critic_hidden_dim: int = 256,
        critic_extra_dim: int = CRITIC_EXTRA_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.enc_dim = int(enc_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_rank = int(gru_rank)
        self.critic_hidden_dim = int(critic_hidden_dim)
        self.arch = "ag_lua_gru"

        self.actor = AGLuaActor(
            obs_dim=self.obs_dim,
            enc_dim=self.enc_dim,
            hidden_dim=self.hidden_dim,
            gru_rank=self.gru_rank,
        )
        self.critic = OmniCriticNet(
            obs_dim=self.obs_dim,
            critic_extra_dim=critic_extra_dim,
            hidden_dim=self.critic_hidden_dim,
            arch="gru",
        )

    def set_fake_int8(self, enabled: bool) -> None:
        self.actor.set_fake_int8(enabled)

    def is_fake_int8(self) -> bool:
        return self.actor.is_fake_int8()

    def actor_param_count(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "enc_dim": self.enc_dim,
            "hidden_dim": self.hidden_dim,
            "gru_rank": self.gru_rank,
            "critic_hidden_dim": self.critic_hidden_dim,
        }

    @torch.no_grad()
    def act_probs(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        h_actor: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_logits, v_logits, next_h = self.actor.forward_step(obs, h_actor)
        m_masked = masked_logits(m_logits, move_mask)
        v_masked = masked_logits(v_logits, verb_mask)
        if deterministic:
            m_act = m_masked.argmax(dim=-1)
            v_act = v_masked.argmax(dim=-1)
        else:
            m_act = torch.multinomial(F.softmax(m_masked, dim=-1), 1).squeeze(-1)
            v_act = torch.multinomial(F.softmax(v_masked, dim=-1), 1).squeeze(-1)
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
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        m_logits, v_logits, next_ha = self.actor.forward_step(obs, h_actor)
        val, next_hc = self.critic.forward_step(obs, critic_extra, h_critic)
        m_lp_all = F.log_softmax(masked_logits(m_logits, move_mask), dim=-1)
        v_lp_all = F.log_softmax(masked_logits(v_logits, verb_mask), dim=-1)
        m_act = torch.multinomial(m_lp_all.exp(), 1).squeeze(-1)
        v_act = torch.multinomial(v_lp_all.exp(), 1).squeeze(-1)
        m_lp = m_lp_all.gather(-1, m_act.unsqueeze(-1)).squeeze(-1)
        v_lp = v_lp_all.gather(-1, v_act.unsqueeze(-1)).squeeze(-1)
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
        m_logits, v_logits, _ = self.actor.forward_sequence(obs_seq, prev_dones_seq, init_ha)
        values, _ = self.critic.forward_sequence(obs_seq, extra_seq, prev_dones_seq, init_hc)

        m_lp_all = F.log_softmax(masked_logits(m_logits, move_mask_seq), dim=-1)
        v_lp_all = F.log_softmax(masked_logits(v_logits, verb_mask_seq), dim=-1)

        m_lp = m_lp_all.gather(-1, move_act_seq.long().unsqueeze(-1)).squeeze(-1)
        v_lp = v_lp_all.gather(-1, verb_act_seq.long().unsqueeze(-1)).squeeze(-1)

        m_p = m_lp_all.exp()
        v_p = v_lp_all.exp()
        ent_m = -(m_p * torch.where(m_p > 0, m_lp_all, torch.zeros_like(m_lp_all))).sum(dim=-1)
        ent_v = -(v_p * torch.where(v_p > 0, v_lp_all, torch.zeros_like(v_lp_all))).sum(dim=-1)
        return m_lp + v_lp, ent_m, ent_v, values, m_lp_all, v_lp_all


# ---------------------------------------------------------------------------
# Schema-Locked Checkpoint I/O
# ---------------------------------------------------------------------------


def save_ag_lua_student_checkpoint(
    path: Path | str,
    student: AGLuaStudent,
    metadata: Optional[dict[str, Any]] = None,
    training_state: Optional[dict[str, Any]] = None,
    *,
    obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "kind": "ag_lua_student",
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "obs_schema_hash": int(obs_schema_hash),
        "engine_fingerprint": int(engine_fingerprint),
        "obs_dim": OBS_DIM,
        "critic_extra_dim": CRITIC_EXTRA_DIM,
        "move_actions": MOVE_ACTIONS,
        "verb_actions": VERB_ACTIONS,
        "fake_int8": student.is_fake_int8(),
        "student_config": student.config_dict(),
        "actor_state_dict": _move_tensors_to_cpu(student.actor.state_dict()),
        "critic_state_dict": _move_tensors_to_cpu(student.critic.state_dict()),
        "metadata": dict(metadata or {}),
    }
    if training_state is not None:
        payload["training_state"] = _move_tensors_to_cpu(training_state)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_ag_lua_student_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
    *,
    load_critic: bool = True,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    allow_engine_fingerprint_mismatch: bool = False,
) -> tuple[AGLuaStudent, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("kind") != "ag_lua_student":
        raise RuntimeError(f"Checkpoint {path} is not an ag_lua_student checkpoint (kind={ckpt.get('kind')!r})")
    if ckpt.get("obs_schema_hash") != int(expected_obs_schema_hash):
        raise RuntimeError(
            f"Checkpoint {path} obs_schema_hash mismatch: "
            f"{ckpt.get('obs_schema_hash')} != 0x{int(expected_obs_schema_hash):016x}"
        )
    if (not allow_engine_fingerprint_mismatch) and ckpt.get("engine_fingerprint") != int(expected_engine_fingerprint):
        raise RuntimeError(
            f"Checkpoint {path} engine_fingerprint mismatch: "
            f"{ckpt.get('engine_fingerprint')} != 0x{int(expected_engine_fingerprint):016x}"
        )
    student = AGLuaStudent(**dict(ckpt["student_config"]))
    student.actor.load_state_dict(ckpt["actor_state_dict"])
    if load_critic and ckpt.get("critic_state_dict") is not None:
        student.critic.load_state_dict(ckpt["critic_state_dict"])
    student.set_fake_int8(bool(ckpt.get("fake_int8", False)))
    meta = dict(ckpt.get("metadata") or {})
    meta["obs_schema_hash"] = int(ckpt["obs_schema_hash"])
    meta["engine_fingerprint"] = int(ckpt["engine_fingerprint"])
    if isinstance(ckpt.get("training_state"), dict):
        meta["_training_state"] = ckpt["training_state"]
    return student.to(device), meta


# ---------------------------------------------------------------------------
# Online DAgger + Forward-KL (`fp32 -> fake_int8`) Distillation
# ---------------------------------------------------------------------------


@dataclass
class AGDistillConfig:
    enc_dim: int = 128
    hidden_dim: int = 192
    gru_rank: int = 48
    ticks_per_step: int = 2
    spawn_idle_wakeup: bool = True
    start_hambat_freshness: float = 1.0
    start_bluecaps: int = 10
    rtt_mean_ms: float = 105.0
    rtt_jitter_ms: float = 35.0
    rtt_min_ms: float = 50.0
    rtt_max_ms: float = 165.0
    eval_rtt_ms: float = 100.0
    eval_rtt_jitter_ms: float = 25.0
    diverse_loadouts: bool = False
    loadout_preset: int = 0
    exact_kit_frac: float = 0.50
    num_envs: int = 256
    num_threads: int = 8
    rollout_len: int = 128
    rounds: int = 120
    qat_start_round: int = 80
    train_epochs: int = 3
    num_minibatches: int = 8
    lr: float = 1.2e-3
    lr_end: float = 1.5e-4
    teacher_beta_frac: float = 0.30
    verb_kl_weight: float = 1.5
    non_none_verb_weight: float = 2.0
    unbury_bias: float = -1.5
    eval_every: int = 20
    eval_seeds: int = 25
    seed: int = 42


def _make_ag_env_pools(
    num_envs: int,
    num_threads: int,
    *,
    exact_kit_frac: float,
    ticks_per_step: int,
    spawn_idle_wakeup: bool,
    start_hambat_freshness: float,
    start_bluecaps: int,
    rtt_mean_ms: float,
    rtt_jitter_ms: float,
    rtt_min_ms: float,
    rtt_max_ms: float,
    diverse_loadouts: bool = False,
    loadout_preset: int = 0,
    with_critic_extra: bool = True,
    lib_path: Optional[Path] = None,
) -> tuple[list[tuple[int, int, ArenaVecEnv]], list[ArenaVecEnv]]:
    n_exact = int(round(num_envs * exact_kit_frac))
    n_rand = num_envs - n_exact
    specs: list[tuple[int, SimConfigSpec]] = []
    if n_rand > 0:
        specs.append(
            (
                n_rand,
                SimConfigSpec(
                    randomize=True,
                    spawn_spiders=True,
                    require_chest_open=True,
                    auto_reset=True,
                    ticks_per_step=ticks_per_step,
                    spawn_idle_wakeup=spawn_idle_wakeup,
                    pillar_jitter=1.5,
                    rtt_mean_ms=rtt_mean_ms,
                    rtt_jitter_ms=rtt_jitter_ms,
                    rtt_min_ms=rtt_min_ms,
                    rtt_max_ms=rtt_max_ms,
                    start_hambat_freshness=start_hambat_freshness,
                    start_bluecaps=start_bluecaps,
                    diverse_loadouts=diverse_loadouts,
                    loadout_preset=loadout_preset,
                ),
            )
        )
    if n_exact > 0:
        n_on = (n_exact + 1) // 2
        n_off = n_exact - n_on
        for cnt, sp in ((n_on, True), (n_off, False)):
            if cnt > 0:
                specs.append(
                    (
                        cnt,
                        SimConfigSpec(
                            randomize=False,
                            spawn_spiders=sp,
                            require_chest_open=True,
                            auto_reset=True,
                            ticks_per_step=ticks_per_step,
                            spawn_idle_wakeup=spawn_idle_wakeup,
                            rtt_mean_ms=rtt_mean_ms,
                            rtt_jitter_ms=rtt_jitter_ms,
                            rtt_min_ms=rtt_min_ms,
                            rtt_max_ms=rtt_max_ms,
                            start_hambat_freshness=start_hambat_freshness,
                            start_bluecaps=start_bluecaps,
                            diverse_loadouts=diverse_loadouts,
                            loadout_preset=loadout_preset,
                        ),
                    )
                )
    pools: list[tuple[int, int, ArenaVecEnv]] = []
    raw_envs: list[ArenaVecEnv] = []
    off = 0
    for cnt, cfg in specs:
        t_alloc = max(1, int(round(num_threads * cnt / max(1, num_envs))))
        env = ArenaVecEnv(
            num_envs=cnt,
            num_threads=min(t_alloc, cnt),
            config=cfg,
            with_critic_extra=with_critic_extra,
            lib_path=lib_path,
        )
        pools.append((off, off + cnt, env))
        raw_envs.append(env)
        off += cnt
    return pools, raw_envs


def _load_any_teacher(
    teacher_ckpt: Path | str,
    device: torch.device,
    allow_prior_rev: bool = True,
) -> ActorCritic | AGLuaStudent:
    ck = torch.load(Path(teacher_ckpt), map_location="cpu", weights_only=True)
    if ck.get("kind") == "ag_lua_student":
        m, _ = load_ag_lua_student_checkpoint(
            teacher_ckpt,
            device=device,
            load_critic=False,
            allow_engine_fingerprint_mismatch=allow_prior_rev,
        )
    else:
        m, _ = load_checkpoint(
            teacher_ckpt,
            device=device,
            load_critic=False,
            allow_engine_fingerprint_mismatch=allow_prior_rev,
        )
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def distill_ag_lua_student(
    teacher_ckpt: Path | str,
    cfg: AGDistillConfig,
    out_dir: Path | str,
    *,
    init_student_ckpt: Optional[Path | str] = None,
    device_str: str = "cuda",
    lib_path: Optional[Path] = None,
) -> Path:
    """On-policy DAgger + Forward-KL distillation (`fp32 -> fake_int8`) into `AGLuaStudent`."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_path / "distill_best.pt"
    latest_ckpt = out_path / "distill.pt"

    teacher = _load_any_teacher(teacher_ckpt, device=device, allow_prior_rev=True)
    if init_student_ckpt is not None:
        student, _ = load_ag_lua_student_checkpoint(
            init_student_ckpt, device=device, load_critic=True, allow_engine_fingerprint_mismatch=True
        )
    else:
        student = AGLuaStudent(
            enc_dim=cfg.enc_dim,
            hidden_dim=cfg.hidden_dim,
            gru_rank=cfg.gru_rank,
        ).to(device)
    student.set_fake_int8(cfg.qat_start_round <= 1)

    optimizer = torch.optim.AdamW(student.actor.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.rounds), eta_min=cfg.lr_end
    )

    N = cfg.num_envs
    T = cfg.rollout_len
    n_splits = min(N, max(1, cfg.num_minibatches))

    b_obs = torch.zeros((T, N, OBS_DIM), dtype=torch.float32, device=device)
    b_mm = torch.zeros((T, N, MOVE_ACTIONS), dtype=torch.uint8, device=device)
    b_vm = torch.zeros((T, N, VERB_ACTIONS), dtype=torch.uint8, device=device)
    b_pd = torch.zeros((T, N), dtype=torch.float32, device=device)
    b_tmp = torch.zeros((T, N, MOVE_ACTIONS), dtype=torch.float32, device=device)
    b_tvp = torch.zeros((T, N, VERB_ACTIONS), dtype=torch.float32, device=device)

    pools, raw_envs = _make_ag_env_pools(
        N,
        cfg.num_threads,
        exact_kit_frac=cfg.exact_kit_frac,
        ticks_per_step=cfg.ticks_per_step,
        spawn_idle_wakeup=cfg.spawn_idle_wakeup,
        start_hambat_freshness=cfg.start_hambat_freshness,
        start_bluecaps=cfg.start_bluecaps,
        rtt_mean_ms=cfg.rtt_mean_ms,
        rtt_jitter_ms=cfg.rtt_jitter_ms,
        rtt_min_ms=cfg.rtt_min_ms,
        rtt_max_ms=cfg.rtt_max_ms,
        diverse_loadouts=cfg.diverse_loadouts,
        loadout_preset=cfg.loadout_preset,
        with_critic_extra=False,
        lib_path=lib_path,
    )
    best_score = (-1.0, -1.0, -1.0)
    t0 = time.perf_counter()
    print(
        f"[AG-Distill] enc={student.enc_dim} h={student.hidden_dim} r={student.gru_rank} "
        f"({student.actor_param_count():,d} params) | rounds={cfg.rounds} (qat>={cfg.qat_start_round}) | "
        f"N={N} T={T} tps={cfg.ticks_per_step} rtt={cfg.rtt_mean_ms:.0f}±{cfg.rtt_jitter_ms:.0f}ms | dev={device}",
        flush=True,
    )

    try:
        seeds = np.arange(AG_DAGGER_SEED_BASE + cfg.seed * 10_000, AG_DAGGER_SEED_BASE + cfg.seed * 10_000 + N, dtype=np.uint64)
        obs_l, mm_l, vm_l = [], [], []
        for s, e, env in pools:
            o, _, mm, vm = env.reset(seeds[s:e])
            obs_l.append(o)
            mm_l.append(mm)
            vm_l.append(vm)
        obs_np = np.concatenate(obs_l, axis=0)
        mm_np = np.concatenate(mm_l, axis=0)
        vm_np = np.concatenate(vm_l, axis=0)

        h_stu = student.actor.init_hidden(N, device)
        h_tea = teacher.actor.init_hidden(N, device)
        prev_done = torch.zeros((N,), dtype=torch.float32, device=device)

        for rd in range(1, cfg.rounds + 1):
            if rd == cfg.qat_start_round and not student.is_fake_int8():
                student.set_fake_int8(True)
                print(f"[AG-Distill] rd {rd}: ENABLED fake_int8=True QAT!", flush=True)

            beta = max(0.0, 1.0 - (rd - 1) / max(1.0, cfg.rounds * cfg.teacher_beta_frac))
            init_h_stu = h_stu.detach().clone()
            student.eval()
            with torch.no_grad():
                for t in range(T):
                    obs_t = torch.from_numpy(obs_np).to(device)
                    mm_t = torch.from_numpy(mm_np).to(device)
                    vm_t = torch.from_numpy(vm_np).to(device)
                    rm = (1.0 - prev_done).view(1, N, 1)
                    h_stu = h_stu * rm
                    if h_tea is not None:
                        h_tea = h_tea * rm

                    b_obs[t] = obs_t
                    b_mm[t] = mm_t
                    b_vm[t] = vm_t
                    b_pd[t] = prev_done

                    t_mp, t_vp, h_tea, _ = teacher.act_probs(obs_t, mm_t, vm_t, h_tea)
                    s_mp, s_vp, h_stu, _ = student.act_probs(obs_t, mm_t, vm_t, h_stu)
                    b_tmp[t] = t_mp
                    b_tvp[t] = t_vp

                    use_t = (torch.rand((N,), device=device) < beta).unsqueeze(-1)
                    act_mp = torch.where(use_t, t_mp, s_mp)
                    act_vp = torch.where(use_t, t_vp, s_vp)
                    ma_t = torch.multinomial(act_mp, 1).squeeze(-1)
                    va_t = torch.multinomial(act_vp, 1).squeeze(-1)
                    acts_cpu = torch.stack((ma_t, va_t), dim=0).to(dtype=torch.uint8).cpu().numpy()
                    ma_np, va_np = acts_cpu[0], acts_cpu[1]

                    obs_l, mm_l, vm_l, d_l = [], [], [], []
                    for s, e, env in pools:
                        o, _, _, d, _, mm, vm, _ = env.step(ma_np[s:e], va_np[s:e], collect_stats=False)
                        obs_l.append(o)
                        mm_l.append(mm)
                        vm_l.append(vm)
                        d_l.append(d)
                    obs_np = np.concatenate(obs_l, axis=0)
                    mm_np = np.concatenate(mm_l, axis=0)
                    vm_np = np.concatenate(vm_l, axis=0)
                    prev_done = torch.from_numpy(np.concatenate(d_l, axis=0).astype(np.float32)).to(device)

            student.train()
            loss_sum = mv_acc_sum = vb_acc_sum = 0.0
            nb = 0
            for _ in range(cfg.train_epochs):
                perm = torch.randperm(N, device=device)
                for idx in torch.tensor_split(perm, n_splits):
                    mb_h = init_h_stu[:, idx].contiguous()
                    ml, vl, _ = student.actor.forward_sequence(b_obs[:, idx], b_pd[:, idx], mb_h)
                    m_lp = F.log_softmax(masked_logits(ml, b_mm[:, idx]), dim=-1)
                    v_lp = F.log_softmax(masked_logits(vl, b_vm[:, idx]), dim=-1)
                    t_mp_mb = b_tmp[:, idx]
                    t_vp_mb = b_tvp[:, idx]

                    m_kl = (t_mp_mb * (t_mp_mb.clamp_min(1e-8).log() - m_lp)).sum(dim=-1).mean()
                    v_kl_raw = (t_vp_mb * (t_vp_mb.clamp_min(1e-8).log() - v_lp)).sum(dim=-1)
                    if cfg.non_none_verb_weight != 1.0:
                        t_v_arg = t_vp_mb.argmax(dim=-1)
                        vw = torch.where(t_v_arg > 0, float(cfg.non_none_verb_weight), 1.0)
                        v_kl = (v_kl_raw * vw).sum() / vw.sum().clamp_min(1.0)
                    else:
                        v_kl = v_kl_raw.mean()
                    loss = m_kl + float(cfg.verb_kl_weight) * v_kl

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
                    optimizer.step()

                    with torch.no_grad():
                        loss_sum += float(loss.item())
                        mv_acc_sum += float((m_lp.argmax(dim=-1) == t_mp_mb.argmax(dim=-1)).float().mean().item())
                        vb_acc_sum += float((v_lp.argmax(dim=-1) == t_vp_mb.argmax(dim=-1)).float().mean().item())
                        nb += 1

            scheduler.step()
            if rd == 1 or rd % 10 == 0 or rd == cfg.rounds:
                sps = (rd * N * T) / max(1e-6, time.perf_counter() - t0)
                print(
                    f"  [AG-Distill] rd {rd:3d}/{cfg.rounds} ({time.perf_counter()-t0:5.1f}s, {sps:,.0f} SPS) "
                    f"qat={int(student.is_fake_int8())} beta={beta:.2f} | kl={loss_sum/max(1,nb):.4f} | "
                    f"mv={100*mv_acc_sum/max(1,nb):.1f}% vb={100*vb_acc_sum/max(1,nb):.1f}%",
                    flush=True,
                )

            if cfg.eval_every > 0 and (rd % cfg.eval_every == 0 or rd == cfg.rounds):
                student.eval()
                rep = run_behavior_runner(
                    label=f"AG-Distill@rd{rd}(qat={int(student.is_fake_int8())})",
                    agent_kind="policy",
                    model=student,
                    device=device,
                    split="val",
                    rtt_ms=cfg.eval_rtt_ms,
                    rtt_jitter_ms=cfg.eval_rtt_jitter_ms,
                    ticks_per_step=cfg.ticks_per_step,
                    spawn_idle_wakeup=cfg.spawn_idle_wakeup,
                    start_hambat_freshness=cfg.start_hambat_freshness,
                    start_bluecaps=cfg.start_bluecaps,
                    diverse_loadouts=cfg.diverse_loadouts,
                    loadout_preset=cfg.loadout_preset,
                    deterministic=True,
                    max_seeds_per_queue=cfg.eval_seeds,
                    print_tables=True,
                    num_threads=min(8, cfg.num_threads),
                    lib_path=lib_path,
                )
                ov = rep["overall"]
                meta = {
                    "stage": "ag_lua_distill",
                    "round": rd,
                    "policy_hz": int(round(30.0 / cfg.ticks_per_step)),
                    "ticks_per_step": cfg.ticks_per_step,
                    "spawn_idle_wakeup": cfg.spawn_idle_wakeup,
                    "start_hambat_freshness": cfg.start_hambat_freshness,
                    "start_bluecaps": cfg.start_bluecaps,
                    "teacher_ckpt": str(teacher_ckpt),
                    "val_overall": ov,
                }
                save_ag_lua_student_checkpoint(latest_ckpt, student, metadata=meta)
                sc = (float(ov["win_rate"]), float(ov["ag_kill_rate"]), float(ov["mean_ag_dmg"]))
                if student.is_fake_int8() and sc > best_score:
                    best_score = sc
                    save_ag_lua_student_checkpoint(best_ckpt, student, metadata=meta)
                    print(
                        f"  >>> NEW BEST QAT DISTILL Win={ov['win_rate']*100:.1f}% "
                        f"Kill={ov['ag_kill_rate']*100:.1f}% Dmg={ov['mean_ag_dmg']:.0f} -> {best_ckpt}",
                        flush=True,
                    )
    finally:
        for env in raw_envs:
            env.close()

    if cfg.unbury_bias is not None:
        if best_ckpt.is_file():
            best_stu, best_meta = load_ag_lua_student_checkpoint(best_ckpt, device="cpu", load_critic=True)
            if best_stu.actor.unbury_verb_biases(min_bias=cfg.unbury_bias) > 0:
                save_ag_lua_student_checkpoint(best_ckpt, best_stu, metadata=best_meta)
        else:
            student.actor.unbury_verb_biases(min_bias=cfg.unbury_bias)
    if not best_ckpt.is_file():
        save_ag_lua_student_checkpoint(
            best_ckpt,
            student,
            metadata={"stage": "ag_lua_distill", "policy_hz": int(round(30.0 / cfg.ticks_per_step))},
        )
    return best_ckpt


# ---------------------------------------------------------------------------
# Direct FP32 Behavior Cloning for `AGLuaStudent` (`HardGRU-256` zero gate mismatch)
# ---------------------------------------------------------------------------


def train_ag_lua_bc(
    *,
    out_dir: Path | str,
    enc_dim: int = 160,
    hidden_dim: int = 256,
    gru_rank: int = 0,
    epochs: int = 35,
    batch_size: int = 32,
    seq_len: int = 64,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-4,
    obs_noise_std: float = 0.01,
    unbury_bias: float = -1.5,
    seed: int = 42,
    device_str: str = "cuda",
) -> Path:
    """Kickstart FP32 `AGLuaStudent` (`HardGRU-256`) directly from `.local/human-demos/run-*.jsonl`."""
    from .bc import _build_chunks, _compute_verb_class_weights
    from .dataset import load_human_bc_dataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "bc_hardgru.pt"

    ds = load_human_bc_dataset()
    chunks = _build_chunks(ds, seq_len=seq_len)
    if not chunks:
        raise ValueError(f"No usable BC chunks (steps={len(ds.obs)}, seq_len={seq_len})")
    verb_class_w = _compute_verb_class_weights(ds.verb_targets).to(device)
    move_class_w = torch.ones((MOVE_ACTIONS,), dtype=torch.float32, device=device)
    move_class_w[0] = 0.35

    student = AGLuaStudent(enc_dim=enc_dim, hidden_dim=hidden_dim, gru_rank=gru_rank).to(device)
    student.set_fake_int8(False)
    optimizer = torch.optim.AdamW(student.actor.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    obs_all = torch.from_numpy(ds.obs)
    mv_all = torch.from_numpy(ds.move_targets)
    vb_all = torch.from_numpy(ds.verb_targets)
    vm_all = torch.from_numpy(ds.verb_masks)
    wt_all = torch.from_numpy(ds.weights)

    print(
        f"[AG-BC] enc={enc_dim} h={hidden_dim} r={gru_rank} ({student.actor_param_count():,d} params) | "
        f"steps={len(ds.obs)} chunks={len(chunks)} epochs={epochs} dev={device}",
        flush=True,
    )
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        student.train()
        order = rng.permutation(len(chunks))
        loss_sum = 0.0
        n_batches = 0
        for b0 in range(0, len(order), batch_size):
            batch_ids = order[b0 : b0 + batch_size]
            B = len(batch_ids)
            max_t = max(chunks[i][1] - chunks[i][0] for i in batch_ids)
            b_obs = torch.zeros((max_t, B, OBS_DIM), dtype=torch.float32)
            b_mv = torch.full((max_t, B), -100, dtype=torch.int64)
            b_vb = torch.full((max_t, B), -100, dtype=torch.int64)
            b_vm = torch.ones((max_t, B, VERB_ACTIONS), dtype=torch.uint8)
            b_wt = torch.zeros((max_t, B), dtype=torch.float32)
            for bi, ci in enumerate(batch_ids):
                s, e = chunks[ci]
                L = e - s
                b_obs[:L, bi] = obs_all[s:e]
                b_mv[:L, bi] = mv_all[s:e]
                b_vb[:L, bi] = vb_all[s:e]
                b_vm[:L, bi] = vm_all[s:e]
                b_wt[:L, bi] = wt_all[s:e]
            b_obs = b_obs.to(device)
            b_mv = b_mv.to(device)
            b_vb = b_vb.to(device)
            b_vm = b_vm.to(device)
            b_wt = b_wt.to(device)
            if obs_noise_std > 0.0:
                b_obs = b_obs + torch.randn_like(b_obs) * float(obs_noise_std)
            ml, vl, _ = student.actor.forward_sequence(b_obs)
            vl_m = masked_logits(vl, b_vm)
            m_loss_raw = F.cross_entropy(ml.reshape(-1, MOVE_ACTIONS), b_mv.reshape(-1), weight=move_class_w, ignore_index=-100, reduction="none").view(max_t, B)
            v_loss_raw = F.cross_entropy(vl_m.reshape(-1, VERB_ACTIONS), b_vb.reshape(-1), weight=verb_class_w, ignore_index=-100, reduction="none").view(max_t, B)
            m_valid = (b_mv >= 0).float() * b_wt
            v_valid = (b_vb >= 0).float() * b_wt
            loss = (m_loss_raw * m_valid).sum() / m_valid.sum().clamp_min(1.0) + 1.5 * ((v_loss_raw * v_valid).sum() / v_valid.sum().clamp_min(1.0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [AG-BC] ep {ep:2d}/{epochs} ({time.perf_counter()-t0:4.1f}s) loss={loss_sum/max(1,n_batches):.4f}", flush=True)

    student.actor.unbury_verb_biases(min_bias=unbury_bias)
    save_ag_lua_student_checkpoint(
        ckpt_path,
        student,
        metadata={"stage": "ag_lua_bc", "epochs": epochs, "policy_hz": 15, "steps": len(ds.obs)},
    )
    print(f"[AG-BC] Saved FP32 HardGRU BC checkpoint -> {ckpt_path}", flush=True)
    return ckpt_path


# ---------------------------------------------------------------------------
# High-SPS GPU-Native `15 Hz` Ruins-Rush FP32 -> QAT Outcome PPO (`AGLuaStudent`)
# ---------------------------------------------------------------------------


def train_ag_lua_ppo(
    run_name: str,
    *,
    init_ckpt: Optional[Path | str] = None,
    enc_dim: int = 160,
    hidden_dim: int = 256,
    gru_rank: int = 0,
    qat_start_update: int = 1,
    allow_engine_fingerprint_mismatch: bool = False,
    out_dir: Path | str = Path(".local/train/ag_lua_15hz"),
    total_steps: int = 25_000_000,
    num_envs: int = 512,
    num_threads: int = 12,
    rollout_len: int = 128,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    lr: float = 1.5e-4,
    lr_end: float = 2.0e-5,
    gamma: float = 0.9987,  # Wall-clock matched to 10 Hz gamma=0.998 (0.998^(2/3) = 0.99867)
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    target_kl: float = 0.025,
    vf_coef: float = 0.5,
    ent_move_coef: float = 0.0025,
    ent_verb_coef: float = 0.0020,
    ent_end_mult: float = 0.30,
    max_grad_norm: float = 0.5,
    critic_warmup_updates: int = 12,
    kl_init_coef: float = 0.015,
    kl_decay_frac: float = 0.35,
    ticks_per_step: int = 2,
    spawn_idle_wakeup: bool = True,
    start_hambat_freshness: float = 1.0,
    start_bluecaps: int = 10,
    diverse_loadouts: bool = False,
    loadout_preset: int = 0,
    rtt_mean_ms: float = 105.0,
    rtt_jitter_ms: float = 35.0,
    rtt_min_ms: float = 50.0,
    rtt_max_ms: float = 165.0,
    eval_rtt_ms: float = 100.0,
    eval_rtt_jitter_ms: float = 25.0,
    exact_kit_frac: float = 0.50,
    step_penalty: float = 0.0007,
    hp_loss_coef: float = 0.020,
    hp_heal_coef: float = 0.008,
    dmg_scale: float = 1.8,
    dmg_scale_end: float = 0.4,
    adaptive_anneal_win: float = 0.65,
    win_bonus: float = 22.0,
    death_pen: float = -6.0,
    timeout_pen: float = -8.0,
    ag_kill_bonus: float = 4.0,
    shadow_kill_bonus: float = 0.25,
    shadow_kill_cap: int = 8,
    hat_craft_bonus: float = 0.30,
    hat_craft_cap: int = 4,
    bluecap_heal_bonus: float = 0.15,
    bluecap_heal_cap: int = 10,
    tentacle_prox_pen: float = 0.0028,
    tentacle_unemerged_mult: float = 0.25,
    shadow_atk_prox_pen: float = 0.0040,
    cavein_prox_pen: float = 0.0040,
    stun_close_bonus: float = 0.15,
    col_stun_bonus: float = 0.0,
    leap_stun_bonus: float = 0.25,
    ag_hit_pen: float = 0.0,
    torch_ag_pen: float = 0.08,
    light_in_light_pen: float = 0.0005,
    overcraft_pen: float = 0.12,
    weak_ag_pen: float = 0.05,
    dark_unequip_pen: float = 0.08,
    bare_head_pen: float = 0.0,
    eval_every: int = 25,
    eval_seeds: int = 50,
    seed: int = 2026,
    device_str: str = "cuda",
    stop_after_update: Optional[int] = None,
    resume_state: bool = False,
    lib_path: Optional[Path] = None,
) -> Path:
    """Fast GPU-native CTDE FP32 -> QAT Outcome PPO for `AGLuaStudent` (`15 Hz`, `rev 14`)."""
    from .ppo import (
        _compute_ag_hit_penalty,
        _compute_bluecap_heal_bonus,
        _compute_cavein_prox_penalty,
        _compute_column_stun_bonus,
        _compute_dense_with_shadow_bonus,
        _compute_discipline_penalties,
        _compute_gae,
        _compute_hat_craft_bonus,
        _compute_hp_shaping,
        _compute_shadow_atk_prox_penalty,
        _compute_stun_close_bonus,
        _compute_tentacle_prox_penalty,
        compute_update_schedule,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best.pt"
    best_fp32_ckpt = run_dir / "best_fp32.pt"
    latest_ckpt = run_dir / "latest.pt"
    metrics_path = run_dir / "metrics.jsonl"

    if init_ckpt is not None:
        model, init_meta = load_ag_lua_student_checkpoint(
            init_ckpt,
            device=device,
            load_critic=True,
            allow_engine_fingerprint_mismatch=allow_engine_fingerprint_mismatch,
        )
    else:
        model = AGLuaStudent(
            enc_dim=enc_dim,
            hidden_dim=hidden_dim,
            gru_rank=gru_rank,
        ).to(device)
        init_meta = {}
        kl_init_coef = 0.0  # No BC anchor when training directly from scratch

    batch_steps = num_envs * rollout_len
    num_updates = max(1, (total_steps + batch_steps - 1) // batch_steps)
    envs_per_mb = num_envs // num_minibatches
    if num_envs % num_minibatches != 0:
        raise ValueError(f"num_envs={num_envs} must be divisible by num_minibatches={num_minibatches}")

    start_update = 0
    global_steps = 0
    cur_dmg_scale = float(dmg_scale)
    anneal_unlocked = False
    best_score = (-1.0, -1.0, -1.0)
    best_fp32_score = (-1.0, -1.0, -1.0)
    if best_ckpt.is_file():
        _, bmeta = load_ag_lua_student_checkpoint(best_ckpt, device="cpu", load_critic=False)
        ov0 = bmeta.get("val_overall")
        if isinstance(ov0, dict) and "win_rate" in ov0:
            best_score = (float(ov0["win_rate"]), float(ov0["ag_kill_rate"]), float(ov0["mean_ag_dmg"]))

    bc_ref_actor = copy.deepcopy(model.actor).to(device).eval() if kl_init_coef > 0.0 else None
    if bc_ref_actor is not None:
        for p in bc_ref_actor.parameters():
            p.requires_grad_(False)

    fused_kw = {"fused": True} if device.type == "cuda" else {}
    actor_opt = torch.optim.Adam(model.actor.parameters(), lr=lr, eps=1e-5, **fused_kw)
    critic_opt = torch.optim.Adam(model.critic.parameters(), lr=lr * 1.5, eps=1e-5, **fused_kw)

    resumed_ts = init_meta.get("_training_state") if resume_state else None
    if isinstance(resumed_ts, dict):
        start_update = int(resumed_ts.get("update", 0))
        global_steps = int(resumed_ts.get("global_steps", 0))
        cur_dmg_scale = float(resumed_ts.get("cur_dmg_scale", cur_dmg_scale))
        anneal_unlocked = bool(resumed_ts.get("anneal_unlocked", False))
        if isinstance(resumed_ts.get("best_score"), (list, tuple)) and len(resumed_ts["best_score"]) == 3:
            best_score = max(best_score, tuple(float(x) for x in resumed_ts["best_score"]))
        if isinstance(resumed_ts.get("best_fp32_score"), (list, tuple)) and len(resumed_ts["best_fp32_score"]) == 3:
            best_fp32_score = max(best_fp32_score, tuple(float(x) for x in resumed_ts["best_fp32_score"]))
        if "actor_opt" in resumed_ts:
            actor_opt.load_state_dict(resumed_ts["actor_opt"])
        if "critic_opt" in resumed_ts:
            critic_opt.load_state_dict(resumed_ts["critic_opt"])
        if bc_ref_actor is not None and isinstance(resumed_ts.get("bc_ref_actor_state_dict"), dict):
            bc_ref_actor.load_state_dict(resumed_ts["bc_ref_actor_state_dict"])

    model.set_fake_int8((start_update + 1) >= int(qat_start_update))

    b_obs = torch.zeros((rollout_len, num_envs, OBS_DIM), dtype=torch.float32, device=device)
    b_extra = torch.zeros((rollout_len, num_envs, CRITIC_EXTRA_DIM), dtype=torch.float32, device=device)
    b_mm = torch.zeros((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.uint8, device=device)
    b_vm = torch.zeros((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.uint8, device=device)
    b_mact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=device)
    b_vact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=device)
    b_logp = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_val = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_prev_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_rew_np = np.zeros((rollout_len, num_envs), dtype=np.float32)
    b_done_np = np.zeros((rollout_len, num_envs), dtype=np.float32)
    b_prev_done_np = np.zeros((rollout_len, num_envs), dtype=np.float32)

    pools, raw_envs = _make_ag_env_pools(
        num_envs,
        num_threads,
        exact_kit_frac=exact_kit_frac,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
        rtt_mean_ms=rtt_mean_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        rtt_min_ms=rtt_min_ms,
        rtt_max_ms=rtt_max_ms,
        diverse_loadouts=diverse_loadouts,
        loadout_preset=loadout_preset,
        with_critic_extra=True,
        lib_path=lib_path,
    )
    step_rust = 0.0005 * (ticks_per_step / 3.0)
    recent_eps: list[dict] = []
    t_start = time.perf_counter()

    try:
        init_seeds = np.arange(
            TRAIN_SEED_BASE + seed * 10_000,
            TRAIN_SEED_BASE + seed * 10_000 + num_envs,
            dtype=np.uint64,
        )
        obs_l, ext_l, mm_l, vm_l = [], [], [], []
        for s, e, env in pools:
            o, ex, mm, vm = env.reset(init_seeds[s:e])
            assert ex is not None
            obs_l.append(o)
            ext_l.append(ex)
            mm_l.append(mm)
            vm_l.append(vm)
        obs_np = np.concatenate(obs_l, axis=0)
        extra_np = np.concatenate(ext_l, axis=0)
        mm_np = np.concatenate(mm_l, axis=0)
        vm_np = np.concatenate(vm_l, axis=0)

        h_actor = model.actor.init_hidden(num_envs, device)
        h_critic = model.critic.init_hidden(num_envs, device)
        h_ref = bc_ref_actor.init_hidden(num_envs, device) if bc_ref_actor is not None else None
        prev_done_np = np.zeros((num_envs,), dtype=np.float32)
        prev_done_any = False
        prev_ag_dead = np.zeros((num_envs,), dtype=bool)

        # Desync parallel envs across opening/mid-fight phases
        stagger_rng = np.random.default_rng(seed + 777)
        for s_i in range(60):
            active_m = (np.arange(num_envs) % 60) > s_i
            mv_s = np.where(active_m, stagger_rng.integers(0, MOVE_ACTIONS, size=num_envs), 0).astype(np.uint8)
            vb_s = np.zeros((num_envs,), dtype=np.uint8)
            obs_l, ext_l, mm_l, vm_l = [], [], [], []
            for s, e, env in pools:
                o, ex, _, _, _, mm, vm, _ = env.step(mv_s[s:e], vb_s[s:e], collect_stats=False)
                assert ex is not None
                obs_l.append(o)
                ext_l.append(ex)
                mm_l.append(mm)
                vm_l.append(vm)
            obs_np = np.concatenate(obs_l, axis=0)
            extra_np = np.concatenate(ext_l, axis=0)
            mm_np = np.concatenate(mm_l, axis=0)
            vm_np = np.concatenate(vm_l, axis=0)

        prev_hp = (obs_np[:, 0] * 150.0).astype(np.float32).copy()
        prev_san = (obs_np[:, 2] * 200.0).astype(np.float32).copy()
        prev_blues = (obs_np[:, 20] * 5.0).astype(np.float32).copy()
        prev_hats = (obs_np[:, 17] * 4.0).astype(np.float32).copy()
        prev_skins = (obs_np[:, 24] * 10.0).astype(np.float32).copy()
        prev_ag_hp_frac = extra_np[:, 0].astype(np.float32).copy()
        ep_sh_kills = np.zeros((num_envs,), dtype=np.int32)
        ep_hat_crafts = np.zeros((num_envs,), dtype=np.int32)
        ep_blue_heals = np.zeros((num_envs,), dtype=np.int32)
        ep_stun_bonuses = np.zeros((num_envs,), dtype=np.int32)
        prev_ag_stun = ((obs_np[:, 36] > 0.5) & ((obs_np[:, 50] > 0.5) | (obs_np[:, 51] > 0.5))).copy()
        prev_ag_charging = ((obs_np[:, 36] > 0.5) & (obs_np[:, 48] > 0.5)).copy()
        prev2_ag_charging = np.zeros((num_envs,), dtype=bool)
        prev_ag_atk = ((obs_np[:, 36] > 0.5) & ((obs_np[:, 48] > 0.5) | (obs_np[:, 49] > 0.5) | (obs_np[:, 54] > 0.5))).copy()
        prev_ag_leap_air = ((obs_np[:, 36] > 0.5) & (obs_np[:, 54] > 0.5)).copy()

        print(
            f"[AG-PPO:{run_name}] enc={model.enc_dim} h={model.hidden_dim} r={model.gru_rank} "
            f"({model.actor_param_count():,d} params) qat>={qat_start_update} div={int(diverse_loadouts)} | "
            f"upd={start_update+1}..{num_updates} ({batch_steps:,d}/upd) | "
            f"tps={ticks_per_step} rtt={rtt_mean_ms:.0f}±{rtt_jitter_ms:.0f}ms "
            f"[{rtt_min_ms:.0f}..{rtt_max_ms:.0f}] | col_stun={col_stun_bonus:.2f} ag_hit={ag_hit_pen:.2f} | dev={device}",
            flush=True,
        )

        for upd in range(start_update + 1, num_updates + 1):
            if upd >= int(qat_start_update) and not model.is_fake_int8():
                model.set_fake_int8(True)
                print(f"[AG-PPO:{run_name}] u={upd}: ENABLED fake_int8=True QAT!", flush=True)
            sched = compute_update_schedule(
                upd=upd,
                num_updates=num_updates,
                critic_warmup_updates=critic_warmup_updates,
                lr=lr,
                lr_end=lr_end,
                ent_move_coef=ent_move_coef,
                ent_verb_coef=ent_verb_coef,
                ent_end_mult=ent_end_mult,
                kl_init_coef=kl_init_coef,
                kl_decay_frac=kl_decay_frac,
                has_bc_ref=bc_ref_actor is not None,
                allow_critic_only=False,
            )
            cur_lr = float(sched["cur_lr"])
            cur_ent_m = float(sched["cur_ent_m"])
            cur_ent_v = float(sched["cur_ent_v"])
            cur_kl = float(sched["cur_kl"])
            in_critic_warmup = bool(sched["in_critic_warmup"])

            for pg in actor_opt.param_groups:
                pg["lr"] = cur_lr
            for pg in critic_opt.param_groups:
                pg["lr"] = cur_lr * 1.5
            if anneal_unlocked:
                cur_dmg_scale = max(dmg_scale_end, cur_dmg_scale * 0.992)

            track_ref = bc_ref_actor is not None and h_ref is not None and (cur_kl > 0.0 or (in_critic_warmup and kl_init_coef > 0.0))
            init_ha = h_actor.detach().clone()
            init_hc = h_critic.detach().clone() if h_critic is not None else None
            init_href = h_ref.detach().clone() if (h_ref is not None and cur_kl > 0.0) else None

            t_roll0 = time.perf_counter()
            model.eval()
            for t in range(rollout_len):
                obs_t = torch.from_numpy(obs_np).to(device, non_blocking=(device.type == "cuda"))
                extra_t = torch.from_numpy(extra_np).to(device, non_blocking=(device.type == "cuda"))
                mm_t = torch.from_numpy(mm_np).to(device, non_blocking=(device.type == "cuda"))
                vm_t = torch.from_numpy(vm_np).to(device, non_blocking=(device.type == "cuda"))

                b_prev_done_np[t] = prev_done_np
                if prev_done_any:
                    reset_m = (1.0 - torch.from_numpy(prev_done_np).to(device)).view(1, num_envs, 1)
                    h_actor = h_actor * reset_m
                    if h_critic is not None:
                        h_critic = h_critic * reset_m
                    if track_ref and h_ref is not None:
                        h_ref = h_ref * reset_m

                b_obs[t] = obs_t
                b_extra[t] = extra_t
                b_mm[t] = mm_t
                b_vm[t] = vm_t

                m_act, v_act, logp, val, h_actor, h_critic = model.rollout_step(
                    obs_t, extra_t, mm_t, vm_t, h_actor, h_critic
                )
                if track_ref and bc_ref_actor is not None:
                    with torch.no_grad():
                        _, _, h_ref = bc_ref_actor.forward_step(obs_t, h_ref)

                b_mact[t] = m_act
                b_vact[t] = v_act
                b_logp[t] = logp
                b_val[t] = val

                acts_cpu = torch.stack((m_act, v_act), dim=0).to(dtype=torch.uint8).cpu().numpy()
                m_act_np, v_act_np = acts_cpu[0], acts_cpu[1]

                disc_pen = _compute_discipline_penalties(
                    obs_np,
                    v_act_np,
                    torch_ag_pen=torch_ag_pen,
                    light_in_light_pen=light_in_light_pen,
                    overcraft_pen=overcraft_pen,
                    weak_ag_pen=weak_ag_pen,
                    dark_unequip_pen=dark_unequip_pen,
                    bare_head_pen=bare_head_pen,
                )

                obs_l, ext_l, rew_l, done_l, out_l, mm_l, vm_l = [], [], [], [], [], [], []
                done_stats: list[dict] = []
                for s, e, env in pools:
                    o, ex, r, d, oc, mm, vm, st = env.step(m_act_np[s:e], v_act_np[s:e], collect_stats=True)
                    assert ex is not None
                    obs_l.append(o)
                    ext_l.append(ex)
                    rew_l.append(r)
                    done_l.append(d)
                    out_l.append(oc)
                    mm_l.append(mm)
                    vm_l.append(vm)
                    for item in st:
                        item["env_idx"] = int(item["env_idx"]) + s
                        done_stats.append(item)
                obs_np = np.concatenate(obs_l, axis=0)
                extra_np = np.concatenate(ext_l, axis=0)
                rew_np = np.concatenate(rew_l, axis=0)
                done_np = np.concatenate(done_l, axis=0)
                out_np = np.concatenate(out_l, axis=0)
                mm_np = np.concatenate(mm_l, axis=0)
                vm_np = np.concatenate(vm_l, axis=0)

                is_done = done_np != 0
                is_win = is_done & ((out_np == 1) | (out_np == 2))
                is_timeout = is_done & (out_np == 4)
                is_death = is_done & (out_np == 3)
                term_rust = np.where(is_done, np.where(is_win, 10.0, -10.0), 0.0).astype(np.float32)
                dense_rust = np.maximum(0.0, rew_np - term_rust + step_rust).astype(np.float32)

                cur_ag_hp_frac = extra_np[:, 0].astype(np.float32)
                dense_term, ep_sh_kills = _compute_dense_with_shadow_bonus(
                    dense_rust=dense_rust,
                    prev_ag_hp_frac=prev_ag_hp_frac,
                    cur_ag_hp_frac=cur_ag_hp_frac,
                    is_done=is_done,
                    done_stats=done_stats,
                    ep_sh_kills=ep_sh_kills,
                    cur_dmg_scale=cur_dmg_scale,
                    shadow_kill_bonus=shadow_kill_bonus,
                    shadow_kill_cap=shadow_kill_cap,
                )
                prev_ag_hp_frac = cur_ag_hp_frac.copy()

                cur_hp = (obs_np[:, 0] * 150.0).astype(np.float32)
                cur_san = (obs_np[:, 2] * 200.0).astype(np.float32)
                cur_blues = (obs_np[:, 20] * 5.0).astype(np.float32)
                _, _, hp_rew = _compute_hp_shaping(
                    prev_hp=prev_hp, cur_hp=cur_hp, is_done=is_done, is_death=is_death,
                    hp_loss_coef=hp_loss_coef, hp_heal_coef=hp_heal_coef,
                )
                blue_rew, ep_blue_heals = _compute_bluecap_heal_bonus(
                    prev_hp=prev_hp, cur_hp=cur_hp, prev_san=prev_san, prev_blues=prev_blues,
                    cur_blues=cur_blues, is_done=is_done, ep_blue_heals=ep_blue_heals,
                    bluecap_heal_bonus=bluecap_heal_bonus, bluecap_heal_cap=bluecap_heal_cap,
                )
                ag_hit_p, prev_ag_atk, prev_ag_leap_air = _compute_ag_hit_penalty(
                    obs_np=obs_np,
                    prev_hp=prev_hp,
                    cur_hp=cur_hp,
                    prev_ag_atk=prev_ag_atk,
                    prev_ag_leap_air=prev_ag_leap_air,
                    is_done=is_done,
                    is_death=is_death,
                    ag_hit_pen=ag_hit_pen,
                )
                prev_hp = cur_hp.copy()
                prev_san = cur_san.copy()
                prev_blues = cur_blues.copy()

                cur_hats = (obs_np[:, 17] * 4.0).astype(np.float32)
                cur_skins = (obs_np[:, 24] * 10.0).astype(np.float32)
                hat_rew, ep_hat_crafts = _compute_hat_craft_bonus(
                    prev_hats=prev_hats, cur_hats=cur_hats, prev_skins=prev_skins, cur_skins=cur_skins,
                    is_done=is_done, ep_hat_crafts=ep_hat_crafts,
                    hat_craft_bonus=hat_craft_bonus, hat_craft_cap=hat_craft_cap,
                )
                prev_hats = cur_hats.copy()
                prev_skins = cur_skins.copy()

                ag_dead_now = (~is_done) & (extra_np[:, 1] > 0.5)
                kill_bonus = np.where(ag_dead_now & (~prev_ag_dead), ag_kill_bonus, 0.0).astype(np.float32)
                prev_ag_dead = np.where(is_done, False, prev_ag_dead | ag_dead_now)

                t_pen = _compute_tentacle_prox_penalty(
                    obs_np, is_done, tentacle_prox_pen, radius=5.2, unemerged_mult=tentacle_unemerged_mult
                )
                sh_atk_pen = _compute_shadow_atk_prox_penalty(obs_np, is_done, shadow_atk_prox_pen, radius=4.1)
                ci_pen = _compute_cavein_prox_penalty(obs_np, is_done, cavein_prox_pen, radius=3.5)
                if col_stun_bonus > 0.0:
                    stun_rew, prev_ag_stun, prev_ag_charging, prev2_ag_charging, ep_stun_bonuses = (
                        _compute_column_stun_bonus(
                            obs_np=obs_np,
                            prev_ag_stun=prev_ag_stun,
                            prev_ag_charging=prev_ag_charging,
                            prev2_ag_charging=prev2_ag_charging,
                            is_done=is_done,
                            ep_stun_bonuses=ep_stun_bonuses,
                            col_stun_bonus=col_stun_bonus,
                            leap_stun_bonus=leap_stun_bonus,
                            stun_close_cap=35,
                        )
                    )
                else:
                    stun_rew, prev_ag_stun, ep_stun_bonuses = _compute_stun_close_bonus(
                        obs_np=obs_np, prev_ag_stun=prev_ag_stun, is_done=is_done,
                        ep_stun_bonuses=ep_stun_bonuses, stun_close_bonus=stun_close_bonus, stun_close_cap=35,
                    )

                term_train = np.where(
                    is_win, win_bonus, np.where(is_timeout, timeout_pen, np.where(is_death, death_pen, 0.0))
                ).astype(np.float32)
                b_rew_np[t] = (
                    -step_penalty + hp_rew + blue_rew + hat_rew + stun_rew
                    - ag_hit_p - t_pen - sh_atk_pen - ci_pen - disc_pen + dense_term + kill_bonus + term_train
                ).astype(np.float32)
                done_f_np = is_done.astype(np.float32)
                b_done_np[t] = done_f_np
                prev_done_np = done_f_np
                prev_done_any = bool(is_done.any())
                if done_stats:
                    recent_eps.extend(done_stats)
                    if len(recent_eps) > 400:
                        recent_eps = recent_eps[-400:]

            b_rew.copy_(torch.from_numpy(b_rew_np), non_blocking=(device.type == "cuda"))
            b_done.copy_(torch.from_numpy(b_done_np), non_blocking=(device.type == "cuda"))
            b_prev_done.copy_(torch.from_numpy(b_prev_done_np), non_blocking=(device.type == "cuda"))
            global_steps += batch_steps
            t_roll = time.perf_counter() - t_roll0

            with torch.no_grad():
                obs_last = torch.from_numpy(obs_np).to(device)
                extra_last = torch.from_numpy(extra_np).to(device)
                hc_boot = h_critic
                if hc_boot is not None and prev_done_any:
                    hc_boot = hc_boot * (1.0 - torch.from_numpy(prev_done_np).to(device)).view(1, num_envs, 1)
                last_val, _ = model.critic.forward_step(obs_last, extra_last, hc_boot)
                advantages, returns = _compute_gae(b_rew, b_val, b_done, last_val, gamma, gae_lambda)

            # Cached frozen KL reference (1 pass instead of 4x!)
            ref_m_lp_all = ref_v_lp_all = None
            if (not in_critic_warmup) and cur_kl > 0.0 and bc_ref_actor is not None:
                with torch.no_grad():
                    rm_l, rv_l, _ = bc_ref_actor.forward_sequence(b_obs, b_prev_done, init_href)
                    ref_m_lp_all = F.log_softmax(masked_logits(rm_l, b_mm), dim=-1)
                    ref_v_lp_all = F.log_softmax(masked_logits(rv_l, b_vm), dim=-1)

            t_upd0 = time.perf_counter()
            model.train()
            vf_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_m_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_v_sum = torch.zeros((), dtype=torch.float32, device=device)
            kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            vf_cnt = ent_cnt = kl_cnt = 0
            actor_kl_stopped = False

            for _ in range(ppo_epochs):
                env_perm = torch.randperm(num_envs, device=device)
                epoch_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
                epoch_kl_cnt = 0
                for mb in range(num_minibatches):
                    idx = env_perm[mb * envs_per_mb : (mb + 1) * envs_per_mb]
                    mb_obs = b_obs[:, idx]
                    mb_extra = b_extra[:, idx]
                    mb_pd = b_prev_done[:, idx]
                    mb_mm = b_mm[:, idx]
                    mb_vm = b_vm[:, idx]
                    mb_mact = b_mact[:, idx]
                    mb_vact = b_vact[:, idx]
                    mb_old_logp = b_logp[:, idx]
                    mb_old_val = b_val[:, idx]
                    mb_adv = advantages[:, idx]
                    mb_ret = returns[:, idx]
                    mb_ha = init_ha[:, idx].contiguous()
                    mb_hc = init_hc[:, idx].contiguous() if init_hc is not None else None

                    if in_critic_warmup or actor_kl_stopped:
                        new_val, _ = model.critic.forward_sequence(mb_obs, mb_extra, mb_pd, mb_hc)
                        if in_critic_warmup:
                            vf_loss = F.smooth_l1_loss(new_val, mb_ret, beta=2.0)
                        else:
                            v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -clip_coef * 5.0, clip_coef * 5.0)
                            vf_loss = torch.max(
                                F.smooth_l1_loss(new_val, mb_ret, beta=2.0, reduction="none"),
                                F.smooth_l1_loss(v_clipped, mb_ret, beta=2.0, reduction="none"),
                            ).mean()
                        critic_opt.zero_grad(set_to_none=True)
                        (vf_loss if in_critic_warmup else vf_coef * vf_loss).backward()
                        torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                        critic_opt.step()
                        vf_sum += vf_loss.detach()
                        vf_cnt += 1
                        continue

                    new_logp, ent_m, ent_v, new_val, m_lp_all, v_lp_all = model.evaluate_sequences(
                        mb_obs, mb_extra, mb_pd, mb_mm, mb_vm, mb_mact, mb_vact, mb_ha, mb_hc
                    )
                    log_ratio = new_logp - mb_old_logp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    epoch_kl_sum += approx_kl.detach()
                    epoch_kl_cnt += 1

                    adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -adv_norm * ratio,
                        -adv_norm * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                    ).mean()

                    v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -clip_coef * 5.0, clip_coef * 5.0)
                    vf_loss = torch.max(
                        F.smooth_l1_loss(new_val, mb_ret, beta=2.0, reduction="none"),
                        F.smooth_l1_loss(v_clipped, mb_ret, beta=2.0, reduction="none"),
                    ).mean()

                    not_busy = (mb_obs[..., 6] < 0.5).to(dtype=ent_m.dtype)
                    ent_m_mean = (ent_m * not_busy).sum() / not_busy.sum().clamp_min(1.0)
                    ent_v_mean = ent_v.mean()
                    actor_loss = pg_loss - cur_ent_m * ent_m_mean - cur_ent_v * ent_v_mean

                    if ref_m_lp_all is not None and ref_v_lp_all is not None and cur_kl > 0.0:
                        kl_m = (m_lp_all.exp() * (m_lp_all - ref_m_lp_all[:, idx])).sum(dim=-1).mean()
                        kl_v = (v_lp_all.exp() * (v_lp_all - ref_v_lp_all[:, idx])).sum(dim=-1).mean()
                        actor_loss = actor_loss + cur_kl * (kl_m + kl_v)

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    (actor_loss + vf_coef * vf_loss).backward()
                    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                    actor_opt.step()
                    critic_opt.step()

                    vf_sum += vf_loss.detach()
                    ent_m_sum += ent_m_mean.detach()
                    ent_v_sum += ent_v_mean.detach()
                    kl_sum += approx_kl.detach()
                    vf_cnt += 1
                    ent_cnt += 1
                    kl_cnt += 1

                if target_kl > 0.0 and epoch_kl_cnt > 0 and (not actor_kl_stopped):
                    if float((epoch_kl_sum / epoch_kl_cnt).item()) > 1.5 * target_kl:
                        actor_kl_stopped = True

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_upd = time.perf_counter() - t_upd0
            upd_sps = batch_steps / max(1e-6, t_roll + t_upd)

            if upd == 1 or upd % 5 == 0 or upd == num_updates:
                tr_n = len(recent_eps)
                tr_win = 100.0 * sum(1 for e in recent_eps if e["outcome"] == 2) / max(1, tr_n)
                tr_kill = 100.0 * sum(1 for e in recent_eps if e["ag_hp_end"] <= 0.0 or e["outcome"] in (1, 2)) / max(1, tr_n)
                tr_dmg = float(np.mean([e["ag_damage"] for e in recent_eps])) if tr_n else 0.0
                tr_ch = float(np.mean([e["charlie_hits"] for e in recent_eps])) if tr_n else 0.0
                tr_agh = float(np.mean([e["ag_hits_taken"] for e in recent_eps])) if tr_n else 0.0
                tr_cs = sum(int(e.get("column_stuns", 0)) for e in recent_eps)
                tr_chg = sum(int(e.get("charges_started", 0)) for e in recent_eps)
                tr_conv = (100.0 * tr_cs / tr_chg) if tr_chg > 0 else 0.0
                print(
                    f"[AG-PPO:{run_name}] u={upd:3d}/{num_updates} steps={global_steps:9,d} qat={int(model.is_fake_int8())} | "
                    f"sps={upd_sps:7,.0f} (r={t_roll:.2f}s u={t_upd:.2f}s) | "
                    f"tr_win={tr_win:4.1f}% kill={tr_kill:4.1f}% dmg={tr_dmg:5.0f} conv={tr_conv:4.1f}% agh={tr_agh:.2f} ch={tr_ch:.2f} | "
                    f"vf={float(vf_sum.item())/max(1,vf_cnt):.3f} entM={float(ent_m_sum.item())/max(1,ent_cnt):.2f} "
                    f"entV={float(ent_v_sum.item())/max(1,ent_cnt):.2f} kl={float(kl_sum.item())/max(1,kl_cnt):.4f}"
                    + (" [CW]" if in_critic_warmup else ""),
                    flush=True,
                )

            run_eval = (upd % eval_every == 0) or (upd == num_updates)
            should_stop = (stop_after_update is not None) and (upd >= stop_after_update)
            if run_eval or should_stop:
                t_state = {
                    "update": upd,
                    "global_steps": global_steps,
                    "cur_dmg_scale": cur_dmg_scale,
                    "anneal_unlocked": anneal_unlocked,
                    "best_score": list(best_score),
                    "best_fp32_score": list(best_fp32_score),
                    "actor_opt": actor_opt.state_dict(),
                    "critic_opt": critic_opt.state_dict(),
                    "bc_ref_actor_state_dict": bc_ref_actor.state_dict() if bc_ref_actor is not None else None,
                }
                if run_eval:
                    model.eval()
                    rep = run_behavior_runner(
                        label=f"{run_name}@u{upd}(qat={int(model.is_fake_int8())})",
                        agent_kind="policy",
                        model=model,
                        device=device,
                        split="val",
                        rtt_ms=eval_rtt_ms,
                        rtt_jitter_ms=eval_rtt_jitter_ms,
                        ticks_per_step=ticks_per_step,
                        spawn_idle_wakeup=spawn_idle_wakeup,
                        start_hambat_freshness=start_hambat_freshness,
                        start_bluecaps=start_bluecaps,
                        diverse_loadouts=diverse_loadouts,
                        loadout_preset=loadout_preset,
                        deterministic=True,
                        max_seeds_per_queue=eval_seeds,
                        print_tables=True,
                        num_threads=min(8, num_threads),
                        lib_path=lib_path,
                    )
                    ov = rep["overall"]
                    if ov["win_rate"] >= adaptive_anneal_win and not anneal_unlocked:
                        anneal_unlocked = True
                        print(f"  >>> [{run_name}] Unlocking dense annealing (Win={ov['win_rate']*100:.1f}%)", flush=True)
                    sc = (float(ov["win_rate"]), float(ov["ag_kill_rate"]), float(ov["mean_ag_dmg"]))
                    meta = {
                        "run_name": run_name,
                        "update": upd,
                        "global_steps": global_steps,
                        "fake_int8": model.is_fake_int8(),
                        "policy_hz": int(round(30.0 / ticks_per_step)),
                        "ticks_per_step": ticks_per_step,
                        "spawn_idle_wakeup": spawn_idle_wakeup,
                        "start_hambat_freshness": start_hambat_freshness,
                        "start_bluecaps": start_bluecaps,
                        "diverse_loadouts": diverse_loadouts,
                        "loadout_preset": loadout_preset,
                        "elapsed_sec": round(time.perf_counter() - t_start, 1),
                        "val_overall": ov,
                        "val_queues": rep["queues"],
                        "buried_verbs": rep["buried_verbs"],
                    }
                    if model.is_fake_int8():
                        is_best = sc > best_score
                        if is_best:
                            best_score = sc
                            t_state["best_score"] = list(best_score)
                        save_ag_lua_student_checkpoint(latest_ckpt, model, metadata=meta, training_state=t_state)
                        if is_best:
                            save_ag_lua_student_checkpoint(best_ckpt, model, metadata=meta, training_state=t_state)
                            print(
                                f"  >>> NEW BEST QAT [{run_name}] Win={ov['win_rate']*100:.1f}% "
                                f"Kill={ov['ag_kill_rate']*100:.1f}% Conv={(ov.get('charge_stun_conv') or 0)*100:.1f}% "
                                f"AGh={ov['hits_taken']['ag']:.2f} -> {best_ckpt}",
                                flush=True,
                            )
                    else:
                        is_best_fp32 = sc > best_fp32_score
                        if is_best_fp32:
                            best_fp32_score = sc
                            t_state["best_fp32_score"] = list(best_fp32_score)
                        save_ag_lua_student_checkpoint(latest_ckpt, model, metadata=meta, training_state=t_state)
                        if is_best_fp32:
                            save_ag_lua_student_checkpoint(best_fp32_ckpt, model, metadata=meta, training_state=t_state)
                            print(
                                f"  >>> NEW BEST FP32 [{run_name}] Win={ov['win_rate']*100:.1f}% "
                                f"Kill={ov['ag_kill_rate']*100:.1f}% Conv={(ov.get('charge_stun_conv') or 0)*100:.1f}% "
                                f"AGh={ov['hits_taken']['ag']:.2f} -> {best_fp32_ckpt}",
                                flush=True,
                            )
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(meta) + "\n")
                else:
                    save_ag_lua_student_checkpoint(
                        latest_ckpt,
                        model,
                        metadata={"run_name": run_name, "update": upd, "global_steps": global_steps, "policy_hz": int(round(30.0 / ticks_per_step))},
                        training_state=t_state,
                    )
                if should_stop:
                    break
    finally:
        for env in raw_envs:
            env.close()

    return best_ckpt if best_ckpt.is_file() else latest_ckpt


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="AGLuaStudent DAgger+KL Distillation & 15 Hz Proper-Kit QAT PPO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("distill", help="Online DAgger + Forward-KL distillation into AGLuaStudent")
    p_d.add_argument("--teacher", required=True)
    p_d.add_argument("--init-student", default=None)
    p_d.add_argument("--out-dir", required=True)
    p_d.add_argument("--enc-dim", type=int, default=128)
    p_d.add_argument("--hidden-dim", type=int, default=192)
    p_d.add_argument("--gru-rank", type=int, default=48)
    p_d.add_argument("--ticks-per-step", type=int, default=2)
    p_d.add_argument("--rtt-mean", type=float, default=105.0)
    p_d.add_argument("--rtt-jitter", type=float, default=35.0)
    p_d.add_argument("--rtt-min", type=float, default=50.0)
    p_d.add_argument("--rtt-max", type=float, default=165.0)
    p_d.add_argument("--eval-rtt", type=float, default=100.0)
    p_d.add_argument("--eval-rtt-jitter", type=float, default=25.0)
    p_d.add_argument("--rounds", type=int, default=120)
    p_d.add_argument("--qat-start-round", type=int, default=80)
    p_d.add_argument("--num-envs", type=int, default=256)
    p_d.add_argument("--num-threads", type=int, default=8)
    p_d.add_argument("--rollout-len", type=int, default=128)
    p_d.add_argument("--lr", type=float, default=1.2e-3)
    p_d.add_argument("--lr-end", type=float, default=1.5e-4)
    p_d.add_argument("--eval-every", type=int, default=20)
    p_d.add_argument("--eval-seeds", type=int, default=25)
    p_d.add_argument("--seed", type=int, default=42)
    p_d.add_argument("--device", default="cuda")
    p_d.add_argument("--lib-path", default=None)

    p_b = sub.add_parser("bc", help="Direct FP32 Behavior Cloning for AGLuaStudent (HardGRU-256) from human demos")
    p_b.add_argument("--out-dir", required=True)
    p_b.add_argument("--enc-dim", type=int, default=160)
    p_b.add_argument("--hidden-dim", type=int, default=256)
    p_b.add_argument("--gru-rank", type=int, default=0)
    p_b.add_argument("--epochs", type=int, default=35)
    p_b.add_argument("--batch-size", type=int, default=32)
    p_b.add_argument("--seq-len", type=int, default=64)
    p_b.add_argument("--lr", type=float, default=1.2e-3)
    p_b.add_argument("--seed", type=int, default=42)
    p_b.add_argument("--device", default="cuda")

    p_r = sub.add_parser("ppo", help="15 Hz Ruins-Rush FP32 -> QAT Outcome PPO for AGLuaStudent")
    p_r.add_argument("--run-name", required=True)
    p_r.add_argument("--init-ckpt", default=None)
    p_r.add_argument("--enc-dim", type=int, default=160)
    p_r.add_argument("--hidden-dim", type=int, default=256)
    p_r.add_argument("--gru-rank", type=int, default=0)
    p_r.add_argument("--qat-start-update", type=int, default=1)
    p_r.add_argument("--allow-fp-mismatch", action="store_true")
    p_r.add_argument("--out-dir", default=".local/train/ag_lua_15hz")
    p_r.add_argument("--total-steps", type=int, default=25_000_000)
    p_r.add_argument("--num-envs", type=int, default=512)
    p_r.add_argument("--num-threads", type=int, default=12)
    p_r.add_argument("--rollout-len", type=int, default=128)
    p_r.add_argument("--lr", type=float, default=1.5e-4)
    p_r.add_argument("--lr-end", type=float, default=2.0e-5)
    p_r.add_argument("--critic-warmup", type=int, default=12)
    p_r.add_argument("--kl-init", type=float, default=0.015)
    p_r.add_argument("--kl-decay-frac", type=float, default=0.35)
    p_r.add_argument("--step-penalty", type=float, default=0.0007)
    p_r.add_argument("--col-stun-bonus", type=float, default=0.0)
    p_r.add_argument("--leap-stun-bonus", type=float, default=0.25)
    p_r.add_argument("--ag-hit-pen", type=float, default=0.0)
    p_r.add_argument("--diverse-loadouts", action="store_true")
    p_r.add_argument("--loadout-preset", type=int, default=0, choices=[0, 1, 2, 3, 4, 5])
    p_r.add_argument("--exact-kit-frac", type=float, default=0.50)
    p_r.add_argument("--rtt-mean", type=float, default=105.0)
    p_r.add_argument("--rtt-jitter", type=float, default=35.0)
    p_r.add_argument("--rtt-min", type=float, default=50.0)
    p_r.add_argument("--rtt-max", type=float, default=165.0)
    p_r.add_argument("--eval-rtt", type=float, default=100.0)
    p_r.add_argument("--eval-rtt-jitter", type=float, default=25.0)
    p_r.add_argument("--eval-every", type=int, default=25)
    p_r.add_argument("--eval-seeds", type=int, default=50)
    p_r.add_argument("--stop-after-update", type=int, default=None)
    p_r.add_argument("--resume-state", action="store_true")
    p_r.add_argument("--seed", type=int, default=2026)
    p_r.add_argument("--device", default="cuda")
    p_r.add_argument("--lib-path", default=None)

    args = parser.parse_args(argv)
    lp = Path(args.lib_path) if getattr(args, "lib_path", None) else None
    if args.cmd == "bc":
        train_ag_lua_bc(
            out_dir=args.out_dir,
            enc_dim=args.enc_dim,
            hidden_dim=args.hidden_dim,
            gru_rank=args.gru_rank,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            seed=args.seed,
            device_str=args.device,
        )
    elif args.cmd == "distill":
        cfg = AGDistillConfig(
            enc_dim=args.enc_dim,
            hidden_dim=args.hidden_dim,
            gru_rank=args.gru_rank,
            ticks_per_step=args.ticks_per_step,
            rtt_mean_ms=args.rtt_mean,
            rtt_jitter_ms=args.rtt_jitter,
            rtt_min_ms=args.rtt_min,
            rtt_max_ms=args.rtt_max,
            eval_rtt_ms=args.eval_rtt,
            eval_rtt_jitter_ms=args.eval_rtt_jitter,
            rounds=args.rounds,
            qat_start_round=args.qat_start_round,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            rollout_len=args.rollout_len,
            lr=args.lr,
            lr_end=args.lr_end,
            eval_every=args.eval_every,
            eval_seeds=args.eval_seeds,
            seed=args.seed,
        )
        distill_ag_lua_student(
            args.teacher,
            cfg,
            args.out_dir,
            init_student_ckpt=args.init_student,
            device_str=args.device,
            lib_path=lp,
        )
    else:
        train_ag_lua_ppo(
            args.run_name,
            init_ckpt=args.init_ckpt,
            enc_dim=args.enc_dim,
            hidden_dim=args.hidden_dim,
            gru_rank=args.gru_rank,
            qat_start_update=args.qat_start_update,
            allow_engine_fingerprint_mismatch=args.allow_fp_mismatch,
            out_dir=args.out_dir,
            total_steps=args.total_steps,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            rollout_len=args.rollout_len,
            lr=args.lr,
            lr_end=args.lr_end,
            critic_warmup_updates=args.critic_warmup,
            kl_init_coef=args.kl_init,
            kl_decay_frac=args.kl_decay_frac,
            step_penalty=args.step_penalty,
            col_stun_bonus=args.col_stun_bonus,
            leap_stun_bonus=args.leap_stun_bonus,
            ag_hit_pen=args.ag_hit_pen,
            diverse_loadouts=args.diverse_loadouts,
            loadout_preset=args.loadout_preset,
            exact_kit_frac=args.exact_kit_frac,
            rtt_mean_ms=args.rtt_mean,
            rtt_jitter_ms=args.rtt_jitter,
            rtt_min_ms=args.rtt_min,
            rtt_max_ms=args.rtt_max,
            eval_rtt_ms=args.eval_rtt,
            eval_rtt_jitter_ms=args.eval_rtt_jitter,
            eval_every=args.eval_every,
            eval_seeds=args.eval_seeds,
            stop_after_update=args.stop_after_update,
            resume_state=args.resume_state,
            seed=args.seed,
            device_str=args.device,
            lib_path=lp,
        )


if __name__ == "__main__":
    main()
