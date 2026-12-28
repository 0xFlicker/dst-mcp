"""Lua-Native `combat_v2` Student Actor-Critic (`CombatLuaStudent`) & Teacher->Student QAT Distillation.

Designed for 15 Hz (2-tick = 66.7 ms) or 10 Hz (3-tick = 100 ms) pure-Lua 5.1.4 `int8 RK`
client-side inference inside DST (`mod/scripts/dst_mcp/combat_lua_runtime.lua`) with 0 ms IPC lag:

- Two Workshop-ready student architectures (`OBS_DIM = 948`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 44`):
  1. `deepsets_gru` (`DeepSets d64/h128 + HardGRU`, `146,455` actor params, zero `math.exp` calls)
  2. `cross_attn_lr_gru` (`Lean d64/h128 1L-EgoCrossAttn + Low-Rank r=16 HardGRU`, `89,751` actor params)
- Strict slot permutation equivariance for dual pointer heads (`ATTACK_SLOT_0..15` at `20..=35` and
  `PICKUP_LOOT_0..7` at `36..=43`) and strict permutation invariance for `move`, `utility_verb`, and `value`.
- Hardware-exact per-row symmetric `int8` STE fake-quantization (`set_fake_int8(True)`) matching
  compiled Lua 5.1.4 `int8 RK` bytecode (`+/- 1..127` immediate operands) to `~1e-7`.
- Online DAgger + Forward-KL teacher-to-student distillation (`distill_lua_student`) supporting both
  `10 Hz` (`200±40 ms` RTT) and `15 Hz` / low-latency (`40–60 ms` RTT) QAT fine-tuning.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    GOAL_DIM,
    GOAL_OFFSET,
    HAZARD_BLOCK_DIM,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    LOOT_BLOCK_DIM,
    LOOT_FEAT_DIM,
    LOOT_OFFSET,
    MAX_HAZARDS,
    MAX_LOOT,
    MAX_MOBS,
    MOB_BLOCK_DIM,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_LOOT_KINDS,
    NUM_RAYS,
    NUM_SPECIES,
    NUM_UNIFIED_ANIMS,
    OBS_DIM,
    OBS_SCHEMA_VERSION,
    RAY_BLOCK_DIM,
    RAY_FEAT_DIM,
    RAY_OFFSET,
    SELF_DIM,
    SELF_OFFSET,
    UTILITY_VERBS,
    VERB_ACTIONS,
)
from .env import CombatSimConfig, CombatVecEnv
from .model import (
    CombatActorCritic,
    DEFAULT_SPECIES_PRIOR_IDS,
    _move_tensors_to_cpu,
    compute_move_causal_mask,
    configure_torch_fast,
    expand_obs_input_state_dict,
    fast_masked_eval,
    fast_masked_sample,
    forward_kl_masked,
    load_checkpoint,
    make_adam_fast,
    make_autocast,
    masked_logits,
    resize_species_embedding_state_dict,
)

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


class QEmbedding(nn.Embedding):
    """Embedding table with optional per-row symmetric `int8` STE QAT."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self.fake_int8: bool = False

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if self.fake_int8 else self.weight
        return F.embedding(idx, w)


class CircularRayEncoderQ(nn.Module):
    """Circular 1D CNN over 16 compass rays `[N, 16, 4]` expressed as exact 3-neighbor QLinears."""

    def __init__(self, in_ch: int = RAY_FEAT_DIM, conv_ch: int = 12, out_dim: int = 32) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.conv_ch = int(conv_ch)
        self.out_dim = int(out_dim)
        self.conv1 = QLinear(self.in_ch * 3, self.conv_ch)
        self.conv2 = QLinear(self.conv_ch * 3, self.conv_ch)
        self.proj = QLinear(self.conv_ch * NUM_RAYS, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim, eps=1e-5)

    @staticmethod
    def _gather_circ3(x: torch.Tensor) -> torch.Tensor:
        prev_x = torch.roll(x, shifts=1, dims=1)
        next_x = torch.roll(x, shifts=-1, dims=1)
        return torch.cat([prev_x, x, next_x], dim=-1)

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        h = hard_silu(self.conv1(self._gather_circ3(rays)))
        h = hard_silu(self.conv2(self._gather_circ3(h)))
        h = h.reshape(h.shape[0], -1)
        return hard_silu(self.norm(self.proj(h)))


class EgoCrossAttentionBlockQ(nn.Module):
    """1-Layer Pre-Norm Multi-Head Ego-Cross-Attention (`O(N)`, zero entity `Q` or entity FFN)."""

    def __init__(self, d_model: int = 64, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads

        self.norm1 = nn.LayerNorm(self.d_model, eps=1e-5)
        self.q_proj = QLinear(self.d_model, self.d_model)
        self.kv_proj = QLinear(self.d_model, 2 * self.d_model)
        self.out_proj = QLinear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model, eps=1e-5)
        self.ff1 = QLinear(self.d_model, self.d_model * ffn_mult)
        self.ff2 = QLinear(self.d_model * ffn_mult, self.d_model)

    def forward(self, tokens: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        N, S, D = tokens.shape
        h = self.norm1(tokens)
        q = self.q_proj(h[:, 0:1, :]).view(N, 1, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(h).view(N, S, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.float().masked_fill(~key_valid_mask.view(N, 1, 1, S), -1e9)
        weights = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn_out = torch.matmul(weights, v).transpose(1, 2).reshape(N, D)

        ego = tokens[:, 0, :] + self.out_proj(attn_out)
        ego = ego + self.ff2(hard_silu(self.ff1(self.norm2(ego))))
        return ego


class MaskedEntitySelfAttentionBlockQ(nn.Module):
    """1-Layer Pre-Norm Multi-Head Full Entity Self-Attention + hard_silu FFN (`int8` QAT).

    Matches `CombatActorCritic.MaskedEntityAttentionBlock` with `F.scaled_dot_product_attention`,
    zero positional encodings (strict slot permutation equivariance), and active-token pruning
    equivalence in pure Lua 5.1.4.
    """

    def __init__(self, d_model: int = 64, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.ffn_mult = int(ffn_mult)

        self.norm1 = nn.LayerNorm(self.d_model, eps=1e-5)
        self.qkv = QLinear(self.d_model, 3 * self.d_model)
        self.out_proj = QLinear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model, eps=1e-5)
        self.ff1 = QLinear(self.d_model, self.d_model * self.ffn_mult)
        self.ff2 = QLinear(self.d_model * self.ffn_mult, self.d_model)

    def forward(self, tokens: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        N, S, D = tokens.shape
        h = self.norm1(tokens)
        qkv = self.qkv(h).view(N, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = key_valid_mask.view(N, 1, 1, S)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(N, S, D)

        x = tokens + self.out_proj(attn_out)
        x = x + self.ff2(hard_silu(self.ff1(self.norm2(x))))
        return x * key_valid_mask.unsqueeze(-1).to(dtype=x.dtype)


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
# CombatLuaStudent (`deepsets_gru`, `cross_attn_lr_gru`, `self_attn_gru`)
# ---------------------------------------------------------------------------


class CombatLuaStudent(nn.Module):
    """Lua-Native `combat_v2` Student Actor-Critic (`deepsets_gru`, `cross_attn_lr_gru`, or `self_attn_gru`)."""

    def __init__(
        self,
        arch_variant: str = "deepsets_gru",
        *,
        obs_dim: int = OBS_DIM,
        d_model: int = 64,
        hidden_dim: Optional[int] = None,
        gru_rank: Optional[int] = None,
        num_heads: int = 4,
        ffn_mult: int = 2,
        ray_conv_ch: Optional[int] = None,
        ray_feat_dim: int = 32,
        species_emb_dim: int = 16,
        anim_emb_dim: int = 8,
        hazard_emb_dim: int = 8,
        loot_emb_dim: int = 6,
        ptr_dim: int = 32,
        num_species: int = NUM_SPECIES,
    ) -> None:
        super().__init__()
        if obs_dim != OBS_DIM:
            raise ValueError(f"CombatLuaStudent requires obs_dim={OBS_DIM}, got {obs_dim}")
        if arch_variant not in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
            raise ValueError(f"Unsupported arch_variant: {arch_variant!r}")
        if hidden_dim is None:
            hidden_dim = 192 if arch_variant == "self_attn_gru" else 128
        if gru_rank is None:
            gru_rank = 16 if arch_variant == "cross_attn_lr_gru" else 0
        if ray_conv_ch is None:
            ray_conv_ch = 16 if arch_variant == "self_attn_gru" else 12

        self.arch_variant = str(arch_variant)
        self.arch = f"lua_{self.arch_variant}"
        self.obs_dim = int(obs_dim)
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.gru_rank = int(gru_rank)
        self.num_heads = int(num_heads)
        self.ffn_mult = int(ffn_mult)
        self.ray_conv_ch = int(ray_conv_ch)
        self.ray_feat_dim = int(ray_feat_dim)
        self.species_emb_dim = int(species_emb_dim)
        self.anim_emb_dim = int(anim_emb_dim)
        self.hazard_emb_dim = int(hazard_emb_dim)
        self.loot_emb_dim = int(loot_emb_dim)
        self.ptr_dim = int(ptr_dim)
        self.num_species = int(num_species)
        self.use_gru = True

        # 1. Circular Ray Encoder
        self.ray_encoder = CircularRayEncoderQ(
            in_ch=RAY_FEAT_DIM, conv_ch=self.ray_conv_ch, out_dim=self.ray_feat_dim
        )

        # 2. 1-Layer Token Encoders (LayerNorm + hard_silu)
        ego_in_dim = SELF_DIM + GOAL_DIM + self.ray_feat_dim
        self.ego_lin = QLinear(ego_in_dim, self.d_model)
        self.ego_ln = nn.LayerNorm(self.d_model, eps=1e-5)

        self.species_emb = QEmbedding(self.num_species, self.species_emb_dim)
        self.anim_emb = QEmbedding(NUM_UNIFIED_ANIMS, self.anim_emb_dim)
        mob_in_dim = (MOB_FEAT_DIM - 2) + self.species_emb_dim + self.anim_emb_dim
        self.mob_lin = QLinear(mob_in_dim, self.d_model)
        self.mob_ln = nn.LayerNorm(self.d_model, eps=1e-5)

        self.hazard_emb = QEmbedding(NUM_HAZARD_KINDS, self.hazard_emb_dim)
        haz_in_dim = (HAZARD_FEAT_DIM - 2) + self.hazard_emb_dim
        self.haz_lin = QLinear(haz_in_dim, self.d_model)
        self.haz_ln = nn.LayerNorm(self.d_model, eps=1e-5)

        self.loot_emb = QEmbedding(NUM_LOOT_KINDS, self.loot_emb_dim)
        loot_in_dim = (LOOT_FEAT_DIM - 2) + self.loot_emb_dim
        self.loot_lin = QLinear(loot_in_dim, self.d_model)
        self.loot_ln = nn.LayerNorm(self.d_model, eps=1e-5)

        # 3. Entity Aggregation (DeepSets Mean+Max OR 1L Ego-Cross-Attn OR 1L Full Entity Self-Attn)
        self.ds_proj: Optional[QLinear] = None
        self.cross_attn: Optional[EgoCrossAttentionBlockQ] = None
        self.self_attn: Optional[MaskedEntitySelfAttentionBlockQ] = None
        self.pool_query: Optional[QLinear] = None
        if self.arch_variant == "deepsets_gru":
            self.ds_proj = QLinear(2 * self.d_model, self.d_model)
        elif self.arch_variant == "cross_attn_lr_gru":
            self.cross_attn = EgoCrossAttentionBlockQ(
                d_model=self.d_model, num_heads=self.num_heads, ffn_mult=self.ffn_mult
            )
        else:
            self.self_attn = MaskedEntitySelfAttentionBlockQ(
                d_model=self.d_model, num_heads=self.num_heads, ffn_mult=self.ffn_mult
            )
            self.pool_query = QLinear(self.d_model, self.d_model)
        self.pool_ln = nn.LayerNorm(self.d_model, eps=1e-5)

        # 4. Temporal Hard-Gate GRU (dense or low-rank)
        self.gru_cell = HardGRUCellQ(
            input_dim=2 * self.d_model,
            hidden_dim=self.hidden_dim,
            gru_rank=self.gru_rank,
        )

        # 5. Factored Dual-Pointer Actor Heads
        self.move_head = QLinear(self.hidden_dim, MOVE_ACTIONS)
        self.utility_verb_head = QLinear(self.hidden_dim, UTILITY_VERBS)
        self.ptr_query = QLinear(self.hidden_dim, self.ptr_dim)
        self.ptr_key = QLinear(self.d_model, self.ptr_dim)
        self.ptr_bias = nn.Parameter(torch.zeros(1))
        self.loot_ptr_query = QLinear(self.hidden_dim, self.ptr_dim)
        self.loot_ptr_key = QLinear(self.d_model, self.ptr_dim)
        self.loot_ptr_bias = nn.Parameter(torch.zeros(1))

        # 6. Critic head (training/PPO/distillation only — omitted from Lua export!)
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        if self.self_attn is not None:
            _ortho_init(self.self_attn.qkv, gain=1.0)
            _ortho_init(self.self_attn.out_proj, gain=1.0)
        if self.pool_query is not None:
            _ortho_init(self.pool_query, gain=1.0)
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.utility_verb_head, gain=0.01)
        _ortho_init(self.ptr_query, gain=0.1)
        _ortho_init(self.ptr_key, gain=0.1)
        _ortho_init(self.loot_ptr_query, gain=0.1)
        _ortho_init(self.loot_ptr_key, gain=0.1)
        _ortho_init(self.value_head[2], gain=1.0)

    def set_fake_int8(self, enabled: bool) -> None:
        for mod in self.modules():
            if isinstance(mod, (QLinear, QEmbedding)):
                mod.fake_int8 = bool(enabled)

    def is_fake_int8(self) -> bool:
        return bool(self.move_head.fake_int8)

    def actor_param_count(self) -> int:
        val_p = sum(p.numel() for p in self.value_head.parameters())
        return sum(p.numel() for p in self.parameters()) - val_p

    def config_dict(self) -> dict[str, Any]:
        return {
            "arch_variant": self.arch_variant,
            "obs_dim": self.obs_dim,
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "gru_rank": self.gru_rank,
            "num_heads": self.num_heads,
            "ffn_mult": self.ffn_mult,
            "ray_conv_ch": self.ray_conv_ch,
            "ray_feat_dim": self.ray_feat_dim,
            "species_emb_dim": self.species_emb_dim,
            "anim_emb_dim": self.anim_emb_dim,
            "hazard_emb_dim": self.hazard_emb_dim,
            "loot_emb_dim": self.loot_emb_dim,
            "ptr_dim": self.ptr_dim,
        }

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def _encode_flat(
        self, obs_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = obs_flat.shape[0]
        self_state = obs_flat[:, SELF_OFFSET : SELF_OFFSET + SELF_DIM]
        goal_cond = obs_flat[:, GOAL_OFFSET : GOAL_OFFSET + GOAL_DIM]
        mobs = obs_flat[:, MOB_OFFSET : MOB_OFFSET + MOB_BLOCK_DIM].view(N, MAX_MOBS, MOB_FEAT_DIM)
        hazards = obs_flat[:, HAZARD_OFFSET : HAZARD_OFFSET + HAZARD_BLOCK_DIM].view(
            N, MAX_HAZARDS, HAZARD_FEAT_DIM
        )
        loot = obs_flat[:, LOOT_OFFSET : LOOT_OFFSET + LOOT_BLOCK_DIM].view(
            N, MAX_LOOT, LOOT_FEAT_DIM
        )
        rays = obs_flat[:, RAY_OFFSET : RAY_OFFSET + RAY_BLOCK_DIM].view(N, NUM_RAYS, RAY_FEAT_DIM)

        ray_feat = self.ray_encoder(rays)
        ego_enc = hard_silu(self.ego_ln(self.ego_lin(torch.cat([self_state, goal_cond, ray_feat], dim=-1))))

        mob_valid = mobs[:, :, 0] > 0.5
        species_id = torch.floor(mobs[:, :, 1] + 0.5).long().clamp(0, self.num_species - 1)
        anim_id = mobs[:, :, 16:26].argmax(dim=-1)
        mob_cont = mobs[:, :, 2:MOB_FEAT_DIM]
        mob_in = torch.cat([mob_cont, self.species_emb(species_id), self.anim_emb(anim_id)], dim=-1)
        mob_tok = hard_silu(self.mob_ln(self.mob_lin(mob_in))) * mob_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        haz_valid = hazards[:, :, 0] > 0.5
        kind_id = torch.floor(hazards[:, :, 1] + 0.5).long().clamp(0, NUM_HAZARD_KINDS - 1)
        haz_cont = hazards[:, :, 2:HAZARD_FEAT_DIM]
        haz_in = torch.cat([haz_cont, self.hazard_emb(kind_id)], dim=-1)
        haz_tok = hard_silu(self.haz_ln(self.haz_lin(haz_in))) * haz_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        loot_valid = loot[:, :, 0] > 0.5
        loot_kind_id = torch.floor(loot[:, :, 1] + 0.5).long().clamp(0, NUM_LOOT_KINDS - 1)
        loot_cont = loot[:, :, 2:LOOT_FEAT_DIM]
        loot_in = torch.cat([loot_cont, self.loot_emb(loot_kind_id)], dim=-1)
        loot_tok = hard_silu(self.loot_ln(self.loot_lin(loot_in))) * loot_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        ent_tok = torch.cat([mob_tok, haz_tok, loot_tok], dim=1)
        ent_valid = torch.cat([mob_valid, haz_valid, loot_valid], dim=1)

        if self.arch_variant == "deepsets_gru":
            assert self.ds_proj is not None
            ent_f = ent_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)
            cnt = ent_f.sum(dim=1).clamp_min(1.0)
            has_ent = ent_valid.any(dim=1, keepdim=True).to(dtype=ego_enc.dtype)
            mean_ent = (ent_tok * ent_f).sum(dim=1) / cnt
            neg_inf = torch.full_like(ent_tok, -1e30)
            max_ent = torch.where(ent_valid.unsqueeze(-1), ent_tok, neg_inf).amax(dim=1)
            max_ent = torch.where(ent_valid.any(dim=1, keepdim=True), max_ent, torch.zeros_like(max_ent))
            ds_out = self.ds_proj(torch.cat([mean_ent, max_ent], dim=-1)) * has_ent
            ego_summary = self.pool_ln(ego_enc + ds_out)
        elif self.arch_variant == "cross_attn_lr_gru":
            assert self.cross_attn is not None
            tokens = torch.cat([ego_enc.unsqueeze(1), ent_tok], dim=1)
            ego_valid = torch.ones((N, 1), dtype=torch.bool, device=obs_flat.device)
            key_valid = torch.cat([ego_valid, ent_valid], dim=1)
            ego_ctx = self.cross_attn(tokens, key_valid)
            ego_summary = self.pool_ln(ego_ctx)
        else:
            assert self.self_attn is not None and self.pool_query is not None
            tokens = torch.cat([ego_enc.unsqueeze(1), ent_tok], dim=1)
            ego_valid = torch.ones((N, 1), dtype=torch.bool, device=obs_flat.device)
            key_valid = torch.cat([ego_valid, ent_valid], dim=1)
            tokens = self.self_attn(tokens, key_valid)

            ego_ctx = tokens[:, 0]
            mob_tok = tokens[:, 1 : 1 + MAX_MOBS]
            loot_start = 1 + MAX_MOBS + MAX_HAZARDS
            loot_tok = tokens[:, loot_start : loot_start + MAX_LOOT]
            ent_ctx = tokens[:, 1:]

            q_pool = self.pool_query(ego_ctx).unsqueeze(1)
            scores = torch.matmul(q_pool, ent_ctx.transpose(-1, -2)).squeeze(1) / math.sqrt(self.d_model)
            scores = scores.float().masked_fill(~ent_valid, -1e9)
            has_any = ent_valid.any(dim=-1, keepdim=True)
            weights = F.softmax(scores, dim=-1) * has_any.to(dtype=torch.float32)
            pooled = torch.matmul(weights.to(dtype=ent_ctx.dtype).unsqueeze(1), ent_ctx).squeeze(1)
            ego_summary = self.pool_ln(ego_ctx + pooled)

        ego_fused = torch.cat([ego_enc, ego_summary], dim=-1)
        return ego_fused, mob_tok, loot_tok

    def _heads_from_hidden(
        self,
        h_feat: torch.Tensor,
        mob_tok: torch.Tensor,
        loot_tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        move_logits = self.move_head(h_feat)
        util_logits = self.utility_verb_head(h_feat)
        scale = math.sqrt(self.ptr_dim)
        q_ptr = self.ptr_query(h_feat)
        k_ptr = self.ptr_key(mob_tok)
        atk_ptr_logits = (
            torch.einsum("...d,...kd->...k", q_ptr.float(), k_ptr.float()) / scale
            + self.ptr_bias.float()
        )
        q_loot = self.loot_ptr_query(h_feat)
        k_loot = self.loot_ptr_key(loot_tok)
        loot_ptr_logits = (
            torch.einsum("...d,...jd->...j", q_loot.float(), k_loot.float()) / scale
            + self.loot_ptr_bias.float()
        )
        verb_logits = torch.cat([util_logits.float(), atk_ptr_logits, loot_ptr_logits], dim=-1)
        value = self.value_head(h_feat).squeeze(-1)
        return move_logits.float(), verb_logits, value.float()

    def forward_step(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ego_fused, mob_tok, loot_tok = self._encode_flat(obs)
        if hidden is None:
            h_prev = torch.zeros((obs.shape[0], self.hidden_dim), dtype=torch.float32, device=obs.device)
        else:
            h_prev = hidden.squeeze(0).float()
        h_new = self.gru_cell(ego_fused.float(), h_prev)
        move_logits, verb_logits, value = self._heads_from_hidden(h_new, mob_tok, loot_tok)
        return move_logits, verb_logits, value, h_new.unsqueeze(0)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        prev_dones_seq: Optional[torch.Tensor] = None,
        init_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence forward `[T, B, 948]` with exact done-boundary GRU resets."""
        T, B, _ = obs_seq.shape
        ego_fused, mob_tok, loot_tok = self._encode_flat(obs_seq.reshape(T * B, self.obs_dim))
        ego_seq = ego_fused.view(T, B, -1).float()
        mob_seq = mob_tok.view(T, B, MAX_MOBS, self.d_model)
        loot_seq = loot_tok.view(T, B, MAX_LOOT, self.d_model)

        h = (
            init_h.squeeze(0).float()
            if init_h is not None
            else torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=obs_seq.device)
        )
        h_seq, h = self.gru_cell.forward_sequence(ego_seq, h, prev_dones_seq)
        move_logits, verb_logits, values = self._heads_from_hidden(h_seq, mob_seq, loot_seq)
        return move_logits, verb_logits, values, h.unsqueeze(0)

    @torch.no_grad()
    def act_inference(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_logits, v_logits, val, next_h = self.forward_step(obs, hidden)
        m_act, _ = fast_masked_sample(m_logits, move_mask, deterministic=deterministic, temperature=temperature)
        v_act, _ = fast_masked_sample(v_logits, verb_mask, deterministic=deterministic, temperature=temperature)
        return m_act, v_act, next_h, v_logits, val

    @torch.no_grad()
    def rollout_step(
        self,
        obs: torch.Tensor,
        move_mask: torch.Tensor,
        verb_mask: torch.Tensor,
        hidden: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_logits, v_logits, val, next_h = self.forward_step(obs, hidden)
        m_act, m_lp = fast_masked_sample(m_logits, move_mask, deterministic=False)
        v_act, v_lp = fast_masked_sample(v_logits, verb_mask, deterministic=False)
        m_causal = compute_move_causal_mask(obs, v_act)
        return m_act, v_act, v_lp + m_causal * m_lp, val, next_h

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        prev_dones_seq: torch.Tensor,
        move_mask_seq: torch.Tensor,
        verb_mask_seq: torch.Tensor,
        move_act_seq: torch.Tensor,
        verb_act_seq: torch.Tensor,
        init_h: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_logits, v_logits, values, _ = self.forward_sequence(obs_seq, prev_dones_seq, init_h)
        m_lp, ent_move, _ = fast_masked_eval(m_logits, move_act_seq, move_mask_seq)
        v_lp, ent_verb, _ = fast_masked_eval(v_logits, verb_act_seq, verb_mask_seq)
        m_causal = compute_move_causal_mask(obs_seq, verb_act_seq)
        return v_lp + m_causal * m_lp, ent_move * m_causal, ent_verb, values, m_logits, v_logits

    @torch.no_grad()
    def unbury_verb_biases(self, min_bias: float = -1.5) -> int:
        b = self.utility_verb_head.bias
        mask = b < min_bias
        count = int(mask.sum().item())
        if count > 0:
            b.data = torch.where(mask, torch.full_like(b, min_bias), b.data)
        if float(self.ptr_bias.item()) < min_bias:
            self.ptr_bias.data.fill_(min_bias)
            count += 1
        if float(self.loot_ptr_bias.item()) < min_bias:
            self.loot_ptr_bias.data.fill_(min_bias)
            count += 1
        return count


# ---------------------------------------------------------------------------
# Schema-Locked Student Checkpoints
# ---------------------------------------------------------------------------


def _cpu_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in state_dict.items()}


def save_lua_student_checkpoint(
    path: Path | str,
    student: CombatLuaStudent,
    metadata: Optional[dict[str, Any]] = None,
    *,
    training_state: Optional[dict[str, Any]] = None,
    obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> None:
    """Atomically save a schema-locked `CombatLuaStudent` checkpoint (`.tmp` -> `replace`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "kind": "combat_lua_student",
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "obs_schema_hash": int(obs_schema_hash),
        "engine_fingerprint": int(engine_fingerprint),
        "obs_dim": OBS_DIM,
        "move_actions": MOVE_ACTIONS,
        "verb_actions": VERB_ACTIONS,
        "num_species": int(student.num_species),
        "num_hazard_kinds": NUM_HAZARD_KINDS,
        "num_loot_kinds": NUM_LOOT_KINDS,
        "num_unified_anims": NUM_UNIFIED_ANIMS,
        "fake_int8": student.is_fake_int8(),
        "student_config": student.config_dict(),
        "state_dict": _cpu_state_dict(student.state_dict()),
        "metadata": dict(metadata or {}),
    }
    if training_state is not None:
        payload["training_state"] = _move_tensors_to_cpu(training_state)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def _validate_lua_student_ckpt(
    ckpt: dict[str, Any],
    path: Path | str,
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    allow_obs_schema_mismatch: bool = False,
    allow_engine_fingerprint_mismatch: bool = False,
    allow_obs_expand: bool = False,
) -> None:
    if ckpt.get("kind") != "combat_lua_student":
        raise RuntimeError(f"Checkpoint {path} is not a combat_lua_student checkpoint (kind={ckpt.get('kind')!r})")
    if ckpt.get("obs_schema_version") != OBS_SCHEMA_VERSION:
        raise RuntimeError(
            f"Checkpoint {path} schema version mismatch: "
            f"{ckpt.get('obs_schema_version')!r} != {OBS_SCHEMA_VERSION!r}"
        )
    ckpt_obs_dim = ckpt.get("obs_dim")
    obs_dim_ok = ckpt_obs_dim == OBS_DIM or (allow_obs_expand and ckpt_obs_dim == 948 and OBS_DIM == 965)
    if (
        (not obs_dim_ok)
        or ckpt.get("move_actions") != MOVE_ACTIONS
        or ckpt.get("verb_actions") != VERB_ACTIONS
    ):
        raise RuntimeError(f"Checkpoint {path} obs/action dims mismatch")
    if (not allow_obs_schema_mismatch) and (not (allow_obs_expand and ckpt_obs_dim != OBS_DIM)):
        if ckpt.get("obs_schema_hash") != int(expected_obs_schema_hash):
            raise RuntimeError(
                f"Checkpoint {path} obs_schema_hash mismatch: "
                f"{ckpt.get('obs_schema_hash')} != 0x{int(expected_obs_schema_hash):016x}"
            )
    if (not allow_engine_fingerprint_mismatch) and (not (allow_obs_expand and ckpt_obs_dim != OBS_DIM)):
        if ckpt.get("engine_fingerprint") != int(expected_engine_fingerprint):
            raise RuntimeError(
                f"Checkpoint {path} engine_fingerprint mismatch: "
                f"{ckpt.get('engine_fingerprint')} != 0x{int(expected_engine_fingerprint):016x}"
            )


def load_lua_student_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    allow_obs_schema_mismatch: bool = False,
    allow_engine_fingerprint_mismatch: bool = False,
    allow_species_resize: bool = False,
    allow_obs_expand: bool = False,
    target_num_species: Optional[int] = None,
    species_prior_ids: Sequence[int] = DEFAULT_SPECIES_PRIOR_IDS,
) -> tuple[CombatLuaStudent, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    _validate_lua_student_ckpt(
        ckpt,
        path,
        expected_obs_schema_hash=expected_obs_schema_hash,
        expected_engine_fingerprint=expected_engine_fingerprint,
        allow_obs_schema_mismatch=allow_obs_schema_mismatch,
        allow_engine_fingerprint_mismatch=allow_engine_fingerprint_mismatch,
        allow_obs_expand=allow_obs_expand,
    )
    sd = dict(ckpt["state_dict"])
    ckpt_obs_dim = int(ckpt.get("obs_dim", OBS_DIM))
    expanded_obs_info: Optional[tuple[int, int]] = None
    if ckpt_obs_dim != OBS_DIM:
        sd, expanded_obs_info = expand_obs_input_state_dict(
            sd,
            ego_weight_key="ego_lin.weight",
            mob_weight_key="mob_lin.weight",
            old_obs_dim=ckpt_obs_dim,
            new_obs_dim=OBS_DIM,
        )
    ckpt_num_species = int(ckpt.get("num_species", sd["species_emb.weight"].shape[0]))
    eff_num_species = int(NUM_SPECIES if target_num_species is None else target_num_species)
    resized_info: Optional[tuple[int, int]] = None
    if ckpt_num_species != eff_num_species:
        if not (allow_species_resize or allow_obs_expand):
            raise RuntimeError(
                f"Checkpoint {path} num_species mismatch: {ckpt_num_species} != {eff_num_species} "
                "(pass allow_species_resize=True or allow_obs_expand=True for warm-start expansion)"
            )
        sd, old_v, new_v = resize_species_embedding_state_dict(
            sd, eff_num_species, prior_species_ids=species_prior_ids
        )
        resized_info = (old_v, new_v)
    cfg = dict(ckpt["student_config"])
    cfg.pop("num_species", None)
    cfg["obs_dim"] = OBS_DIM
    student = CombatLuaStudent(**cfg, num_species=eff_num_species)
    student.load_state_dict(sd)
    student.set_fake_int8(bool(ckpt.get("fake_int8", False)))
    meta = dict(ckpt.get("metadata") or {})
    meta["obs_schema_hash"] = int(ckpt["obs_schema_hash"])
    meta["engine_fingerprint"] = int(ckpt["engine_fingerprint"])
    meta["loaded_num_species"] = ckpt_num_species
    meta["loaded_obs_dim"] = ckpt_obs_dim
    if resized_info is not None:
        meta["resized_species_emb"] = resized_info
    if expanded_obs_info is not None:
        meta["expanded_obs_dim"] = expanded_obs_info
    return student.to(device), meta


def load_lua_student_checkpoint_with_training_state(
    path: Path | str,
    device: torch.device | str = "cpu",
    require_full: bool = False,
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> tuple[CombatLuaStudent, dict[str, Any], Optional[dict[str, Any]]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    _validate_lua_student_ckpt(
        ckpt,
        path,
        expected_obs_schema_hash=expected_obs_schema_hash,
        expected_engine_fingerprint=expected_engine_fingerprint,
    )
    ts = ckpt.get("training_state")
    if require_full and not isinstance(ts, dict):
        raise ValueError(
            f"Checkpoint {path} lacks training_state required for --resume; "
            f"use weights-only load for warm start."
        )
    ckpt_num_species = int(ckpt.get("num_species", ckpt["state_dict"]["species_emb.weight"].shape[0]))
    if ckpt_num_species != NUM_SPECIES:
        raise RuntimeError(
            f"Checkpoint {path} num_species mismatch on --resume: {ckpt_num_species} != {NUM_SPECIES}"
        )
    cfg = dict(ckpt["student_config"])
    cfg.pop("num_species", None)
    student = CombatLuaStudent(**cfg, num_species=ckpt_num_species)
    student.load_state_dict(ckpt["state_dict"])
    student.set_fake_int8(bool(ckpt.get("fake_int8", False)))
    meta = dict(ckpt.get("metadata") or {})
    meta["obs_schema_hash"] = int(ckpt["obs_schema_hash"])
    meta["engine_fingerprint"] = int(ckpt["engine_fingerprint"])
    meta["loaded_num_species"] = ckpt_num_species
    return student.to(device), meta, (dict(ts) if isinstance(ts, dict) else None)


# ---------------------------------------------------------------------------
# Teacher -> Student Online DAgger + Forward-KL + int8 QAT Distillation
# ---------------------------------------------------------------------------


@dataclass
class DistillConfig:
    arch_variant: str = "deepsets_gru"
    policy_hz: int = 15  # 15 Hz (40-60ms pure-Lua RTT) or 10 Hz (200+-40ms HTTP RTT)
    stage: int = 3
    num_envs: int = 64
    num_threads: int = 8
    rollout_steps: int = 64
    iters: int = 200
    qat_warmup_iters: int = 40
    lr: float = 1e-3
    lr_end: float = 1e-4
    temperature: float = 1.0
    value_coef: float = 0.25
    grad_clip: float = 1.0
    dagger_beta_start: float = 0.0  # 0.0 = pure teacher rollout -> anneal toward 1.0 (student rollout)
    dagger_beta_end: float = 0.85
    seed: int = 42
    rtt_mean_ms: Optional[float] = None
    rtt_jitter_ms: Optional[float] = None
    rtt_min_ms: Optional[float] = None
    rtt_max_ms: Optional[float] = None
    # Optional Auxiliary Human Demo BC/KL regularization (`r6`, gracefully disabled if unset/missing)
    human_demos_dir: Optional[str] = None
    human_bc_coef: float = 0.0
    human_bc_batch: int = 16
    human_bc_seq_len: int = 32
    human_bc_include_runs: tuple[str, ...] = ("human-beefalo_pair-axe-try2",)
    human_bc_label_smoothing: float = 0.02
    # Optional `rev 13` Glass-Cannon & hygiene shaping pass-through (strictly OFF by default!)
    glass_cannon_mode: Optional[bool] = None
    glass_cannon_hit_penalty: Optional[float] = None
    glass_cannon_zero_hit_bonus: Optional[float] = None
    glass_cannon_max_hits: Optional[int] = None
    swap_thrash_penalty: Optional[float] = None
    craft_waste_penalty: Optional[float] = None

    def resolved_sim_config(self) -> CombatSimConfig:
        if self.policy_hz == 15:
            # Pure-Lua native client RPC RTT (~1.5-2 DST ticks = 40..60 ms, zero QueryServer IPC lag!)
            rtt_mean = 50.0 if self.rtt_mean_ms is None else float(self.rtt_mean_ms)
            rtt_jit = 10.0 if self.rtt_jitter_ms is None else float(self.rtt_jitter_ms)
            rtt_min = 40.0 if self.rtt_min_ms is None else float(self.rtt_min_ms)
            rtt_max = 60.0 if self.rtt_max_ms is None else float(self.rtt_max_ms)
        elif self.policy_hz == 10:
            rtt_mean = 210.0 if self.rtt_mean_ms is None else float(self.rtt_mean_ms)
            rtt_jit = 70.0 if self.rtt_jitter_ms is None else float(self.rtt_jitter_ms)
            rtt_min = 140.0 if self.rtt_min_ms is None else float(self.rtt_min_ms)
            rtt_max = 290.0 if self.rtt_max_ms is None else float(self.rtt_max_ms)
        else:
            raise ValueError(f"Unsupported policy_hz={self.policy_hz}; expected 10 or 15")
        kw: dict[str, Any] = {
            "stage": int(self.stage),
            "split": "train",
            "auto_reset": True,
            "randomize": True,
            "rtt_mean_ms": rtt_mean,
            "rtt_jitter_ms": rtt_jit,
            "rtt_min_ms": rtt_min,
            "rtt_max_ms": rtt_max,
            "glass_cannon_mode": self.glass_cannon_mode,
            "glass_cannon_hit_penalty": self.glass_cannon_hit_penalty,
            "glass_cannon_zero_hit_bonus": self.glass_cannon_zero_hit_bonus,
            "glass_cannon_max_hits": self.glass_cannon_max_hits,
            "swap_thrash_penalty": self.swap_thrash_penalty,
            "craft_waste_penalty": self.craft_waste_penalty,
        }
        # Wire `ticks_per_step` automatically once `CombatSimConfig` exposes it (post-rev 11).
        if any(f.name == "ticks_per_step" for f in dataclasses.fields(CombatSimConfig)):
            kw["ticks_per_step"] = 2 if self.policy_hz == 15 else 3
        return CombatSimConfig(**kw)


def distill_step_on_batch(
    student: CombatLuaStudent,
    optimizer: torch.optim.Optimizer,
    *,
    obs_seq: torch.Tensor,
    prev_dones_seq: torch.Tensor,
    move_mask_seq: torch.Tensor,
    verb_mask_seq: torch.Tensor,
    teacher_move_logits: torch.Tensor,
    teacher_verb_logits: torch.Tensor,
    teacher_values: torch.Tensor,
    student_init_h: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    value_coef: float = 0.25,
    grad_clip: float = 1.0,
    human_batch: Optional[Any] = None,
    human_bc_coef: float = 0.0,
    human_bc_label_smoothing: float = 0.02,
) -> tuple[dict[str, float], torch.Tensor]:
    """Run one masked Forward-KL + value (+ optional human demo BC) distillation step on `[T, B, OBS_DIM]`."""
    temp = max(float(temperature), 1e-3)
    s_m, s_v, s_val, next_h = student.forward_sequence(obs_seq, prev_dones_seq, student_init_h)

    with torch.no_grad():
        t_v_act = masked_logits(teacher_verb_logits, verb_mask_seq).argmax(dim=-1)
        m_causal = compute_move_causal_mask(obs_seq, t_v_act)

    kl_m_raw = forward_kl_masked(teacher_move_logits / temp, s_m / temp, move_mask_seq)
    kl_m = (kl_m_raw * m_causal).sum() / m_causal.sum().clamp_min(1.0)
    kl_v = forward_kl_masked(teacher_verb_logits / temp, s_v / temp, verb_mask_seq).mean()
    val_loss = F.mse_loss(s_val, teacher_values.detach())
    loss = (kl_m + kl_v) * (temp * temp) + float(value_coef) * val_loss

    hbc_metrics: dict[str, float] = {}
    if human_batch is not None and float(human_bc_coef) > 0.0:
        from .human_demos import compute_human_bc_loss

        hbc_loss, hbc_metrics = compute_human_bc_loss(
            student,
            human_batch,
            label_smoothing=float(human_bc_label_smoothing),
            use_bf16=False,
        )
        loss = loss + float(human_bc_coef) * hbc_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(student.parameters(), float(grad_clip)).item())
    optimizer.step()

    with torch.no_grad():
        t_m_act = masked_logits(teacher_move_logits, move_mask_seq).argmax(dim=-1)
        s_m_act = masked_logits(s_m, move_mask_seq).argmax(dim=-1)
        s_v_act = masked_logits(s_v, verb_mask_seq).argmax(dim=-1)
        m_acc = ((s_m_act == t_m_act).float() * m_causal).sum() / m_causal.sum().clamp_min(1.0)
        v_acc = (s_v_act == t_v_act).float().mean()

    metrics = {
        "loss": float(loss.item()),
        "kl_move": float(kl_m.item()),
        "kl_verb": float(kl_v.item()),
        "val_loss": float(val_loss.item()),
        "move_agree": float(m_acc.item()),
        "verb_agree": float(v_acc.item()),
        "grad_norm": grad_norm,
    }
    if hbc_metrics:
        metrics["human_bc_loss"] = hbc_metrics["bc_loss"]
        metrics["human_bc_move_acc"] = hbc_metrics["bc_move_acc"]
        metrics["human_bc_verb_acc"] = hbc_metrics["bc_verb_acc"]
    return metrics, next_h.detach()


def distill_lua_student(
    teacher: CombatActorCritic,
    student: CombatLuaStudent,
    cfg: DistillConfig,
    *,
    out_ckpt: Optional[Path | str] = None,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Online DAgger + Forward-KL + int8 QAT (+ optional auxiliary human BC) distillation."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    use_bf16 = configure_torch_fast(dev)
    teacher = teacher.to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = student.to(dev).train()
    optimizer = make_adam_fast(student.parameters(), lr=cfg.lr, device=dev)

    human_batcher = None
    if cfg.human_demos_dir and float(cfg.human_bc_coef) > 0.0:
        from .human_demos import HumanDemoBatcher, load_human_demo_dataset

        eps = load_human_demo_dataset(
            Path(cfg.human_demos_dir),
            verdicts=("keep",),
            include_run_ids=cfg.human_bc_include_runs,
        )
        if eps:
            human_batcher = HumanDemoBatcher(
                eps,
                seq_len=int(cfg.human_bc_seq_len),
                batch_size=int(cfg.human_bc_batch),
                device=dev,
                seed=int(cfg.seed) + 777,
            )

    sim_cfg = cfg.resolved_sim_config()
    env = CombatVecEnv(
        num_envs=cfg.num_envs,
        num_threads=cfg.num_threads,
        config=sim_cfg,
    )
    rng = np.random.default_rng(cfg.seed)
    history: list[dict[str, float]] = []

    try:
        reset_seeds = np.arange(cfg.seed, cfg.seed + cfg.num_envs, dtype=np.uint64)
        obs_np, mm_np, vm_np = env.reset(reset_seeds)
        t_h = teacher.init_hidden(cfg.num_envs, dev)
        s_h = student.init_hidden(cfg.num_envs, dev)
        prev_dones_np = np.zeros((cfg.num_envs,), dtype=np.float32)

        for it in range(1, cfg.iters + 1):
            t0 = time.perf_counter()
            frac = (it - 1) / max(cfg.iters - 1, 1)
            lr_now = cfg.lr + (cfg.lr_end - cfg.lr) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            beta = cfg.dagger_beta_start + (cfg.dagger_beta_end - cfg.dagger_beta_start) * frac
            qat_on = it > cfg.qat_warmup_iters
            student.set_fake_int8(qat_on)

            T = int(cfg.rollout_steps)
            B = int(cfg.num_envs)
            obs_buf = torch.empty((T, B, OBS_DIM), dtype=torch.float32, device=dev)
            pd_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
            mm_buf = torch.empty((T, B, MOVE_ACTIONS), dtype=torch.uint8, device=dev)
            vm_buf = torch.empty((T, B, VERB_ACTIONS), dtype=torch.uint8, device=dev)
            tm_buf = torch.empty((T, B, MOVE_ACTIONS), dtype=torch.float32, device=dev)
            tv_buf = torch.empty((T, B, VERB_ACTIONS), dtype=torch.float32, device=dev)
            tval_buf = torch.empty((T, B), dtype=torch.float32, device=dev)

            s_init_h = s_h.detach().clone()

            with torch.no_grad():
                for step_i in range(T):
                    obs_t = torch.from_numpy(obs_np).to(dev, non_blocking=True)
                    mm_t = torch.from_numpy(mm_np).to(dev, non_blocking=True)
                    vm_t = torch.from_numpy(vm_np).to(dev, non_blocking=True)
                    pd_t = torch.from_numpy(prev_dones_np).to(dev, non_blocking=True)

                    if t_h is not None:
                        t_h = t_h * (1.0 - pd_t).view(1, B, 1)
                    s_h = s_h * (1.0 - pd_t).view(1, B, 1)

                    with make_autocast(dev, use_bf16):
                        tm_l, tv_l, tval, t_h = teacher.forward_step(obs_t, t_h)
                        sm_l, sv_l, _, s_h = student.forward_step(obs_t, s_h)

                    obs_buf[step_i] = obs_t
                    pd_buf[step_i] = pd_t
                    mm_buf[step_i] = mm_t
                    vm_buf[step_i] = vm_t
                    tm_buf[step_i] = tm_l
                    tv_buf[step_i] = tv_l
                    tval_buf[step_i] = tval

                    use_student = (rng.random(B) < beta)
                    t_m_act, _ = fast_masked_sample(tm_l, mm_t, deterministic=False)
                    t_v_act, _ = fast_masked_sample(tv_l, vm_t, deterministic=False)
                    s_m_act, _ = fast_masked_sample(sm_l, mm_t, deterministic=False)
                    s_v_act, _ = fast_masked_sample(sv_l, vm_t, deterministic=False)
                    us_t = torch.from_numpy(use_student).to(dev)
                    act_m = torch.where(us_t, s_m_act, t_m_act).cpu().numpy().astype(np.uint8)
                    act_v = torch.where(us_t, s_v_act, t_v_act).cpu().numpy().astype(np.uint8)

                    obs_np, mm_np, vm_np, _, dones_np, _ = env.step(act_m, act_v, collect_infos=False)
                    prev_dones_np = dones_np.astype(np.float32)

            hbatch = human_batcher.sample() if human_batcher is not None else None
            metrics, _ = distill_step_on_batch(
                student,
                optimizer,
                obs_seq=obs_buf,
                prev_dones_seq=pd_buf,
                move_mask_seq=mm_buf,
                verb_mask_seq=vm_buf,
                teacher_move_logits=tm_buf,
                teacher_verb_logits=tv_buf,
                teacher_values=tval_buf,
                student_init_h=s_init_h,
                temperature=cfg.temperature,
                value_coef=cfg.value_coef,
                grad_clip=cfg.grad_clip,
                human_batch=hbatch,
                human_bc_coef=float(cfg.human_bc_coef),
                human_bc_label_smoothing=float(cfg.human_bc_label_smoothing),
            )
            metrics["iter"] = float(it)
            metrics["qat"] = 1.0 if qat_on else 0.0
            metrics["beta"] = float(beta)
            metrics["iter_s"] = time.perf_counter() - t0
            history.append(metrics)
    finally:
        env.close()

    summary = {
        "arch_variant": student.arch_variant,
        "policy_hz": cfg.policy_hz,
        "sim_ticks_per_step": int(getattr(sim_cfg, "ticks_per_step", 3) or 3),
        "rtt_range_ms": [sim_cfg.rtt_min_ms, sim_cfg.rtt_max_ms],
        "actor_params": student.actor_param_count(),
        "fake_int8": student.is_fake_int8(),
        "human_bc_enabled": human_batcher is not None,
        "iters": len(history),
        "final_metrics": history[-1] if history else {},
    }
    if out_ckpt is not None:
        save_lua_student_checkpoint(out_ckpt, student, metadata=summary)
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Distill a combat_v2 CombatActorCritic teacher into a pure-Lua int8 RK CombatLuaStudent."
    )
    parser.add_argument("--teacher", type=Path, required=True, help="Path to trained CombatActorCritic .pt checkpoint")
    parser.add_argument("--init-student", type=Path, default=None, help="Optional warm-start student .pt checkpoint")
    parser.add_argument("--allow-obs-expand", action="store_true", help="Allow safe 948->965 zero-column warm-start expansion")
    parser.add_argument("--out", type=Path, required=True, help="Output student .pt checkpoint path")
    parser.add_argument("--arch", choices=("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"), default="self_attn_gru")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--gru-rank", type=int, default=None)
    parser.add_argument("--ffn-mult", type=int, default=2)
    parser.add_argument("--hz", type=int, choices=(10, 15), default=15)
    parser.add_argument("--stage", type=int, default=3)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--qat-warmup", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--human-demos-dir", type=str, default=None)
    parser.add_argument("--human-bc-coef", type=float, default=0.0)
    parser.add_argument("--human-bc-batch", type=int, default=16)
    parser.add_argument("--human-bc-seq-len", type=int, default=32)
    parser.add_argument("--human-bc-include-runs", type=str, default="human-beefalo_pair-axe-try2")
    parser.add_argument("--glass-cannon", action="store_true")
    parser.add_argument("--glass-cannon-hit-penalty", type=float, default=None)
    parser.add_argument("--glass-cannon-zero-hit-bonus", type=float, default=None)
    parser.add_argument("--glass-cannon-max-hits", type=int, default=None)
    parser.add_argument("--swap-thrash-penalty", type=float, default=None)
    parser.add_argument("--craft-waste-penalty", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    teacher, _ = load_checkpoint(
        args.teacher,
        device="cpu",
        allow_engine_fingerprint_mismatch=bool(args.allow_obs_expand),
        allow_obs_expand=bool(args.allow_obs_expand),
    )
    if args.init_student is not None:
        student, _ = load_lua_student_checkpoint(
            args.init_student,
            device="cpu",
            allow_engine_fingerprint_mismatch=bool(args.allow_obs_expand),
            allow_obs_expand=bool(args.allow_obs_expand),
        )
    else:
        student = CombatLuaStudent(
            arch_variant=args.arch,
            d_model=args.d_model,
            hidden_dim=args.hidden_dim,
            gru_rank=args.gru_rank,
            ffn_mult=args.ffn_mult,
        )
    inc_runs = tuple(r.strip() for r in str(args.human_bc_include_runs or "").split(",") if r.strip())
    cfg = DistillConfig(
        arch_variant=student.arch_variant,
        policy_hz=args.hz,
        stage=args.stage,
        num_envs=args.envs,
        num_threads=args.threads,
        rollout_steps=args.steps,
        iters=args.iters,
        qat_warmup_iters=args.qat_warmup,
        lr=args.lr,
        seed=args.seed,
        human_demos_dir=args.human_demos_dir,
        human_bc_coef=args.human_bc_coef,
        human_bc_batch=args.human_bc_batch,
        human_bc_seq_len=args.human_bc_seq_len,
        human_bc_include_runs=inc_runs,
        glass_cannon_mode=True if args.glass_cannon else None,
        glass_cannon_hit_penalty=args.glass_cannon_hit_penalty,
        glass_cannon_zero_hit_bonus=args.glass_cannon_zero_hit_bonus,
        glass_cannon_max_hits=args.glass_cannon_max_hits,
        swap_thrash_penalty=args.swap_thrash_penalty,
        craft_waste_penalty=args.craft_waste_penalty,
    )
    summary = distill_lua_student(teacher, student, cfg, out_ckpt=args.out, device=args.device)
    print(f"Distillation complete: {summary}")


if __name__ == "__main__":
    main()
