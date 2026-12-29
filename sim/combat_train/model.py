"""Unified Entity-Attention + GRU + Dual Pointer Actor-Critic (`CombatActorCritic`) for `combat_v2`.

Architecture (`OBS_DIM = 948` -> `move_17`, `verb_44` with pointer `ATTACK_SLOT_0..15` at `20..=35`
and pointer `PICKUP_LOOT_0..7` at `36..=43`):
- Slices flat `(..., 948)` obs into:
  - `self_state[68]` (`0..68`)
  - `goal_cond[16]` (`68..84`)
  - `mob_tokens[16, 32]` (`84..596`): `species_id -> Embedding(40, 24)`, `anim_id -> Embedding(10, 12)`,
    continuous features -> Linear/LayerNorm/SiLU (`d_model`)
  - `hazard_tokens[12, 16]` (`596..788`): `kind_id -> Embedding(18, 12)`, continuous features -> Linear/LayerNorm/SiLU (`d_model`)
  - `loot_tokens[8, 12]` (`788..884`): `loot_kind_id -> Embedding(4, 8)`, continuous features -> Linear/LayerNorm/SiLU (`d_model`)
  - `rays_16[16, 4]` (`884..948`): circular Conv1d over the 16 compass rays -> `ray_feat`
- Masked Pre-Norm Multi-Head Self/Cross-Attention over `[ego(1), mobs(16), hazards(12), loot(8)]`
  (`S = 37`) with **zero positional encoding on mob/hazard/loot slots**, guaranteeing strict
  permutation equivariance of pointer `ATTACK(slot_k)` logits (`20..35`) AND pointer `PICKUP_LOOT(slot_j)`
  logits (`36..43`), and strict permutation invariance of `move_logits`, `utility_verb_logits`, and `value`!
- Temporal `nn.GRU(hidden_size=256|384)` with exact reset-span BPTT chunking.
- Dual pointer heads:
  `verb_logits = cat([utility_verb_head(20), atk_ptr_logits(16), loot_ptr_logits(8)])`.
- FastStack primitives: TF32 + BF16 autocast + fused Adam + CUDA-Graph-safe Gumbel-Max sampling +
  NaN-proof masked entropy + strict `-1e9` masking + SHA/fingerprint-locked checkpoints.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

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
    V_TOSS_TORCH,
    VERB_ACTIONS,
)


# ---------------------------------------------------------------------------
# FastStack PyTorch Primitives (CUDA BF16 / TF32 / Fused Adam / Gumbel-Max)
# ---------------------------------------------------------------------------


def _try_make_mps_bf16_autocast():
    mps_backend = getattr(torch.backends, "mps", None)
    is_available = getattr(mps_backend, "is_available", None)
    if not callable(is_available) or not is_available():
        return None
    is_macos_or_newer = getattr(mps_backend, "is_macos_or_newer", None)
    if not callable(is_macos_or_newer) or not is_macos_or_newer(14, 0):
        return None
    amp_mod = getattr(torch, "amp", None)
    is_amp_available = getattr(amp_mod, "is_autocast_available", None)
    autocast_cls = getattr(amp_mod, "autocast", None)
    if not callable(is_amp_available) or not callable(autocast_cls):
        return None
    if not is_amp_available("mps"):
        return None
    try:
        ctx = autocast_cls("mps", dtype=torch.bfloat16)
    except (RuntimeError, ValueError, TypeError):
        return None
    if not getattr(ctx, "_enabled", False):
        return None
    return ctx


def configure_torch_fast(device: torch.device) -> bool:
    """Enable TF32, cuDNN autotuning, and return whether CUDA/MPS BF16 is supported."""
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return bool(torch.cuda.is_bf16_supported())
    if device.type == "mps":
        return _try_make_mps_bf16_autocast() is not None
    return False


def make_autocast(device: torch.device, use_bf16: bool):
    if not use_bf16:
        return nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        ctx = _try_make_mps_bf16_autocast()
        if ctx is not None:
            return ctx
    return nullcontext()


def mark_cudagraph_step() -> None:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "cudagraph_mark_step_begin"):
        compiler.cudagraph_mark_step_begin()


def make_adam_fast(
    params,
    lr: float,
    eps: float = 1e-5,
    device: torch.device = torch.device("cuda"),
) -> torch.optim.Adam:
    if device.type == "cuda":
        try:
            return torch.optim.Adam(params, lr=lr, eps=eps, fused=True)
        except Exception:
            pass
    return torch.optim.Adam(params, lr=lr, eps=eps)


def masked_logits(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Apply strict `-1e9` legality mask (`mask > 0.5` / `True` = legal) without all-masked NaNs."""
    logits_f = logits.float()
    if mask is None:
        return logits_f
    m = mask.to(device=logits_f.device)
    if m.dtype != torch.bool:
        m = m > 0.5
    any_valid = m.any(dim=-1, keepdim=True)
    safe_m = m.clone()
    safe_m[..., 0] = safe_m[..., 0] | (~any_valid.squeeze(-1))
    return logits_f.masked_fill(~safe_m, -1e9)


def fast_masked_sample(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused masked log_softmax + CUDA-Graph-safe Gumbel-Max sampling (zero CPU syncs)."""
    logits_m = masked_logits(logits, mask)
    log_probs = F.log_softmax(logits_m, dim=-1)
    if deterministic:
        act = logits_m.argmax(dim=-1)
    else:
        scaled = logits_m / max(float(temperature), 1e-4)
        u = torch.empty_like(scaled).uniform_(1e-6, 1.0 - 1e-6)
        gumbel = -(-u.log()).log()
        act = (scaled + gumbel).argmax(dim=-1)
    lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, lp


def compute_move_causal_mask(obs: torch.Tensor, verb_act: torch.Tensor) -> torch.Tensor:
    """Return float mask (`1.0` / `0.0`) identifying steps where `move_dir` is physically dispatched (`combat_v2`).

    Matches `sim/dst-combat-sim/src/{lib,latency}.rs` & `mod/modmain.lua` (`0.21.1`):
    - `move_dir` executes when `verb == 0 (NONE)`, `verb` is a `0t` instant equip/detach (`1..=7`),
      OR `verb == 10 (V_TOSS_TORCH)` where `move_dir` aims the throw (`0` = 1.5u along facing,
      `1..=16` = 4.0u along compass vector) — NOT `ATTACK_SLOT_0..15` (`20..=35`), `PICKUP_LOOT_0..7`
      (`36..=43`), or timed interact/eat/craft verbs (`8..=9, 11..=19`).
    - Under `~200ms` (`6t`) RTT, short decision-time `obs[9]` busy (`6t` `doshortaction`) or `obs[12]`
      flinch (`8t`) often expires before the RPC arrives so `move_dir` DOES execute; therefore we
      gate strictly on `is_move_verb` rather than dropping gradient credit on transient locks.
    """
    _ = obs
    v = verb_act.long()
    is_move_verb = (v == 0) | ((v >= 1) & (v <= 7)) | (v == V_TOSS_TORCH)
    return is_move_verb.to(dtype=torch.float32)


def fast_masked_eval(
    logits: torch.Tensor,
    actions: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused masked log_prob, NaN-proof entropy, and full log_probs."""
    logits_m = masked_logits(logits, mask)
    log_probs = F.log_softmax(logits_m, dim=-1)
    lp = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
    return lp, ent, log_probs


def forward_kl_masked(
    ref_logits: torch.Tensor,
    cur_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mode-covering Forward KL: KL(pi_ref || pi_cur) over legal actions."""
    r = masked_logits(ref_logits, mask)
    c = masked_logits(cur_logits, mask)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_cur = F.log_softmax(c, dim=-1)
    p_ref = log_p_ref.exp()
    kl = (p_ref * (log_p_ref.clamp(min=-30.0) - log_p_cur.clamp(min=-30.0))).sum(dim=-1)
    return kl.clamp(min=0.0)


# ---------------------------------------------------------------------------
# Initialization & Reset-Aware GRU
# ---------------------------------------------------------------------------


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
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


def _run_gru_with_resets(
    gru: nn.GRU,
    x: torch.Tensor,
    h: torch.Tensor,
    prev_dones_seq: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused GRU across contiguous reset-free spans (exact done-boundary resets)."""
    if prev_dones_seq is None:
        return gru(x, h)
    T, B, _ = x.shape
    any_reset = (prev_dones_seq > 0.5).any(dim=1)
    reset_ts = torch.nonzero(any_reset, as_tuple=False).reshape(-1).tolist()
    if not reset_ts:
        return gru(x, h)
    outs = []
    cur = 0
    for rt in reset_ts:
        if rt > cur:
            y, h = gru(x[cur:rt], h)
            outs.append(y)
        reset_mask = (1.0 - prev_dones_seq[rt].to(dtype=h.dtype)).view(1, B, 1)
        h = h * reset_mask
        cur = rt
    if cur < T:
        y, h = gru(x[cur:T], h)
        outs.append(y)
    return torch.cat(outs, dim=0), h


# ---------------------------------------------------------------------------
# Lean Permutation-Equivariant Entity-Attention Blocks
# ---------------------------------------------------------------------------


class CircularRayEncoder(nn.Module):
    """Circular 1D CNN over the 16 compass rays `[..., 16, 4]`."""

    def __init__(self, in_ch: int = RAY_FEAT_DIM, conv_ch: int = 16, out_dim: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, conv_ch, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(conv_ch, conv_ch, kernel_size=3, padding=0)
        self.proj = nn.Linear(conv_ch * NUM_RAYS, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        _ortho_init(self.conv1, gain=math.sqrt(2.0))
        _ortho_init(self.conv2, gain=math.sqrt(2.0))
        _ortho_init(self.proj, gain=math.sqrt(2.0))

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        x = rays.transpose(1, 2)
        x = F.silu(self.conv1(F.pad(x, (1, 1), mode="circular")))
        x = F.silu(self.conv2(F.pad(x, (1, 1), mode="circular")))
        x = x.reshape(x.shape[0], -1)
        return F.silu(self.norm(self.proj(x)))


class MaskedEntityAttentionBlock(nn.Module):
    """Pre-Norm Multi-Head Attention + FFN over `[ego(1), mobs(16), hazards(12), loot(8)]` (`S = 37`).

    Uses `F.scaled_dot_product_attention` with a key validity mask where token 0 (ego)
    is always valid, guaranteeing zero NaN rows and strict slot permutation equivariance.
    """

    def __init__(self, d_model: int = 128, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        _ortho_init(self.qkv, gain=1.0)
        _ortho_init(self.out_proj, gain=1.0)
        self.ffn.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        N, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(N, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = key_valid_mask.view(N, 1, 1, S)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(N, S, D)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x * key_valid_mask.unsqueeze(-1).to(dtype=x.dtype)


class CombatActorCritic(nn.Module):
    """Unified Entity-Attention + GRU + Dual Pointer Policy for `combat_v2`.

    Inputs:
      - `obs`: `[B, 948]` (step) or `[T, B, 948]` (sequence)
    Outputs:
      - `move_logits`: `[..., 17]`
      - `verb_logits`: `[..., 44]` (`0..19` utility + `20..35` `ATTACK_SLOT_k` + `36..43` `PICKUP_LOOT_j`)
      - `value`: `[...]`
      - `next_h`: `[1, B, hidden_dim]` (or `None` if `use_gru=False`)
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        d_model: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_attn_layers: int = 2,
        species_emb_dim: int = 24,
        anim_emb_dim: int = 12,
        hazard_emb_dim: int = 12,
        loot_emb_dim: int = 8,
        ray_feat_dim: int = 64,
        ptr_dim: int = 64,
        use_gru: bool = True,
        num_species: int = NUM_SPECIES,
    ) -> None:
        super().__init__()
        if obs_dim != OBS_DIM:
            raise ValueError(f"CombatActorCritic requires obs_dim={OBS_DIM}, got {obs_dim}")
        self.obs_dim = obs_dim
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_attn_layers = int(num_attn_layers)
        self.species_emb_dim = int(species_emb_dim)
        self.anim_emb_dim = int(anim_emb_dim)
        self.hazard_emb_dim = int(hazard_emb_dim)
        self.loot_emb_dim = int(loot_emb_dim)
        self.ray_feat_dim = int(ray_feat_dim)
        self.ptr_dim = int(ptr_dim)
        self.use_gru = bool(use_gru)
        self.num_species = int(num_species)
        self.arch = "entity_attn_gru" if self.use_gru else "entity_attn_mlp"

        # 1. Compass ray circular Conv1d branch
        self.ray_encoder = CircularRayEncoder(
            in_ch=RAY_FEAT_DIM, conv_ch=16, out_dim=self.ray_feat_dim
        )

        # 2. Ego + Goal + Rays encoder -> d_model
        ego_in_dim = SELF_DIM + GOAL_DIM + self.ray_feat_dim
        self.ego_encoder = nn.Sequential(
            nn.Linear(ego_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        # 3. Mob token encoder (species_id -> Emb(num_species, 24), anim_id -> Emb(10, 12), cont[30] -> Linear)
        self.species_emb = nn.Embedding(self.num_species, self.species_emb_dim)
        self.anim_emb = nn.Embedding(NUM_UNIFIED_ANIMS, self.anim_emb_dim)
        mob_in_dim = (MOB_FEAT_DIM - 2) + self.species_emb_dim + self.anim_emb_dim
        self.mob_encoder = nn.Sequential(
            nn.Linear(mob_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

        # 4. Hazard token encoder (kind_id -> Emb(18, 12), cont[14] -> Linear)
        self.hazard_emb = nn.Embedding(NUM_HAZARD_KINDS, self.hazard_emb_dim)
        haz_in_dim = (HAZARD_FEAT_DIM - 2) + self.hazard_emb_dim
        self.hazard_encoder = nn.Sequential(
            nn.Linear(haz_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

        # 5. Loot / Dropped-Gear token encoder (loot_kind_id -> Emb(4, 8), cont[10] -> Linear)
        self.loot_emb = nn.Embedding(NUM_LOOT_KINDS, self.loot_emb_dim)
        loot_in_dim = (LOOT_FEAT_DIM - 2) + self.loot_emb_dim
        self.loot_encoder = nn.Sequential(
            nn.Linear(loot_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

        # 6. Masked Multi-Head Entity Attention stack (ZERO positional embeddings on entity slots!)
        self.attn_blocks = nn.ModuleList(
            [
                MaskedEntityAttentionBlock(d_model=self.d_model, num_heads=self.num_heads)
                for _ in range(self.num_attn_layers)
            ]
        )

        # Attentive pooling gate over valid mobs + hazards + loot (strictly permutation-invariant)
        self.pool_query = nn.Linear(self.d_model, self.d_model)
        self.pool_norm = nn.LayerNorm(self.d_model)

        # 7. Temporal GRU over cat([ego_enc, ego_summary]) -> hidden_dim
        gru_in_dim = self.d_model * 2
        if self.use_gru:
            self.gru = nn.GRU(gru_in_dim, self.hidden_dim, batch_first=False)
            self.pre_head = None
        else:
            self.gru = None
            self.pre_head = nn.Sequential(
                nn.Linear(gru_in_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )

        # 8. Factored Policy Heads (move_17, utility_verb_20, attack_ptr_16, loot_ptr_8) + Value Head
        self.move_head = nn.Linear(self.hidden_dim, MOVE_ACTIONS)
        self.utility_verb_head = nn.Linear(self.hidden_dim, UTILITY_VERBS)
        self.ptr_query = nn.Linear(self.hidden_dim, self.ptr_dim)
        self.ptr_key = nn.Linear(self.d_model, self.ptr_dim)
        self.ptr_bias = nn.Parameter(torch.zeros(1))
        self.loot_ptr_query = nn.Linear(self.hidden_dim, self.ptr_dim)
        self.loot_ptr_key = nn.Linear(self.d_model, self.ptr_dim)
        self.loot_ptr_bias = nn.Parameter(torch.zeros(1))
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        # Orthogonal initialization
        self.ego_encoder.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        self.mob_encoder.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        self.hazard_encoder.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        self.loot_encoder.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.pool_query, gain=1.0)
        if self.gru is not None:
            _ortho_init(self.gru, gain=1.0)
        if self.pre_head is not None:
            self.pre_head.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.utility_verb_head, gain=0.01)
        _ortho_init(self.ptr_query, gain=0.1)
        _ortho_init(self.ptr_key, gain=0.1)
        _ortho_init(self.loot_ptr_query, gain=0.1)
        _ortho_init(self.loot_ptr_key, gain=0.1)
        _ortho_init(self.value_head[0], gain=math.sqrt(2.0))
        _ortho_init(self.value_head[2], gain=1.0)

    def config_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_attn_layers": self.num_attn_layers,
            "species_emb_dim": self.species_emb_dim,
            "anim_emb_dim": self.anim_emb_dim,
            "hazard_emb_dim": self.hazard_emb_dim,
            "loot_emb_dim": self.loot_emb_dim,
            "ray_feat_dim": self.ray_feat_dim,
            "ptr_dim": self.ptr_dim,
            "use_gru": self.use_gru,
        }

    def init_hidden(self, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
        if not self.use_gru:
            return None
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def _encode_flat(
        self, obs_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[N, 948]` -> `(ego_fused [N, 2D], mob_ctx [N, 16, D], loot_ctx [N, 8, D], mob_valid [N, 16])`."""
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

        # Rays + Ego token
        ray_feat = self.ray_encoder(rays)
        ego_enc = self.ego_encoder(torch.cat([self_state, goal_cond, ray_feat], dim=-1))

        # Mob tokens
        mob_valid = mobs[:, :, 0] > 0.5
        species_id = mobs[:, :, 1].round().long().clamp(0, self.num_species - 1)
        anim_id = mobs[:, :, 16:26].argmax(dim=-1)
        mob_cont = mobs[:, :, 2:MOB_FEAT_DIM]
        mob_in = torch.cat([mob_cont, self.species_emb(species_id), self.anim_emb(anim_id)], dim=-1)
        mob_tok = self.mob_encoder(mob_in) * mob_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        # Hazard tokens
        haz_valid = hazards[:, :, 0] > 0.5
        kind_id = hazards[:, :, 1].round().long().clamp(0, NUM_HAZARD_KINDS - 1)
        haz_cont = hazards[:, :, 2:HAZARD_FEAT_DIM]
        haz_in = torch.cat([haz_cont, self.hazard_emb(kind_id)], dim=-1)
        haz_tok = self.hazard_encoder(haz_in) * haz_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        # Loot tokens
        loot_valid = loot[:, :, 0] > 0.5
        loot_kind_id = loot[:, :, 1].round().long().clamp(0, NUM_LOOT_KINDS - 1)
        loot_cont = loot[:, :, 2:LOOT_FEAT_DIM]
        loot_in = torch.cat([loot_cont, self.loot_emb(loot_kind_id)], dim=-1)
        loot_tok = self.loot_encoder(loot_in) * loot_valid.unsqueeze(-1).to(dtype=ego_enc.dtype)

        # Concatenate [ego(1), mobs(16), hazards(12), loot(8)] -> [N, 37, D]
        tokens = torch.cat([ego_enc.unsqueeze(1), mob_tok, haz_tok, loot_tok], dim=1)
        ego_valid = torch.ones((N, 1), dtype=torch.bool, device=obs_flat.device)
        key_valid = torch.cat([ego_valid, mob_valid, haz_valid, loot_valid], dim=1)

        for blk in self.attn_blocks:
            tokens = blk(tokens, key_valid)

        ego_ctx = tokens[:, 0]
        mob_ctx = tokens[:, 1 : 1 + MAX_MOBS]
        loot_start = 1 + MAX_MOBS + MAX_HAZARDS
        loot_ctx = tokens[:, loot_start : loot_start + MAX_LOOT]
        ent_tokens = tokens[:, 1:]
        ent_valid = key_valid[:, 1:]

        # Permutation-invariant attentive pooling over valid mobs + hazards + loot
        q_pool = self.pool_query(ego_ctx).unsqueeze(1)
        scores = torch.matmul(q_pool, ent_tokens.transpose(-1, -2)).squeeze(1) / math.sqrt(self.d_model)
        scores = scores.float().masked_fill(~ent_valid, -1e9)
        has_any_ent = ent_valid.any(dim=-1, keepdim=True)
        weights = F.softmax(scores, dim=-1) * has_any_ent.to(dtype=torch.float32)
        pooled = torch.matmul(weights.to(dtype=ent_tokens.dtype).unsqueeze(1), ent_tokens).squeeze(1)
        ego_summary = self.pool_norm(ego_ctx + pooled)

        ego_fused = torch.cat([ego_enc, ego_summary], dim=-1)
        return ego_fused, mob_ctx, loot_ctx, mob_valid

    def _heads_from_hidden(
        self,
        h_feat: torch.Tensor,
        mob_ctx: torch.Tensor,
        loot_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(move_logits [..., 17], verb_logits [..., 44], value [...])`."""
        move_logits = self.move_head(h_feat)
        util_logits = self.utility_verb_head(h_feat)

        scale = math.sqrt(self.ptr_dim)
        q_ptr = self.ptr_query(h_feat)
        k_ptr = self.ptr_key(mob_ctx)
        atk_ptr_logits = (
            torch.einsum("...d,...kd->...k", q_ptr.float(), k_ptr.float()) / scale
            + self.ptr_bias.float()
        )

        q_loot = self.loot_ptr_query(h_feat)
        k_loot = self.loot_ptr_key(loot_ctx)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-step forward `[B, 948]` -> `(move_logits [B, 17], verb_logits [B, 44], value [B], next_h)`."""
        ego_fused, mob_ctx, loot_ctx, _ = self._encode_flat(obs)
        if self.gru is not None:
            if hidden is None:
                hidden = self.init_hidden(obs.shape[0], obs.device)
            out, next_h = self.gru(ego_fused.float().unsqueeze(0), hidden.float())
            h_feat = out.squeeze(0)
        else:
            assert self.pre_head is not None
            h_feat = self.pre_head(ego_fused)
            next_h = None
        move_logits, verb_logits, value = self._heads_from_hidden(h_feat, mob_ctx, loot_ctx)
        return move_logits, verb_logits, value, next_h

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        prev_dones_seq: Optional[torch.Tensor] = None,
        init_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Sequence forward `[T, B, 948]` with exact done-boundary hidden resets."""
        T, B, _ = obs_seq.shape
        ego_fused, mob_ctx, loot_ctx, _ = self._encode_flat(obs_seq.reshape(T * B, self.obs_dim))
        ego_seq = ego_fused.view(T, B, -1)
        mob_ctx_seq = mob_ctx.view(T, B, MAX_MOBS, self.d_model)
        loot_ctx_seq = loot_ctx.view(T, B, MAX_LOOT, self.d_model)
        if self.gru is not None:
            h0 = init_h if init_h is not None else self.init_hidden(B, obs_seq.device)
            h_seq, next_h = _run_gru_with_resets(self.gru, ego_seq.float(), h0.float(), prev_dones_seq)
        else:
            assert self.pre_head is not None
            h_seq = self.pre_head(ego_seq)
            next_h = None
        move_logits, verb_logits, values = self._heads_from_hidden(h_seq, mob_ctx_seq, loot_ctx_seq)
        return move_logits, verb_logits, values, next_h

    @torch.no_grad()
    def act_inference(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        m_logits, v_logits, val, next_h = self.forward_step(obs, hidden)
        m_act, _ = fast_masked_sample(m_logits, move_mask, deterministic=deterministic, temperature=temperature)
        v_act, _ = fast_masked_sample(v_logits, verb_mask, deterministic=deterministic, temperature=temperature)
        return m_act, v_act, next_h, v_logits, val

    @torch.no_grad()
    def act_probs(
        self,
        obs: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        verb_mask: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        m_logits, v_logits, val, next_h = self.forward_step(obs, hidden)
        m_probs = F.softmax(masked_logits(m_logits, move_mask), dim=-1)
        v_probs = F.softmax(masked_logits(v_logits, verb_mask), dim=-1)
        return m_probs, v_probs, next_h, v_logits, val

    @torch.no_grad()
    def rollout_step(
        self,
        obs: torch.Tensor,
        move_mask: torch.Tensor,
        verb_mask: torch.Tensor,
        hidden: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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
        """Clamp deeply buried utility verb biases and pointer biases back toward `min_bias`."""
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
# Zero-Overhead CUDA Graph Runners (Sub-ms B=1 Live Serving & Fast Rollouts)
# ---------------------------------------------------------------------------


class CUDAGraphInferenceRunner:
    """Captures `CombatActorCritic.act_inference` into a native `torch.cuda.CUDAGraph`."""

    def __init__(
        self,
        model: CombatActorCritic,
        batch_size: int = 1,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        use_bf16: bool = False,
    ) -> None:
        dev = next(model.parameters()).device
        if dev.type != "cuda":
            raise ValueError(f"CUDAGraphInferenceRunner requires a CUDA model, got {dev}")
        self.model = model.eval()
        self.device = dev
        self.batch_size = int(batch_size)
        self.deterministic = bool(deterministic)
        self.temperature = float(temperature)
        self.use_bf16 = bool(use_bf16)

        self._obs = torch.zeros((self.batch_size, OBS_DIM), dtype=torch.float32, device=dev)
        self._mm = torch.ones((self.batch_size, MOVE_ACTIONS), dtype=torch.uint8, device=dev)
        self._vm = torch.ones((self.batch_size, VERB_ACTIONS), dtype=torch.uint8, device=dev)
        self._h = self.model.init_hidden(self.batch_size, dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s), torch.no_grad(), make_autocast(dev, self.use_bf16):
            for _ in range(5):
                self.model.act_inference(
                    self._obs,
                    self._mm,
                    self._vm,
                    self._h,
                    deterministic=self.deterministic,
                    temperature=self.temperature,
                )
        torch.cuda.current_stream(device=dev).wait_stream(s)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph), torch.no_grad(), make_autocast(dev, self.use_bf16):
            self._m_act, self._v_act, self._next_h, self._v_logits, self._val = (
                self.model.act_inference(
                    self._obs,
                    self._mm,
                    self._vm,
                    self._h,
                    deterministic=self.deterministic,
                    temperature=self.temperature,
                )
            )
        torch.cuda.synchronize(dev)

    @torch.no_grad()
    def step(
        self,
        obs: torch.Tensor,
        move_mask: torch.Tensor,
        verb_mask: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        self._obs.copy_(obs, non_blocking=True)
        self._mm.copy_(move_mask, non_blocking=True)
        self._vm.copy_(verb_mask, non_blocking=True)
        if self._h is not None:
            if hidden is None:
                self._h.zero_()
            else:
                self._h.copy_(hidden, non_blocking=True)
        self._graph.replay()
        next_h = self._next_h.clone() if self._next_h is not None else None
        return self._m_act, self._v_act, next_h, self._v_logits, self._val


class CUDAGraphRolloutRunner:
    """Captures `CombatActorCritic.rollout_step` into a `torch.cuda.CUDAGraph` for fast PPO rollouts."""

    def __init__(
        self,
        model: CombatActorCritic,
        num_envs: int,
        *,
        use_bf16: bool = True,
    ) -> None:
        dev = next(model.parameters()).device
        if dev.type != "cuda":
            raise ValueError(f"CUDAGraphRolloutRunner requires a CUDA model, got {dev}")
        self.model = model
        self.device = dev
        self.num_envs = int(num_envs)
        self.use_bf16 = bool(use_bf16)

        self._obs = torch.zeros((self.num_envs, OBS_DIM), dtype=torch.float32, device=dev)
        self._mm = torch.ones((self.num_envs, MOVE_ACTIONS), dtype=torch.uint8, device=dev)
        self._vm = torch.ones((self.num_envs, VERB_ACTIONS), dtype=torch.uint8, device=dev)
        self._h = self.model.init_hidden(self.num_envs, dev)
        self._param_ptrs: tuple[int, ...] = ()
        self._capture()

    def _current_param_ptrs(self) -> tuple[int, ...]:
        return tuple(p.data_ptr() for p in self.model.parameters())

    def _capture(self) -> None:
        dev = self.device
        was_training = self.model.training
        self.model.eval()
        try:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(s), torch.no_grad(), make_autocast(dev, self.use_bf16):
                for _ in range(5):
                    self.model.rollout_step(self._obs, self._mm, self._vm, self._h)
            torch.cuda.current_stream(device=dev).wait_stream(s)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph), torch.no_grad(), make_autocast(dev, self.use_bf16):
                self._m_act, self._v_act, self._logp, self._val, self._next_h = (
                    self.model.rollout_step(self._obs, self._mm, self._vm, self._h)
                )
            torch.cuda.synchronize(dev)
            self._param_ptrs = self._current_param_ptrs()
        finally:
            self.model.train(was_training)

    def ensure_valid(self) -> bool:
        if self._current_param_ptrs() != self._param_ptrs:
            self._capture()
            return True
        return False

    @torch.no_grad()
    def step(
        self,
        obs: torch.Tensor,
        move_mask: torch.Tensor,
        verb_mask: torch.Tensor,
        hidden: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        self._obs.copy_(obs, non_blocking=True)
        self._mm.copy_(move_mask, non_blocking=True)
        self._vm.copy_(verb_mask, non_blocking=True)
        if self._h is not None:
            if hidden is None:
                self._h.zero_()
            else:
                self._h.copy_(hidden, non_blocking=True)
        self._graph.replay()
        next_h = self._next_h.clone() if self._next_h is not None else None
        return self._m_act, self._v_act, self._logp, self._val, next_h


# ---------------------------------------------------------------------------
# Atomic Schema-Locked Checkpointing
# ---------------------------------------------------------------------------


# Default prior species for expanding `species_emb` across sim revisions: tallbird (5) + beefalo (6).
DEFAULT_SPECIES_PRIOR_IDS: tuple[int, ...] = (5, 6)


def resize_species_embedding_state_dict(
    state_dict: dict[str, Any],
    target_num_species: int,
    *,
    key: str = "species_emb.weight",
    prior_species_ids: Sequence[int] = DEFAULT_SPECIES_PRIOR_IDS,
) -> tuple[dict[str, Any], int, int]:
    """Expand `species_emb.weight` from `(old_V, D)` to `(target_num_species, D)`.

    Preserves rows `0..old_V` verbatim (bit-identical behavior on all existing species, including
    under per-row `int8` QAT) and initializes new rows `old_V..target_num_species` to the mean of
    `prior_species_ids` (default: tallbird `5` and beefalo `6`). Never shrinks an embedding table.
    """
    if key not in state_dict:
        raise KeyError(f"State dict missing required species embedding key {key!r}")
    old_w = state_dict[key]
    if not isinstance(old_w, torch.Tensor) or old_w.ndim != 2:
        raise ValueError(f"Expected 2D tensor for {key!r}, got {type(old_w)!r}")
    old_v, emb_dim = int(old_w.shape[0]), int(old_w.shape[1])
    new_v = int(target_num_species)
    if new_v == old_v:
        return dict(state_dict), old_v, new_v
    if new_v < old_v:
        raise ValueError(
            f"Refusing to shrink {key!r} from {old_v} to {new_v} species"
        )
    new_w = torch.empty((new_v, emb_dim), dtype=old_w.dtype, device=old_w.device)
    new_w[:old_v].copy_(old_w)
    valid_priors = [int(i) for i in prior_species_ids if 0 <= int(i) < old_v]
    if valid_priors:
        prior_vec = old_w[valid_priors].float().mean(dim=0).to(dtype=old_w.dtype)
    else:
        prior_vec = old_w.float().mean(dim=0).to(dtype=old_w.dtype)
    new_w[old_v:].copy_(prior_vec.unsqueeze(0).expand(new_v - old_v, emb_dim))
    out = dict(state_dict)
    out[key] = new_w
    return out, old_v, new_v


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
    model: CombatActorCritic,
    metadata: Optional[dict[str, Any]] = None,
    training_state: Optional[dict[str, Any]] = None,
    obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> None:
    """Atomically save a schema-locked `combat_v2` checkpoint (`.tmp` -> `os.replace`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "obs_schema_hash": int(obs_schema_hash),
        "engine_fingerprint": int(engine_fingerprint),
        "obs_dim": OBS_DIM,
        "move_actions": MOVE_ACTIONS,
        "verb_actions": VERB_ACTIONS,
        "num_species": int(model.num_species),
        "num_hazard_kinds": NUM_HAZARD_KINDS,
        "num_loot_kinds": NUM_LOOT_KINDS,
        "num_unified_anims": NUM_UNIFIED_ANIMS,
        "model_config": model.config_dict(),
        "state_dict": _move_tensors_to_cpu(model.state_dict()),
        "metadata": dict(metadata or {}),
    }
    if training_state is not None:
        payload["training_state"] = _move_tensors_to_cpu(training_state)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def expand_obs_input_state_dict(
    state_dict: dict[str, Any],
    *,
    ego_weight_key: str,
    mob_weight_key: str,
    old_obs_dim: int,
    new_obs_dim: int = OBS_DIM,
) -> tuple[dict[str, Any], tuple[int, int]]:
    """Safe zero-column warm-start expansion from `rev 12` (`OBS_DIM=948`) -> `rev 13` (`OBS_DIM=965`).

    Inserts exact zero columns at the semantic feature boundaries so step-0 logits are bit-identical
    to the `rev 12` checkpoint whenever the new features are multiplied by 0:
    - `ego_weight_key`: insert 1 zero column at index `68` (`self_state[68] = is_insulated`, before `goal_cond` & `ray_feat`).
    - `mob_weight_key`: insert 1 zero column at index `30` (`mob_tokens[slot][32] = secs_since_last_attack`, before `species_emb` & `anim_emb`).
    """
    if int(old_obs_dim) == int(new_obs_dim):
        return state_dict, (int(old_obs_dim), int(new_obs_dim))
    if not (int(old_obs_dim) == 948 and int(new_obs_dim) == 965 and SELF_DIM == 69 and MOB_FEAT_DIM == 33):
        raise RuntimeError(
            f"Unsupported obs_dim expansion {old_obs_dim} -> {new_obs_dim} "
            f"(only exact rev 12 948 -> rev 13 965 zero-column expansion is supported)"
        )
    if ego_weight_key not in state_dict or mob_weight_key not in state_dict:
        raise KeyError(f"Expected {ego_weight_key!r} and {mob_weight_key!r} in checkpoint state_dict")

    out = dict(state_dict)

    w_ego = out[ego_weight_key]
    old_self_dim = 68
    if w_ego.ndim != 2 or w_ego.shape[1] <= old_self_dim:
        raise RuntimeError(f"Unexpected {ego_weight_key} shape {tuple(w_ego.shape)} for rev 12 -> rev 13 expansion")
    z_ego = torch.zeros((w_ego.shape[0], 1), dtype=w_ego.dtype, device=w_ego.device)
    out[ego_weight_key] = torch.cat([w_ego[:, :old_self_dim], z_ego, w_ego[:, old_self_dim:]], dim=1)

    w_mob = out[mob_weight_key]
    old_mob_cont_dim = 30  # `32 - 2` (`valid` and `species_id` stripped; `2..32`)
    if w_mob.ndim != 2 or w_mob.shape[1] <= old_mob_cont_dim:
        raise RuntimeError(f"Unexpected {mob_weight_key} shape {tuple(w_mob.shape)} for rev 12 -> rev 13 expansion")
    z_mob = torch.zeros((w_mob.shape[0], 1), dtype=w_mob.dtype, device=w_mob.device)
    out[mob_weight_key] = torch.cat([w_mob[:, :old_mob_cont_dim], z_mob, w_mob[:, old_mob_cont_dim:]], dim=1)

    return out, (int(old_obs_dim), int(new_obs_dim))


def _validate_checkpoint_header(
    ckpt: dict[str, Any],
    path: Path | str,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    allow_obs_schema_mismatch: bool = False,
    allow_engine_fingerprint_mismatch: bool = False,
    allow_obs_expand: bool = False,
) -> None:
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
        raise RuntimeError(
            f"Checkpoint {path} action/obs dim mismatch: "
            f"({ckpt_obs_dim}, {ckpt.get('move_actions')}, {ckpt.get('verb_actions')}) "
            f"!= ({OBS_DIM}, {MOVE_ACTIONS}, {VERB_ACTIONS})"
        )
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


def load_checkpoint(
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
) -> tuple[CombatActorCritic, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    _validate_checkpoint_header(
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
            ego_weight_key="ego_encoder.0.weight",
            mob_weight_key="mob_encoder.0.weight",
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
    cfg = dict(ckpt["model_config"])
    cfg.pop("num_species", None)
    cfg["obs_dim"] = OBS_DIM
    model = CombatActorCritic(**cfg, num_species=eff_num_species)
    model.load_state_dict(sd)
    meta = dict(ckpt.get("metadata") or {})
    meta.setdefault("loaded_obs_schema_hash", ckpt.get("obs_schema_hash"))
    meta.setdefault("loaded_engine_fingerprint", ckpt.get("engine_fingerprint"))
    meta["loaded_num_species"] = ckpt_num_species
    meta["loaded_obs_dim"] = ckpt_obs_dim
    if resized_info is not None:
        meta["resized_species_emb"] = resized_info
    if expanded_obs_info is not None:
        meta["expanded_obs_dim"] = expanded_obs_info
    return model.to(device), meta


def load_checkpoint_with_training_state(
    path: Path | str,
    device: torch.device | str = "cpu",
    require_full: bool = False,
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> tuple[CombatActorCritic, dict[str, Any], Optional[dict[str, Any]]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    _validate_checkpoint_header(
        ckpt,
        path,
        expected_obs_schema_hash=expected_obs_schema_hash,
        expected_engine_fingerprint=expected_engine_fingerprint,
    )
    ts = ckpt.get("training_state")
    if require_full and not isinstance(ts, dict):
        raise ValueError(
            f"Checkpoint {path} lacks training_state required for --resume; "
            f"use --init-ckpt for a weights-only warm start."
        )
    ckpt_num_species = int(ckpt.get("num_species", ckpt["state_dict"]["species_emb.weight"].shape[0]))
    if ckpt_num_species != NUM_SPECIES:
        raise RuntimeError(
            f"Checkpoint {path} num_species mismatch on --resume: {ckpt_num_species} != {NUM_SPECIES}"
        )
    cfg = dict(ckpt["model_config"])
    cfg.pop("num_species", None)
    model = CombatActorCritic(**cfg, num_species=ckpt_num_species)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), dict(ckpt.get("metadata") or {}), (dict(ts) if isinstance(ts, dict) else None)
