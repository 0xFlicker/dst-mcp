"""Client-only recurrent actor, isolated training critic, and checkpoint contract."""

from __future__ import annotations

import math
import os
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from . import (
    ARG_SLICES, ENT_END, ENT_FEAT, IDS, INV_END, MASK_MOVE_SL, MASK_VERB_SL, MASKS,
    MOVE_VERBS, MOVES, OBS, OBS_SPEC, PRIV_OBS, SCHEMA_VERSION, SELF_END, VERBS,
)


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def _mps_bf16() -> bool:
    backend = torch.backends.mps
    return (backend.is_available() and hasattr(backend, "is_macos_or_newer")
            and backend.is_macos_or_newer(14, 0) and torch.amp.is_autocast_available("mps"))


def configure_torch_fast(device: torch.device) -> bool:
    """Configure CUDA and return whether this device can autocast to BF16."""
    if device.type == "cuda":
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "tf32"
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
        if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
            cudnn_conv.fp32_precision = "tf32"
        else:
            torch.backends.cudnn.allow_tf32 = True
        return torch.cuda.is_bf16_supported()
    return device.type == "mps" and _mps_bf16()


def make_autocast(device: torch.device, use_bf16: bool):
    if use_bf16 and (device.type == "cuda" or (device.type == "mps" and _mps_bf16())):
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    return nullcontext()


def make_adam_fast(params, lr: float, eps: float = 1e-5, device=torch.device("cpu")):
    return torch.optim.Adam(params, lr=lr, eps=eps, fused=device.type == "cuda")


def klei_hash(s: str) -> int:
    """Klei ASCII-lowercase SDBM on UTF-8 bytes, wrapping at 32 bits."""
    h = 0
    for byte in s.encode():
        h = ((byte + 32 if 65 <= byte <= 90 else byte) + 65599 * h) & 0xFFFF_FFFF
    return h


def klei_hash_to_bucket(ids_u32: torch.Tensor, num_buckets: int) -> torch.Tensor:
    ids = ids_u32.long() & 0xFFFF_FFFF
    mixed = ((ids * 2654435761) & 0xFFFF_FFFF) % (num_buckets - 1) + 1
    return torch.where(ids != 0, mixed, 0)


def masked_log_probs_and_entropy(logits, mask_bool, active_rows=None, *, validate_inputs=True):
    """§7.2. Inactive rows have a constant dummy choice with zero entropy.

    Mask *before* normalization and zero invalid log-probs *before* multiplying.
    CPU/CUDA retain finite ±3e38 differences in float64. Metal lacks float64,
    so saturate unrepresentable negative log-probs at the float32 limit there.
    """
    if logits.shape != mask_bool.shape:
        raise ValueError("logits and mask must have identical shapes")
    mask = mask_bool.bool()
    if active_rows is not None:
        if active_rows.shape != mask.shape[:-1]:
            raise ValueError("active_rows shape mismatch")
        mask = mask & active_rows.bool().unsqueeze(-1)
    if validate_inputs:
        empty = ~mask.any(-1)
        if (empty if active_rows is None else empty & active_rows.bool()).any():
            raise ValueError("active row has an all-False legal action mask")
        if (mask & ~torch.isfinite(logits)).any():
            raise ValueError("non-finite logit on legal action entry")
    dtype = torch.float32 if logits.device.type == "mps" else torch.float64
    with torch.amp.autocast(logits.device.type, enabled=False):
        valid = mask
        if active_rows is not None:
            first = torch.arange(mask.shape[-1], device=mask.device) == 0
            valid = mask | (~active_rows.bool().unsqueeze(-1) & first)
        clean = torch.where(mask, logits.to(dtype), 0.0)
        lp = F.log_softmax(clean.masked_fill(~valid, -torch.inf), dim=-1)
        probs = lp.exp()
        safe_lp = torch.where(valid, lp, 0.0)
        if dtype == torch.float32:
            safe_lp = safe_lp.clamp_min(torch.finfo(dtype).min)
        if validate_inputs and not torch.isfinite(safe_lp).all():
            raise ValueError("non-finite normalized log-probability on legal action entry")
        entropy = -(probs * safe_lp).sum(-1)
    return safe_lp, probs.float(), entropy.float()


def _choose(lp, legal, deterministic):
    """Gumbel-Max without categorical validation, multinomial, or device reads."""
    score = lp.masked_fill(~legal, -torch.inf)
    if not deterministic:
        u = torch.empty_like(score, dtype=torch.float32).uniform_(1e-7, 1 - 1e-7)
        score = score - (-u.log()).log()
    return score.argmax(-1)


def _run_gru_with_resets(gru: nn.GRU, seq_x: torch.Tensor, hx: torch.Tensor,
                         done_mask: torch.Tensor | None):
    """Time-major GRU. done_mask[t,b] resets *before* input t, including t=0."""
    if done_mask is None:
        return gru(seq_x, hx)
    t, b = seq_x.shape[:2]
    reset = done_mask.reshape(t, b).bool()
    hx = hx.masked_fill(reset[0].view(1, b, 1), 0)
    if t == 1:
        return gru(seq_x, hx)
    # One boundary transfer per BPTT sequence, never per rollout step.
    boundaries = reset[1:].any(1).nonzero().flatten().tolist()
    outputs, start = [], 0
    for i in boundaries:
        end = i + 1
        span, hx = gru(seq_x[start:end], hx)
        outputs.append(span)
        hx = hx.masked_fill(reset[end].view(1, b, 1), 0)
        start = end
    last, hx = gru(seq_x[start:], hx)
    return (torch.cat([*outputs, last]) if outputs else last), hx


@dataclass(frozen=True, slots=True)
class ModelConfig:
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    gru_dim: int = 256
    prefab_buckets: int = 4096
    anim_buckets: int = 2048
    recipe_buckets: int = 1024
    emb_dim: int = 24
    value_mode: str = "hl_gauss"
    aux_heads: bool = False

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name not in ("value_mode", "aux_heads") and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads or min(self.prefab_buckets, self.anim_buckets, self.recipe_buckets) < 2:
            raise ValueError("heads must divide d_model and each embedding needs a padding bucket")
        if type(self.aux_heads) is not bool or self.value_mode not in ("hl_gauss", "scalar"):
            raise ValueError("invalid auxiliary or value head configuration")


class SpatialBias(nn.Module):
    """Directed ego↔entity and entity↔entity relative geometry per head."""

    def __init__(self, n_heads):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, n_heads, bias=False))

    def forward(self, obs, ent):
        # Slots 0..32 are ego and entities. Inventory/recipe pairs get zero bias.
        pos = F.pad(ent[..., 1:3], (0, 0, 1, 0))
        ego_dist = F.pad(ent[..., 3], (1, 0))
        facing = torch.cat((obs[:, None, 2:4], ent[..., 6:8]), dim=1)
        delta = pos[:, None, :, :] - pos[:, :, None, :]
        dx, dz = delta.unbind(-1)
        cos, sin = facing.unbind(-1)
        # DST positive rotation faces toward -Z.
        features = torch.stack((
            dx, dz, torch.linalg.vector_norm(delta, dim=-1),
            ego_dist[:, None, :] - ego_dist[:, :, None],
            dx * cos[:, :, None] - dz * sin[:, :, None],
            dx * sin[:, :, None] + dz * cos[:, :, None],
            cos[:, :, None] * cos[:, None, :] + sin[:, :, None] * sin[:, None, :],
        ), dim=-1)
        return F.pad(self.net(features).permute(0, 3, 1, 2), (0, 56, 0, 56))


class AttentionBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.q_norm = nn.RMSNorm(d // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(d // heads, eps=1e-6)
        self.out = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.RMSNorm(d, eps=1e-6)
        self.gate_up = nn.Linear(d, d * 4, bias=False)
        self.down = nn.Linear(d * 2, d, bias=False)

    def forward(self, x, bias):
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x.float())).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q, k = self.q_norm(q.float()).to(v.dtype), self.k_norm(k.float()).to(v.dtype)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(v.dtype))
        x = x + self.out(h.transpose(1, 2).reshape(b, n, d))
        gate, up = self.gate_up(self.ff_norm(x.float())).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def forward_first(self, x, bias):
        """Query-0-only final layer for PrivilegedCriticNet (mathematically identical to forward()[:, :1])."""
        b, n, d = x.shape
        h_dim = d // self.heads
        nx = self.norm(x.float())
        q = F.linear(nx[:, :1], self.qkv.weight[:d]).reshape(b, 1, self.heads, h_dim).transpose(1, 2)
        kv = F.linear(nx, self.qkv.weight[d:]).reshape(b, n, 2, self.heads, h_dim)
        k, v = kv.transpose(1, 3).unbind(2)
        q, k = self.q_norm(q.float()).to(v.dtype), self.k_norm(k.float()).to(v.dtype)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, :, :1, :].to(v.dtype))
        x0 = x[:, :1] + self.out(h.transpose(1, 2).reshape(b, 1, d))
        gate, up = self.gate_up(self.ff_norm(x0.float())).chunk(2, dim=-1)
        return x0 + self.down(F.silu(gate) * up)


def _refresh_gru_cell_params_hook(module, _incompatible):
    module._refresh_gru_cell_params()


class _ClientTrunk(nn.Module):
    """Same construction for both networks. They never share weights or state."""

    def __init__(self, config: ModelConfig | None = None, **kwargs):
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("pass ModelConfig or keyword fields")
        self.config = c = config or ModelConfig(**kwargs)
        self.d_model, self.gru_dim = d, g = c.d_model, c.gru_dim
        self.prefab_emb = nn.Embedding(c.prefab_buckets, c.emb_dim, padding_idx=0)
        self.anim_emb = nn.Embedding(c.anim_buckets, c.emb_dim, padding_idx=0)
        self.recipe_emb = nn.Embedding(c.recipe_buckets, c.emb_dim, padding_idx=0)
        self.rays = nn.Sequential(
            nn.Conv1d(3, 16, 3, padding=1, padding_mode="circular"), nn.SiLU(),
            nn.Conv1d(16, 16, 3, padding=1, padding_mode="circular"), nn.SiLU(), nn.Flatten(),
        )
        self.self_enc = nn.Linear((SELF_END - 24) + 16 * 8, d)
        self.ent_enc = nn.Linear(ENT_FEAT + 2 * c.emb_dim, d)
        self.inv_enc = nn.Linear(32 + c.emb_dim, d)
        self.rec_enc = nn.Linear(8 + c.emb_dim, d)
        self.spatial_bias = SpatialBias(c.n_heads)
        self.layers = nn.ModuleList(AttentionBlock(d, c.n_heads) for _ in range(c.n_layers))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.gru = nn.GRU(d, g)
        # Plain parameter tuple for branchless t==1 gru_cell (0 graph breaks under torch.compile).
        self._refresh_gru_cell_params()
        self.register_load_state_dict_post_hook(_refresh_gru_cell_params_hook)

    def _refresh_gru_cell_params(self):
        g = self._modules.get("gru")
        if g is not None:
            self._gru_cell_params = (g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "gru":
            self._refresh_gru_cell_params()

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse=recurse)
        self._refresh_gru_cell_params()
        return out

    def _tokens(self, obs, ids):
        flat = obs.reshape(-1, OBS)
        ids = ids.reshape(-1, IDS)
        ent = flat[:, INV_END:ENT_END].reshape(-1, 32, ENT_FEAT)
        inv = flat[:, SELF_END:INV_END].reshape(-1, 32, 32)
        rec = flat[:, ENT_END:].reshape(-1, 24, 8)
        pf = self.prefab_emb(klei_hash_to_bucket(ids[:, :64], self.prefab_emb.num_embeddings))
        anim = self.anim_emb(klei_hash_to_bucket(ids[:, 64:96], self.anim_emb.num_embeddings))
        recipe = self.recipe_emb(klei_hash_to_bucket(ids[:, 96:], self.recipe_emb.num_embeddings))
        rays = self.rays(flat[:, SELF_END - 24:SELF_END].reshape(-1, 3, 8))
        ego = self.self_enc(torch.cat((flat[:, :SELF_END - 24], rays), dim=-1))
        tokens = torch.cat((
            ego[:, None],
            self.ent_enc(torch.cat((ent, pf[:, 32:], anim), dim=-1)),
            self.inv_enc(torch.cat((inv, pf[:, :32]), dim=-1)),
            self.rec_enc(torch.cat((rec, recipe), dim=-1)),
        ), dim=1)
        valid = torch.cat((ent[..., 0], inv[..., 0], rec[..., 0]), dim=1) > 0.5
        valid = F.pad(valid, (1, 0), value=True)
        bias = self.spatial_bias(flat, ent).masked_fill(~valid[:, None, None, :], -torch.inf)
        return tokens, bias

    def _encode_trunk(self, obs, ids):
        tokens, bias = self._tokens(obs, ids)
        for block in self.layers:
            tokens = block(tokens, bias)
        return self.norm(tokens.float())

    def _context_from_tokens(self, tokens, batch_size, hx, done_mask):
        with torch.amp.autocast(tokens.device.type, enabled=False):
            x = tokens[:, 0].reshape(-1, batch_size, self.d_model).float()
            if hx is None:
                hx = x.new_zeros((batch_size, self.gru_dim))
            if x.shape[0] == 1:
                h0 = hx.reshape(batch_size, self.gru_dim)
                if done_mask is not None:
                    h0 = h0.masked_fill(done_mask.reshape(batch_size, 1).bool(), 0)
                h1 = torch._VF.gru_cell(x[0], h0, *self._gru_cell_params)
                return h1, tokens, h1
            y, h = _run_gru_with_resets(self.gru, x, hx.reshape(1, batch_size, self.gru_dim), done_mask)
        return y.reshape(-1, self.gru_dim), tokens, h.squeeze(0)

    def _context(self, tokens, bias, batch_size, hx, done_mask):
        for block in self.layers:
            tokens = block(tokens, bias)
        return self._context_from_tokens(self.norm(tokens.float()), batch_size, hx, done_mask)


def _action_masks(masks, validate_inputs):
    move = masks[:, MASK_MOVE_SL].bool()
    verb = masks[:, MASK_VERB_SL].bool()
    pair = masks[:, 178:2226].reshape(-1, 2, 32, 32).bool()
    first = torch.cat((
        masks[:, 18:178].reshape(-1, 5, 32).bool(),
        pair.any(-1), F.pad(masks[:, None, ARG_SLICES[-1]].bool(), (0, 8)),
    ), dim=1)
    if validate_inputs:
        if ((masks != 0) & (masks != 1)).any() or not (move[:, 0] & verb[:, 0]).all():
            raise ValueError("non-binary masks or missing STOP/NONE")
        if (first.any(-1) != verb[:, 1:]).any():
            raise ValueError("verb mask disagrees with legal arguments")
        if pair[:, 0].diagonal(dim1=-2, dim2=-1).any():
            raise ValueError("INV_APPLY_INV cannot target its source")
    return verb, move, first, pair


def _check_inputs(obs, ids, masks, actions, validate_inputs):
    shape = obs.shape[:-1]
    if obs.ndim not in (2, 3) or obs.shape[-1] != OBS or ids.shape != (*shape, IDS):
        raise ValueError(f"expected [B,{OBS}]/[B,{IDS}] or time-major [T,B,...] observations/IDs")
    if masks.shape != (*shape, MASKS):
        raise ValueError("masks shape mismatch")
    if validate_inputs and not torch.isfinite(obs).all():
        raise ValueError("non-finite observation")
    if actions is not None:
        if not isinstance(actions, torch.Tensor) or actions.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise TypeError("actions must be an integer tensor (not bool or float)")
        if actions.shape != (*shape, 4):
            raise ValueError(f"actions shape must be {(*shape, 4)}")


class DstNativeV1Actor(_ClientTrunk):
    """The complete deployment module. All inputs are client data or actor memory."""

    def __init__(self, config: ModelConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)
        d, g = self.d_model, self.gru_dim
        self.verb_head = nn.Linear(g, VERBS)
        self.verb_emb = nn.Embedding(VERBS, d)
        self.move_head = nn.Linear(g + d, MOVES)
        self.arg1_q = nn.Linear(g + d, d)
        self.arg1_ent_k = nn.Linear(d, d)
        self.inv_equip_head = nn.Linear(d, d)
        self.inv_use_head = nn.Linear(d, d)
        self.arg1_inv_k = nn.Linear(d, d)
        self.arg1_rec_k = nn.Linear(d, d)
        self.arg2_q = nn.Linear(g + 2 * d, d)
        self.arg2_inv_k = nn.Linear(d, d)
        self.arg2_ent_k = nn.Linear(d, d)
        # Zero-cheat client-only Tactical Risk Advisor head (runs on detached GRU context so
        # supervised risk loss never perturbs PPO action gradients).
        self.risk_head = nn.Sequential(nn.Linear(g, 64), nn.SiLU(), nn.Linear(64, 3))
        self.register_buffer("move_verbs", torch.tensor(MOVE_VERBS), persistent=False)
        self.register_buffer("stop_probs", (torch.arange(MOVES) == 0).float(), persistent=False)

    @torch.no_grad()
    def enforce_survival_bias_floor(self):
        self.verb_head.bias[1:].clamp_(min=-6.0)

    def encode(self, obs, ids, hx=None, done_mask=None, *, trunk_fn=None):
        tokens = (self._encode_trunk if trunk_fn is None else trunk_fn)(obs, ids)
        ctx, out, next_hx = self._context_from_tokens(tokens, obs.shape[-2], hx, done_mask)
        return ctx, out[:, 33:65], out[:, 1:33], out[:, 65:], next_hx

    def _pointer_logits(self, ctx, inv, ent, rec):
        b, d = ctx.shape[0], self.d_model
        z = torch.cat((ctx[:, None].expand(-1, VERBS, -1),
                       self.verb_emb.weight[None].expand(b, -1, -1)), dim=-1)
        move = self.move_head(z.index_select(1, self.move_verbs))
        q = self.arg1_q(z[:, 1:])

        def score(query, keys):
            return torch.bmm(query, keys.transpose(1, 2)) * (d ** -0.5)

        first = torch.cat((
            score(q[:, :2], self.arg1_ent_k(ent)),
            score(q[:, 2:3], self.inv_equip_head(inv)),
            score(q[:, 3:4], self.inv_use_head(inv)),
            score(q[:, 4:7], self.arg1_inv_k(inv)),
            F.pad(score(q[:, 7:8], self.arg1_rec_k(rec)), (0, 8)),
        ), dim=1)
        q2 = self.arg2_q(torch.cat((z[:, 6:8, None].expand(-1, -1, 32, -1),
                                    inv[:, None].expand(-1, 2, -1, -1)), dim=-1))
        second = torch.stack((score(q2[:, 0], self.arg2_inv_k(inv)),
                              score(q2[:, 1], self.arg2_ent_k(ent))), dim=1)
        return move, first, second

    def act_and_evaluate(self, obs, ids, masks, hx=None, actions=None, deterministic=False,
                         done_mask=None, validate_inputs=True, return_factors=False,
                         return_features=False, *, trunk_fn=None):
        """Sample or rescore [B,4] or [T,B,4]. Entropy integrates all legal branches."""
        _check_inputs(obs, ids, masks, actions, validate_inputs)
        shape = obs.shape[:-1]
        vm, mm, am, bm = _action_masks(masks.reshape(-1, MASKS), validate_inputs)
        ctx, inv, ent, rec, next_hx = self.encode(obs, ids, hx, done_mask, trunk_fn=trunk_fn)
        with torch.amp.autocast(ctx.device.type, enabled=False):
            logits = self.verb_head(ctx)
            ml, al, bl = self._pointer_logits(ctx, inv, ent, rec)
            risk_raw = self.risk_head(ctx.detach().float())
            p_win = risk_raw[..., 0].sigmoid()
            p_death_5s = risk_raw[..., 1].sigmoid()
            expected_dmg_5s = F.softplus(risk_raw[..., 2]) * 150.0

        def dist(x, mask, active=None):
            return masked_log_probs_and_entropy(x, mask, active, validate_inputs=validate_inputs)

        vlp, vp, hverb = dist(logits, vm)
        mlp, mp, mh = dist(ml, mm[:, None].expand_as(ml), vm.index_select(1, self.move_verbs))
        alp, ap, ah = dist(al, am, vm[:, 1:])
        blp, bp, bh = dist(bl, bm, am[:, 5:7] & vm[:, 6:8, None])
        hmove = (vp.index_select(1, self.move_verbs) * mh).sum(-1)
        harg = (vp[:, 1:] * ah).sum(-1) + (vp[:, 6:8] * (ap[:, 5:7] * bh).sum(-1)).sum(-1)
        # Branch-unbiased conditional entropy for PPO regularization: detach parent
        # selection probabilities so high-cardinality verbs (INV_EQUIP, INV_APPLY_WORLD)
        # cannot farm sub-branch entropy through verb_head at the expense of WORLD_PRIMARY/NONE.
        hmove_reg = (vp.detach().index_select(1, self.move_verbs) * mh).sum(-1)
        harg_reg = (vp.detach()[:, 1:] * ah).sum(-1) + (
            vp.detach()[:, 6:8] * (ap.detach()[:, 5:7] * bh).sum(-1)
        ).sum(-1)

        row = torch.arange(len(ctx), device=ctx.device)
        if actions is None:
            verb = _choose(vlp, vm, deterministic)
        else:
            move, verb, arg1, arg2 = actions.reshape(-1, 4).long().unbind(-1)
            if validate_inputs and ((verb < 0) | (verb >= VERBS) | ~vm[row, verb.clamp(0, 8)]).any():
                raise ValueError("supplied verb violates verb_mask")
        moving = (verb == 0) | (verb == 3) | (verb == 5)
        mi = torch.where(verb == 0, 0, torch.where(verb == 3, 1, 2))
        ai = (verb - 1).clamp(0, 7)
        bi = (verb - 6).clamp(0, 1)
        pair = (verb == 6) | (verb == 7)
        if actions is None:
            move = torch.where(moving, _choose(mlp[row, mi], mm, deterministic), 0)
            arg1 = torch.where(verb != 0, _choose(alp[row, ai], am[row, ai], deterministic), 0)
            arg2 = torch.where(pair, _choose(blp[row, bi, arg1], bm[row, bi, arg1], deterministic), 0)
        elif validate_inputs:
            if ((move < 0) | (move >= MOVES) | (moving & ~mm[row, move.clamp(0, 8)])).any():
                raise ValueError("supplied move_dir violates move_mask")
            if ((arg1 < 0) | (arg1 >= 32) | torch.where(
                verb == 0, arg1 != 0, ~am[row, ai, arg1.clamp(0, 31)]
            )).any():
                raise ValueError("supplied arg1 violates legal mask or nonzero-unused rule")
            if ((arg2 < 0) | (arg2 >= 32) | torch.where(
                pair, ~bm[row, bi, arg1, arg2.clamp(0, 31)], arg2 != 0
            )).any():
                raise ValueError("supplied arg2 violates legal mask or nonzero-unused rule")

        log_prob = (vlp[row, verb] + torch.where(moving, mlp[row, mi, move], 0.0)
                    + torch.where(verb != 0, alp[row, ai, arg1], 0.0)
                    + torch.where(pair, blp[row, bi, arg1, arg2], 0.0))
        if ctx.device.type == "mps":
            log_prob = log_prob.clamp_min(torch.finfo(torch.float32).min)
        out = dict(actions=torch.stack((move, verb, arg1, arg2), -1).byte(),
                   log_prob=log_prob, entropy=hverb + hmove + harg,
                   ent_verb=hverb, ent_move=hmove, ent_arg=harg,
                   ent_move_reg=hmove_reg, ent_arg_reg=harg_reg,
                   verb_logits=logits.float(), verb_probs=vp, move_active=moving,
                   move_probs=torch.where(moving[:, None], mp[row, mi], self.stop_probs),
                   p_win=p_win, p_death_5s=p_death_5s, expected_dmg_5s=expected_dmg_5s)
        if return_factors:
            out.update(move_cond=mp, arg1_cond=ap, arg2_cond=bp)
        if return_features:
            out.update(context=ctx, entity_tokens=ent,
                       risk_win_logit=risk_raw[..., 0], risk_death_5s_logit=risk_raw[..., 1],
                       risk_dmg_norm=expected_dmg_5s / 150.0)
        out = {key: x.reshape(*shape, *x.shape[1:]) for key, x in out.items()}
        out["next_hx"] = next_hx
        return out

    forward = act_and_evaluate


def symlog(x):
    return x.sign() * x.abs().log1p()


def symexp(x):
    return x.sign() * x.abs().expm1()


class HLGauss(nn.Module):
    """Two-hot projection and Gaussian histogram targets on one symlog grid.

    The adjacent-bin representation preserves E[return] exactly. Training uses
    the smoothed histogram (normal CDF integrated between bin midpoints, tails
    assigned to the endpoints). Decode *each* center before taking expectations.
    """
    bins = 51
    limit = 80.0
    delta = 2 * math.log1p(limit) / (bins - 1)
    sigma = 0.75 * delta

    def __init__(self):
        super().__init__()
        centers = torch.arange(-25, 26, dtype=torch.float32) * self.delta
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("support", symexp(centers), persistent=False)
        self.register_buffer("edges", (centers[1:] + centers[:-1]) / 2, persistent=False)

    def two_hot(self, returns):
        x = returns.float().clamp(-self.limit, self.limit)
        lo = ((symlog(x) / self.delta) + 25).floor().long().clamp(0, self.bins - 2)
        lower, upper = self.support[lo], self.support[lo + 1]
        fraction = ((x - lower) / (upper - lower)).clamp(0, 1)
        p = x.new_zeros((*x.shape, self.bins))
        p.scatter_(-1, lo.unsqueeze(-1), (1 - fraction).unsqueeze(-1))
        return p.scatter_(-1, (lo + 1).unsqueeze(-1), fraction.unsqueeze(-1))

    def encode(self, returns):
        with torch.amp.autocast(returns.device.type, enabled=False):
            center = symlog(returns.float().clamp(-self.limit, self.limit))
            z = (self.edges - center.unsqueeze(-1)) / (self.sigma * math.sqrt(2.0))
            cdf = 0.5 * (1 + z.erf())
            return torch.cat((cdf[..., :1], cdf.diff(dim=-1), 1 - cdf[..., -1:]), dim=-1)

    def decode(self, logits):
        with torch.amp.autocast(logits.device.type, enabled=False):
            return (logits.float().softmax(dim=-1) * self.support).sum(dim=-1)

    def loss(self, logits, returns, *, reduction="mean"):
        with torch.amp.autocast(logits.device.type, enabled=False):
            return F.cross_entropy(logits.float().movedim(-1, 1), self.encode(returns).movedim(-1, 1),
                                   reduction=reduction)


class PrivilegedCriticNet(_ClientTrunk):
    """Separate recurrent value network. Privileged features are optional."""

    def __init__(self, config: ModelConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)
        self.priv_global = nn.Linear(16, self.d_model, bias=False)
        self.priv_ent = nn.Linear(16, self.d_model, bias=False)
        self.distribution = HLGauss() if self.config.value_mode == "hl_gauss" else None
        self.value_head = nn.Linear(self.gru_dim, HLGauss.bins if self.distribution else 1)

    def _encode_trunk(self, obs, ids, priv_obs=None):
        tokens, bias = self._tokens(obs, ids)
        if priv_obs is not None:
            if priv_obs.shape != (*obs.shape[:-1], PRIV_OBS):
                raise ValueError("critic requires 16 global + 32 × 16 privileged features")
            priv = priv_obs.reshape(-1, PRIV_OBS)
            global_tok = self.priv_global(priv[:, :16])
            entity_tok = self.priv_ent(priv[:, 16:].reshape(-1, 32, 16))
            tokens = torch.cat((tokens[:, :1] + global_tok[:, None],
                                tokens[:, 1:33] + entity_tok, tokens[:, 33:]), dim=1)
        for block in self.layers[:-1]:
            tokens = block(tokens, bias)
        tokens = self.layers[-1].forward_first(tokens, bias)
        return self.norm(tokens.float())

    def forward(self, obs, ids, priv_obs=None, hx=None, done_mask=None, *,
                trunk_fn=None, return_hidden: bool = False):
        tokens = (self._encode_trunk if trunk_fn is None else trunk_fn)(obs, ids, priv_obs)
        ctx, _, next_hx = self._context_from_tokens(tokens, obs.shape[-2], hx, done_mask)
        with torch.amp.autocast(ctx.device.type, enabled=False):
            logits = self.value_head(ctx).reshape(*obs.shape[:-1], -1)
        value = self.distribution.decode(logits) if self.distribution else logits.squeeze(-1)
        out = {"value": value, "value_logits": logits, "next_hx": next_hx}
        if return_hidden:
            out["hidden"] = ctx.reshape(*obs.shape[:-1], self.gru_dim)
        return out

    def loss(self, out, returns, *, reduction="mean"):
        if self.distribution is None:
            return 0.5 * F.mse_loss(out["value"], returns.float(), reduction=reduction)
        return self.distribution.loss(out["value_logits"], returns, reduction=reduction)


class DstNativeV1ActorCritic(nn.Module):
    def __init__(self, config: ModelConfig | None = None, **kwargs):
        super().__init__()
        self.actor = DstNativeV1Actor(config, **kwargs)
        self.config = self.actor.config
        self.critic = PrivilegedCriticNet(self.config)
        self.aux_heads = nn.ModuleDict()
        if self.config.aux_heads:
            self.aux_heads.update({
                "hp_frac": nn.Linear(self.config.d_model, 1),
                "incoming_hit": nn.Linear(self.config.gru_dim, 1),
                "windup_next": nn.Linear(self.config.d_model, 1),
            })

    def policy_parameters(self):
        risk_ids = {id(p) for p in self.actor.risk_head.parameters()}
        for p in self.actor.parameters():
            if id(p) not in risk_ids:
                yield p
        yield from self.aux_heads.parameters()

    def risk_parameters(self):
        yield from self.actor.risk_head.parameters()

    def actor_parameters(self):
        yield from self.policy_parameters()
        yield from self.risk_parameters()

    def evaluate_actor(self, obs, ids, masks, hx=None, actions=None, deterministic=False,
                       *, done_mask=None, validate_inputs=True, trunk_fn=None):
        """Client-only actor + optional training aux heads, strictly independent of the critic."""
        aux = self.training and bool(self.aux_heads)
        need_features = self.training
        out = self.actor(obs, ids, masks, hx, actions, deterministic, done_mask, validate_inputs,
                         return_features=need_features, trunk_fn=trunk_fn)
        if need_features:
            context, entities = out.pop("context"), out.pop("entity_tokens")
            if aux:
                with torch.amp.autocast(context.device.type, enabled=False):
                    for name, head in self.aux_heads.items():
                        x = context if name == "incoming_hit" else entities
                        out[name] = head(x).squeeze(-1)
        return out

    def act_and_evaluate(self, obs, ids, masks, hx=None, actions=None, deterministic=False,
                         *, priv_obs=None, critic_hx=None, done_mask=None, validate_inputs=True):
        out = self.evaluate_actor(obs, ids, masks, hx, actions, deterministic,
                                  done_mask=done_mask, validate_inputs=validate_inputs)
        critic = self.critic(obs, ids, priv_obs, critic_hx, done_mask)
        out.update(value=critic["value"], value_logits=critic["value_logits"],
                   next_critic_hx=critic["next_hx"])
        return out

    forward = act_and_evaluate


def save_checkpoint(path, model: DstNativeV1ActorCritic, *, actor_opt=None, critic_opt=None,
                    training_state=None) -> None:
    """Publish only complete trainer snapshots. Actor export never needs the critic."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION, "obs_spec": OBS_SPEC,
        "model_config": asdict(model.config),
        "actor_state_dict": model.actor.state_dict(),
        "critic_state_dict": model.critic.state_dict(),
        "aux_state_dict": model.aux_heads.state_dict(),
        "actor_opt": None if actor_opt is None else actor_opt.state_dict(),
        "critic_opt": None if critic_opt is None else critic_opt.state_dict(),
        "training_state": dict(training_state or {}),
    }
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            torch.save(payload, stream)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_checkpoint(path, expected_config):
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = data.get("obs_spec") if isinstance(data, dict) else None
    if spec != OBS_SPEC or any(type(v) is not int for v in spec) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"checkpoint {SCHEMA_VERSION} schema or ABI mismatch")
    raw = data.get("model_config")
    if not isinstance(raw, dict) or set(raw) != set(asdict(ModelConfig())):
        raise ValueError("checkpoint architecture fields mismatch")
    config = ModelConfig(**raw)
    if expected_config is not None and config != expected_config:
        raise ValueError(f"checkpoint architecture mismatch: {config} != {expected_config}")
    return data, config


def load_actor(path, device="cpu", *, expected_config=None) -> DstNativeV1Actor:
    data, config = _read_checkpoint(path, expected_config)
    actor = DstNativeV1Actor(config)
    actor.load_state_dict(data["actor_state_dict"], strict=True)
    return actor.to(device).eval()


def load_checkpoint(path, device="cpu", *, model=None, actor_opt=None, critic_opt=None, expected_config=None,
                    load_critic=True):
    """Return (model, training_state). To restore optimizers pass their bound model."""
    if model is None and (actor_opt is not None or critic_opt is not None):
        raise ValueError("optimizer restore requires the model bound to those optimizers")
    data, config = _read_checkpoint(path, expected_config)
    if model is None:
        model = DstNativeV1ActorCritic(config)
    if model.config != config:
        raise ValueError("model and checkpoint architecture mismatch")
    model.actor.load_state_dict(data["actor_state_dict"], strict=True)
    if load_critic:
        model.critic.load_state_dict(data["critic_state_dict"], strict=True)
    elif critic_opt is not None:
        raise ValueError("critic optimizer requires load_critic=True")
    else:
        model.critic = None
    model.aux_heads.load_state_dict(data["aux_state_dict"], strict=True)
    model.to(device)
    for key, optimizer in (("actor_opt", actor_opt), ("critic_opt", critic_opt)):
        if optimizer is not None:
            if data[key] is None:
                raise ValueError(f"checkpoint missing {key} state")
            optimizer.load_state_dict(data[key])
    return model, data["training_state"]
