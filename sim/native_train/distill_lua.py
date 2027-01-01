#!/usr/bin/env python3
"""Distill full-size `dst_native_v1.2` CUDA champions into compact pure-Lua 5.1.4 models.

Workflow:
  1. `collect`: Roll out a full-size teacher (`d=192, L=3, g=256`) on real-Lua TRAIN seeds
     (< 1_000_000) with optional student DAgger mixing, storing compact zero-Charlie episodes
     (obs, ids, masks, actions, dones).
  2. `train`: Train a compact `DstNativeV1Actor` student (`d=64, L=1, n_heads=4, g=96,
     emb=16, prefab=512, anim=256, recipe=128`, ~185K params) via truncated-BPTT online
     teacher KL distillation across all 4 hierarchical action heads `(verb, move, arg1, arg2)`
     plus Risk Advisor `(p_win, p_death_5s, expected_dmg_5s)` distillation and hard-action CE.
  3. `export`: Quantize the trained compact student to per-row symmetric int8 + Base64 blob
     with SHA-256 checksum and emit a standalone Lua 5.1.4 weights module consumable by
     `mod/scripts/dst_mcp/native_rl_lua_runtime.lua`.
  4. `verify`: Verify int8 quantization fidelity against PyTorch float32 logits/actions.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    ARG_SLICES, IDS, MASKS, MOVE_VERBS, MOVES, OBS, OBS_SPEC, SCHEMA_VERSION, VERBS,
)
from .env import MultiScenarioPool, stage_scenarios
from .eval import VAL_SEED_MIN, client_tensors, evaluate_policy, read_step_charlie_hits, scenario_configs
from .model import (
    DstNativeV1Actor, DstNativeV1ActorCritic, ModelConfig, configure_torch_fast,
    load_checkpoint, make_adam_fast, make_autocast, masked_log_probs_and_entropy,
    resolve_device, save_checkpoint,
)

LUA_STUDENT_SCHEMA = "dst_native_v1.2_lua_int8_v1"

DEFAULT_STUDENT_CONFIG = ModelConfig(
    d_model=64,
    n_layers=1,
    n_heads=4,
    gru_dim=96,
    prefab_buckets=512,
    anim_buckets=256,
    recipe_buckets=128,
    emb_dim=16,
    value_mode="scalar",
    aux_heads=False,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _masked_kl(p_teacher: torch.Tensor, lp_student: torch.Tensor, mask: torch.Tensor,
               active: torch.Tensor | None = None) -> torch.Tensor:
    """Exact forward KL(p_teacher || p_student) masked strictly to legal entries."""
    legal = mask.bool()
    if active is not None:
        legal = legal & active.bool().unsqueeze(-1)
    p = torch.where(legal, p_teacher.float().clamp_min(1e-12), 0.0)
    log_p = torch.where(legal, p.log(), 0.0)
    lp_s = torch.where(legal, lp_student.float(), 0.0)
    kl = (p * (log_p - lp_s)).sum(dim=-1).clamp_min(0.0)
    if active is not None:
        return torch.where(active.bool(), kl, 0.0)
    return kl


def _forward_all_factors(actor: DstNativeV1Actor, obs: torch.Tensor, ids: torch.Tensor,
                         masks: torch.Tensor, hx: torch.Tensor | None,
                         done_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Run actor on `[T, B, ...]` and return exact masked log-probs, probs, and risk heads."""
    t_steps, batch_size = obs.shape[:2]
    ctx, inv, ent, rec, next_hx = actor.encode(obs, ids, hx=hx, done_mask=done_mask)
    mflat = masks.reshape(-1, MASKS)
    move_m = mflat[:, :MOVES].bool()
    verb_m = mflat[:, MOVES:MOVES + VERBS].bool()
    pair_m = mflat[:, 178:2226].reshape(-1, 2, 32, 32).bool()
    first_m = torch.cat((
        mflat[:, 18:178].reshape(-1, 5, 32).bool(),
        pair_m.any(-1),
        F.pad(mflat[:, None, ARG_SLICES[-1]].bool(), (0, 8)),
    ), dim=1)

    with torch.amp.autocast(ctx.device.type, enabled=False):
        verb_logits = actor.verb_head(ctx)
        ml, al, bl = actor._pointer_logits(ctx, inv, ent, rec)
        risk_raw = actor.risk_head(ctx.float())

    vlp, vp, _ = masked_log_probs_and_entropy(verb_logits, verb_m, validate_inputs=False)
    move_active_v = verb_m.index_select(1, actor.move_verbs)
    mlp, mp, _ = masked_log_probs_and_entropy(
        ml, move_m[:, None].expand_as(ml), move_active_v, validate_inputs=False,
    )
    alp, ap, _ = masked_log_probs_and_entropy(al, first_m, verb_m[:, 1:], validate_inputs=False)
    pair_active = first_m[:, 5:7] & verb_m[:, 6:8, None]
    blp, bp, _ = masked_log_probs_and_entropy(bl, pair_m, pair_active, validate_inputs=False)

    return dict(
        vlp=vlp.reshape(t_steps, batch_size, VERBS),
        vp=vp.reshape(t_steps, batch_size, VERBS),
        verb_m=verb_m.reshape(t_steps, batch_size, VERBS),
        mlp=mlp.reshape(t_steps, batch_size, 3, MOVES),
        mp=mp.reshape(t_steps, batch_size, 3, MOVES),
        move_m=move_m.reshape(t_steps, batch_size, MOVES),
        move_active_v=move_active_v.reshape(t_steps, batch_size, 3),
        alp=alp.reshape(t_steps, batch_size, 8, 32),
        ap=ap.reshape(t_steps, batch_size, 8, 32),
        first_m=first_m.reshape(t_steps, batch_size, 8, 32),
        blp=blp.reshape(t_steps, batch_size, 2, 32, 32),
        bp=bp.reshape(t_steps, batch_size, 2, 32, 32),
        pair_m=pair_m.reshape(t_steps, batch_size, 2, 32, 32),
        pair_active=pair_active.reshape(t_steps, batch_size, 2, 32),
        risk_win_logit=risk_raw[..., 0].reshape(t_steps, batch_size),
        risk_death_logit=risk_raw[..., 1].reshape(t_steps, batch_size),
        risk_dmg_norm=(F.softplus(risk_raw[..., 2])).reshape(t_steps, batch_size),
        p_win=risk_raw[..., 0].sigmoid().reshape(t_steps, batch_size),
        p_death_5s=risk_raw[..., 1].sigmoid().reshape(t_steps, batch_size),
        next_hx=next_hx,
    )


def distillation_loss(
    teacher_actor: DstNativeV1Actor,
    student_actor: DstNativeV1Actor,
    obs: torch.Tensor,
    ids: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    dones: torch.Tensor,
    *,
    burn_in: int = 8,
    ce_weight: float = 0.25,
    risk_weight: float = 0.30,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Truncated-BPTT 4-head factored KL + hard CE + Risk Advisor distillation loss."""
    t_steps, batch_size = obs.shape[:2]
    done_mask = dones.bool()
    with torch.no_grad():
        t_out = _forward_all_factors(teacher_actor, obs, ids, masks, None, done_mask)
    s_out = _forward_all_factors(student_actor, obs, ids, masks, None, done_mask)

    sl = slice(min(burn_in, max(0, t_steps - 1)), t_steps)
    kl_verb = _masked_kl(t_out["vp"][sl], s_out["vlp"][sl], s_out["verb_m"][sl]).mean()

    t_vp_m = t_out["vp"][sl].index_select(-1, student_actor.move_verbs)
    kl_move_per_v = _masked_kl(
        t_out["mp"][sl], s_out["mlp"][sl],
        s_out["move_m"][sl][..., None, :].expand_as(s_out["mlp"][sl]),
        s_out["move_active_v"][sl],
    )
    kl_move = (t_vp_m * kl_move_per_v).sum(-1).mean()

    t_vp_a = t_out["vp"][sl][..., 1:]
    kl_arg1_per_v = _masked_kl(
        t_out["ap"][sl], s_out["alp"][sl], s_out["first_m"][sl], s_out["verb_m"][sl][..., 1:],
    )
    kl_arg1 = (t_vp_a * kl_arg1_per_v).sum(-1).mean()

    t_vp_p = t_out["vp"][sl][..., 6:8]
    t_ap_p = t_out["ap"][sl][..., 5:7, :]
    kl_arg2_per_a = _masked_kl(
        t_out["bp"][sl], s_out["blp"][sl], s_out["pair_m"][sl], s_out["pair_active"][sl],
    )
    kl_arg2 = (t_vp_p * (t_ap_p * kl_arg2_per_a).sum(-1)).sum(-1).mean()

    # Optional hard-action CE anchor on teacher-collected actions
    act = actions[sl].long()
    mv, vb, a1, a2 = act.unbind(-1)
    ce_verb = -s_out["vlp"][sl].gather(-1, vb.unsqueeze(-1)).squeeze(-1).mean()
    moving = (vb == 0) | (vb == 3) | (vb == 5)
    mi = torch.where(vb == 0, 0, torch.where(vb == 3, 1, 2))
    mlp_sel = s_out["mlp"][sl].gather(-2, mi.unsqueeze(-1).unsqueeze(-1).expand(*mi.shape, 1, MOVES)).squeeze(-2)
    ce_move = -(mlp_sel.gather(-1, mv.unsqueeze(-1)).squeeze(-1) * moving.float()).sum() / moving.float().sum().clamp_min(1.0)
    has_a1 = vb > 0
    ai = (vb - 1).clamp(0, 7)
    alp_sel = s_out["alp"][sl].gather(-2, ai.unsqueeze(-1).unsqueeze(-1).expand(*ai.shape, 1, 32)).squeeze(-2)
    ce_arg1 = -(alp_sel.gather(-1, a1.unsqueeze(-1)).squeeze(-1) * has_a1.float()).sum() / has_a1.float().sum().clamp_min(1.0)

    # Risk Advisor distillation (match teacher's p_win, p_death_5s, expected_dmg_5s)
    loss_risk_win = F.binary_cross_entropy_with_logits(
        s_out["risk_win_logit"][sl], t_out["p_win"][sl].detach(),
    )
    loss_risk_death = F.binary_cross_entropy_with_logits(
        s_out["risk_death_logit"][sl], t_out["p_death_5s"][sl].detach(),
    )
    loss_risk_dmg = F.smooth_l1_loss(
        s_out["risk_dmg_norm"][sl], t_out["risk_dmg_norm"][sl].detach(), beta=0.25,
    )
    loss_risk = loss_risk_win + loss_risk_death + loss_risk_dmg

    kl_total = kl_verb + kl_move + kl_arg1 + kl_arg2
    ce_total = ce_verb + ce_move + ce_arg1
    total = kl_total + ce_weight * ce_total + risk_weight * loss_risk
    metrics = dict(
        loss=float(total.detach().item()),
        kl_verb=float(kl_verb.detach().item()),
        kl_move=float(kl_move.detach().item()),
        kl_arg1=float(kl_arg1.detach().item()),
        kl_arg2=float(kl_arg2.detach().item()),
        ce=float(ce_total.detach().item()),
        risk=float(loss_risk.detach().item()),
    )
    return total, metrics


def collect_trajectories(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    bf16 = configure_torch_fast(device)
    teacher_path = args.teacher.resolve()
    teacher, _ = load_checkpoint(teacher_path, device, load_critic=False)
    teacher.eval()

    student = None
    if args.student is not None and args.dagger_beta > 0.0:
        student, _ = load_checkpoint(args.student.resolve(), device, load_critic=False)
        student.eval()

    pool_opts = json.loads(args.pool_options) if args.pool_options else {}
    if args.shard == "ag":
        shard_arg = "caves"
        pool_opts.setdefault("scenario_mix", ["ancient_guardian"])
    else:
        shard_arg = "overworld" if args.shard == "ow" else "caves"
        pool_opts.setdefault("scenario_mix", list(stage_scenarios(shard_arg, "full")))

    configs = scenario_configs(
        shard_arg, args.num_envs, args.seed, real_lua=True, pool_options=pool_opts, training=True,
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ep_obs, ep_ids, ep_masks, ep_actions, ep_dones = [], [], [], [], []
    kept_steps = 0
    total_eps = 0
    kept_eps = 0
    charlie_dropped = 0
    t0 = time.monotonic()

    with MultiScenarioPool.from_configs(configs, args.lib_path) as pool:
        n = pool.num_envs
        seeds = rng.integers(0, VAL_SEED_MIN, size=n, dtype=np.uint64)
        batch = pool.reset(seeds=seeds)
        hx_t = torch.zeros((n, teacher.config.gru_dim), device=device)
        hx_s = torch.zeros((n, student.config.gru_dim), device=device) if student is not None else None
        prev_done = torch.zeros(n, dtype=torch.bool, device=device)

        lane_buf = [dict(obs=[], ids=[], masks=[], actions=[], dones=[], charlie=0) for _ in range(n)]

        while kept_steps < args.target_steps:
            obs_np, ids_np, masks_np = batch
            obs_t, ids_t, masks_t = client_tensors(batch, device)
            with torch.inference_mode(), make_autocast(device, bf16):
                t_out = teacher.actor.act_and_evaluate(
                    obs_t, ids_t, masks_t, hx=hx_t,
                    deterministic=args.deterministic, done_mask=prev_done, validate_inputs=False,
                )
                hx_t = t_out["next_hx"]
                t_act = t_out["actions"].cpu().numpy()
                exec_act = t_act
                if student is not None and hx_s is not None:
                    s_out = student.actor.act_and_evaluate(
                        obs_t, ids_t, masks_t, hx=hx_s,
                        deterministic=False, done_mask=prev_done, validate_inputs=False,
                    )
                    hx_s = s_out["next_hx"]
                    s_act = s_out["actions"].cpu().numpy()
                    use_s = rng.random(n) < args.dagger_beta
                    exec_act = np.where(use_s[:, None], s_act, t_act)

            next_seeds = rng.integers(0, VAL_SEED_MIN, size=n, dtype=np.uint64)
            new_obs, new_ids, new_masks, _, dones = pool.step(exec_act, next_seeds=next_seeds)
            ch = read_step_charlie_hits(pool, n)

            for i in range(n):
                b = lane_buf[i]
                b["obs"].append(obs_np[i].copy())
                b["ids"].append(ids_np[i].copy())
                b["masks"].append(masks_np[i].copy())
                # Always supervise with teacher action (DAgger!), even if student stepped.
                b["actions"].append(t_act[i].copy())
                b["dones"].append(1 if len(b["obs"]) == 1 else 0)
                if ch is not None:
                    b["charlie"] += int(ch[i])
                if dones[i]:
                    total_eps += 1
                    if b["charlie"] == 0 and len(b["obs"]) >= 8:
                        ep_obs.append(np.asarray(b["obs"], dtype=np.float16))
                        ep_ids.append(np.asarray(b["ids"], dtype=np.uint32))
                        ep_masks.append(np.packbits(np.asarray(b["masks"], dtype=np.uint8), axis=-1))
                        ep_actions.append(np.asarray(b["actions"], dtype=np.uint8))
                        ep_dones.append(np.asarray(b["dones"], dtype=np.uint8))
                        kept_steps += len(b["obs"])
                        kept_eps += 1
                    else:
                        charlie_dropped += 1
                    lane_buf[i] = dict(obs=[], ids=[], masks=[], actions=[], dones=[], charlie=0)

            prev_done = torch.from_numpy(np.not_equal(dones, 0)).to(device)
            batch = (new_obs, new_ids, new_masks)

            if total_eps > 0 and total_eps % 40 == 0:
                print(
                    f"[collect {args.shard}] steps={kept_steps}/{args.target_steps} "
                    f"kept_eps={kept_eps}/{total_eps} charlie_drop={charlie_dropped} "
                    f"elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    obs_cat = np.concatenate(ep_obs, axis=0)
    ids_cat = np.concatenate(ep_ids, axis=0)
    masks_cat = np.concatenate(ep_masks, axis=0)
    act_cat = np.concatenate(ep_actions, axis=0)
    done_cat = np.concatenate(ep_dones, axis=0)
    ep_starts = np.flatnonzero(done_cat).astype(np.int64)

    npz_path = out_dir / "dataset.npz"
    np.savez(
        npz_path,
        obs=obs_cat,
        ids=ids_cat,
        masks_packed=masks_cat,
        actions=act_cat,
        dones=done_cat,
        ep_starts=ep_starts,
    )
    meta = dict(
        shard=args.shard,
        teacher=str(teacher_path),
        teacher_sha256=sha256_file(teacher_path),
        kept_steps=int(len(obs_cat)),
        kept_eps=kept_eps,
        total_eps=total_eps,
        charlie_dropped=charlie_dropped,
        dagger_beta=args.dagger_beta,
        elapsed_s=round(time.monotonic() - t0, 2),
    )
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[collect {args.shard}] DONE {json.dumps(meta)}", flush=True)
    return 0


def train_student(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    bf16 = configure_torch_fast(device)
    teacher_path = args.teacher.resolve()
    teacher, _ = load_checkpoint(teacher_path, device, load_critic=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student_cfg = ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        gru_dim=args.gru_dim,
        prefab_buckets=args.prefab_buckets,
        anim_buckets=args.anim_buckets,
        recipe_buckets=args.recipe_buckets,
        emb_dim=args.emb_dim,
        value_mode="scalar",
        aux_heads=False,
    )
    if args.resume is not None:
        student, _ = load_checkpoint(args.resume.resolve(), device, expected_config=student_cfg, load_critic=False)
    else:
        student = DstNativeV1ActorCritic(student_cfg).to(device)
    student.train()
    opt = make_adam_fast(student.actor.parameters(), lr=args.lr, device=device)

    npz = np.load(args.data.resolve() / "dataset.npz")
    obs_all = npz["obs"]
    ids_all = npz["ids"]
    masks_packed = npz["masks_packed"]
    act_all = npz["actions"]
    done_all = npz["dones"]
    total_n = len(obs_all)
    clip_len = args.clip_len
    if total_n <= clip_len:
        raise ValueError(f"dataset too short ({total_n}) for clip_len={clip_len}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.monotonic()
    best_loss = math.inf
    running = []

    for step in range(1, args.steps + 1):
        starts = rng.integers(0, total_n - clip_len, size=args.batch_size)
        idx = starts[None, :] + np.arange(clip_len)[:, None]  # [T, B]
        obs_b = torch.from_numpy(obs_all[idx].astype(np.float32)).to(device, non_blocking=True)
        ids_b = torch.from_numpy(ids_all[idx].astype(np.int64)).to(device, non_blocking=True)
        m_unpacked = np.unpackbits(masks_packed[idx], axis=-1)[..., :MASKS]
        masks_b = torch.from_numpy(m_unpacked).to(device, non_blocking=True)
        act_b = torch.from_numpy(act_all[idx]).to(device, non_blocking=True)
        done_b = torch.from_numpy(done_all[idx]).to(device, non_blocking=True)
        done_b[0] = 1  # Always reset hidden state at start of sampled clip.

        progress = (step - 1) / max(1, args.steps)
        lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        with make_autocast(device, bf16):
            loss, metrics = distillation_loss(
                teacher.actor, student.actor, obs_b, ids_b, masks_b, act_b, done_b,
                burn_in=args.burn_in, ce_weight=args.ce_weight, risk_weight=args.risk_weight,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
        opt.step()
        student.actor.enforce_survival_bias_floor()
        running.append(metrics["loss"])

        if step % args.log_every == 0 or step == args.steps:
            avg_loss = float(np.mean(running[-args.log_every:]))
            print(
                f"[distill {args.shard}] step={step}/{args.steps} lr={lr_now:.2e} "
                f"loss={avg_loss:.4f} kl_v={metrics['kl_verb']:.4f} kl_m={metrics['kl_move']:.4f} "
                f"kl_a1={metrics['kl_arg1']:.4f} kl_a2={metrics['kl_arg2']:.4f} "
                f"risk={metrics['risk']:.4f} elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )
            state = dict(step=step, shard=args.shard, teacher_sha256=sha256_file(teacher_path), avg_loss=avg_loss)
            save_checkpoint(out_dir / "latest.pt", student, training_state=state)
            if avg_loss < best_loss:
                best_loss = avg_loss
                save_checkpoint(out_dir / "best.pt", student, training_state=state)

    print(f"[distill {args.shard}] DONE best_loss={best_loss:.4f} ckpt={out_dir / 'best.pt'}", flush=True)
    return 0


def _quantize_matrix_int8(tensor: torch.Tensor) -> tuple[bytes, list[float], int, int]:
    """Per-row symmetric int8 quantization: q in [-127, 127], stored as uint8 (q + 128)."""
    w = tensor.detach().cpu().float().numpy()
    if w.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int32)
    u8 = (q + 128).astype(np.uint8)
    return u8.tobytes(), [round(float(s), 8) for s in scales.tolist()], int(rows), int(cols)


def _fmt_floats(tensor: torch.Tensor) -> list[float]:
    arr = tensor.detach().cpu().float().reshape(-1).numpy()
    return [round(float(x), 7) for x in arr.tolist()]


def build_lua_weights_spec(actor: DstNativeV1Actor, *, specialist: str,
                           source_sha: str = "") -> dict[str, Any]:
    """Quantize a `DstNativeV1Actor` into the exact spec consumed by `native_rl_lua_runtime.lua`."""
    c = actor.config
    blob_parts: list[bytes] = []
    mats: dict[str, dict[str, Any]] = {}
    offset = 1  # 1-indexed Lua byte array offset

    def add_mat(name: str, tensor: torch.Tensor) -> None:
        nonlocal offset
        raw, scales, rows, cols = _quantize_matrix_int8(tensor)
        mats[name] = dict(off=offset, r=rows, c=cols, s=scales)
        blob_parts.append(raw)
        offset += len(raw)

    # Embeddings
    add_mat("prefab_emb", actor.prefab_emb.weight)
    add_mat("anim_emb", actor.anim_emb.weight)
    add_mat("recipe_emb", actor.recipe_emb.weight)

    # Circular 1D ray convolutions: Conv1d(in_c, out_c, k=3) -> [out_c, in_c * 3]
    add_mat("rays_w1", actor.rays[0].weight.reshape(16, -1))
    add_mat("rays_w2", actor.rays[2].weight.reshape(16, -1))

    # Token encoders
    add_mat("self_w", actor.self_enc.weight)
    add_mat("ent_w", actor.ent_enc.weight)
    add_mat("inv_w", actor.inv_enc.weight)
    add_mat("rec_w", actor.rec_enc.weight)

    # Spatial bias MLP
    add_mat("sb_w1", actor.spatial_bias.net[0].weight)
    add_mat("sb_w2", actor.spatial_bias.net[2].weight)

    # Transformer attention blocks
    layer_norms: list[dict[str, list[float]]] = []
    for li, blk in enumerate(actor.layers):
        p = f"l{li}_"
        add_mat(p + "qkv", blk.qkv.weight)
        add_mat(p + "out", blk.out.weight)
        add_mat(p + "gate_up", blk.gate_up.weight)
        add_mat(p + "down", blk.down.weight)
        layer_norms.append(dict(
            norm=_fmt_floats(blk.norm.weight),
            q_norm=_fmt_floats(blk.q_norm.weight),
            k_norm=_fmt_floats(blk.k_norm.weight),
            ff_norm=_fmt_floats(blk.ff_norm.weight),
        ))

    # GRUCell
    add_mat("gru_w_ih", actor.gru.weight_ih_l0)
    add_mat("gru_w_hh", actor.gru.weight_hh_l0)

    # Policy + pointer + risk heads
    add_mat("verb_w", actor.verb_head.weight)
    add_mat("move_w", actor.move_head.weight)
    add_mat("arg1_q_w", actor.arg1_q.weight)
    add_mat("arg1_ent_k_w", actor.arg1_ent_k.weight)
    add_mat("inv_equip_w", actor.inv_equip_head.weight)
    add_mat("inv_use_w", actor.inv_use_head.weight)
    add_mat("arg1_inv_k_w", actor.arg1_inv_k.weight)
    add_mat("arg1_rec_k_w", actor.arg1_rec_k.weight)
    add_mat("arg2_q_w", actor.arg2_q.weight)
    add_mat("arg2_inv_k_w", actor.arg2_inv_k.weight)
    add_mat("arg2_ent_k_w", actor.arg2_ent_k.weight)
    add_mat("risk_w1", actor.risk_head[0].weight)
    add_mat("risk_w2", actor.risk_head[2].weight)

    raw_blob = b"".join(blob_parts)
    weights_sha256 = hashlib.sha256(raw_blob).hexdigest()
    b64_str = base64.b64encode(raw_blob).decode("ascii")
    # Split base64 into clean 120-char Lua string chunks so Lua 5.1 lexer stays fast.
    chunk_size = 120
    qchunks = [b64_str[i:i + chunk_size] for i in range(0, len(b64_str), chunk_size)]

    vecs = dict(
        rays_b1=_fmt_floats(actor.rays[0].bias),
        rays_b2=_fmt_floats(actor.rays[2].bias),
        self_b=_fmt_floats(actor.self_enc.bias),
        ent_b=_fmt_floats(actor.ent_enc.bias),
        inv_b=_fmt_floats(actor.inv_enc.bias),
        rec_b=_fmt_floats(actor.rec_enc.bias),
        sb_b1=_fmt_floats(actor.spatial_bias.net[0].bias),
        final_norm=_fmt_floats(actor.norm.weight),
        gru_b_ih=_fmt_floats(actor.gru.bias_ih_l0),
        gru_b_hh=_fmt_floats(actor.gru.bias_hh_l0),
        verb_b=_fmt_floats(actor.verb_head.bias),
        verb_emb=_fmt_floats(actor.verb_emb.weight),
        move_b=_fmt_floats(actor.move_head.bias),
        arg1_q_b=_fmt_floats(actor.arg1_q.bias),
        arg1_ent_k_b=_fmt_floats(actor.arg1_ent_k.bias),
        inv_equip_b=_fmt_floats(actor.inv_equip_head.bias),
        inv_use_b=_fmt_floats(actor.inv_use_head.bias),
        arg1_inv_k_b=_fmt_floats(actor.arg1_inv_k.bias),
        arg1_rec_k_b=_fmt_floats(actor.arg1_rec_k.bias),
        arg2_q_b=_fmt_floats(actor.arg2_q.bias),
        arg2_inv_k_b=_fmt_floats(actor.arg2_inv_k.bias),
        arg2_ent_k_b=_fmt_floats(actor.arg2_ent_k.bias),
        risk_b1=_fmt_floats(actor.risk_head[0].bias),
        risk_b2=_fmt_floats(actor.risk_head[2].bias),
    )

    return dict(
        schema=LUA_STUDENT_SCHEMA,
        obs_schema_version=SCHEMA_VERSION,
        specialist=specialist,
        source_sha256=source_sha,
        weights_sha256=weights_sha256,
        qblob_bytes=len(raw_blob),
        cfg=asdict(c),
        mats=mats,
        layer_norms=layer_norms,
        vecs=vecs,
        qchunks=qchunks,
    )


def _lua_num(v: float | int) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if v == 0.0:
        return "0"
    s = f"{v:.7g}"
    return s


def _lua_num_list(vals: list[float]) -> str:
    return "{" + ",".join(_lua_num(v) for v in vals) + "}"


def render_lua_weights_module(spec: dict[str, Any], global_name: str) -> str:
    """Render a strict.lua-safe, 0-HTTP Lua 5.1.4 weights module."""
    c = spec["cfg"]
    lines = [
        "-- Auto-generated by sim/native_train/distill_lua.py",
        f"-- schema: {spec['schema']} | specialist: {spec['specialist']} | qblob_bytes: {spec['qblob_bytes']}",
        f"-- weights_sha256 = \"{spec['weights_sha256']}\"",
        "local W = {",
        f'  schema = "{spec["schema"]}",',
        f'  obs_schema_version = "{spec["obs_schema_version"]}",',
        f'  specialist = "{spec["specialist"]}",',
        f'  source_sha256 = "{spec["source_sha256"]}",',
        f'  weights_sha256 = "{spec["weights_sha256"]}",',
        f'  qblob_bytes = {spec["qblob_bytes"]},',
        "  cfg = {",
        f'    d_model = {c["d_model"]}, n_layers = {c["n_layers"]}, n_heads = {c["n_heads"]},',
        f'    gru_dim = {c["gru_dim"]}, emb_dim = {c["emb_dim"]},',
        f'    prefab_buckets = {c["prefab_buckets"]}, anim_buckets = {c["anim_buckets"]}, recipe_buckets = {c["recipe_buckets"]},',
        "  },",
        "  mats = {",
    ]
    for name, m in spec["mats"].items():
        lines.append(
            f'    {name} = {{ off = {m["off"]}, r = {m["r"]}, c = {m["c"]}, s = {_lua_num_list(m["s"])} }},'
        )
    lines.append("  },")
    lines.append("  layer_norms = {")
    for ln in spec["layer_norms"]:
        lines.append("    {")
        for k, vals in ln.items():
            lines.append(f"      {k} = {_lua_num_list(vals)},")
        lines.append("    },")
    lines.append("  },")
    lines.append("  vecs = {")
    for k, vals in spec["vecs"].items():
        lines.append(f"    {k} = {_lua_num_list(vals)},")
    lines.append("  },")
    lines.append("  qchunks = {")
    for ch in spec["qchunks"]:
        lines.append(f'    "{ch}",')
    lines.append("  },")
    lines.append("}")
    lines.append(f"{global_name} = W")
    lines.append("return W")
    return "\n".join(lines) + "\n"


def export_lua_weights(ckpt_path: Path, out_lua: Path, *, specialist: str, global_name: str) -> dict[str, Any]:
    ckpt_path = ckpt_path.resolve()
    model, _ = load_checkpoint(ckpt_path, torch.device("cpu"), load_critic=False)
    model.eval()
    spec = build_lua_weights_spec(model.actor, specialist=specialist, source_sha=sha256_file(ckpt_path))
    lua_src = render_lua_weights_module(spec, global_name)
    out_lua.parent.mkdir(parents=True, exist_ok=True)
    out_lua.write_text(lua_src, encoding="utf-8")
    return dict(
        out_lua=str(out_lua),
        bytes=len(lua_src.encode("utf-8")),
        qblob_bytes=spec["qblob_bytes"],
        weights_sha256=spec["weights_sha256"],
        cfg=spec["cfg"],
    )


def dequantize_actor_copy(actor: DstNativeV1Actor) -> DstNativeV1Actor:
    """Return an identical float32 actor whose 2D weights went through int8 quant->dequant."""
    import copy
    q_actor = copy.deepcopy(actor).cpu().eval()
    spec = build_lua_weights_spec(q_actor, specialist="verify")
    blob = np.frombuffer(base64.b64decode("".join(spec["qchunks"])), dtype=np.uint8)

    def load_q(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        m = spec["mats"][name]
        off0 = m["off"] - 1
        r, c = m["r"], m["c"]
        q = blob[off0:off0 + r * c].reshape(r, c).astype(np.float32) - 128.0
        s = np.asarray(m["s"], dtype=np.float32)[:, None]
        return torch.from_numpy((q * s).reshape(shape))

    with torch.no_grad():
        q_actor.prefab_emb.weight.copy_(load_q("prefab_emb", tuple(q_actor.prefab_emb.weight.shape)))
        q_actor.anim_emb.weight.copy_(load_q("anim_emb", tuple(q_actor.anim_emb.weight.shape)))
        q_actor.recipe_emb.weight.copy_(load_q("recipe_emb", tuple(q_actor.recipe_emb.weight.shape)))
        q_actor.rays[0].weight.copy_(load_q("rays_w1", tuple(q_actor.rays[0].weight.shape)))
        q_actor.rays[2].weight.copy_(load_q("rays_w2", tuple(q_actor.rays[2].weight.shape)))
        q_actor.self_enc.weight.copy_(load_q("self_w", tuple(q_actor.self_enc.weight.shape)))
        q_actor.ent_enc.weight.copy_(load_q("ent_w", tuple(q_actor.ent_enc.weight.shape)))
        q_actor.inv_enc.weight.copy_(load_q("inv_w", tuple(q_actor.inv_enc.weight.shape)))
        q_actor.rec_enc.weight.copy_(load_q("rec_w", tuple(q_actor.rec_enc.weight.shape)))
        q_actor.spatial_bias.net[0].weight.copy_(load_q("sb_w1", tuple(q_actor.spatial_bias.net[0].weight.shape)))
        q_actor.spatial_bias.net[2].weight.copy_(load_q("sb_w2", tuple(q_actor.spatial_bias.net[2].weight.shape)))
        for li, blk in enumerate(q_actor.layers):
            p = f"l{li}_"
            blk.qkv.weight.copy_(load_q(p + "qkv", tuple(blk.qkv.weight.shape)))
            blk.out.weight.copy_(load_q(p + "out", tuple(blk.out.weight.shape)))
            blk.gate_up.weight.copy_(load_q(p + "gate_up", tuple(blk.gate_up.weight.shape)))
            blk.down.weight.copy_(load_q(p + "down", tuple(blk.down.weight.shape)))
        q_actor.gru.weight_ih_l0.copy_(load_q("gru_w_ih", tuple(q_actor.gru.weight_ih_l0.shape)))
        q_actor.gru.weight_hh_l0.copy_(load_q("gru_w_hh", tuple(q_actor.gru.weight_hh_l0.shape)))
        q_actor.verb_head.weight.copy_(load_q("verb_w", tuple(q_actor.verb_head.weight.shape)))
        q_actor.move_head.weight.copy_(load_q("move_w", tuple(q_actor.move_head.weight.shape)))
        q_actor.arg1_q.weight.copy_(load_q("arg1_q_w", tuple(q_actor.arg1_q.weight.shape)))
        q_actor.arg1_ent_k.weight.copy_(load_q("arg1_ent_k_w", tuple(q_actor.arg1_ent_k.weight.shape)))
        q_actor.inv_equip_head.weight.copy_(load_q("inv_equip_w", tuple(q_actor.inv_equip_head.weight.shape)))
        q_actor.inv_use_head.weight.copy_(load_q("inv_use_w", tuple(q_actor.inv_use_head.weight.shape)))
        q_actor.arg1_inv_k.weight.copy_(load_q("arg1_inv_k_w", tuple(q_actor.arg1_inv_k.weight.shape)))
        q_actor.arg1_rec_k.weight.copy_(load_q("arg1_rec_k_w", tuple(q_actor.arg1_rec_k.weight.shape)))
        q_actor.arg2_q.weight.copy_(load_q("arg2_q_w", tuple(q_actor.arg2_q.weight.shape)))
        q_actor.arg2_inv_k.weight.copy_(load_q("arg2_inv_k_w", tuple(q_actor.arg2_inv_k.weight.shape)))
        q_actor.arg2_ent_k.weight.copy_(load_q("arg2_ent_k_w", tuple(q_actor.arg2_ent_k.weight.shape)))
        q_actor.risk_head[0].weight.copy_(load_q("risk_w1", tuple(q_actor.risk_head[0].weight.shape)))
        q_actor.risk_head[2].weight.copy_(load_q("risk_w2", tuple(q_actor.risk_head[2].weight.shape)))
        q_actor._refresh_gru_cell_params()
    return q_actor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--shard", choices=["ow", "cv", "ag"], required=True)
    p_col.add_argument("--teacher", type=Path, required=True)
    p_col.add_argument("--student", type=Path, default=None)
    p_col.add_argument("--dagger-beta", type=float, default=0.0)
    p_col.add_argument("--out-dir", type=Path, required=True)
    p_col.add_argument("--target-steps", type=int, default=200_000)
    p_col.add_argument("--num-envs", type=int, default=32)
    p_col.add_argument("--seed", type=int, default=12345)
    p_col.add_argument("--device", default="auto")
    p_col.add_argument("--deterministic", action="store_true")
    p_col.add_argument("--pool-options", default=None)
    p_col.add_argument("--lib-path", type=Path, default=None)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--shard", choices=["ow", "cv", "ag"], required=True)
    p_tr.add_argument("--teacher", type=Path, required=True)
    p_tr.add_argument("--data", type=Path, required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--resume", type=Path, default=None)
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--steps", type=int, default=2500)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--clip-len", type=int, default=64)
    p_tr.add_argument("--burn-in", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--ce-weight", type=float, default=0.25)
    p_tr.add_argument("--risk-weight", type=float, default=0.30)
    p_tr.add_argument("--log-every", type=int, default=100)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--d-model", type=int, default=DEFAULT_STUDENT_CONFIG.d_model)
    p_tr.add_argument("--n-layers", type=int, default=DEFAULT_STUDENT_CONFIG.n_layers)
    p_tr.add_argument("--n-heads", type=int, default=DEFAULT_STUDENT_CONFIG.n_heads)
    p_tr.add_argument("--gru-dim", type=int, default=DEFAULT_STUDENT_CONFIG.gru_dim)
    p_tr.add_argument("--emb-dim", type=int, default=DEFAULT_STUDENT_CONFIG.emb_dim)
    p_tr.add_argument("--prefab-buckets", type=int, default=DEFAULT_STUDENT_CONFIG.prefab_buckets)
    p_tr.add_argument("--anim-buckets", type=int, default=DEFAULT_STUDENT_CONFIG.anim_buckets)
    p_tr.add_argument("--recipe-buckets", type=int, default=DEFAULT_STUDENT_CONFIG.recipe_buckets)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--checkpoint", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--specialist", choices=["overworld", "caves", "ag"], required=True)
    p_exp.add_argument("--global-name", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return collect_trajectories(args)
    if args.cmd == "train":
        return train_student(args)
    if args.cmd == "export":
        info = export_lua_weights(args.checkpoint, args.out, specialist=args.specialist, global_name=args.global_name)
        print(json.dumps(info, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
