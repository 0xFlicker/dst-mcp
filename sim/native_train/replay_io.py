"""dst-viewer JSONL sidecars. Step t describes the decision at tick ticks_per_step * t.

The reward belongs to the ensuing transition. Nothing in the actor observation
identifies hidden GUIDs, the server's Charlie timer, or the RPC queue.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import ARG_SLICES, ENT_END, ENT_FEAT, IDS, INV_END, MASKS, OBS, SELF_END, VERB_NAMES

TELEMETRY_SCHEMA = "dst_native_v1_telemetry"
TELEMETRY_VERSION = 1


def _probs(values, mask):
    p = np.asarray(values, dtype=np.float64)
    if p.shape != (9,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1.0):
        raise ValueError("expected nine finite normalized probabilities")
    if p[mask == 0].any():
        raise ValueError("policy assigns probability to a masked choice")
    return p.tolist()


def telemetry_step(*, step, obs, ids, masks, action, reward, cum_reward, value,
                   entropy, log_prob, move_probs, verb_probs, tick=None,
                   p_win=None, p_death_5s=None, expected_dmg_5s=None):
    """Convert a single client observation + decision to the viewer's wire units."""
    if obs.shape != (OBS,) or ids.shape != (IDS,) or masks.shape != (MASKS,) or not np.isfinite(obs).all():
        raise ValueError("invalid native observation for telemetry")
    move, verb, first, second = map(int, action)
    act = dict(move_dir=move, verb=verb, arg1=first, arg2=second)
    policy = dict(reward=float(reward), cum_reward=float(cum_reward), value=float(value),
                  entropy=float(entropy), log_prob=float(log_prob),
                  move_probs=_probs(move_probs, masks[:9]), verb_probs=_probs(verb_probs, masks[9:18]))
    risk_fields = {}
    for key, val in (("p_win", p_win), ("p_death_5s", p_death_5s), ("expected_dmg_5s", expected_dmg_5s)):
        if val is not None:
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"non-finite {key}")
            policy[key] = fval
            risk_fields[key] = fval
    rays = dict(
        clr8=obs[SELF_END - 24:SELF_END - 16].tolist(),
        light8=obs[SELF_END - 16:SELF_END - 8].tolist(),
        web8=obs[SELF_END - 8:SELF_END].tolist(),
    )
    vision = dict(in_light=bool(obs[25]), light_val=float(obs[26]) * 2,
                  vis_radius=float(obs[27]) * 20, darkness_ticks=round(float(obs[28]) * 30),
                  has_nightvision=bool(obs[29]))
    task = dict(mode=int(obs[41:46].argmax()), waypoint_active=bool(obs[46]),
                dx=float(obs[47]) * 32, dz=float(obs[48]) * 32, dist=float(obs[49]) * 32)
    # Sparse indices retain the complete hierarchy without 2,048 mostly-zero bytes.
    slots = {}
    for v, sl in enumerate(ARG_SLICES, 1):
        sub = masks[sl]
        slots[VERB_NAMES[v]] = (np.argwhere(sub.reshape(32, 32)).tolist() if v in (6, 7)
                                else np.flatnonzero(sub).tolist())
    legal = dict(move_mask=masks[:9].tolist(), verb_mask=masks[9:18].tolist(),
                 legal_counts=[int(masks[:9].sum()), *(len(x) for x in slots.values())])
    recipes = [
        dict(slot=i, name=f"{int(ids[96+i]):08x}", name_hash=int(ids[96+i]),
             can_build=bool(r[1]), knows=bool(r[2]), num_ingredients_norm=float(r[3]),
             categories=r[4:].tolist())
        for i, r in enumerate(obs[ENT_END:].reshape(24, 8)) if r[0]
    ]
    entities = [
        dict(slot=i, prefab_hash=int(ids[32+i]), anim_hash=int(ids[64+i]),
             dx=float(e[1]) * 32, dz=float(e[2]) * 32, dist=float(e[3]) * 32,
             cos_rot=float(e[6]), sin_rot=float(e[7]), anim_frame=round(float(e[9]) * 30),
             is_aggroed=bool(e[14]), effect_radius=float(e[27]) * 10,
             is_hazard_or_web=bool(e[29]), is_designated_target=bool(e[32]))
        for i, e in enumerate(obs[INV_END:ENT_END].reshape(32, ENT_FEAT)) if e[0]
    ]
    # dst-viewer's typed frame and sparkline index read the scalar fields at
    # the top level. Derive them from the same structured decision record.
    return dict(type="step", tick=tick, step=step,
                action=act, policy=policy, rays=rays, vision=vision, task=task,
                masks=dict(**legal, arg_slots=slots), recipes=recipes, entities_obs=entities,
                **act, **rays, **vision, **legal, **risk_fields,
                **{k: policy[k] for k in ("reward", "cum_reward", "value", "entropy")})


def validate_ticks_per_step(ticks_per_step):
    if type(ticks_per_step) is not int or not 1 <= ticks_per_step <= 60:
        raise ValueError("ticks_per_step must be an integer in [1, 60]")


def export_episode_telemetry(path, rows, *, scenario=None, seed=None, checkpoint_step=None,
                             rtt_ms=None, obs_delay_ticks=None, ticks_per_step=2, overwrite: bool = False) -> Path:
    """Write one complete, ordered episode beside a replay or to a .rl.jsonl path."""
    validate_ticks_per_step(ticks_per_step)
    path = Path(path)
    if not path.name.endswith(".rl.jsonl"):
        path = path.with_suffix(".rl.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = dict(type="header", schema=TELEMETRY_SCHEMA, version=TELEMETRY_VERSION,
                  tick_rate_hz=30, ticks_per_step=ticks_per_step, scenario=scenario, seed=seed,
                  checkpoint_step=checkpoint_step, rtt_ms=rtt_ms, obs_delay_ticks=obs_delay_ticks)
    stream = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(stream.name)
    try:
        with stream as f:
            f.write(json.dumps(header, allow_nan=False) + "\n")
            prev_step = prev_tick = -1
            for record in rows:
                if record.get("tick") is None:
                    record = dict(record, tick=record["step"] * ticks_per_step)
                if record["tick"] <= prev_tick or record["step"] <= prev_step:
                    raise ValueError("telemetry ticks and steps must be strictly increasing")
                prev_tick, prev_step = record["tick"], record["step"]
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            if prev_tick < 0:
                raise ValueError("cannot export an empty episode")
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
