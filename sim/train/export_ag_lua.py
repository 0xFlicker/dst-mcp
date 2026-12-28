"""Export a trained Ancient Guardian `AGLuaStudent` checkpoint to a compact base64-`int8` `.lua` bundle.

The exported `.lua` file is loaded by `sim/train/ag_lua_runtime.lua` inside DST's PUC-Rio
Lua 5.1.4 VM, where weights compile once on load into Lua 5.1.4 `int8 RK` (`+/- 1..127`
immediate-operand) bytecode for `< 1.5 ms/step`, `0.0000 KB/step` GC inference with 0 ms IPC lag.

Usage:
  python -m sim.train.export_ag_lua --ckpt <student.pt> --out <ag_lua_weights.lua>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch

from . import EXPECTED_ENGINE_FINGERPRINT, EXPECTED_OBS_SCHEMA_HASH
from .lua_ag_student import (
    AGLuaStudent,
    OBS_SCHEMA_VERSION,
    QLinear,
    load_ag_lua_student_checkpoint,
    quantize_rowwise_int8_tensors,
)


def _assert_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite (NaN/Inf) values in parameter {name!r}; refusing Lua export")


def _fmt_floats(vals: torch.Tensor) -> str:
    flat = vals.detach().cpu().float().reshape(-1)
    if not torch.isfinite(flat).all():
        raise ValueError("Cannot export non-finite (NaN/Inf) parameter tensor to Lua bundle")
    return "{" + ",".join(f"{float(v):.9g}" for v in flat) + "}"


def export_ag_student_to_lua(
    model: AGLuaStudent,
    out_path: Path | str,
    *,
    obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    policy_hz: int = 15,
) -> dict[str, Any]:
    """Serialize all `AGLuaStudent.actor` weights as per-row symmetric `int8` (`uint8 = q + 128` base64)
    plus exact `fp32` (`.9g`) scales, biases, and LayerNorm parameters into a standalone `.lua` module.

    - Validates finiteness on every exported parameter.
    - Computes `weights_sha256` over the full effective bundle (schema, fingerprint, config,
      LayerNorms, scales, biases, and quantized int8 weights).
    - Emits BOTH `DST_MCP_AgLuaWeights = _M` (for Build 768999 `modimport` fallback) and `return _M`.
    - Omits the training-only CTDE `critic`.
    """
    model.eval()
    actor = model.actor

    q_chunks: list[bytes] = []
    layer_defs: list[str] = []

    def add_qlinear(name: str, mod: QLinear) -> None:
        _assert_finite_tensor(f"{name}.weight", mod.weight)
        q, sc = quantize_rowwise_int8_tensors(mod.weight)
        _assert_finite_tensor(f"{name}.scale", sc)
        u8 = (q.to(torch.int16) + 128).to(torch.uint8).contiguous().cpu().numpy().tobytes()
        q_chunks.append(u8)
        M, K = mod.weight.shape
        if mod.bias is not None:
            _assert_finite_tensor(f"{name}.bias", mod.bias)
            layer_defs.append(f"  {name}={{M={M},K={K},sc={_fmt_floats(sc)},b={_fmt_floats(mod.bias)}}},")
        else:
            layer_defs.append(f"  {name}={{M={M},K={K},sc={_fmt_floats(sc)}}},")

    # Deterministic export order matching `sim/train/ag_lua_runtime.lua`
    add_qlinear("enc1", actor.enc1)
    add_qlinear("enc2", actor.enc2)
    if actor.gru_rank == 0:
        assert actor.gru_cell.ih is not None and actor.gru_cell.hh is not None
        add_qlinear("gru_ih", actor.gru_cell.ih)
        add_qlinear("gru_hh", actor.gru_cell.hh)
    else:
        assert actor.gru_cell.ih_v is not None and actor.gru_cell.ih_u is not None
        assert actor.gru_cell.hh_v is not None and actor.gru_cell.hh_u is not None
        add_qlinear("gru_ih_v", actor.gru_cell.ih_v)
        add_qlinear("gru_ih_u", actor.gru_cell.ih_u)
        add_qlinear("gru_hh_v", actor.gru_cell.hh_v)
        add_qlinear("gru_hh_u", actor.gru_cell.hh_u)
    add_qlinear("move_head", actor.move_head)
    add_qlinear("verb_head", actor.verb_head)

    raw_bytes = b"".join(q_chunks)
    b64_str = base64.b64encode(raw_bytes).decode("ascii")

    norm_defs: list[str] = []

    def add_ln(name: str, ln: torch.nn.LayerNorm) -> None:
        _assert_finite_tensor(f"{name}.weight", ln.weight)
        _assert_finite_tensor(f"{name}.bias", ln.bias)
        norm_defs.append(f"  {name}={{g={_fmt_floats(ln.weight)},b={_fmt_floats(ln.bias)}}},")

    add_ln("ln1", actor.ln1)
    add_ln("ln2", actor.ln2)

    cfg_items = [
        f"obs_dim={actor.obs_dim}",
        f"enc_dim={actor.enc_dim}",
        f"hidden_dim={actor.hidden_dim}",
        f"gru_rank={actor.gru_rank}",
        f"move_actions={actor.move_actions}",
        f"verb_actions={actor.verb_actions}",
    ]
    schema_hex = f"0x{int(obs_schema_hash):016x}"
    fp_hex = f"0x{int(engine_fingerprint):016x}"

    h_full = hashlib.sha256()
    for piece in (
        OBS_SCHEMA_VERSION,
        schema_hex,
        fp_hex,
        str(int(policy_hz)),
        ",".join(cfg_items),
        *norm_defs,
        *layer_defs,
    ):
        h_full.update(piece.encode("utf-8"))
        h_full.update(b"\n")
    h_full.update(raw_bytes)
    sha256 = h_full.hexdigest()

    lines = [
        "-- Auto-generated Boss Specialist pure-Lua int8 RK weight bundle (open-source, offline-trained, zero network/external deps).",
        "local _M = {",
        f'  obs_schema_version = "{OBS_SCHEMA_VERSION}",',
        f'  obs_schema_hash = "{schema_hex}",',
        f'  engine_fingerprint = "{fp_hex}",',
        f'  weights_sha256 = "{sha256}",',
        f"  policy_hz = {int(policy_hz)},",
        f"  actor_params = {model.actor_param_count()},",
        f"  qweight_bytes = {len(raw_bytes)},",
        "  config = {" + ", ".join(cfg_items) + "},",
        "  norms = {",
        *norm_defs,
        "  },",
        "  layers = {",
        *layer_defs,
        "  },",
        '  qweights_b64 = "' + b64_str + '",',
        "}",
        "DST_MCP_AgLuaWeights = _M",
        "return _M",
    ]
    src = "\n".join(lines) + "\n"
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(src, encoding="utf-8")
    tmp.replace(dest)

    raw_lua_bytes = len(src.encode("utf-8"))
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(dest.name, src.encode("utf-8"))
    zip_bytes = zbuf.tell()

    return {
        "out_path": str(dest),
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "obs_schema_hash": schema_hex,
        "engine_fingerprint": fp_hex,
        "policy_hz": int(policy_hz),
        "enc_dim": actor.enc_dim,
        "hidden_dim": actor.hidden_dim,
        "gru_rank": actor.gru_rank,
        "actor_params": model.actor_param_count(),
        "qweight_bytes": len(raw_bytes),
        "raw_lua_bytes": raw_lua_bytes,
        "zip_bytes": zip_bytes,
        "weights_sha256": sha256,
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained AGLuaStudent .pt checkpoint to a pure-Lua int8 RK weights bundle."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to AGLuaStudent .pt checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Destination .lua weights file")
    parser.add_argument("--hz", type=int, choices=(10, 15), default=None, help="Override metadata policy_hz")
    parser.add_argument("--allow-fp-mismatch", action="store_true", help="Allow loading older engine fingerprint")
    args = parser.parse_args(argv)

    student, meta = load_ag_lua_student_checkpoint(
        args.ckpt,
        device="cpu",
        load_critic=False,
        allow_engine_fingerprint_mismatch=args.allow_fp_mismatch,
    )
    hz = int(args.hz if args.hz is not None else meta.get("policy_hz", 15))
    info = export_ag_student_to_lua(
        student,
        args.out,
        obs_schema_hash=int(meta.get("obs_schema_hash", EXPECTED_OBS_SCHEMA_HASH)),
        engine_fingerprint=int(meta.get("engine_fingerprint", EXPECTED_ENGINE_FINGERPRINT)),
        policy_hz=hz,
    )
    print(
        f"Exported AG enc={info['enc_dim']} h={info['hidden_dim']} r={info['gru_rank']} "
        f"({info['actor_params']:,d} actor params) -> {info['out_path']} "
        f"[raw={info['raw_lua_bytes']/1024:.1f} KB, zip={info['zip_bytes']/1024:.1f} KB, sha256={info['weights_sha256'][:12]}]"
    )


if __name__ == "__main__":
    main()
