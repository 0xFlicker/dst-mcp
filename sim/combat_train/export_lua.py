"""Export a `combat_v2` `CombatLuaStudent` into a standalone compact base64-`int8` `.lua` bundle.

The exported `.lua` file is loaded by `mod/scripts/dst_mcp/combat_lua_runtime.lua` inside DST's
client Lua 5.1.4 VM, where weights are compiled once on load into Lua 5.1.4 `int8 RK` (`+/- 1..127`
immediate-operand) bytecode for ~98 MMAC/s (195 MFLOP/s) zero-GC inference with 0 ms IPC lag.

Usage:
  python -m sim.combat_train.export_lua --ckpt <student.pt> --out <weights.lua>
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

from . import EXPECTED_ENGINE_FINGERPRINT, EXPECTED_OBS_SCHEMA_HASH, OBS_SCHEMA_VERSION
from .lua_student import (
    CombatLuaStudent,
    QEmbedding,
    QLinear,
    load_lua_student_checkpoint,
    quantize_rowwise_int8_tensors,
)

# `compile_circ_ray_conv_rk` loads `3 * ray_conv_ch` locals inside a Lua 5.1 function (limit 200).
MAX_EXPORT_RAY_CONV_CH = 32


def _fmt_floats(vals: torch.Tensor) -> str:
    flat = vals.detach().cpu().float().reshape(-1)
    if not torch.isfinite(flat).all():
        raise ValueError("Cannot export non-finite (NaN/Inf) parameter tensor to Lua bundle")
    return "{" + ",".join(f"{float(v):.9g}" for v in flat) + "}"


def _assert_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite (NaN/Inf) values in parameter {name!r}; refusing Lua export")


def export_student_to_lua(
    model: CombatLuaStudent,
    out_path: Path | str,
    *,
    obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
    policy_hz: int = 15,
) -> dict[str, Any]:
    """Serialize all actor weights as per-row symmetric `int8` (stored as `uint8 = q + 128` base64)
    plus exact `fp32` (`.9g`) scales, biases, and LayerNorm parameters into a standalone `.lua` module.

    - Validates finiteness on every exported parameter and `ray_conv_ch <= MAX_EXPORT_RAY_CONV_CH`.
    - Computes `weights_sha256` over the full effective bundle (quantized weights + all scales,
      biases, LayerNorms, scalars, config, and schema/fingerprint locks).
    - Emits BOTH `DST_MCP_CombatLuaWeights = _M` (for Build 768999 `modimport` fallback) and `return _M`.
    - Omits the training-only critic `value_head`.
    """
    model.eval()
    if int(model.ray_conv_ch) <= 0 or int(model.ray_conv_ch) > MAX_EXPORT_RAY_CONV_CH:
        raise ValueError(
            f"ray_conv_ch={model.ray_conv_ch} exceeds Lua 5.1 safe register cap ({MAX_EXPORT_RAY_CONV_CH})"
        )
    if model.arch_variant in ("cross_attn_lr_gru", "self_attn_gru"):
        if int(model.d_model) % int(model.num_heads) != 0:
            raise ValueError(f"d_model={model.d_model} not divisible by num_heads={model.num_heads}")
        if (int(model.d_model) // int(model.num_heads)) > 32:
            raise ValueError(
                f"head_dim={model.d_model // model.num_heads} exceeds Lua 5.1 unrolled MHA register cap (32)"
            )
    _assert_finite_tensor("ptr_bias", model.ptr_bias)
    _assert_finite_tensor("loot_ptr_bias", model.loot_ptr_bias)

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

    def add_qemb(name: str, mod: QEmbedding) -> None:
        _assert_finite_tensor(f"{name}.weight", mod.weight)
        q, sc = quantize_rowwise_int8_tensors(mod.weight)
        _assert_finite_tensor(f"{name}.scale", sc)
        u8 = (q.to(torch.int16) + 128).to(torch.uint8).contiguous().cpu().numpy().tobytes()
        q_chunks.append(u8)
        V, D = mod.weight.shape
        layer_defs.append(f"  {name}={{V={V},D={D},sc={_fmt_floats(sc)}}},")

    # Deterministic export order matching `mod/scripts/dst_mcp/combat_lua_runtime.lua`
    add_qlinear("ray_c1", model.ray_encoder.conv1)
    add_qlinear("ray_c2", model.ray_encoder.conv2)
    add_qlinear("ray_proj", model.ray_encoder.proj)
    add_qlinear("ego_lin", model.ego_lin)
    add_qemb("species_emb", model.species_emb)
    add_qemb("anim_emb", model.anim_emb)
    add_qlinear("mob_lin", model.mob_lin)
    add_qemb("hazard_emb", model.hazard_emb)
    add_qlinear("haz_lin", model.haz_lin)
    add_qemb("loot_emb", model.loot_emb)
    add_qlinear("loot_lin", model.loot_lin)

    if model.arch_variant == "deepsets_gru":
        assert model.ds_proj is not None
        add_qlinear("ds_proj", model.ds_proj)
    elif model.arch_variant == "cross_attn_lr_gru":
        assert model.cross_attn is not None
        add_qlinear("xa_q", model.cross_attn.q_proj)
        add_qlinear("xa_kv", model.cross_attn.kv_proj)
        add_qlinear("xa_out", model.cross_attn.out_proj)
        add_qlinear("xa_ff1", model.cross_attn.ff1)
        add_qlinear("xa_ff2", model.cross_attn.ff2)
    elif model.arch_variant == "self_attn_gru":
        assert model.self_attn is not None and model.pool_query is not None
        add_qlinear("sa_qkv", model.self_attn.qkv)
        add_qlinear("sa_out", model.self_attn.out_proj)
        add_qlinear("sa_ff1", model.self_attn.ff1)
        add_qlinear("sa_ff2", model.self_attn.ff2)
        add_qlinear("pool_q", model.pool_query)
    else:
        raise ValueError(f"Unsupported arch_variant for Lua export: {model.arch_variant!r}")

    if model.gru_rank == 0:
        assert model.gru_cell.ih is not None and model.gru_cell.hh is not None
        add_qlinear("gru_ih", model.gru_cell.ih)
        add_qlinear("gru_hh", model.gru_cell.hh)
    else:
        assert model.gru_cell.ih_v is not None and model.gru_cell.ih_u is not None
        assert model.gru_cell.hh_v is not None and model.gru_cell.hh_u is not None
        add_qlinear("gru_ih_v", model.gru_cell.ih_v)
        add_qlinear("gru_ih_u", model.gru_cell.ih_u)
        add_qlinear("gru_hh_v", model.gru_cell.hh_v)
        add_qlinear("gru_hh_u", model.gru_cell.hh_u)

    add_qlinear("move_head", model.move_head)
    add_qlinear("util_head", model.utility_verb_head)
    add_qlinear("ptr_q", model.ptr_query)
    add_qlinear("ptr_k", model.ptr_key)
    add_qlinear("lptr_q", model.loot_ptr_query)
    add_qlinear("lptr_k", model.loot_ptr_key)

    raw_bytes = b"".join(q_chunks)
    b64_str = base64.b64encode(raw_bytes).decode("ascii")

    norm_defs: list[str] = []

    def add_ln(name: str, ln: torch.nn.LayerNorm) -> None:
        _assert_finite_tensor(f"{name}.weight", ln.weight)
        _assert_finite_tensor(f"{name}.bias", ln.bias)
        norm_defs.append(f"  {name}={{g={_fmt_floats(ln.weight)},b={_fmt_floats(ln.bias)}}},")

    add_ln("ray_ln", model.ray_encoder.norm)
    add_ln("ego_ln", model.ego_ln)
    add_ln("mob_ln", model.mob_ln)
    add_ln("haz_ln", model.haz_ln)
    add_ln("loot_ln", model.loot_ln)
    if model.arch_variant == "cross_attn_lr_gru":
        assert model.cross_attn is not None
        add_ln("xa_ln1", model.cross_attn.norm1)
        add_ln("xa_ln2", model.cross_attn.norm2)
    elif model.arch_variant == "self_attn_gru":
        assert model.self_attn is not None
        add_ln("sa_ln1", model.self_attn.norm1)
        add_ln("sa_ln2", model.self_attn.norm2)
    add_ln("pool_ln", model.pool_ln)

    cfg = model.config_dict()
    cfg_items: list[str] = []
    for k, v in cfg.items():
        if isinstance(v, str):
            cfg_items.append(f'{k}="{v}"')
        elif isinstance(v, bool):
            cfg_items.append(f'{k}={"true" if v else "false"}')
        else:
            cfg_items.append(f"{k}={v}")

    schema_hex = f"0x{int(obs_schema_hash):016x}"
    fp_hex = f"0x{int(engine_fingerprint):016x}"
    ptr_bias_s = f"{float(model.ptr_bias.item()):.9g}"
    loot_ptr_bias_s = f"{float(model.loot_ptr_bias.item()):.9g}"

    # Hash the FULL effective bundle (metadata + scales/biases + LayerNorms + quantized weights)
    h_full = hashlib.sha256()
    for piece in (
        OBS_SCHEMA_VERSION,
        schema_hex,
        fp_hex,
        str(int(policy_hz)),
        ",".join(cfg_items),
        ptr_bias_s,
        loot_ptr_bias_s,
        *norm_defs,
        *layer_defs,
    ):
        h_full.update(piece.encode("utf-8"))
        h_full.update(b"\n")
    h_full.update(raw_bytes)
    sha256 = h_full.hexdigest()

    lines = [
        "-- Auto-generated combat_v2 int8 RK Lua 5.1.4 weight bundle (zero external deps)",
        "-- Open-source offline neural-network policy weights (pure data, zero external network calls).",
        "-- Base64 payload stores ONLY quantized int8 neural weight matrices (no executable code).",
        "local _M = {",
        f'  obs_schema_version = "{OBS_SCHEMA_VERSION}",',
        f'  obs_schema_hash = "{schema_hex}",',
        f'  engine_fingerprint = "{fp_hex}",',
        f'  weights_sha256 = "{sha256}",',
        f"  policy_hz = {int(policy_hz)},",
        f"  actor_params = {model.actor_param_count()},",
        f"  qweight_bytes = {len(raw_bytes)},",
        "  config = {" + ", ".join(cfg_items) + "},",
        "  scalars = {",
        f"    ptr_bias = {ptr_bias_s},",
        f"    loot_ptr_bias = {loot_ptr_bias_s},",
        "  },",
        "  norms = {",
        *norm_defs,
        "  },",
        "  layers = {",
        *layer_defs,
        "  },",
        '  qweights_b64 = "' + b64_str + '",',
        "}",
        "DST_MCP_CombatLuaWeights = _M",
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
        "arch_variant": model.arch_variant,
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "obs_schema_hash": schema_hex,
        "engine_fingerprint": fp_hex,
        "policy_hz": int(policy_hz),
        "actor_params": model.actor_param_count(),
        "qweight_bytes": len(raw_bytes),
        "raw_lua_bytes": raw_lua_bytes,
        "zip_bytes": zip_bytes,
        "weights_sha256": sha256,
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained CombatLuaStudent .pt checkpoint to a pure-Lua int8 RK weights bundle."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to CombatLuaStudent .pt checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Destination .lua weights file")
    parser.add_argument("--hz", type=int, choices=(10, 15), default=None, help="Override metadata policy_hz")
    parser.add_argument("--allow-fp-mismatch", action="store_true", help="Allow loading older engine fingerprint")
    args = parser.parse_args(argv)

    student, meta = load_lua_student_checkpoint(
        args.ckpt,
        device="cpu",
        allow_engine_fingerprint_mismatch=args.allow_fp_mismatch,
    )
    hz = int(args.hz if args.hz is not None else meta.get("policy_hz", 15))
    info = export_student_to_lua(
        student,
        args.out,
        obs_schema_hash=int(meta.get("obs_schema_hash", EXPECTED_OBS_SCHEMA_HASH)),
        engine_fingerprint=int(meta.get("engine_fingerprint", EXPECTED_ENGINE_FINGERPRINT)),
        policy_hz=hz,
    )
    print(
        f"Exported {info['arch_variant']} ({info['actor_params']:,d} actor params) -> {info['out_path']} "
        f"[raw={info['raw_lua_bytes']/1024:.1f} KB, zip={info['zip_bytes']/1024:.1f} KB, sha256={info['weights_sha256'][:12]}]"
    )


if __name__ == "__main__":
    main()
