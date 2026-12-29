"""Loopback-only HTTP inference server for 1:1 tile DST MapUNet predictions.

Mirrors `sim/train/live_policy.py` security boundaries:
  - Strictly binds to 127.0.0.1:<port> (default 8768)
  - Rejects non-loopback Host headers and browser Origin headers
  - Enforces bounded request body sizes

Endpoints:
  - GET  /health  -> loaded shards, taxonomy hash, device, latency stats
  - POST /predict -> 1:1 UNet forward pass + geodesic travel-time frontier ranking

Usage:
  .local/venv/bin/python -m map_model.serve --port 8768
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ._lifecycle import arm_parent_exit_watchdog
from .fog_sim import build_input_tensors
from .frontier_planner import (
    compute_geodesic_distance,
    extract_top_peaks,
    rank_frontiers_for_target,
    render_prediction_preview,
    select_alternative_frontiers,
)
from .taxonomy import (
    NATIVE_SIZE,
    PAD_SIZE,
    TAXONOMY_HASH,
    get_shard_spec,
    is_tile_passable,
    pad_offset,
    resolve_target_alias,
    tile_id_to_vocab,
    tile_to_world,
    world_to_tile,
)
from .train import DEFAULT_MODEL_DIR, load_checkpoint, select_device, supports_bf16

MAX_BODY_BYTES = 8 * 1024 * 1024  # 8 MB max payload for full revealed tile map
MAX_REVEALED_TILES = PAD_SIZE * PAD_SIZE
MAX_WITNESSED_POIS = 50_000
MAX_FRONTIERS = 512
MAX_VISITED_BRANCHES = 256
MAX_TARGETS = 16
REQUEST_TIMEOUT_SEC = 5.0
DEFAULT_PREVIEW_DIR = DEFAULT_MODEL_DIR / "previews"

# Additional human aliases for already-trained MapUNet v2 channels without modifying taxonomy.py / TAXONOMY_HASH.
EXTRA_TARGET_ALIASES: Dict[str, Dict[str, str]] = {
    "surface": {
        "pig village": "biome_pig_village",
        "pig village biome": "biome_pig_village",
    },
    "caves": {
        "ruins sacred": "biome_ruins_sacred",
        "sacred ruins": "biome_ruins_sacred",
        "ruins military": "biome_ruins_military",
        "military ruins": "biome_ruins_military",
        "ruins wilds": "biome_ruins_wilds",
        "lichen land": "biome_ruins_wilds",
        "ruins village": "biome_ruins_village",
        "ruins residential": "biome_ruins_village",
        "monkey village": "biome_ruins_village",
        "blue mushroom": "biome_blue_mushtree",
        "blue cap": "biome_blue_mushtree",
        "blue forest": "biome_blue_mushtree",
        "the labyrinth": "biome_labyrinth",
    },
}


def _resolve_serve_target(shard: str, query: str) -> Optional[str]:
    canon = resolve_target_alias(shard, query)
    if canon is not None:
        return canon
    normalized = query.strip().lower().replace("-", " ").replace("_", " ").strip()
    return EXTRA_TARGET_ALIASES.get(shard, {}).get(normalized)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def oracle_overlay(prob_map, fog_mask, width, height, biome):
    """Return separated search regions and a bounded 8x8-tile heat grid for the HUD."""
    # Separate biome candidates by 40 tiles rather than clustering along one forest edge.
    peaks = extract_top_peaks(prob_map, fog_mask, width=width, height=height,
                              top_k=10, nms_radius=40 if biome else 18)
    fog = prob_map * fog_mask
    h, w = fog.shape
    padded = np.pad(fog, ((0, -h % 8), (0, -w % 8)))
    cells = padded.reshape(padded.shape[0] // 8, 8, -1, 8).max(axis=(1, 3))
    heat = []
    # Reserve coverage for each peak before filling the remaining pool by confidence.
    used = set()
    def add(y, x):
        if (y, x) in used or len(heat) >= 160:
            return
        used.add((y, x))
        wx, wz = tile_to_world(x * 8 + 3.5, y * 8 + 3.5, width, height)
        heat.append([wx, wz, round(float(cells[y, x]), 4)])
    for peak in peaks:
        y, x = peak["tile_y"] // 8, peak["tile_x"] // 8
        for iy in range(max(0, y-1), min(cells.shape[0], y+2)):
            for ix in range(max(0, x-1), min(cells.shape[1], x+2)):
                if cells[iy, ix] >= max(0.03, peak["probability"] * 0.4):
                    add(iy, ix)
    for idx in np.argsort(-cells, axis=None):
        y, x = divmod(int(idx), cells.shape[1])
        if len(heat) >= 160 or cells[y, x] < max(0.03, cells.max() * 0.38):
            break
        add(y, x)
    return peaks, heat


class MapPredictionEngine:
    """Thread-safe 1:1 tile UNet inference engine for Overworld and Caves."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        device: str = "auto",
    ) -> None:
        self.device = select_device(device)
        self.model_dir = Path(model_dir)
        self.models: Dict[str, torch.nn.Module] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._admit = threading.BoundedSemaphore(2)
        self.requests = 0
        self.total_ms = 0.0
        self.reload()

    @torch.no_grad()
    def _forward_model(
        self, model: torch.nn.Module, tv_t: torch.Tensor, cf_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_bf16 = supports_bf16(self.device)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                if use_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        return model(tv_t, cf_t)
                return model(tv_t, cf_t)
        if use_bf16:
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                return model(tv_t, cf_t)
        return model(tv_t, cf_t)

    @torch.no_grad()
    def _warmup_model(self, model: torch.nn.Module) -> None:
        """Pre-compile accelerator kernels on MPS/CUDA and synchronize before serving."""
        if self.device.type not in ("mps", "cuda"):
            return
        cont_ch = int(model.config["cont_channels"])
        tv = torch.zeros((1, PAD_SIZE, PAD_SIZE), dtype=torch.long, device=self.device)
        cf = torch.zeros((1, cont_ch, PAD_SIZE, PAD_SIZE), dtype=torch.float32, device=self.device)
        self._forward_model(model, tv, cf)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            mps_mod = getattr(torch, "mps", None)
            if mps_mod is not None and hasattr(mps_mod, "synchronize"):
                mps_mod.synchronize()

    def reload(self) -> None:
        with self._lock:
            self.models.clear()
            self.metadata.clear()
            for shard in ("surface", "caves"):
                ckpt_path = self.model_dir / f"{shard}_unet.pt"
                if ckpt_path.is_file():
                    model, ckpt = load_checkpoint(
                        ckpt_path, device=self.device, expected_shard=shard
                    )
                    self.models[shard] = model
                    self.metadata[shard] = {
                        "path": str(ckpt_path),
                        "epoch": ckpt.get("epoch"),
                        "metrics": ckpt.get("metrics", {}),
                        "taxonomy_hash": ckpt.get("taxonomy_hash"),
                    }
                    self._warmup_model(model)

    def health(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "device": str(self.device),
            "taxonomy_hash": TAXONOMY_HASH,
            "pad_size": PAD_SIZE,
            "loaded_shards": sorted(self.models.keys()),
            "models": self.metadata,
            "requests": self.requests,
            "avg_ms": round(self.total_ms / max(self.requests, 1), 2),
        }

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._admit.acquire(timeout=2.0):
            raise RuntimeError("Inference server busy; retry shortly.")
        try:
            return self._predict_admitted(payload)
        finally:
            self._admit.release()

    @torch.no_grad()
    def _predict_admitted(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        t0 = time.monotonic()
        shard = get_shard_spec(str(payload.get("shard", "surface"))).shard
        if shard not in self.models:
            raise ValueError(
                f"No trained UNet checkpoint loaded for shard {shard!r}. "
                f"Expected {self.model_dir / f'{shard}_unet.pt'}."
            )

        spec = get_shard_spec(shard)
        width = int(payload.get("width", PAD_SIZE))
        height = int(payload.get("height", PAD_SIZE))
        if width <= 0 or height <= 0 or width > PAD_SIZE or height > PAD_SIZE:
            raise ValueError(f"Unsupported map dimensions {width}x{height} (max {PAD_SIZE}).")

        raw_tiles = payload.get("revealed_tiles", [])
        raw_pois = payload.get("witnessed_pois", [])
        frontiers = payload.get("frontiers") or []
        visited_branches = payload.get("visited_branches")
        if visited_branches is None:
            visited_branches = payload.get("explored_branches") or []
        if not isinstance(raw_tiles, list) or len(raw_tiles) > MAX_REVEALED_TILES:
            raise ValueError(f"revealed_tiles must be a list of at most {MAX_REVEALED_TILES} entries.")
        if not isinstance(raw_pois, list) or len(raw_pois) > MAX_WITNESSED_POIS:
            raise ValueError(f"witnessed_pois must be a list of at most {MAX_WITNESSED_POIS} entries.")
        if not isinstance(frontiers, list) or len(frontiers) > MAX_FRONTIERS:
            raise ValueError(f"frontiers must be a list of at most {MAX_FRONTIERS} entries.")
        if not isinstance(visited_branches, list) or len(visited_branches) > MAX_VISITED_BRANCHES:
            raise ValueError(f"visited_branches must be a list of at most {MAX_VISITED_BRANCHES} entries.")
        for vb in visited_branches:
            if not isinstance(vb, dict):
                raise ValueError("Every visited_branches entry must be an object.")
            has_id = isinstance(vb.get("branch_id"), str) and bool(vb["branch_id"].strip())
            has_xy = _is_finite_num(vb.get("x")) and _is_finite_num(vb.get("z"))
            if not (has_id or has_xy):
                raise ValueError("Every visited_branches entry must provide finite x/z or non-empty branch_id.")
            if "visits" in vb and vb["visits"] is not None and (not _is_finite_num(vb["visits"]) or float(vb["visits"]) < 0):
                raise ValueError("visited_branches visits must be finite and >= 0.")
            if "radius" in vb and vb["radius"] is not None and (not _is_finite_num(vb["radius"]) or float(vb["radius"]) <= 0):
                raise ValueError("visited_branches radius must be finite and > 0.")
        for f in frontiers:
            if not isinstance(f, dict) or not (_is_finite_num(f.get("x")) and _is_finite_num(f.get("z"))):
                raise ValueError("Every frontier must contain finite x and z coordinates.")
            if "heading_x" in f and f["heading_x"] is not None and not _is_finite_num(f["heading_x"]):
                raise ValueError("Frontier heading_x must be finite.")
            if "heading_z" in f and f["heading_z"] is not None and not _is_finite_num(f["heading_z"]):
                raise ValueError("Frontier heading_z must be finite.")

        # Rasterize client-revealed tiles strictly (0 everywhere unrevealed)
        tile_vocab = np.zeros((height, width), dtype=np.int64)
        passable = np.zeros((height, width), dtype=np.uint8)
        roads = np.zeros((height, width), dtype=np.uint8)
        revealed = np.zeros((height, width), dtype=np.uint8)

        for entry in raw_tiles:
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                if not (_is_finite_num(entry[0]) and _is_finite_num(entry[1])):
                    continue
                tx, ty = int(entry[0]), int(entry[1])
                tid = int(entry[2]) if entry[2] is not None else 0
                is_pass = bool(entry[3]) if len(entry) > 3 and entry[3] is not None else is_tile_passable(tid)
                is_road = bool(entry[4]) if len(entry) > 4 and entry[4] is not None else (tid == 2)
            elif isinstance(entry, dict):
                if "tile_x" in entry and "tile_y" in entry:
                    if not (_is_finite_num(entry["tile_x"]) and _is_finite_num(entry["tile_y"])):
                        continue
                    tx, ty = int(entry["tile_x"]), int(entry["tile_y"])
                elif _is_finite_num(entry.get("x")) and _is_finite_num(entry.get("z")):
                    tx, ty = world_to_tile(float(entry["x"]), float(entry["z"]), width, height)
                else:
                    continue
                tid = int(entry.get("tile") or 0)
                is_pass = bool(entry["passable"]) if "passable" in entry else is_tile_passable(tid)
                is_road = bool(entry.get("road")) or (tid == 2)
            else:
                continue

            if 0 <= tx < width and 0 <= ty < height:
                revealed[ty, tx] = 1
                tile_vocab[ty, tx] = tile_id_to_vocab(tid)
                passable[ty, tx] = 1 if is_pass else 0
                if is_road:
                    roads[ty, tx] = 1

        # Rasterize witnessed entities/POIs strictly inside revealed tiles (zero fog leakage)
        witnessed_pois = np.zeros((len(spec.pois), height, width), dtype=np.float32)
        spawn_yx: Optional[Tuple[int, int]] = None
        spawn_prefabs = set(spec.spawn_prefabs)
        for item in raw_pois:
            if isinstance(item, dict):
                prefab = str(item.get("prefab", ""))
                if "tile_x" in item and "tile_y" in item:
                    if not (_is_finite_num(item["tile_x"]) and _is_finite_num(item["tile_y"])):
                        continue
                    tx, ty = int(item["tile_x"]), int(item["tile_y"])
                elif _is_finite_num(item.get("x")) and _is_finite_num(item.get("z")):
                    tx, ty = world_to_tile(float(item["x"]), float(item["z"]), width, height)
                else:
                    continue
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                if not (_is_finite_num(item[0]) and _is_finite_num(item[1])):
                    continue
                tx, ty, prefab = int(item[0]), int(item[1]), str(item[2])
            else:
                continue
            if 0 <= tx < width and 0 <= ty < height and revealed[ty, tx]:
                poi_idx = spec.prefab_to_poi_idx.get(prefab)
                if poi_idx is not None:
                    witnessed_pois[poi_idx, ty, tx] = 1.0
                if prefab in spawn_prefabs and spawn_yx is None:
                    spawn_yx = (ty, tx)

        player = payload.get("player")
        player_yx: Optional[Tuple[int, int]] = None
        if isinstance(player, dict) and _is_finite_num(player.get("x")) and _is_finite_num(player.get("z")):
            ptx, pty = world_to_tile(float(player["x"]), float(player["z"]), width, height)
            if 0 <= ptx < width and 0 <= pty < height:
                player_yx = (pty, ptx)
        if spawn_yx is None and player_yx is not None and revealed[player_yx[0], player_yx[1]]:
            spawn_yx = player_yx

        # Build zero-leakage 1:1 padded input tensors
        tv_pad, cont_pad = build_input_tensors(
            tile_vocab=tile_vocab,
            passable=passable,
            roads=roads,
            revealed=revealed,
            witnessed_pois=witnessed_pois,
            spawn_yx=spawn_yx,
            player_yx=player_yx,
            pad_size=PAD_SIZE,
        )

        # Resolve and deduplicate requested targets (bounded to MAX_TARGETS)
        raw_targets = payload.get("targets")
        if not raw_targets:
            raw_targets = (
                ["biome_pig_king", "poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_grass"]
                if shard == "surface"
                else ["biome_mud", "poi_lightbulb", "poi_glowberry", "biome_ruins_all", "poi_ancient_altar", "poi_ancient_guardian"]
            )
        if not isinstance(raw_targets, list) or len(raw_targets) > MAX_TARGETS:
            raise ValueError(f"targets must be a list of 1..{MAX_TARGETS} target names.")
        resolved_targets: List[Tuple[str, str]] = []
        for q in raw_targets:
            canon = _resolve_serve_target(shard, str(q))
            if canon is None:
                raise ValueError(f"Unknown target {q!r} for shard {shard!r}.")
            resolved_targets.append((str(q), canon))

        # Run 1:1 UNet forward pass
        with self._lock:
            model = self.models[shard]
            tv_t = torch.from_numpy(tv_pad).unsqueeze(0).to(self.device)
            cf_t = torch.from_numpy(cont_pad).unsqueeze(0).to(self.device)
            b_logits, p_logits = self._forward_model(model, tv_t, cf_t)
            b_probs_pad = torch.sigmoid(b_logits.float())[0].cpu().numpy()
            p_probs_pad = torch.sigmoid(p_logits.float())[0].cpu().numpy()

        # Unpad back to exact native (height, width)
        py = pad_offset(height, PAD_SIZE)
        px = pad_offset(width, PAD_SIZE)
        b_probs = b_probs_pad[:, py : py + height, px : px + width]
        p_probs = p_probs_pad[:, py : py + height, px : px + width]

        fog_mask = (1 - revealed).astype(np.float32)
        geodesic = (
            compute_geodesic_distance(passable, roads, player_yx)
            if (frontiers and player_yx is not None)
            else None
        )

        biome_idx_map = {name: i for i, name in enumerate(spec.biomes)}
        poi_idx_map = {name: i for i, name in enumerate(spec.pois)}

        predictions: Dict[str, Any] = {}
        canon_cache: Dict[str, Dict[str, Any]] = {}
        preview_png: Optional[str] = None
        top_k = max(1, min(10, int(payload.get("top_k", 5))))

        for query_label, canon in resolved_targets:
            if canon in canon_cache:
                predictions[query_label] = canon_cache[canon]
                continue
            if canon in biome_idx_map:
                prob_map = b_probs[biome_idx_map[canon]]
                kind = "biome"
            else:
                prob_map = p_probs[poi_idx_map[canon]]
                kind = "poi"

            peaks = extract_top_peaks(prob_map, fog_mask, width=width, height=height, top_k=top_k)
            ranked = (
                rank_frontiers_for_target(
                    prob_map,
                    fog_mask,
                    geodesic,
                    player_yx,
                    frontiers,
                    width=width,
                    height=height,
                    passable=passable,
                    revealed=revealed,
                    visited_branches=visited_branches,
                )
                if (geodesic is not None and player_yx is not None)
                else []
            )
            entry = {
                "channel": canon,
                "kind": kind,
                "max_fog_prob": round(float((prob_map * fog_mask).max()), 4),
                "peaks": peaks,
                "ranked_frontiers": ranked[:12],
                "alternative_frontiers": select_alternative_frontiers(ranked, max_items=5),
            }
            if payload.get("oracle_overlay") is True:
                entry["peaks"], entry["heat"] = oracle_overlay(prob_map, fog_mask, width, height, kind == "biome")
            canon_cache[canon] = entry
            predictions[query_label] = entry
            if payload.get("render_png") and preview_png is None:
                out_file = DEFAULT_PREVIEW_DIR / f"{shard}_{canon}_{int(time.time())}.png"
                render_prediction_preview(
                    revealed, passable, prob_map, player_yx or (height // 2, width // 2), peaks, out_file
                )
                preview_png = str(out_file)

        dt_ms = (time.monotonic() - t0) * 1000.0
        with self._lock:
            self.requests += 1
            self.total_ms += dt_ms

        return {
            "shard": shard,
            "backend": "http",
            "taxonomy_hash": TAXONOMY_HASH,
            "latency_ms": round(dt_ms, 1),
            "revealed_tiles": int(revealed.sum()),
            "revealed_land_tiles": int((revealed & passable).sum()),
            "predictions": predictions,
            **({"preview_png": preview_png} if preview_png else {}),
        }


def make_handler(engine: MapPredictionEngine, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"}

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_SEC

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_loopback(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host and host not in allowed_hosts:
                self._send_json(403, {"error": "Forbidden host header."})
                return False
            if self.headers.get("Origin"):
                self._send_json(403, {"error": "Browser Origin requests are forbidden."})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_loopback():
                return
            if self.path == "/health":
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._check_loopback():
                return
            if self.path != "/predict":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Payload size must be 1..{MAX_BODY_BYTES} bytes."})
                return
            # Acquire concurrency slot BEFORE allocating request body and decoding JSON
            if not engine._admit.acquire(timeout=1.0):
                self._send_json(503, {"error": "Inference server busy; retry shortly."})
                return
            try:
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                result = engine._predict_admitted(payload)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            finally:
                engine._admit.release()

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    parser = argparse.ArgumentParser(description="Loopback DST MapUNet inference server.")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    engine = MapPredictionEngine(model_dir=args.model_dir, device=args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, args.port))
    print(
        f"DST MapUNet server listening on http://127.0.0.1:{args.port} "
        f"| device={engine.device} | loaded={sorted(engine.models.keys())}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
