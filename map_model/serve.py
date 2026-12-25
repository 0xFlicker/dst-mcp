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
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .fog_sim import build_input_tensors
from .frontier_planner import (
    compute_geodesic_distance,
    extract_top_peaks,
    rank_frontiers_for_target,
    render_prediction_preview,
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
    world_to_tile,
)
from .train import DEFAULT_MODEL_DIR, load_checkpoint, select_device

MAX_BODY_BYTES = 8 * 1024 * 1024  # 8 MB max payload for full revealed tile map
DEFAULT_PREVIEW_DIR = DEFAULT_MODEL_DIR / "previews"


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
        self.requests = 0
        self.total_ms = 0.0
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self.models.clear()
            self.metadata.clear()
            for shard in ("surface", "caves"):
                ckpt_path = self.model_dir / f"{shard}_unet.pt"
                if ckpt_path.is_file():
                    model, ckpt = load_checkpoint(ckpt_path, device=self.device)
                    self.models[shard] = model
                    self.metadata[shard] = {
                        "path": str(ckpt_path),
                        "epoch": ckpt.get("epoch"),
                        "metrics": ckpt.get("metrics", {}),
                        "taxonomy_hash": ckpt.get("taxonomy_hash"),
                    }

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

    @torch.no_grad()
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.monotonic()
        shard = get_shard_spec(str(payload.get("shard", "surface"))).shard
        if shard not in self.models:
            raise ValueError(
                f"No trained UNet checkpoint loaded for shard {shard!r}. "
                f"Expected {self.model_dir / f'{shard}_unet.pt'}."
            )

        spec = get_shard_spec(shard)
        width = int(payload.get("width", NATIVE_SIZE))
        height = int(payload.get("height", NATIVE_SIZE))
        if width <= 0 or height <= 0 or width > PAD_SIZE or height > PAD_SIZE:
            raise ValueError(f"Unsupported map dimensions {width}x{height} (max {PAD_SIZE}).")

        # Rasterize client-revealed tiles strictly (0 everywhere unrevealed)
        tile_vocab = np.zeros((height, width), dtype=np.int64)
        passable = np.zeros((height, width), dtype=np.uint8)
        roads = np.zeros((height, width), dtype=np.uint8)
        revealed = np.zeros((height, width), dtype=np.uint8)

        for entry in payload.get("revealed_tiles", ()):
            # Accepts either compact [tx, tz, tile_id, passable, road] or dict {x, z, tile, passable, road}
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                tx, ty = int(entry[0]), int(entry[1])
                tid = int(entry[2]) if entry[2] is not None else 0
                is_pass = bool(entry[3]) if len(entry) > 3 and entry[3] is not None else is_tile_passable(tid)
                is_road = bool(entry[4]) if len(entry) > 4 and entry[4] is not None else (tid == 2)
            elif isinstance(entry, dict):
                if "tile_x" in entry and "tile_y" in entry:
                    tx, ty = int(entry["tile_x"]), int(entry["tile_y"])
                else:
                    tx, ty = world_to_tile(float(entry["x"]), float(entry["z"]), width, height)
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

        # Rasterize witnessed entities/POIs strictly inside revealed tiles
        witnessed_pois = np.zeros((len(spec.pois), height, width), dtype=np.float32)
        spawn_yx: Optional[Tuple[int, int]] = None
        spawn_prefabs = set(spec.spawn_prefabs)
        for item in payload.get("witnessed_pois", ()):
            if isinstance(item, dict):
                prefab = str(item.get("prefab", ""))
                if "tile_x" in item and "tile_y" in item:
                    tx, ty = int(item["tile_x"]), int(item["tile_y"])
                else:
                    tx, ty = world_to_tile(float(item["x"]), float(item["z"]), width, height)
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                tx, ty, prefab = int(item[0]), int(item[1]), str(item[2])
            else:
                continue
            if 0 <= tx < width and 0 <= ty < height:
                poi_idx = spec.prefab_to_poi_idx.get(prefab)
                if poi_idx is not None and revealed[ty, tx]:
                    witnessed_pois[poi_idx, ty, tx] = 1.0
                if prefab in spawn_prefabs and spawn_yx is None:
                    spawn_yx = (ty, tx)

        player = payload.get("player")
        player_yx: Tuple[int, int]
        if isinstance(player, dict) and "x" in player and "z" in player:
            ptx, pty = world_to_tile(float(player["x"]), float(player["z"]), width, height)
            player_yx = (min(max(0, pty), height - 1), min(max(0, ptx), width - 1))
        else:
            player_yx = spawn_yx or (height // 2, width // 2)

        if spawn_yx is None:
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

        # Resolve requested targets (default to headline POIs/biomes for the shard)
        raw_targets = payload.get("targets")
        if not raw_targets:
            raw_targets = (
                ["biome_pig_king", "poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_grass"]
                if shard == "surface"
                else ["biome_mud", "poi_lightbulb", "poi_glowberry", "biome_ruins_all", "poi_ancient_altar", "poi_ancient_guardian"]
            )
        resolved_targets: List[Tuple[str, str]] = []
        for q in raw_targets:
            canon = resolve_target_alias(shard, str(q))
            if canon is None:
                raise ValueError(f"Unknown target {q!r} for shard {shard!r}.")
            resolved_targets.append((str(q), canon))

        # Run 1:1 UNet forward pass
        with self._lock:
            model = self.models[shard]
            tv_t = torch.from_numpy(tv_pad).unsqueeze(0).to(self.device)
            cf_t = torch.from_numpy(cont_pad).unsqueeze(0).to(self.device)
            use_bf16 = self.device.type in ("mps", "cuda")
            if use_bf16:
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    b_logits, p_logits = model(tv_t, cf_t)
            else:
                b_logits, p_logits = model(tv_t, cf_t)
            b_probs_pad = torch.sigmoid(b_logits.float())[0].cpu().numpy()
            p_probs_pad = torch.sigmoid(p_logits.float())[0].cpu().numpy()

        # Unpad back to exact native (height, width)
        py = pad_offset(height, PAD_SIZE)
        px = pad_offset(width, PAD_SIZE)
        b_probs = b_probs_pad[:, py : py + height, px : px + width]
        p_probs = p_probs_pad[:, py : py + height, px : px + width]

        fog_mask = (1 - revealed).astype(np.float32)
        frontiers = payload.get("frontiers") or []
        geodesic = (
            compute_geodesic_distance(passable, roads, player_yx)
            if frontiers
            else np.zeros((height, width), dtype=np.float32)
        )

        biome_idx_map = {name: i for i, name in enumerate(spec.biomes)}
        poi_idx_map = {name: i for i, name in enumerate(spec.pois)}

        predictions: Dict[str, Any] = {}
        preview_png: Optional[str] = None
        top_k = max(1, min(10, int(payload.get("top_k", 5))))

        for query_label, canon in resolved_targets:
            if canon in biome_idx_map:
                prob_map = b_probs[biome_idx_map[canon]]
                kind = "biome"
            else:
                prob_map = p_probs[poi_idx_map[canon]]
                kind = "poi"

            peaks = extract_top_peaks(prob_map, fog_mask, width=width, height=height, top_k=top_k)
            ranked = rank_frontiers_for_target(
                prob_map, fog_mask, geodesic, player_yx, frontiers, width=width, height=height
            )
            predictions[query_label] = {
                "channel": canon,
                "kind": kind,
                "max_fog_prob": round(float((prob_map * fog_mask).max()), 4),
                "peaks": peaks,
                "ranked_frontiers": ranked[:12],
            }
            if payload.get("render_png") and preview_png is None:
                out_file = DEFAULT_PREVIEW_DIR / f"{shard}_{canon}_{int(time.time())}.png"
                render_prediction_preview(revealed, passable, prob_map, player_yx, peaks, out_file)
                preview_png = str(out_file)

        dt_ms = (time.monotonic() - t0) * 1000.0
        with self._lock:
            self.requests += 1
            self.total_ms += dt_ms

        return {
            "shard": shard,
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
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                result = engine.predict(payload)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> int:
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
