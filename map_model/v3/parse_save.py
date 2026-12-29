"""MapUNet v3 save parser with room-level forest masks and passable Labyrinth connectivity.

Reuses low-level Lua parsing primitives from `map_model/parse_save.py` without
modifying any v2 files. Extracts:
  - Surface: distinct forest tasks + room-level `biome_deep_forest`,
    `biome_ocean_waterlogged`, `poi_livingtree`, `poi_mandrake`, `poi_junkyard`,
    `poi_terrarium`, and Ocean POIs (`poi_crabking`, `poi_pearl`, `poi_moon_quay`,
    `poi_mangroves`).
  - Caves: separate `biome_toadstool_mud` / `biome_toadstool_cave`, and exact
    passable-connectivity `biome_labyrinth_approach` + `poi_labyrinth_gateway`
    (captures both 4-column `LabyrinthEntrance` and Run-3-style non-Entrance
    passable bridges while strictly excluding impassable chasm rims).
"""

from __future__ import annotations

import gzip
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..parse_save import (
    ParsedMap,
    _RE_ENT_BLOCK,
    _RE_IDS,
    _RE_MAP_FN,
    _RE_NUM_PAIR,
    _RE_POLY,
    _RE_PREFAB,
    _RE_QUOTED,
    _RE_TOP_FIELD,
    _extract_balanced_braces,
    _parse_roads,
    _parse_tiles,
    _rasterize_polygon_into,
    _strip_nested_braces,
)
from .taxonomy import (
    OCEAN_COASTAL_TILES,
    OCEAN_DEEP_TILES,
    OCEAN_WATERLOGGED_TILE,
    PAD_SIZE,
    TAXONOMY_HASH_V3,
    ShardSpecV3,
    get_shard_spec_v3,
    is_tile_passable,
    world_to_tile,
)

_RE_META_FN = re.compile(
    r'tablefunctions\["meta_fn"\]\s*=\s*function\(\)\s*return\s*\{(.*?)\}\s*end',
    re.S,
)
_RE_META_INLINE = re.compile(r'savedata\["meta"\]\s*=\s*\{(.*?)\}', re.S)
_RE_SEED = re.compile(r'\bseed\s*=\s*(?:"([^"]+)"|([0-9]+))')


@dataclass
class ParsedMapV3(ParsedMap):
    seed: str = ""


def parse_save_seed(text: str) -> str:
    """Extract DST worldgen `meta.seed` from a `0000000002` Lua save file."""
    for pat in (_RE_META_FN, _RE_META_INLINE):
        m = pat.search(text)
        if m:
            ms = _RE_SEED.search(m.group(1))
            if ms:
                return (ms.group(1) or ms.group(2) or "").strip()
    ms = _RE_SEED.search(text)
    if ms:
        return (ms.group(1) or ms.group(2) or "").strip()
    return ""


def read_save_text(save_path: str | Path) -> str:
    """Read a plain or gzip-compressed (`.gz`) DST save file as UTF-8 text."""
    p = Path(save_path)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return p.read_text(encoding="utf-8", errors="replace")


def _dilate4(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    out = mask.astype(bool, copy=True)
    for _ in range(steps):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def _bfs_bounded(
    passable: np.ndarray,
    starts: Sequence[Tuple[int, int]],
    max_dist: Optional[int] = None,
) -> np.ndarray:
    """4-connected BFS over `passable`, optionally bounded to `max_dist` tile steps."""
    h, w = passable.shape
    vis = np.zeros((h, w), dtype=np.uint8)
    q: deque[Tuple[int, int, int]] = deque()
    for y, x in starts:
        if 0 <= y < h and 0 <= x < w and passable[y, x] and not vis[y, x]:
            vis[y, x] = 1
            q.append((y, x, 0))
    while q:
        y, x, d = q.popleft()
        if max_dist is not None and d >= max_dist:
            continue
        nd = d + 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and passable[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = 1
                q.append((ny, nx, nd))
    return vis > 0


def _snap_spawns_to_passable(
    passable: np.ndarray, spawn_tiles: np.ndarray, radius: int = 3
) -> List[Tuple[int, int]]:
    h, w = passable.shape
    starts: List[Tuple[int, int]] = []
    for row in spawn_tiles:
        sy, sx = int(row[0]), int(row[1])
        if 0 <= sy < h and 0 <= sx < w and passable[sy, sx]:
            starts.append((sy, sx))
            continue
        found: Optional[Tuple[int, int]] = None
        for r in range(1, radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    ny, nx = sy + dy, sx + dx
                    if 0 <= ny < h and 0 <= nx < w and passable[ny, nx]:
                        found = (ny, nx)
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is not None:
            starts.append(found)
    if not starts:
        ys, xs = np.nonzero(passable)
        if len(ys):
            starts.append((int(ys[0]), int(xs[0])))
    return starts


def compute_labyrinth_connectivity(
    passable: np.ndarray,
    lab_mask: np.ndarray,
    spawn_tiles: np.ndarray,
    *,
    outside_funnel_steps: int = 12,
    inside_funnel_steps: int = 4,
    gateway_merge_dilate: int = 3,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Derive exact passable Labyrinth approach funnel & gateway centroid(s).

    Strictly requires walkable 4-connected land from `spawn_tiles` (`cave_exit`)
    to `lab_mask` (`TheLabyrinth`). Captures both standard 4-column gateways and
    indirect / Run-3-style non-Entrance passable bridges while excluding chasm rims.

    Returns:
        approach_mask: uint8[H, W] binary passable funnel around every gateway
        gateway_points: list of `(ty, tx)` passable gateway centroids
    """
    h, w = passable.shape
    pass_b = passable > 0
    lab_p = (lab_mask > 0) & pass_b
    if not np.any(lab_p):
        return np.zeros((h, w), dtype=np.uint8), []

    outside_p = pass_b & ~lab_p
    starts = _snap_spawns_to_passable(outside_p, spawn_tiles)
    if not starts:
        return np.zeros((h, w), dtype=np.uint8), []

    reach_out = _bfs_bounded(outside_p, starts)
    entry_border = reach_out & _dilate4(lab_p, 1)
    if not np.any(entry_border):
        return np.zeros((h, w), dtype=np.uint8), []

    lab_side_entry = lab_p & _dilate4(reach_out, 1)

    ey, ex = np.nonzero(entry_border)
    out_funnel = _bfs_bounded(
        reach_out, list(zip(ey.tolist(), ex.tolist())), max_dist=outside_funnel_steps
    )
    ly, lx = np.nonzero(lab_side_entry)
    in_funnel = _bfs_bounded(
        lab_p, list(zip(ly.tolist(), lx.tolist())), max_dist=inside_funnel_steps
    )
    approach_mask = (out_funnel | in_funnel).astype(np.uint8)

    # Cluster nearby entry_border tiles into distinct passable gateways
    cluster_mask = _dilate4(entry_border, gateway_merge_dilate)
    vis = np.zeros((h, w), dtype=np.uint8)
    cy_all, cx_all = np.nonzero(cluster_mask)
    gateway_points: List[Tuple[int, int]] = []
    for y0, x0 in zip(cy_all.tolist(), cx_all.tolist()):
        if vis[y0, x0]:
            continue
        q: deque[Tuple[int, int]] = deque([(y0, x0)])
        vis[y0, x0] = 1
        border_pts: List[Tuple[int, int]] = []
        while q:
            y, x = q.popleft()
            if entry_border[y, x]:
                border_pts.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if 0 <= nx < w and cluster_mask[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = 1
                        q.append((ny, nx))
        if border_pts:
            arr = np.asarray(border_pts, dtype=np.float32)
            mean_y, mean_x = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            d2 = (arr[:, 0] - mean_y) ** 2 + (arr[:, 1] - mean_x) ** 2
            best = border_pts[int(np.argmin(d2))]
            gateway_points.append(best)

    return approach_mask, gateway_points


def _parse_topology_biomes_v3(
    map_body: str, tiles: np.ndarray, spec: ShardSpecV3
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = tiles.shape
    num_biomes = len(spec.biomes)
    biomes = np.zeros((num_biomes, height, width), dtype=np.uint8)

    m_topo = re.search(r'\btopology=\{', map_body)
    if m_topo:
        topo_content, _ = _extract_balanced_braces(map_body, m_topo.end() - 1)
        m_ids = _RE_IDS.search(topo_content)
        ids = _RE_QUOTED.findall(m_ids.group(1)) if m_ids else []

        m_nodes = re.search(r'\bnodes=\{', topo_content)
        if m_nodes and ids:
            nodes_content, _ = _extract_balanced_braces(topo_content, m_nodes.end() - 1)
            idx = 0
            node_idx = 0
            n = len(nodes_content)
            while idx < n and node_idx < len(ids):
                brace = nodes_content.find("{", idx)
                if brace == -1:
                    break
                node_str, end_idx = _extract_balanced_braces(nodes_content, brace)
                idx = end_idx + 1
                node_id = ids[node_idx]
                node_idx += 1

                parts = node_id.split(":")
                task_name = parts[0]
                room_name = parts[-1] if len(parts) >= 2 else node_id

                t_indices = spec.task_to_biome_indices.get(task_name) or ()
                r_indices = spec.room_to_biome_indices.get(room_name) or ()
                if not t_indices and not r_indices:
                    continue
                m_poly = _RE_POLY.search(node_str)
                if not m_poly:
                    continue
                poly_pts = [
                    (float(pm.group(1)), float(pm.group(2)))
                    for pm in _RE_NUM_PAIR.finditer(m_poly.group(1))
                ]
                for b_idx in set(t_indices) | set(r_indices):
                    _rasterize_polygon_into(biomes[b_idx], poly_pts, width, height)

    passable = np.vectorize(is_tile_passable, otypes=[np.uint8])(tiles)
    for b_idx, b_name in enumerate(spec.biomes):
        if b_name == "biome_land_passable":
            biomes[b_idx] = passable
        elif b_name == "biome_ocean_coastal":
            biomes[b_idx] = np.isin(tiles, list(OCEAN_COASTAL_TILES)).astype(np.uint8)
        elif b_name == "biome_ocean_deep":
            biomes[b_idx] = np.isin(tiles, list(OCEAN_DEEP_TILES)).astype(np.uint8)
        elif b_name == "biome_ocean_waterlogged":
            biomes[b_idx] = (tiles == OCEAN_WATERLOGGED_TILE).astype(np.uint8)
        elif b_name == "biome_labyrinth_approach":
            # Populated after spawn_tiles are parsed
            continue
        else:
            biomes[b_idx] &= passable

    return biomes, passable


def _parse_entities_v3(
    text: str, width: int, height: int, spec: ShardSpecV3
) -> Tuple[np.ndarray, np.ndarray]:
    poi_rows: List[Tuple[int, int, int]] = []
    spawn_rows: List[Tuple[int, int]] = []
    spawn_set = set(spec.spawn_prefabs)

    for m in _RE_ENT_BLOCK.finditer(text):
        prefab = m.group(1)
        poi_idx = spec.prefab_to_poi_idx.get(prefab)
        is_spawn = prefab in spawn_set
        if poi_idx is None and not is_spawn:
            continue
        body, _ = _extract_balanced_braces(text, m.end() - 1)
        idx = 0
        n = len(body)
        while idx < n:
            brace = body.find("{", idx)
            if brace == -1:
                break
            rec, end_idx = _extract_balanced_braces(body, brace)
            idx = end_idx + 1
            top = _strip_nested_braces(rec)
            wx: Optional[float] = None
            wz: Optional[float] = None
            for fm in _RE_TOP_FIELD.finditer(top):
                if fm.group(1) == "x":
                    wx = float(fm.group(2))
                elif fm.group(1) == "z":
                    wz = float(fm.group(2))
            if wx is None or wz is None:
                continue
            tx, ty = world_to_tile(wx, wz, width, height)
            if 0 <= tx < width and 0 <= ty < height:
                if poi_idx is not None:
                    poi_rows.append((poi_idx, ty, tx))
                if is_spawn:
                    spawn_rows.append((ty, tx))

    poi_arr = (
        np.asarray(poi_rows, dtype=np.int16)
        if poi_rows
        else np.zeros((0, 3), dtype=np.int16)
    )
    spawn_arr = (
        np.asarray(spawn_rows, dtype=np.int16)
        if spawn_rows
        else np.zeros((0, 2), dtype=np.int16)
    )
    return poi_arr, spawn_arr


def parse_save_file_v3(save_path: str | Path, shard: Optional[str] = None) -> ParsedMapV3:
    """Parse a plain or `.gz` DST Lua save (`0000000002`) into a v3 `ParsedMapV3`."""
    text = read_save_text(save_path)
    seed = parse_save_seed(text)
    m_map = _RE_MAP_FN.search(text)
    if not m_map:
        raise ValueError(f"Could not locate map_fn in save file: {save_path}")
    map_body = m_map.group(1)

    m_prefab = _RE_PREFAB.search(map_body)
    if not m_prefab:
        raise ValueError("Could not determine shard prefab from map_fn.")
    prefab_name = m_prefab.group(1)
    if prefab_name == "cave":
        detected_shard = "caves"
    elif prefab_name == "forest":
        detected_shard = "surface"
    else:
        raise ValueError(f"Unsupported DST world prefab {prefab_name!r} in {save_path}")

    if shard is not None:
        expected = get_shard_spec_v3(shard).shard
        if expected != detected_shard:
            raise ValueError(
                f"Save file {save_path} has prefab {prefab_name!r} ({detected_shard}), "
                f"which disagrees with requested shard {expected!r}."
            )
    shard = detected_shard

    spec = get_shard_spec_v3(shard)
    width, height, tiles = _parse_tiles(map_body)
    roads = _parse_roads(map_body, width, height)
    roads |= (tiles == 2).astype(np.uint8)
    biomes, passable = _parse_topology_biomes_v3(map_body, tiles, spec)
    poi_coords, spawn_tiles = _parse_entities_v3(text, width, height, spec)

    # Caves: derive exact passable Labyrinth approach funnel & gateway centroid(s)
    if spec.shard == "caves":
        b_map = {n: i for i, n in enumerate(spec.biomes)}
        p_map = {n: i for i, n in enumerate(spec.pois)}
        approach_mask, gateways = compute_labyrinth_connectivity(
            passable, biomes[b_map["biome_labyrinth"]], spawn_tiles
        )
        biomes[b_map["biome_labyrinth_approach"]] = approach_mask
        if gateways:
            gw_idx = p_map["poi_labyrinth_gateway"]
            gw_rows = np.asarray(
                [(gw_idx, ty, tx) for ty, tx in gateways], dtype=np.int16
            )
            poi_coords = (
                np.concatenate([poi_coords, gw_rows], axis=0)
                if len(poi_coords)
                else gw_rows
            )

    return ParsedMapV3(
        shard=spec.shard,
        width=width,
        height=height,
        tiles=tiles,
        roads=roads,
        biomes=biomes,
        poi_coords=poi_coords,
        spawn_tiles=spawn_tiles,
        seed=seed,
    )


def save_parsed_map_v3(parsed: ParsedMap, out_path: str | Path) -> Path:
    """Write a compressed v3 `.npz` tensor stamped with `TAXONOMY_HASH_V3` and `seed`."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    b, h, w = parsed.biomes.shape
    biomes_packed = np.packbits(parsed.biomes.reshape(b, h * w), axis=1)
    roads_packed = np.packbits(parsed.roads.reshape(h * w))
    seed_str = str(getattr(parsed, "seed", "") or "")
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        shard=np.array(parsed.shard),
        taxonomy_hash=np.array(TAXONOMY_HASH_V3),
        seed=np.array(seed_str),
        width=np.int32(parsed.width),
        height=np.int32(parsed.height),
        tiles=parsed.tiles,
        roads_packed=roads_packed,
        biomes_packed=biomes_packed,
        poi_coords=parsed.poi_coords,
        spawn_tiles=parsed.spawn_tiles,
    )
    tmp.replace(out)
    return out


def is_valid_map_file_v3(
    npz_path: str | Path,
    expected_shard: str,
    max_dim: int = PAD_SIZE,
    *,
    require_seed: bool = False,
) -> bool:
    p = Path(npz_path)
    if not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=False) as d:
            if (
                str(d["shard"]) != expected_shard
                or str(d["taxonomy_hash"]) != TAXONOMY_HASH_V3
                or int(d["width"]) > max_dim
                or int(d["height"]) > max_dim
            ):
                return False
            if require_seed and ("seed" not in d or not str(d["seed"]).strip()):
                return False
            return True
    except Exception:
        return False


def load_parsed_map_v3(
    npz_path: str | Path, expected_shard: Optional[str] = None
) -> ParsedMapV3:
    with np.load(npz_path, allow_pickle=False) as d:
        stored_hash = str(d["taxonomy_hash"]) if "taxonomy_hash" in d else ""
        if stored_hash != TAXONOMY_HASH_V3:
            raise ValueError(
                f"Map file {npz_path} has taxonomy_hash={stored_hash!r}, "
                f"expected v3 {TAXONOMY_HASH_V3!r}."
            )
        shard = str(d["shard"])
        if expected_shard is not None and shard != expected_shard:
            raise ValueError(
                f"Map file {npz_path} is for shard {shard!r}, expected {expected_shard!r}."
            )
        width = int(d["width"])
        height = int(d["height"])
        seed = str(d["seed"]) if "seed" in d else ""
        tiles = d["tiles"]
        n_pix = height * width
        roads = np.unpackbits(d["roads_packed"])[:n_pix].reshape(height, width)
        bp = d["biomes_packed"]
        biomes = np.unpackbits(bp, axis=1)[:, :n_pix].reshape(bp.shape[0], height, width)
        poi_coords = d["poi_coords"]
        spawn_tiles = d["spawn_tiles"]
    return ParsedMapV3(
        shard=shard,
        width=width,
        height=height,
        tiles=tiles,
        roads=roads,
        biomes=biomes,
        poi_coords=poi_coords,
        spawn_tiles=spawn_tiles,
        seed=seed,
    )
