"""Fast, dependency-free parser for Don't Starve Together worldgen save files.

Parses DST's `0000000002` Lua save file into a compact 1:1 native tile tensor:
  - width, height (int, typically 425x425)
  - tiles: uint16[H, W] exact WORLD_TILES IDs
  - roads: uint8[H, W] binary road mask rasterized from map.roads splines
  - biomes_packed: uint8[B, ceil(H*W/8)] bitpacked exact topology biome masks
  - poi_coords: int16[N, 3] sparse (poi_idx, ty, tx) entity coordinates
  - spawn_tiles: int16[S, 2] spawn anchor tiles (multiplayer_portal or cave_exit)
"""

from __future__ import annotations

import base64
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .taxonomy import (
    OCEAN_COASTAL_TILES,
    OCEAN_DEEP_TILES,
    PAD_SIZE,
    TAXONOMY_HASH,
    ShardSpec,
    get_shard_spec,
    is_tile_passable,
    world_to_tile,
)

# Precompiled regexes for DST's deterministic Lua serializer format
_RE_ENT_BLOCK = re.compile(
    r'tablefunctions\["ents_([^"]+)_fn"\] = function\(\)\s*return \{',
    re.S,
)
_RE_TOP_FIELD = re.compile(r'(?:^|[,{\s])([xz])=([-\d.eE+]+)')
_RE_MAP_FN = re.compile(
    r'tablefunctions\["map_fn"\] = function\(\)\s*return \{(.*)\}\s*end\s*savedata\["map"\]',
    re.S,
)
_RE_TILES_B64 = re.compile(r'\btiles="([^"]+)"')
_RE_NODE_MAP = re.compile(r'\bnodeidtilemap="([^"]+)"')
_RE_NODE_TAGS = re.compile(r'\btags=\{([^}]*)\}')
_RE_WIDTH = re.compile(r'\bwidth=(\d+)')
_RE_HEIGHT = re.compile(r'\bheight=(\d+)')
_RE_PREFAB = re.compile(r'\bprefab="([^"]+)"')
_RE_IDS = re.compile(r'\bids=\{([^}]*)\}')
_RE_QUOTED = re.compile(r'"([^"]+)"')
_RE_POLY = re.compile(r'poly=\{\{(.*?)\}\}', re.S)
_RE_NUM_PAIR = re.compile(r'([-\d.eE+]+),([-\d.eE+]+)')


@dataclass
class ParsedMap:
    shard: str
    width: int
    height: int
    tiles: np.ndarray          # uint16[H, W]
    roads: np.ndarray          # uint8[H, W]
    biomes: np.ndarray         # uint8[B, H, W] (0 or 1)
    poi_coords: np.ndarray     # int16[N, 3] -> (poi_idx, ty, tx)
    spawn_tiles: np.ndarray    # int16[S, 2] -> (ty, tx)


def _extract_balanced_braces(text: str, open_idx: int) -> Tuple[str, int]:
    """Return substring inside `{...}` starting at `open_idx` and the closing index."""
    depth = 0
    in_str = False
    esc = False
    n = len(text)
    i = open_idx
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : i], i
        i += 1
    raise ValueError("Unbalanced braces while parsing Lua save table.")


def _rasterize_polygon_into(
    mask: np.ndarray,
    poly_world: Sequence[Tuple[float, float]],
    width: int,
    height: int,
) -> None:
    """Vectorized point-in-polygon rasterizer over the polygon's tight tile bbox."""
    if len(poly_world) < 3:
        return
    # Convert world polygon vertices to continuous tile coordinates
    pts = np.asarray(poly_world, dtype=np.float64)
    px = pts[:, 0] / 4.0 + width / 2.0
    py = pts[:, 1] / 4.0 + height / 2.0

    x0 = max(0, int(math.floor(px.min())))
    x1 = min(width - 1, int(math.ceil(px.max())))
    y0 = max(0, int(math.floor(py.min())))
    y1 = min(height - 1, int(math.ceil(py.max())))
    if x1 < x0 or y1 < y0:
        return

    # Sample exact DST tile centers: tile (tx, ty) has world center ((tx - W/2)*4, (ty - H/2)*4),
    # which corresponds to continuous tile coordinate (tx, ty) when px = wx/4 + W/2.
    gx = np.arange(x0, x1 + 1, dtype=np.float64)
    gy = np.arange(y0, y1 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(gx, gy)  # [h_box, w_box]

    inside = np.zeros(xx.shape, dtype=bool)
    n = len(px)
    j = n - 1
    for i in range(n):
        yi, yj = py[i], py[j]
        xi, xj = px[i], px[j]
        cond = (yi > yy) != (yj > yy)
        if np.any(cond):
            denom = (yj - yi) if (yj != yi) else 1e-12
            x_intersect = xi + (yy - yi) * (xj - xi) / denom
            inside ^= cond & (xx < x_intersect)
        j = i

    mask[y0 : y1 + 1, x0 : x1 + 1] |= inside.astype(np.uint8)


def _draw_segment(grid: np.ndarray, x0: int, y0: int, x1: int, y1: int, radius: int = 0) -> None:
    """Draw a tile-space line segment into a uint8 grid."""
    h, w = grid.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            xx = xs + dx
            yy = ys + dy
            valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            grid[yy[valid], xx[valid]] = 1


def _parse_roads(map_body: str, width: int, height: int) -> np.ndarray:
    roads = np.zeros((height, width), dtype=np.uint8)
    m = re.search(r'\broads=\{', map_body)
    if not m:
        return roads
    roads_content, _ = _extract_balanced_braces(map_body, m.end() - 1)
    # Each road entry is {road_type, {x1, z1}, {x2, z2}, ...}
    idx = 0
    n = len(roads_content)
    while idx < n:
        brace = roads_content.find("{", idx)
        if brace == -1:
            break
        entry, end_idx = _extract_balanced_braces(roads_content, brace)
        idx = end_idx + 1
        pts: List[Tuple[int, int]] = []
        for pm in _RE_NUM_PAIR.finditer(entry):
            wx, wz = float(pm.group(1)), float(pm.group(2))
            tx, ty = world_to_tile(wx, wz, width, height)
            pts.append((tx, ty))
        for a, b in zip(pts, pts[1:]):
            _draw_segment(roads, a[0], a[1], b[0], b[1], radius=0)
    return roads


def _parse_topology_biomes(
    map_body: str, tiles: np.ndarray, spec: ShardSpec
) -> np.ndarray:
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

                task_name = node_id.split(":", 1)[0]
                biome_indices = spec.task_to_biome_indices.get(task_name)
                if not biome_indices:
                    continue
                m_poly = _RE_POLY.search(node_str)
                if not m_poly:
                    continue
                poly_pts = [
                    (float(pm.group(1)), float(pm.group(2)))
                    for pm in _RE_NUM_PAIR.finditer(m_poly.group(1))
                ]
                for b_idx in biome_indices:
                    _rasterize_polygon_into(biomes[b_idx], poly_pts, width, height)

    # Tile-derived geometry masks (100% exact per tile)
    passable = np.vectorize(is_tile_passable, otypes=[np.uint8])(tiles)
    # Clip land biome polygons to actual passable tiles so ocean/void overhang isn't labeled as land biome
    for b_idx, b_name in enumerate(spec.biomes):
        if b_name == "biome_land_passable":
            biomes[b_idx] = passable
        elif b_name == "biome_ocean_coastal":
            biomes[b_idx] = np.isin(tiles, list(OCEAN_COASTAL_TILES)).astype(np.uint8)
        elif b_name == "biome_ocean_deep":
            biomes[b_idx] = np.isin(tiles, list(OCEAN_DEEP_TILES)).astype(np.uint8)
        else:
            biomes[b_idx] &= passable

    return biomes


def _parse_tiles(map_body: str) -> Tuple[int, int, np.ndarray]:
    m_w = _RE_WIDTH.search(map_body)
    m_h = _RE_HEIGHT.search(map_body)
    m_t = _RE_TILES_B64.search(map_body)
    if not (m_w and m_h and m_t):
        raise ValueError("Missing width, height, or tiles in map_fn.")
    width = int(m_w.group(1))
    height = int(m_h.group(1))
    return width, height, _decode_grid(m_t.group(1), width, height)


def _decode_grid(encoded: str, width: int, height: int) -> np.ndarray:
    raw = base64.b64decode(encoded, validate=True)
    expected_bytes = width * height * 2
    if raw[:4] == b"VRSN":
        header_len = len(raw) - expected_bytes
        if header_len < 4 or header_len > 32:
            raise ValueError(
                f"Unexpected tile buffer size: raw={len(raw)}, expected_body={expected_bytes}"
            )
        body = raw[header_len:]
    else:
        body = raw
    return np.frombuffer(body, dtype="<u2").reshape(height, width).copy()


def node_map_and_tags(map_body: str, width: int, height: int) -> tuple[np.ndarray, list[dict]]:
    """Read the one-based area grid and corresponding topology tags for native map queries."""
    data = _RE_NODE_MAP.search(map_body)
    ids = _RE_IDS.search(map_body)
    nodes = re.search(r'\bnodes=\{', map_body)
    if not (data and ids and nodes):
        raise ValueError("Missing node grid or topology in map_fn")
    names = _RE_QUOTED.findall(ids.group(1))
    records, _ = _extract_balanced_braces(map_body, nodes.end() - 1)
    tags = _RE_NODE_TAGS.findall(records)
    if len(names) != len(tags) or not names:
        raise ValueError("Incomplete map topology tags")
    grid = _decode_grid(data.group(1), width, height)
    return grid, [{"id": name, "tags": _RE_QUOTED.findall(row)}
                  for name, row in zip(names, tags)]


def _strip_nested_braces(record: str) -> str:
    """Remove nested `{...}` subtables and quoted string contents from an entity record."""
    out: List[str] = []
    depth = 0
    in_str = False
    esc = False
    for ch in record:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif depth == 0:
                out.append(ch)
    return "".join(out)


def entity_positions(
    text: str, prefabs: Optional[Collection[str]] = None
) -> Iterator[Tuple[str, float, float]]:
    """Yield top-level entity positions at the original save precision."""
    for m in _RE_ENT_BLOCK.finditer(text):
        prefab = m.group(1)
        if prefabs is not None and prefab not in prefabs:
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
            if wx is not None and wz is not None:
                yield prefab, wx, wz


def _parse_entities(
    text: str, width: int, height: int, spec: ShardSpec
) -> Tuple[np.ndarray, np.ndarray]:
    poi_rows: List[Tuple[int, int, int]] = []
    spawn_rows: List[Tuple[int, int]] = []
    spawn_set = set(spec.spawn_prefabs)
    for prefab, wx, wz in entity_positions(text, spec.prefab_to_poi_idx.keys() | spawn_set):
        tx, ty = world_to_tile(wx, wz, width, height)
        if 0 <= tx < width and 0 <= ty < height:
            poi_idx = spec.prefab_to_poi_idx.get(prefab)
            if poi_idx is not None:
                poi_rows.append((poi_idx, ty, tx))
            if prefab in spawn_set:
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


def map_body_and_shard(
    text: str, save_path: str | Path, shard: Optional[str] = None
) -> Tuple[str, str]:
    """Check the world prefab before decoding its native tiles."""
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
        expected = get_shard_spec(shard).shard
        if expected != detected_shard:
            raise ValueError(
                f"Save file {save_path} has prefab {prefab_name!r} ({detected_shard}), "
                f"which disagrees with requested shard {expected!r}."
            )
    return map_body, detected_shard


def parse_save_file(save_path: str | Path, shard: Optional[str] = None) -> ParsedMap:
    """Parse a DST Lua save file (`0000000002`) into a `ParsedMap`."""
    text = Path(save_path).read_text(encoding="utf-8", errors="replace")
    map_body, shard = map_body_and_shard(text, save_path, shard)
    spec = get_shard_spec(shard)
    width, height, tiles = _parse_tiles(map_body)
    roads = _parse_roads(map_body, width, height)
    # Also mark road tiles directly from WORLD_TILES.ROAD (2)
    roads |= (tiles == 2).astype(np.uint8)
    biomes = _parse_topology_biomes(map_body, tiles, spec)
    poi_coords, spawn_tiles = _parse_entities(text, width, height, spec)

    return ParsedMap(
        shard=spec.shard,
        width=width,
        height=height,
        tiles=tiles,
        roads=roads,
        biomes=biomes,
        poi_coords=poi_coords,
        spawn_tiles=spawn_tiles,
    )


def save_parsed_map(parsed: ParsedMap, out_path: str | Path) -> Path:
    """Write a compact compressed `.npz` tensor for a parsed DST map."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Bitpack biomes along flattened spatial axis for ~8x smaller storage
    b, h, w = parsed.biomes.shape
    biomes_packed = np.packbits(parsed.biomes.reshape(b, h * w), axis=1)
    roads_packed = np.packbits(parsed.roads.reshape(h * w))
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        shard=np.array(parsed.shard),
        taxonomy_hash=np.array(TAXONOMY_HASH),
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


def is_valid_map_file(
    npz_path: str | Path, expected_shard: str, max_dim: int = PAD_SIZE
) -> bool:
    """Return True iff `.npz` exists, matches shard & TAXONOMY_HASH, and fits within `max_dim`."""
    p = Path(npz_path)
    if not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=False) as d:
            return (
                str(d["shard"]) == expected_shard
                and str(d["taxonomy_hash"]) == TAXONOMY_HASH
                and int(d["width"]) <= max_dim
                and int(d["height"]) <= max_dim
            )
    except Exception:
        return False


def load_parsed_map(npz_path: str | Path, expected_shard: Optional[str] = None) -> ParsedMap:
    """Load a compressed `.npz` map back into a `ParsedMap`, verifying taxonomy fingerprint."""
    with np.load(npz_path, allow_pickle=False) as d:
        stored_hash = str(d["taxonomy_hash"]) if "taxonomy_hash" in d else ""
        if stored_hash != TAXONOMY_HASH:
            raise ValueError(
                f"Map file {npz_path} has taxonomy_hash={stored_hash!r}, expected {TAXONOMY_HASH!r}. "
                "Regenerate the dataset with `npm run map:generate`."
            )
        shard = str(d["shard"])
        if expected_shard is not None and shard != expected_shard:
            raise ValueError(
                f"Map file {npz_path} is for shard {shard!r}, expected {expected_shard!r}."
            )
        width = int(d["width"])
        height = int(d["height"])
        tiles = d["tiles"]
        n_pix = height * width
        roads = np.unpackbits(d["roads_packed"])[:n_pix].reshape(height, width)
        bp = d["biomes_packed"]
        biomes = np.unpackbits(bp, axis=1)[:, :n_pix].reshape(bp.shape[0], height, width)
        poi_coords = d["poi_coords"]
        spawn_tiles = d["spawn_tiles"]
    return ParsedMap(
        shard=shard,
        width=width,
        height=height,
        tiles=tiles,
        roads=roads,
        biomes=biomes,
        poi_coords=poi_coords,
        spawn_tiles=spawn_tiles,
    )
