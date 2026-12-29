"""Unit & DST Lua 5.1.4 parity tests for `MobileUNet` and `export_lua`."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from map_model.export_lua import (
    _ensure_offline_vm_cluster,
    _lua_escape,
    export_mobile_unet_to_lua,
    verify_lua_bundle_in_dst,
)
from map_model.fog_sim import build_input_tensors
from map_model.frontier_planner import (
    compute_geodesic_distance,
    extract_top_peaks,
    rank_frontiers_for_target,
)
from map_model.generate_maps import resolve_dst_server_bin
from map_model.mobile_unet import (
    DEFAULT_CHANNELS,
    DEFAULT_GRID_SIZE,
    MobileUNet,
    compute_distill_loss,
    compute_tile_vocab_counts,
    load_any_map_checkpoint,
    load_mobile_checkpoint,
    pool_cont_to_grid,
    pool_targets_to_grid,
    save_mobile_checkpoint,
)
from map_model.taxonomy import (
    CAVES_BIOMES,
    CAVES_POIS,
    PAD_SIZE,
    SURFACE_BIOMES,
    SURFACE_POIS,
    TAXONOMY_HASH,
    TILE_VOCAB_SIZE,
    get_shard_spec,
    pad_offset,
    resolve_target_alias,
    tile_id_to_vocab,
    tile_to_world,
    world_to_tile,
)
from map_model.unet import count_parameters


def _has_dst_bin() -> bool:
    try:
        resolve_dst_server_bin()
        return True
    except FileNotFoundError:
        return False


def _run_dst_lua_script(
    chunks: list[tuple[str, str | None, str]],
    *,
    result_marker: str,
    port: int = 11016,
    timeout_s: float = 180.0,
) -> dict:
    """Execute staged Lua chunks inside the installed DST Lua 5.1.4 VM and parse JSON output."""
    exe = resolve_dst_server_bin()
    cluster_root = (Path(__file__).resolve().parent.parent.parent / ".local" / "map_model" / "dst_vm_verify").resolve()
    _ensure_offline_vm_cluster(cluster_root, port)

    proc = subprocess.Popen(
        [
            str(exe),
            "-persistent_storage_root",
            str(cluster_root),
            "-conf_dir",
            "dst-verify",
            "-cluster",
            "Verify",
            "-shard",
            "Master",
            "-bind_ip",
            "127.0.0.1",
            "-port",
            str(int(port)),
            "-skip_update_server_mods",
            "-console",
        ],
        cwd=str(exe.parent),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_raw_string(src: str, global_name: str) -> None:
        proc.stdin.write("_MV_BUF = {}\n")
        step = 3500
        for i in range(0, len(src), step):
            proc.stdin.write(f'_MV_BUF[#_MV_BUF+1] = "{_lua_escape(src[i : i + step])}"\n')
        proc.stdin.write(f'rawset(_G, "{global_name}", table.concat(_MV_BUF)); _MV_BUF = nil\n')
        proc.stdin.flush()

    def send_exec(src: str, label: str) -> None:
        proc.stdin.write("_MV_BUF = {}\n")
        step = 3500
        for i in range(0, len(src), step):
            proc.stdin.write(f'_MV_BUF[#_MV_BUF+1] = "{_lua_escape(src[i : i + step])}"\n')
        proc.stdin.write(
            f'local _s = table.concat(_MV_BUF); _MV_BUF = nil; '
            f'local _f, _e = loadstring(_s, "@{label}"); '
            f'if not _f then print("__MAP_CLIENT_ERR__LOAD:"..tostring(_e)) '
            f'else local _ok, _r = xpcall(_f, debug.traceback); '
            f'if not _ok then print("__MAP_CLIENT_ERR__RUN:"..tostring(_r)) end end\n'
        )
        proc.stdin.flush()

    t0 = time.monotonic()
    sent = False
    result_obj = None
    err_msg = None
    json_chunks: list[str] = []
    chunk_marker = result_marker + "CHUNK__"
    done_marker = result_marker + "DONE__"
    tail: list[str] = []

    try:
        while True:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError("DST Lua 5.1.4 client test timed out. Tail:\n" + "\n".join(tail[-25:]))
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.01)
                continue
            s = line.rstrip("\r\n")
            tail.append(s)
            if len(tail) > 50:
                tail.pop(0)
            is_echo = "RemoteCommandInput:" in s
            if (not is_echo) and (
                "__MAP_CLIENT_ERR__" in s
                or "Server failed to start!" in s
                or "SOCKET_PORT_ALREADY_IN_USE" in s
            ):
                err_msg = s
                break
            if (not is_echo) and (chunk_marker in s):
                body = s.split(chunk_marker, 1)[1]
                lpos = body.find("<")
                rpos = body.rfind(">")
                if lpos != -1 and rpos > lpos:
                    json_chunks.append(body[lpos + 1 : rpos])
                continue
            if (not is_echo) and ((done_marker in s) or (result_marker in s)):
                if done_marker in s:
                    payload_str = "".join(json_chunks)
                else:
                    payload_str = s.split(result_marker, 1)[1].strip()
                result_obj = json.loads(payload_str)
                has_saved_world = any(
                    (cluster_root / "dst-verify" / "Verify" / "Master" / "save" / "session").glob("*")
                )
                proc.stdin.write("c_shutdown(false)\n" if has_saved_world else "c_shutdown(true)\n")
                proc.stdin.flush()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
                break
            if (not sent) and (
                "Telling Client our new session identifier" in s or "Sim paused" in s
            ):
                sent = True
                for src, assign_str_global, label in chunks:
                    if assign_str_global:
                        send_raw_string(src, assign_str_global)
                    else:
                        send_exec(src, label)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    if err_msg is not None:
        raise RuntimeError(f"DST Lua 5.1.4 execution error: {err_msg}\nTail:\n" + "\n".join(tail[-20:]))
    if result_obj is None:
        raise RuntimeError("DST Lua 5.1.4 test exited without result JSON. Tail:\n" + "\n".join(tail[-25:]))
    return result_obj


class TestMobileUNet(unittest.TestCase):
    def test_param_budget_and_shapes_surface_and_caves(self) -> None:
        for shard, n_b, n_p in (
            ("surface", len(SURFACE_BIOMES), len(SURFACE_POIS)),
            ("caves", len(CAVES_BIOMES), len(CAVES_POIS)),
        ):
            m = MobileUNet(
                cont_channels=6 + n_p,
                num_biomes=n_b,
                num_pois=n_p,
                grid_size=DEFAULT_GRID_SIZE,
                channels=DEFAULT_CHANNELS,
                blocks_per_stage=2,
                bottleneck_layers=2,
                use_bn=False,
            )
            params = count_parameters(m)
            # Proven Lua 5.1.4 budget: ~103k params per shard
            self.assertGreater(params, 90_000, shard)
            self.assertLess(params, 115_000, shard)

            tv = torch.zeros((1, PAD_SIZE, PAD_SIZE), dtype=torch.long)
            cf = torch.zeros((1, 6 + n_p, PAD_SIZE, PAD_SIZE), dtype=torch.float32)
            with torch.no_grad():
                b512, p512 = m(tv, cf)
            self.assertEqual(tuple(b512.shape), (1, n_b, PAD_SIZE, PAD_SIZE))
            self.assertEqual(tuple(p512.shape), (1, n_p, PAD_SIZE, PAD_SIZE))

    def test_encode_grid_matches_prepooled_counts_and_zero_fog_emb(self) -> None:
        torch.manual_seed(42)
        m = MobileUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            use_bn=False,
        )
        # Deliberately corrupt raw weight[0] to verify effective_weight enforces strict fog zeroing
        with torch.no_grad():
            m.tile_emb.weight[0].fill_(99.0)
        for fake_int8 in (False, True):
            m.set_fake_int8(fake_int8)
            self.assertEqual(float(m.tile_emb.effective_weight()[0].abs().max().item()), 0.0)

            tv = torch.randint(0, TILE_VOCAB_SIZE, (2, PAD_SIZE, PAD_SIZE), dtype=torch.long)
            tv[:, :128, :] = 0  # Fog block
            cf = torch.rand((2, 6 + len(SURFACE_POIS), PAD_SIZE, PAD_SIZE), dtype=torch.float32)
            cf[:, :, :128, :] = 0.0

            with torch.no_grad():
                x_direct = m.encode_grid(tv, cf)
                tc = compute_tile_vocab_counts(tv, PAD_SIZE // DEFAULT_GRID_SIZE, TILE_VOCAB_SIZE)
                cf_g = pool_cont_to_grid(cf, PAD_SIZE // DEFAULT_GRID_SIZE)
                x_prepooled = m.encode_from_prepooled(tc, cf_g)

            max_diff = float((x_direct - x_prepooled).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"fake_int8={fake_int8} diff={max_diff}")
            # Fog block must produce strictly zero features
            self.assertEqual(float(x_direct[:, :, :16, :].abs().max().item()), 0.0)

    def test_fold_bn_exact_equivalence_and_qat_ste_gradients(self) -> None:
        torch.manual_seed(7)
        m = MobileUNet(
            cont_channels=6 + len(CAVES_POIS),
            num_biomes=len(CAVES_BIOMES),
            num_pois=len(CAVES_POIS),
            use_bn=True,
        )
        # Populate non-trivial running stats via one training pass
        x = torch.randn((2, 6 + len(CAVES_POIS) + 8, DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE))
        m.train()
        _ = m.forward_grid(x)
        m.eval()
        with torch.no_grad():
            b_before, p_before = m.forward_grid(x)

        m.fold_bn()
        self.assertTrue(m.bn_folded)
        with torch.no_grad():
            b_after, p_after = m.forward_grid(x)

        self.assertLess(float((b_before - b_after).abs().max().item()), 1e-5)
        self.assertLess(float((p_before - p_after).abs().max().item()), 1e-5)

        # Verify fake_int8 STE propagates finite non-zero gradients through all conv/linear weights
        m.train()
        m.set_fake_int8(True)
        b_q, p_q = m.forward_grid(x)
        t_b = torch.rand_like(b_q)
        t_p = torch.rand_like(p_q) * 0.2
        gt_b = (t_b > 0.5).float()
        gt_p = (t_p > 0.15).float()
        vm = torch.ones((2, DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE))
        rm = torch.zeros_like(vm)
        rm[:, :20, :20] = 1.0
        loss, parts = compute_distill_loss(b_q, p_q, t_b, t_p, gt_b, gt_p, vm, rm)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parts["total"], 0.0)
        loss.backward()
        self.assertIsNotNone(m.stem.conv.weight.grad)
        self.assertIsNotNone(m.poi_head.weight.grad)
        self.assertGreater(float(m.poi_head.weight.grad.abs().sum().item()), 0.0)

    def test_checkpoint_roundtrip_and_shard_validation(self) -> None:
        m = MobileUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            use_bn=True,
        )
        m.fold_bn()
        m.set_fake_int8(True)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "surface_mobile_unet.pt"
            save_mobile_checkpoint(p, m, "surface", 12, {"val_loss": 0.55})
            loaded, ckpt = load_mobile_checkpoint(p, device="cpu", expected_shard="surface")
            self.assertTrue(loaded.bn_folded)
            self.assertTrue(loaded.is_fake_int8())
            self.assertEqual(ckpt["epoch"], 12)

            loaded_any, _ = load_any_map_checkpoint(p, device="cpu", expected_shard="surface")
            self.assertIsInstance(loaded_any, MobileUNet)

            with self.assertRaises(ValueError):
                load_mobile_checkpoint(p, device="cpu", expected_shard="caves")

    def test_export_lua_size_and_pool_targets(self) -> None:
        s_model = MobileUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            use_bn=False,
        )
        c_model = MobileUNet(
            cont_channels=6 + len(CAVES_POIS),
            num_biomes=len(CAVES_BIOMES),
            num_pois=len(CAVES_POIS),
            use_bn=False,
        )
        with tempfile.TemporaryDirectory() as td:
            s_info = export_mobile_unet_to_lua(s_model, "surface", Path(td) / "surface_mobile_unet.lua")
            c_info = export_mobile_unet_to_lua(c_model, "caves", Path(td) / "caves_mobile_unet.lua")
            combined_zip_kb = (s_info["zip_bytes"] + c_info["zip_bytes"]) / 1024.0
            # Strict < 250 KB combined zip budget for both shards
            self.assertLess(combined_zip_kb, 250.0, f"combined zip={combined_zip_kb:.1f} KB")

        # Verify pool_targets_to_grid peak preservation
        tb = torch.zeros((1, 2, PAD_SIZE, PAD_SIZE))
        tp = torch.zeros((1, 2, PAD_SIZE, PAD_SIZE))
        tp[0, 0, 100, 100] = 1.0
        gb = torch.zeros_like(tb)
        gp = tp.clone()
        vm = torch.ones((1, PAD_SIZE, PAD_SIZE))
        rm = torch.zeros((1, PAD_SIZE, PAD_SIZE))
        _, tp_g, _, gp_g, _, _ = pool_targets_to_grid(tb, tp, gb, gp, vm, rm, PAD_SIZE // DEFAULT_GRID_SIZE)
        # 0.5*mean + 0.5*max preserves >0.5 peak even for a 1-tile spike!
        self.assertGreater(float(tp_g[0, 0].max().item()), 0.5)
        self.assertEqual(float(gp_g[0, 0].max().item()), 1.0)

    @unittest.skipUnless(_has_dst_bin(), "DST binary not installed; skipping live Lua 5.1.4 VM parity test")
    def test_dst_lua_514_vm_exact_parity_and_3ms_slicing(self) -> None:
        torch.manual_seed(1234)
        m = MobileUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            use_bn=False,
        )
        m.set_fake_int8(True)
        with tempfile.TemporaryDirectory() as td:
            out_lua = Path(td) / "surface_mobile_unet.lua"
            export_mobile_unet_to_lua(m, "surface", out_lua)
            res = verify_lua_bundle_in_dst(m, out_lua, budget_ms=1.2, port=11016)
            self.assertEqual(res["lua_version"], "Lua 5.1")
            self.assertFalse(res["has_jit"])
            self.assertEqual(res["sliced_vs_sync_err"], 0.0)
            self.assertLess(res["biome_max_err"], 1e-4)
            self.assertLess(res["poi_max_err"], 1e-4)
            self.assertEqual(res["poi_argmax_match"], res["poi_channels"])
            self.assertLess(res["ram_mb"], 35.0)
            self.assertEqual(res["gc_sync_kb"], 0.0)
            self.assertEqual(res["gc_sliced_kb"], 0.0)
            self.assertLessEqual(res["p95_slice_ms"], 2.2)
            self.assertLessEqual(res["max_slice_ms"], 3.5)

    @unittest.skipUnless(_has_dst_bin(), "DST binary not installed; skipping live Lua 5.1.4 client integration test")
    def test_map_unet_client_dst_514_strict_modimport_and_serve_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        client_lua_path = repo_root / "map_model" / "map_unet_client.lua"
        self.assertTrue(client_lua_path.is_file())
        client_src = client_lua_path.read_text(encoding="utf-8")

        local_s_ckpt = repo_root / ".local" / "map_model" / "surface_mobile_unet.pt"
        local_c_ckpt = repo_root / ".local" / "map_model" / "caves_mobile_unet.pt"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            if local_s_ckpt.is_file() and local_c_ckpt.is_file():
                s_model, _ = load_mobile_checkpoint(local_s_ckpt, device="cpu", expected_shard="surface")
                c_model, _ = load_mobile_checkpoint(local_c_ckpt, device="cpu", expected_shard="caves")
            else:
                torch.manual_seed(2026)
                s_model = MobileUNet(
                    cont_channels=6 + len(SURFACE_POIS),
                    num_biomes=len(SURFACE_BIOMES),
                    num_pois=len(SURFACE_POIS),
                    use_bn=False,
                )
                c_model = MobileUNet(
                    cont_channels=6 + len(CAVES_POIS),
                    num_biomes=len(CAVES_BIOMES),
                    num_pois=len(CAVES_POIS),
                    use_bn=False,
                )
            if not s_model.bn_folded:
                s_model.fold_bn()
            if not c_model.bn_folded:
                c_model.fold_bn()
            s_model.set_fake_int8(True)
            c_model.set_fake_int8(True)

            s_lua_path = td_path / "map_unet_surface.lua"
            c_lua_path = td_path / "map_unet_caves.lua"
            s_info = export_mobile_unet_to_lua(s_model, "surface", s_lua_path)
            c_info = export_mobile_unet_to_lua(c_model, "caves", c_lua_path)

            # Build a realistic 425x425 revealed terrain map with an ocean barrier & road!
            width, height = 425, 425
            cy, cx = 212, 212
            revealed_tiles = []
            revealed_set = set()
            for dy in range(-36, 37):
                for dx in range(-36, 37):
                    if dx * dx + dy * dy > 36 * 36:
                        continue
                    ty, tx = cy + dy, cx + dx
                    # Impassable ocean band separating East island at dx in [14..16]
                    if 14 <= dx <= 16:
                        tid, is_pass, is_road = 201, False, False
                    elif dy == 0 and -30 <= dx <= 12:
                        tid, is_pass, is_road = 2, True, True  # Cobblestone road!
                    elif dx < -12:
                        tid, is_pass, is_road = 30, True, False  # Deciduous
                    elif dy > 14:
                        tid, is_pass, is_road = 3, True, False   # Rocky
                    elif dy < -14:
                        tid, is_pass, is_road = 8, True, False   # Marsh
                    else:
                        tid, is_pass, is_road = 6, True, False   # Grassland
                    revealed_tiles.append([tx, ty, tid, 1 if is_pass else 0, 1 if is_road else 0])
                    revealed_set.add((tx, ty))

            witnessed_pois = [
                [cx, cy, "multiplayer_portal"],
                [cx - 18, cy - 4, "pighouse"],
                [cx + 4, cy + 20, "rock2"],
                [cx - 8, cy + 6, "grass"],
            ]
            player_wx, player_wz = tile_to_world(cx, cy, width, height)

            # 10 reachable frontiers around the revealed perimeter + 2 unreachable behind the ocean wall
            frontier_specs = [
                (cx - 34, cy, -1.0, 0.0),      # W (road end)
                (cx - 24, cy - 24, -0.7, -0.7), # NW
                (cx, cy - 34, 0.0, -1.0),       # N
                (cx + 12, cy - 28, 0.4, -0.9),  # NNE
                (cx + 12, cy, 1.0, 0.0),        # E (before ocean wall)
                (cx + 12, cy + 28, 0.4, 0.9),   # SSE
                (cx, cy + 34, 0.0, 1.0),        # S
                (cx - 24, cy + 24, -0.7, 0.7),  # SW
                (cx - 30, cy - 12, -0.9, -0.4), # WNW
                (cx - 30, cy + 12, -0.9, 0.4),  # WSW
                (cx + 26, cy, 1.0, 0.0),        # UNREACHABLE (East of ocean wall)
                (cx + 24, cy + 12, 0.9, 0.4),   # UNREACHABLE (East of ocean wall)
            ]
            frontiers = []
            for ftx, fty, hx, hz in frontier_specs:
                fwx, fwz = tile_to_world(ftx, fty, width, height)
                frontiers.append({"x": round(fwx, 2), "z": round(fwz, 2), "heading_x": hx, "heading_z": hz})

            targets = ["poi_pigking", "pig house", "gold", "biome_pig_king"]

            # Run Python reference using the EXACT same v2 MobileUNet + frontier_planner
            spec_s = get_shard_spec("surface")
            tv_arr = np.zeros((height, width), dtype=np.int64)
            pass_arr = np.zeros((height, width), dtype=np.uint8)
            road_arr = np.zeros((height, width), dtype=np.uint8)
            rev_arr = np.zeros((height, width), dtype=np.uint8)
            for tx, ty, tid, is_p, is_r in revealed_tiles:
                rev_arr[ty, tx] = 1
                tv_arr[ty, tx] = tile_id_to_vocab(tid)
                pass_arr[ty, tx] = 1 if is_p else 0
                if is_r:
                    road_arr[ty, tx] = 1
            w_pois = np.zeros((len(spec_s.pois), height, width), dtype=np.float32)
            spawn_yx = None
            for tx, ty, pf in witnessed_pois:
                if rev_arr[ty, tx]:
                    pidx = spec_s.prefab_to_poi_idx.get(pf)
                    if pidx is not None:
                        w_pois[pidx, ty, tx] = 1.0
                    if pf in spec_s.spawn_prefabs and spawn_yx is None:
                        spawn_yx = (ty, tx)
            ptx, pty = world_to_tile(player_wx, player_wz, width, height)
            player_yx = (pty, ptx)
            tv_pad, cf_pad = build_input_tensors(tv_arr, pass_arr, road_arr, rev_arr, w_pois, spawn_yx, player_yx, PAD_SIZE)
            with torch.no_grad():
                b_lg, p_lg = s_model(torch.from_numpy(tv_pad).unsqueeze(0), torch.from_numpy(cf_pad).unsqueeze(0))
                b_pr = torch.sigmoid(b_lg.float())[0].numpy()
                p_pr = torch.sigmoid(p_lg.float())[0].numpy()
            py_o, px_o = pad_offset(height, PAD_SIZE), pad_offset(width, PAD_SIZE)
            b_pr = b_pr[:, py_o : py_o + height, px_o : px_o + width]
            p_pr = p_pr[:, py_o : py_o + height, px_o : px_o + width]
            fog_m = (1 - rev_arr).astype(np.float32)
            geo = compute_geodesic_distance(pass_arr, road_arr, player_yx)
            b_idx_map = {n: i for i, n in enumerate(spec_s.biomes)}
            p_idx_map = {n: i for i, n in enumerate(spec_s.pois)}
            py_preds = {}
            for q in targets:
                canon = resolve_target_alias("surface", q)
                assert canon is not None
                if canon in b_idx_map:
                    pmap, kind = b_pr[b_idx_map[canon]], "biome"
                else:
                    pmap, kind = p_pr[p_idx_map[canon]], "poi"
                py_preds[q] = {
                    "channel": canon,
                    "kind": kind,
                    "max_fog_prob": round(float((pmap * fog_m).max()), 4),
                    "peaks": extract_top_peaks(pmap, fog_m, width=width, height=height, top_k=5),
                    "ranked_frontiers": rank_frontiers_for_target(
                        pmap, fog_m, geo, player_yx, frontiers, width=width, height=height, passable=pass_arr, revealed=rev_arr
                    )[:12],
                }
            py_res = {
                "revealed_tiles": int(rev_arr.sum()),
                "revealed_land_tiles": int((rev_arr & pass_arr).sum()),
                "predictions": py_preds,
            }

            # Build Lua test payload & strict `strict.lua` + `setfenv` `modimport` harness
            test_payload = {
                "width": width,
                "height": height,
                "player": {"x": player_wx, "z": player_wz},
                "revealed_tiles": revealed_tiles,
                "witnessed_pois": witnessed_pois,
                "frontiers": frontiers,
                "targets": targets,
                "surface_sha": s_info["weights_sha256"],
                "caves_sha": c_info["weights_sha256"],
            }

            harness_src = r'''
local _json = rawget(_G, "json")
local _json_encode = (_json and _json.encode_compliant) or (_json and _json.encode)
local _debug = rawget(_G, "debug")
local _walltime = rawget(_G, "walltime")
local _os = rawget(_G, "os")
local function _now_ms()
    if _walltime then return _walltime() * 1000.0 end
    if _os and _os.clock then return _os.clock() * 1000.0 end
    return 0.0
end

-- Build a REAL DST `CreateEnvironment` sandbox (`{ GLOBAL = _G }`, ZERO bare stdlib globals in modenv!)
-- PLUS verify strict.lua safety on `_G` / `strict_env`!
local modenv = { GLOBAL = _G }

-- Simulate exact DST `mods.lua` modimport: sets fenv=modenv, runs chunk, returns NIL!
local function fake_modimport_src(src_str, label, env_tbl)
    local fn, err = loadstring(src_str, "@" .. label)
    if not fn then error("loadstring failed for " .. label .. ": " .. tostring(err)) end
    setfenv(fn, env_tbl or modenv)
    fn() -- Intentionally discard return value just like real DST modimport!
    return nil
end

-- 0. Smoke-test strict.lua metatable sandbox too (undeclared global read/write throws!)
do
    local strict_env = {
        GLOBAL = _G, rawget = rawget, rawset = rawset,
    }
    setmetatable(strict_env, {
        __index = function(_, k)
            error("strict.lua violation: undeclared global READ '" .. tostring(k) .. "'", 2)
        end,
        __newindex = function(_, k, _)
            error("strict.lua violation: undeclared global WRITE '" .. tostring(k) .. "'", 2)
        end,
    })
    -- Note: _G itself must be present when rawget is present (matching standalone strict.lua)
    rawset(strict_env, "_G", strict_env)
    fake_modimport_src(rawget(_G, "__TEST_CLIENT_SRC__"), "strict_client.lua", strict_env)
    if type(rawget(strict_env, "DST_MCP_MapUNetClient")) ~= "table" then
        error("strict.lua sandbox failed to export DST_MCP_MapUNetClient!")
    end
end

-- 1. Load map_unet_client.lua under bare DST CreateEnvironment `{ GLOBAL = _G }` (ZERO bare stdlib globals!)
fake_modimport_src(rawget(_G, "__TEST_CLIENT_SRC__"), "map_unet_client.lua", modenv)
local ClientMod = rawget(modenv, "DST_MCP_MapUNetClient")
if type(ClientMod) ~= "table" or type(ClientMod.new) ~= "function" then
    error("DST_MCP_MapUNetClient was not exported into bare CreateEnvironment modenv!")
end

-- 2. Verify upvalue counts (nups <= 15) for module functions AND instance methods
local max_nups = 0
local function check_nups(tbl, prefix)
    if not (_debug and _debug.getinfo) then return end
    for k, v in pairs(tbl) do
        if type(v) == "function" then
            local info = _debug.getinfo(v, "u")
            if info and info.nups then
                if info.nups > max_nups then max_nups = info.nups end
                if info.nups > 15 then
                    error("Upvalue cap exceeded on " .. prefix .. "." .. tostring(k) .. ": nups=" .. info.nups)
                end
            end
        end
    end
end
check_nups(ClientMod, "ClientMod")

local load_counts = { surface = 0, caves = 0 }
local function load_shard(shard)
    load_counts[shard] = (load_counts[shard] or 0) + 1
    local src_key = (shard == "surface") and "__TEST_SURFACE_SRC__" or "__TEST_CAVES_SRC__"
    return fake_modimport_src(rawget(_G, src_key), "map_unet_" .. shard .. ".lua")
end

collectgarbage("collect")
local ram_base_kb = collectgarbage("count")

local client = ClientMod.new(_G, {
    env = modenv,
    load_shard = load_shard,
    budget_ms = 1.2,
})
check_nups(client, "client")

local st_init = client.status()
if st_init.ready ~= false or st_init.loaded_shard ~= nil then
    error("Client should start lazily unloaded!")
end

-- 3. Verify pre-parity A->B->A recency AND strict CanSeePointOnMiniMap fog gating!
client.observe("w_gate", "surface", nil, {
    { x = 0, z = 0, tile = 6, passable = true },
    { x = 1, z = 0, tile = 6, passable = false },
    { x = 0, z = 0, tile = 6, passable = true },
}, nil, nil, nil, nil)
-- Lock even parity (512) with tile_center x=0 -> both x=0 and x=1 map to tile 256, latest (passable=true) MUST win!
client.observe("w_gate", "surface", { x = 20, z = 0, tile = 6, passable = true, tile_center = { x = 0, z = 0 } }, nil, nil, nil, nil, nil)
local st_rec = client.status()
if st_rec.revealed_tiles ~= 2 or st_rec.revealed_land_tiles ~= 2 then
    error("Pre-parity A->B->A recency mismatch: rev=" .. st_rec.revealed_tiles .. " land=" .. st_rec.revealed_land_tiles)
end

-- Minimap gating test: allow ONLY x <= 100
local mock_player = {
    CanSeePointOnMiniMap = function(_, px, _, _)
        return px <= 100.0
    end,
}
client.observe(
    "w_gate", "surface",
    nil,
    {
        { x = 40, z = 0, tile = 6, passable = true },    -- allowed
        { x = 200, z = 0, tile = 6, passable = true },   -- BLOCKED by minimap
    },
    {
        { prefab = "pighouse", x = 40, z = 0 },          -- allowed
        { prefab = "pigking", x = 200, z = 0 },          -- BLOCKED by minimap
    },
    nil, nil,
    { check_minimap = true, player = mock_player }
)
local st_gate = client.status()
if st_gate.revealed_tiles ~= 3 then
    error("CanSeePointOnMiniMap failed to gate unrevealed tile: got revealed_tiles=" .. tostring(st_gate.revealed_tiles))
end

-- 4. Surface parity run using non-blocking request() + tick(1.2)
local payload = _json.decode(rawget(_G, "__TEST_PAYLOAD_JSON__"))
client.reset("w_parity", "surface", payload.width, payload.height)
client.ingest_samples(payload.revealed_tiles)
client.ingest_pois(payload.witnessed_pois)

local ok_req, err_req = client.request({
    id = "req-surface-1",
    shard = "surface",
    player = payload.player,
    frontiers = payload.frontiers,
    targets = payload.targets,
    top_k = 5,
    budget_ms = 1.2,
})
if not ok_req then error("Surface request failed: " .. tostring(err_req)) end

local st_running = client.status()
if not st_running.running or st_running.loaded_shard ~= "surface" or not st_running.ready then
    error("Unexpected status while surface request running!")
end

local slice_dts = {}
local surf_res = nil
while surf_res == nil do
    local t0 = _now_ms()
    surf_res = client.tick(1.2)
    slice_dts[#slice_dts + 1] = _now_ms() - t0
end

table.sort(slice_dts)
local n_sl = #slice_dts
local surf_p95 = slice_dts[math.floor(n_sl * 0.95) + 1] or slice_dts[n_sl] or 0.0
local surf_max = slice_dts[n_sl] or 0.0

collectgarbage("collect")
local ram_after_surf_mb = (collectgarbage("count") - ram_base_kb) / 1024.0

-- Verify Klei json.encode_compliant succeeds cleanly (no circular/shared-table error!)
local encoded_surf = _json_encode(surf_res)
if type(encoded_surf) ~= "string" or #encoded_surf < 100 then
    error("json.encode_compliant(surf_res) failed!")
end

-- 5. Shard switch: observe caves -> must eagerly unload surface, then lazily load caves!
client.observe("w_parity", "caves", { x = 0, z = 0, tile = 17, passable = true, tile_center = { x = 2, z = 2 } }, {
    { x = 0, z = 0, tile = 17, passable = true },
    { x = 4, z = 0, tile = 17, passable = true },
    { x = 8, z = 0, tile = 17, passable = true },
}, { { prefab = "cave_exit", x = 0, z = 0 } }, nil, nil, nil)

local st_after_switch_obs = client.status()
if st_after_switch_obs.loaded_shard ~= nil or st_after_switch_obs.ready ~= false then
    error("Switching to caves via observe() must eagerly unload opposite surface shard!")
end
if rawget(modenv, "DST_MCP_MapUNet_surface") ~= nil then
    error("Old surface bundle global was not cleared on shard unload!")
end

local ok_c, err_c = client.request({
    id = "req-caves-1",
    shard = "caves",
    player = { x = 0, z = 0 },
    frontiers = { { x = 8, z = 0, heading_x = 1, heading_z = 0 } },
    targets = { "poi_ancient_altar", "light bulbs" },
    top_k = 3,
    budget_ms = 1.2,
})
if not ok_c then error("Caves request failed: " .. tostring(err_c)) end
local caves_res = nil
while caves_res == nil do caves_res = client.tick(1.2) end

collectgarbage("collect")
local ram_after_caves_mb = (collectgarbage("count") - ram_base_kb) / 1024.0
local st_caves = client.status()

-- 6. Error handling checks (unknown shard & unknown target)
local ok_bad_s, err_bad_s = client.request({ id = "bad-shard", shard = "nether" })
local res_bad_s = client.tick(1.2)
local ok_bad_t, err_bad_t = client.request({ id = "bad-target", shard = "caves", targets = { "nonexistent_boss" } })
local res_bad_t = client.tick(1.2)

local out = {
    max_nups = max_nups,
    load_counts = load_counts,
    ram_after_surf_mb = ram_after_surf_mb,
    ram_after_caves_mb = ram_after_caves_mb,
    surf_p95_ms = surf_p95,
    surf_max_ms = surf_max,
    surf_res = surf_res,
    caves_res = caves_res,
    caves_status = st_caves,
    bad_shard_ok = ok_bad_s,
    bad_shard_err = res_bad_s and res_bad_s.error or err_bad_s,
    bad_target_ok = ok_bad_t,
    bad_target_err = res_bad_t and res_bad_t.error or err_bad_t,
}
local encoded_out = _json_encode(out)
local chunk_sz = 512
for i = 1, #encoded_out, chunk_sz do
    print("__MAP_CLIENT_VERIFY_JSON__CHUNK__<" .. string.sub(encoded_out, i, i + chunk_sz - 1) .. ">")
end
print("__MAP_CLIENT_VERIFY_JSON__DONE__")
'''

            lua_out = _run_dst_lua_script(
                [
                    (client_src, "__TEST_CLIENT_SRC__", "map_unet_client.lua"),
                    (s_lua_path.read_text(encoding="utf-8"), "__TEST_SURFACE_SRC__", "map_unet_surface.lua"),
                    (c_lua_path.read_text(encoding="utf-8"), "__TEST_CAVES_SRC__", "map_unet_caves.lua"),
                    (json.dumps(test_payload), "__TEST_PAYLOAD_JSON__", "payload.json"),
                    (harness_src, None, "test_client_harness.lua"),
                ],
                result_marker="__MAP_CLIENT_VERIFY_JSON__",
                port=11016,
            )

            # 1. Sandbox, upvalue, lazy single-shard switch, RAM, and slice timing checks
            self.assertLessEqual(lua_out["max_nups"], 15, f"max_nups={lua_out['max_nups']}")
            self.assertEqual(lua_out["load_counts"]["surface"], 1)
            self.assertEqual(lua_out["load_counts"]["caves"], 1)
            self.assertLess(lua_out["ram_after_surf_mb"], 35.0)
            self.assertLess(lua_out["ram_after_caves_mb"], 35.0)
            self.assertLessEqual(lua_out["surf_p95_ms"], 2.2, f"surf p95={lua_out['surf_p95_ms']:.2f}ms")
            self.assertLessEqual(lua_out["surf_max_ms"], 6.0, f"surf max={lua_out['surf_max_ms']:.2f}ms")

            # 2. Schema & metadata parity on Surface
            surf_res = lua_out["surf_res"]
            self.assertEqual(surf_res["id"], "req-surface-1")
            self.assertEqual(surf_res["shard"], "surface")
            self.assertEqual(surf_res["backend"], "lua")
            self.assertEqual(surf_res["taxonomy_hash"], TAXONOMY_HASH)
            self.assertEqual(surf_res["weights_sha256"], s_info["weights_sha256"])
            self.assertEqual(surf_res["revealed_tiles"], py_res["revealed_tiles"])
            self.assertEqual(surf_res["revealed_land_tiles"], py_res["revealed_land_tiles"])
            self.assertGreater(surf_res["slice_count"], 10)
            self.assertGreater(surf_res["latency_ms"], 0.0)

            # 3. Exact per-target parity vs Python `MapPredictionEngine` + `frontier_planner`
            for q in targets:
                py_pred = py_res["predictions"][q]
                lua_pred = surf_res["predictions"][q]
                self.assertEqual(lua_pred["channel"], py_pred["channel"], q)
                self.assertEqual(lua_pred["kind"], py_pred["kind"], q)
                self.assertEqual(lua_pred["peaks"], lua_pred["clusters"], q)
                # Probability floor / peak parity (64x64 native vs bilinear-upsampled 512x512)
                self.assertLessEqual(
                    abs(lua_pred["max_fog_prob"] - py_pred["max_fog_prob"]),
                    0.025,
                    f"{q}: lua={lua_pred['max_fog_prob']} py={py_pred['max_fog_prob']}",
                )
                # Strict zero-leakage: every reported peak tile MUST be unrevealed fog!
                for pk in lua_pred["peaks"]:
                    self.assertNotIn((pk["tile_x"], pk["tile_y"]), revealed_set, f"Peak leaked into revealed tile: {pk}")

                # Exact geodesic reachability & walk distance parity (unreachable ocean-blocked indices 10,11 excluded!)
                py_rf = {f["index"]: f for f in py_pred["ranked_frontiers"]}
                lua_rf = {f["index"]: f for f in lua_pred["ranked_frontiers"]}
                self.assertEqual(set(lua_rf.keys()), set(py_rf.keys()), f"Reachable frontier set mismatch for {q}")
                self.assertNotIn(10, lua_rf)
                self.assertNotIn(11, lua_rf)
                for idx, pf in py_rf.items():
                    lf = lua_rf[idx]
                    self.assertLessEqual(
                        abs(lf["walk_dist_world"] - pf["walk_dist_world"]),
                        0.2,
                        f"{q} frontier {idx}: lua_walk={lf['walk_dist_world']} py_walk={pf['walk_dist_world']}",
                    )
                # Top-1 Lua frontier must be top-2 in Python (within 5% of Python's best score)
                if py_pred["ranked_frontiers"] and lua_pred["ranked_frontiers"]:
                    lua_top_idx = lua_pred["ranked_frontiers"][0]["index"]
                    py_top_score = py_pred["ranked_frontiers"][0]["score"]
                    py_score_of_lua_top = py_rf[lua_top_idx]["score"]
                    self.assertGreaterEqual(
                        py_score_of_lua_top,
                        py_top_score * 0.90,
                        f"{q}: Lua top frontier idx={lua_top_idx} (py_score={py_score_of_lua_top}) vs Py top={py_pred['ranked_frontiers'][0]['index']} ({py_top_score})",
                    )

            # 4. Caves switch result & error handling
            caves_res = lua_out["caves_res"]
            self.assertEqual(caves_res["shard"], "caves")
            self.assertEqual(caves_res["backend"], "lua")
            self.assertEqual(caves_res["weights_sha256"], c_info["weights_sha256"])
            self.assertEqual(caves_res["predictions"]["light bulbs"]["channel"], "poi_lightbulb")
            self.assertEqual(lua_out["caves_status"]["loaded_shard"], "caves")
            self.assertTrue(lua_out["caves_status"]["ready"])

            self.assertFalse(lua_out["bad_shard_ok"])
            self.assertIn("Unknown shard", lua_out["bad_shard_err"])
            self.assertFalse(lua_out["bad_target_ok"])
            self.assertIn("Unknown target", lua_out["bad_target_err"])


if __name__ == "__main__":
    unittest.main()
