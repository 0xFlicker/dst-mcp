"""Unit tests for map_model taxonomy, parser, fog-of-war, UNet, server, and frontier planner."""

from __future__ import annotations

import _thread
import contextlib
import ctypes
import io
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from map_model._lifecycle import (
    _JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    _reset_shutdown_state,
    arm_parent_exit_watchdog,
    ensure_win32_process_job,
    is_shutting_down,
    register_child_process,
    request_shutdown,
    spawn_child_process,
    stop_child_process,
)
from map_model.eval_travel import _build_arg_parser, _supports_bf16
from map_model.generate_maps import _host_port_lock, generate_shard, resolve_dst_server_bin

from map_model.fog_sim import build_input_tensors, simulate_fog_of_war
from map_model.frontier_planner import (
    branch_id_for_world,
    compute_geodesic_distance,
    extract_top_peaks,
    rank_frontiers_for_target,
    reconstruct_path,
    render_prediction_preview,
    select_alternative_frontiers,
)
from map_model.parse_save import ParsedMap, _parse_entities, save_parsed_map
from map_model.serve import MAX_FRONTIERS, MAX_TARGETS, MAX_VISITED_BRANCHES, MapPredictionEngine, make_handler
from map_model.taxonomy import (
    CAVES_BIOMES,
    CAVES_POIS,
    PAD_SIZE,
    SURFACE_BIOMES,
    SURFACE_POIS,
    TAXONOMY_HASH,
    get_shard_spec,
    resolve_target_alias,
    tile_to_world,
    world_to_tile,
)
from map_model.train import (
    _configure_cuda_device,
    compute_loss,
    load_checkpoint,
    main as train_main,
    make_lr_lambda,
    save_checkpoint,
    select_device,
    supports_bf16 as train_supports_bf16,
)
from map_model.unet import MapUNet
from map_model.v3.taxonomy import (
    CAVES_BIOMES_V3,
    CAVES_POIS_V3,
    SURFACE_BIOMES_V3,
    SURFACE_POIS_V3,
    TAXONOMY_HASH_V3,
)
from map_model.v3.train import save_checkpoint_v3


class TestMapModel(unittest.TestCase):
    def test_oracle_overlay(self):
        from map_model.serve import oracle_overlay
        prob = np.zeros((128, 128), dtype=np.float32)
        fog = np.ones_like(prob, dtype=bool)
        prob[10, 10], prob[12, 12], prob[110, 110] = 1, 0.8, 0.2
        peaks, heat = oracle_overlay(prob, fog, 128, 128, True)
        self.assertEqual(len(peaks), 2)
        self.assertEqual(len(heat), 2)
        fog[:20, :20] = False
        peaks, heat = oracle_overlay(prob, fog, 128, 128, True)
        self.assertEqual([p["tile_x"] for p in peaks], [110])
        self.assertEqual(len(heat), 1)
        self.assertLessEqual(len(oracle_overlay(np.ones((256, 256)), np.ones((256, 256)), 256, 256, True)[1]), 160)


    def test_taxonomy_aliases(self) -> None:
        self.assertEqual(resolve_target_alias("surface", "pig king biome"), "biome_pig_king")
        self.assertEqual(resolve_target_alias("surface", "pig houses"), "poi_pighouse")
        self.assertEqual(resolve_target_alias("surface", "gold rocks"), "poi_gold_rock")
        self.assertEqual(resolve_target_alias("surface", "grass"), "poi_grass")
        self.assertEqual(resolve_target_alias("surface", "moonbase"), "poi_moonbase")
        self.assertEqual(resolve_target_alias("surface", "glommer"), "poi_glommer")
        self.assertEqual(resolve_target_alias("caves", "light bubls"), "poi_lightbulb")
        self.assertEqual(resolve_target_alias("caves", "mud biome"), "biome_mud")
        self.assertEqual(resolve_target_alias("caves", "glowberries"), "poi_glowberry")
        self.assertEqual(resolve_target_alias("caves", "the ruins"), "biome_ruins_all")
        self.assertEqual(resolve_target_alias("caves", "ancient psuedo sciene station"), "poi_ancient_altar")
        self.assertEqual(resolve_target_alias("caves", "the ancient guardian"), "poi_ancient_guardian")
        self.assertEqual(len(SURFACE_BIOMES), 17)
        self.assertEqual(len(SURFACE_POIS), 26)
        self.assertEqual(len(CAVES_BIOMES), 18)
        self.assertEqual(len(CAVES_POIS), 20)
        self.assertEqual(PAD_SIZE, 512)

    def test_world_tile_roundtrip_odd_and_even(self) -> None:
        for dim in (425, 453, 454, 477, 511, 512):
            for tx in (0, 1, dim // 2, dim - 2, dim - 1):
                wx, wz = tile_to_world(tx, tx, dim, dim)
                rx, ry = world_to_tile(wx, wz, dim, dim)
                self.assertEqual((rx, ry), (tx, tx), f"dim={dim} tx={tx}")
                # Boundary jitter within +/-1.99 world units stays in the same tile
                self.assertEqual(world_to_tile(wx + 1.9, wz - 1.9, dim, dim), (tx, tx))

    def test_nested_entity_parsing_wormholes_and_tentacle_pillars(self) -> None:
        lua_surface = '''
        tablefunctions["ents_wormhole_fn"] = function()
        return {
          {x=120.5,data={teleporter={target=42,nested={x=999,z=999}}},z=-64.0},
          {z=40.0,data={id=1},label="fake x=80,z=80",x=-80.0}
        }
        end
        '''
        pois, _ = _parse_entities(lua_surface, 425, 425, get_shard_spec("surface"))
        self.assertEqual(len(pois), 2, "must extract wormholes despite nested data={...} and quoted coords")
        expected_1 = world_to_tile(120.5, -64.0, 425, 425)
        expected_2 = world_to_tile(-80.0, 40.0, 425, 425)
        self.assertEqual((int(pois[0, 2]), int(pois[0, 1])), expected_1)
        self.assertEqual((int(pois[1, 2]), int(pois[1, 1])), expected_2)

        lua_caves = '''
        tablefunctions["ents_tentacle_pillar_fn"] = function()
        return {
          {x=-200.0,data={teleporter={target=7}},z=140.0}
        }
        end
        '''
        c_pois, _ = _parse_entities(lua_caves, 454, 454, get_shard_spec("caves"))
        self.assertEqual(len(c_pois), 1)

    def test_fog_of_war_zero_leakage_including_spawn(self) -> None:
        h, w = 64, 64
        tile_vocab = np.full((h, w), 7, dtype=np.int64)
        passable = np.ones((h, w), dtype=np.uint8)
        roads = np.ones((h, w), dtype=np.uint8)
        witnessed = np.ones((4, h, w), dtype=np.float32)
        revealed = np.zeros((h, w), dtype=np.uint8)
        revealed[20:30, 20:30] = 1

        # Pass an UNREVEALED spawn coordinate (55, 55) — must produce identical tensors to None
        tv_a, cf_a = build_input_tensors(
            tile_vocab, passable, roads, revealed, witnessed, (55, 55), (25, 25), pad_size=64
        )
        tv_b, cf_b = build_input_tensors(
            tile_vocab, passable, roads, revealed, witnessed, None, (25, 25), pad_size=64
        )
        np.testing.assert_array_equal(tv_a, tv_b)
        np.testing.assert_array_equal(cf_a, cf_b)

        fog = revealed == 0
        self.assertEqual(int(tv_a[fog].sum()), 0)
        self.assertEqual(float(cf_a[0][fog].sum()), 0.0)
        self.assertEqual(float(cf_a[1][fog].sum()), 0.0)
        self.assertEqual(float(cf_a[2][fog].sum()), 0.0)
        self.assertEqual(float(cf_a[3][fog].sum()), 0.0)
        self.assertEqual(float(cf_a[4].sum()), 0.0)  # unrevealed spawn must be strictly 0
        self.assertEqual(float(cf_a[6:][:, fog].sum()), 0.0)

    def test_simulate_fog_of_war_bounds(self) -> None:
        passable = np.zeros((100, 100), dtype=np.uint8)
        passable[10:90, 10:90] = 1
        roads = np.zeros((100, 100), dtype=np.uint8)
        roads[50, 10:90] = 1
        spawns = np.array([[50, 50]], dtype=np.int16)
        rev, spawn_yx, player_yx = simulate_fog_of_war(
            passable, roads, spawns, np.random.default_rng(42), target_fraction=0.15
        )
        self.assertEqual(spawn_yx, (50, 50))
        self.assertGreater(int(rev.sum()), 100)
        self.assertEqual(int(rev[player_yx[0], player_yx[1]]), 1)

    def test_unet_1to1_forward_shape_and_checkpoint_shard_validation(self) -> None:
        model = MapUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            channels=(16, 32, 64, 96, 128),
            bottleneck_layers=1,
        )
        tv = torch.zeros((1, PAD_SIZE, PAD_SIZE), dtype=torch.long)
        cf = torch.zeros((1, 6 + len(SURFACE_POIS), PAD_SIZE, PAD_SIZE), dtype=torch.float32)
        with torch.no_grad():
            b_logits, p_logits = model(tv, cf)
        self.assertEqual(tuple(b_logits.shape), (1, len(SURFACE_BIOMES), PAD_SIZE, PAD_SIZE))
        self.assertEqual(tuple(p_logits.shape), (1, len(SURFACE_POIS), PAD_SIZE, PAD_SIZE))

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "surface_unet.pt"
            save_checkpoint(ckpt, model, "surface", 1, {"val_loss": 1.0})
            loaded, _ = load_checkpoint(ckpt, device="cpu", expected_shard="surface")
            self.assertIsInstance(loaded, MapUNet)
            with self.assertRaises(ValueError):
                load_checkpoint(ckpt, device="cpu", expected_shard="caves")
            # Incompatible tile_vocab_size must be rejected
            bad_model = MapUNet(
                cont_channels=6 + len(SURFACE_POIS),
                num_biomes=len(SURFACE_BIOMES),
                num_pois=len(SURFACE_POIS),
                tile_vocab_size=8,
                channels=(8, 16, 32, 48, 64),
                bottleneck_layers=1,
            )
            bad_ckpt = Path(td) / "bad_vocab.pt"
            save_checkpoint(bad_ckpt, bad_model, "surface", 1, {"val_loss": 1.0})
            with self.assertRaisesRegex(ValueError, "model_config dimensions mismatch"):
                load_checkpoint(bad_ckpt, device="cpu", expected_shard="surface")

        # Verify warmup + cosine LR schedule helper (train.py)
        fn = make_lr_lambda(total_epochs=40, warmup_epochs=2, min_ratio=0.05)
        self.assertAlmostEqual(fn(0), 0.10, places=6)
        self.assertAlmostEqual(fn(1), 0.55, places=6)
        self.assertAlmostEqual(fn(2), 1.00, places=6)
        self.assertAlmostEqual(fn(39), 0.05, places=6)
        fn_nowarm = make_lr_lambda(total_epochs=10, warmup_epochs=0, min_ratio=0.05)
        self.assertAlmostEqual(fn_nowarm(0), 1.00, places=6)
        self.assertAlmostEqual(fn_nowarm(9), 0.05, places=6)

        # CUDA device configuration must NOT call torch.cuda.set_device on indexless auto/'cuda' (F-001)
        with mock.patch("torch.backends.mps.is_available", return_value=False), mock.patch(
            "torch.cuda.is_available", return_value=True
        ):
            auto_cuda = select_device("auto")
            explicit_cuda = select_device("cuda")
            indexed_cuda = select_device("cuda:1")
        self.assertEqual(auto_cuda, torch.device("cuda"))
        self.assertIsNone(auto_cuda.index)
        self.assertEqual(explicit_cuda, torch.device("cuda"))
        self.assertIsNone(explicit_cuda.index)
        self.assertEqual(indexed_cuda, torch.device("cuda:1"))
        self.assertEqual(indexed_cuda.index, 1)

        # Real PyTorch call (no mock on set_device) proves indexless auto/'cuda' never raises ValueError
        _configure_cuda_device(torch.device("cpu"))
        _configure_cuda_device(auto_cuda)
        _configure_cuda_device(explicit_cuda)

        set_dev_calls: list[torch.device] = []
        with mock.patch("torch.cuda.set_device", side_effect=lambda d: set_dev_calls.append(d)):
            _configure_cuda_device(torch.device("cpu"))
            _configure_cuda_device(auto_cuda)
            _configure_cuda_device(explicit_cuda)
            _configure_cuda_device(indexed_cuda)
        self.assertEqual(set_dev_calls, [torch.device("cuda:1")])

        # Verify supports_bf16 handles auto-selected CUDA, 'cuda', and 'cuda:1' cleanly
        seen_cuda_devs: list[torch.device] = []

        @contextlib.contextmanager
        def _fake_train_cuda_ctx(dev):
            seen_cuda_devs.append(dev)
            yield

        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.device", side_effect=_fake_train_cuda_ctx
        ), mock.patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertTrue(train_supports_bf16(auto_cuda))
            self.assertTrue(train_supports_bf16(explicit_cuda))
            self.assertTrue(train_supports_bf16(indexed_cuda))
        self.assertEqual(seen_cuda_devs, [auto_cuda, explicit_cuda, indexed_cuda])

        # CLI argument validation rejects non-positive grad-accum / lr / epochs
        for bad_args in (
            ["--shard", "caves", "--grad-accum", "0"],
            ["--shard", "caves", "--lr", "0"],
            ["--shard", "caves", "--epochs", "0"],
            ["--shard", "caves", "--warmup-epochs", "-1"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_main(bad_args)

        # End-to-end CPU check of --grad-accum (exact step count & partial-window scaling),
        # --resume (improved & unimproved checkpoint preservation), in-place history preservation,
        # and malformed/non-list history rejection (F-002, F-003, F-004).
        spec_c = get_shard_spec("caves")
        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td) / "ds"
            out_dir = Path(td) / "out"
            caves_dir = ds_dir / "caves"
            caves_dir.mkdir(parents=True)
            names = []
            for idx in range(5):
                pm = ParsedMap(
                    shard="caves",
                    width=64,
                    height=64,
                    tiles=np.full((64, 64), 13, dtype=np.uint16),
                    roads=np.zeros((64, 64), dtype=np.uint8),
                    biomes=np.zeros((len(spec_c.biomes), 64, 64), dtype=np.uint8),
                    poi_coords=np.array([[0, 32, 32]], dtype=np.int16),
                    spawn_tiles=np.array([[32, 32]], dtype=np.int16),
                )
                pm.biomes[0, 16:48, 16:48] = 1
                fname = f"map_{idx:05d}.npz"
                save_parsed_map(pm, caves_dir / fname)
                names.append(fname)
            (ds_dir / "splits.json").write_text(
                json.dumps({
                    "taxonomy_hash": TAXONOMY_HASH,
                    "caves": {"train": names[:3], "val": names[3:4], "test": names[4:]},
                }),
                encoding="utf-8",
            )
            orig_unet = MapUNet

            def _tiny_unet(**kw):
                kw["channels"] = (8, 8, 8, 8, 8)
                kw["bottleneck_layers"] = 1
                return orig_unet(**kw)

            # 1. Verify exact 2 optimizer steps and partial-window [2, 1] gradient scaling on 3 micro-batches
            step_calls: list[int] = []
            orig_step = torch.optim.AdamW.step
            orig_compute_loss = compute_loss
            backward_scales: list[float] = []
            raw_losses: list[float] = []

            def _tracked_step(opt, *a, **k):
                step_calls.append(1)
                return orig_step(opt, *a, **k)

            def _tracked_loss(*a, **k):
                loss, parts = orig_compute_loss(*a, **k)
                raw_losses.append(float(loss.detach().item()))
                return loss, parts

            orig_backward = torch.Tensor.backward

            def _tracked_backward(self_t, *a, **k):
                if raw_losses:
                    backward_scales.append(float(self_t.detach().item()) / max(raw_losses[-1], 1e-12))
                return orig_backward(self_t, *a, **k)

            with mock.patch("map_model.train.MapUNet", side_effect=_tiny_unet), mock.patch(
                "map_model.train.PAD_SIZE", 64
            ), mock.patch("map_model.fog_sim.PAD_SIZE", 64):
                with mock.patch.object(torch.optim.AdamW, "step", _tracked_step), mock.patch(
                    "map_model.train.compute_loss", side_effect=_tracked_loss
                ), mock.patch.object(torch.Tensor, "backward", _tracked_backward), contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    rc1 = train_main([
                        "--shard", "caves",
                        "--dataset-dir", str(ds_dir),
                        "--out-dir", str(out_dir),
                        "--epochs", "1",
                        "--batch-size", "1",
                        "--grad-accum", "2",  # 3 micro-batches -> windows of [2, 1]
                        "--workers", "0",
                        "--device", "cpu",
                        "--no-bf16",
                    ])
                self.assertEqual(rc1, 0)
                self.assertEqual(len(step_calls), 2, "3 micro-batches with grad-accum=2 must perform 2 optimizer steps")
                self.assertEqual(len(backward_scales), 3)
                self.assertAlmostEqual(backward_scales[0], 0.5, places=5)
                self.assertAlmostEqual(backward_scales[1], 0.5, places=5)
                self.assertAlmostEqual(backward_scales[2], 1.0, places=5)

                ckpt_file = out_dir / "caves_unet.pt"
                self.assertTrue(ckpt_file.is_file())

                # 2. In-place resume where prior best ckpt (epoch 7) predates final history row (epoch 10):
                #    unimproved val_loss MUST preserve prior checkpoint AND preserve prior history untouched (F-002, F-004).
                loaded_m, _ = load_checkpoint(ckpt_file, device="cpu", expected_shard="caves")
                save_checkpoint(ckpt_file, loaded_m, "caves", 7, {"val_loss": 0.50, "fog_biome_miou": 0.12})
                ep7_bytes = ckpt_file.read_bytes()
                prior_hist_payload = json.dumps([{"epoch": e, "val_loss": 0.55} for e in range(1, 11)]) + "\n"
                (out_dir / "caves_history.json").write_text(prior_hist_payload, encoding="utf-8")

                unimproved_vals = iter([
                    {"val_loss": 0.50, "fog_biome_miou": 0.12},  # baseline
                    {"val_loss": 0.65, "fog_biome_miou": 0.11},  # epoch 8 (worse -> do NOT overwrite ckpt)
                ])
                with mock.patch(
                    "map_model.train.evaluate_fog_metrics", side_effect=lambda *a, **k: next(unimproved_vals)
                ), contextlib.redirect_stdout(io.StringIO()):
                    rc_unimp = train_main([
                        "--shard", "caves",
                        "--dataset-dir", str(ds_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(ckpt_file),
                        "--epochs", "1",
                        "--batch-size", "1",
                        "--grad-accum", "2",
                        "--warmup-epochs", "1",
                        "--workers", "0",
                        "--device", "cpu",
                        "--no-bf16",
                    ])
                self.assertEqual(rc_unimp, 0)
                self.assertEqual(ckpt_file.read_bytes(), ep7_bytes, "unimproved resume must keep prior best checkpoint")
                self.assertEqual((out_dir / "caves_history.json").read_text(encoding="utf-8"), prior_hist_payload)
                resume_hist_path = out_dir / "caves_history_resume_ep7_1.json"
                self.assertTrue(resume_hist_path.is_file())
                resume_hist = json.loads(resume_hist_path.read_text(encoding="utf-8"))
                self.assertEqual(len(resume_hist), 1)
                self.assertEqual(resume_hist[0]["epoch"], 8)
                self.assertEqual(resume_hist[0]["resumed_epoch"], 7)

                # 3. Improved resume updates checkpoint to epoch 8 and creates next non-colliding history file
                improved_vals = iter([
                    {"val_loss": 0.50, "fog_biome_miou": 0.12},  # baseline
                    {"val_loss": 0.42, "fog_biome_miou": 0.15},  # epoch 8 (better -> overwrite ckpt)
                ])
                with mock.patch(
                    "map_model.train.evaluate_fog_metrics", side_effect=lambda *a, **k: next(improved_vals)
                ), contextlib.redirect_stdout(io.StringIO()):
                    rc_imp = train_main([
                        "--shard", "caves",
                        "--dataset-dir", str(ds_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(ckpt_file),
                        "--epochs", "1",
                        "--batch-size", "1",
                        "--grad-accum", "2",
                        "--workers", "0",
                        "--device", "cpu",
                        "--no-bf16",
                    ])
                self.assertEqual(rc_imp, 0)
                _, updated_ckpt = load_checkpoint(ckpt_file, device="cpu", expected_shard="caves")
                self.assertEqual(updated_ckpt["epoch"], 8)
                self.assertTrue((out_dir / "caves_history_resume_ep7_2.json").is_file())

                # 4. Malformed JSON, non-standard NaN JSON, and non-list history files MUST raise actionable ValueError (F-003)
                for idx_bad, bad_content in enumerate((
                    "{not valid json",
                    json.dumps({"not": "a list"}),
                    '[{"epoch": 1, "val_loss": NaN}]',
                )):
                    bad_dir = Path(td) / f"bad_{idx_bad}"
                    bad_dir.mkdir()
                    bad_hist = bad_dir / "caves_history.json"
                    bad_hist.write_text(bad_content, encoding="utf-8")
                    with contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(ValueError, "caves_history.json"):
                            train_main([
                                "--shard", "caves",
                                "--dataset-dir", str(ds_dir),
                                "--out-dir", str(bad_dir),
                                "--resume", str(ckpt_file),
                                "--epochs", "1",
                                "--batch-size", "1",
                                "--workers", "0",
                                "--device", "cpu",
                                "--no-bf16",
                            ])
                    self.assertEqual(bad_hist.read_text(encoding="utf-8"), bad_content)

                # 5. Fresh run with nonfinite validation loss on epoch 1 MUST fail without overwriting prior history (F-005)
                for idx_nf, bad_val in enumerate((float("nan"), float("inf"), float("-inf"))):
                    nf_dir = Path(td) / f"nonfinite_val_{idx_nf}"
                    nf_dir.mkdir()
                    nf_hist = nf_dir / "caves_history.json"
                    nf_hist.write_text(prior_hist_payload, encoding="utf-8")
                    with mock.patch(
                        "map_model.train.evaluate_fog_metrics",
                        return_value={"val_loss": bad_val, "fog_biome_miou": float("nan")},
                    ), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(RuntimeError, "Nonfinite validation loss"):
                            train_main([
                                "--shard", "caves",
                                "--dataset-dir", str(ds_dir),
                                "--out-dir", str(nf_dir),
                                "--epochs", "1",
                                "--batch-size", "1",
                                "--workers", "0",
                                "--device", "cpu",
                                "--no-bf16",
                            ])
                    self.assertEqual(nf_hist.read_text(encoding="utf-8"), prior_hist_payload)
                    self.assertFalse((nf_dir / "caves_history.tmp.json").exists())

                # 6. Unavailable secondary metric (NaN fog_biome_miou) with finite val_loss serializes as strict JSON null (F-005)
                null_dir = Path(td) / "nan_miou"
                with mock.patch(
                    "map_model.train.evaluate_fog_metrics",
                    return_value={"val_loss": 0.48, "fog_biome_miou": float("nan")},
                ), contextlib.redirect_stdout(io.StringIO()):
                    rc_null = train_main([
                        "--shard", "caves",
                        "--dataset-dir", str(ds_dir),
                        "--out-dir", str(null_dir),
                        "--epochs", "1",
                        "--batch-size", "1",
                        "--workers", "0",
                        "--device", "cpu",
                        "--no-bf16",
                    ])
                self.assertEqual(rc_null, 0)
                strict_rows = json.loads(
                    (null_dir / "caves_history.json").read_text(encoding="utf-8"),
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-strict JSON: {c}")),
                )
                self.assertEqual(len(strict_rows), 1)
                self.assertIsNone(strict_rows[0]["fog_biome_miou"])

                # 7. Nonfinite resume baseline (NaN / +inf / -inf) MUST abort before training and preserve ckpt + history (F-006)
                for idx_bl, bad_base in enumerate((float("nan"), float("inf"), float("-inf"))):
                    bl_dir = Path(td) / f"bad_baseline_{idx_bl}"
                    bl_dir.mkdir()
                    bl_ckpt = bl_dir / "caves_unet.pt"
                    bl_ckpt.write_bytes(ep7_bytes)
                    bl_hist = bl_dir / "caves_history.json"
                    bl_hist.write_text(prior_hist_payload, encoding="utf-8")
                    bl_steps: list[int] = []
                    with mock.patch(
                        "map_model.train.evaluate_fog_metrics",
                        return_value={"val_loss": bad_base, "fog_biome_miou": 0.12},
                    ), mock.patch.object(
                        torch.optim.AdamW, "step", lambda opt, *a, **k: bl_steps.append(1)
                    ), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(RuntimeError, "nonfinite baseline"):
                            train_main([
                                "--shard", "caves",
                                "--dataset-dir", str(ds_dir),
                                "--out-dir", str(bl_dir),
                                "--resume", str(bl_ckpt),
                                "--epochs", "1",
                                "--batch-size", "1",
                                "--workers", "0",
                                "--device", "cpu",
                                "--no-bf16",
                            ])
                    self.assertEqual(bl_steps, [], "training must not execute any optimizer step on nonfinite baseline")
                    self.assertEqual(bl_ckpt.read_bytes(), ep7_bytes)
                    self.assertEqual(bl_hist.read_text(encoding="utf-8"), prior_hist_payload)
                    self.assertEqual(list(bl_dir.glob("caves_history_resume_*.json")), [])

    def test_geodesic_sealed_wall_and_partial_detour(self) -> None:
        h, w = 80, 80
        roads = np.zeros((h, w), dtype=np.uint8)

        # 1. Fully sealed 1-tile wall at x=40 -> x=60 must be strictly unreachable (inf)
        sealed = np.ones((h, w), dtype=np.uint8)
        sealed[:, 40] = 0
        dist_sealed = compute_geodesic_distance(sealed, roads, (20, 20))
        self.assertTrue(math.isinf(float(dist_sealed[20, 60])), "sealed 1-tile wall must block routing")

        # 2. Partial wall leaving an opening at y=70..79 -> detour distance must be > 100 tiles
        partial = np.ones((h, w), dtype=np.uint8)
        partial[:70, 40] = 0
        dist_partial, prev = compute_geodesic_distance(partial, roads, (20, 20), return_prev=True)
        self.assertGreater(float(dist_partial[20, 60]), 95.0, "must detour around partial wall")
        path = reconstruct_path(prev, (20, 20), (20, 60))
        self.assertGreater(len(path), 80)
        self.assertTrue(all(partial[y, x] == 1 for y, x in path))

        # 3. Unreachable frontier across sealed wall must be excluded from ranking
        prob = np.zeros((h, w), dtype=np.float32)
        prob[16:25, 56:65] = 0.9
        fog = np.ones((h, w), dtype=np.float32)
        f_reach_x, f_reach_z = tile_to_world(30, 20, w, h)
        f_block_x, f_block_z = tile_to_world(60, 20, w, h)
        ranked = rank_frontiers_for_target(
            prob,
            fog,
            dist_sealed,
            (20, 20),
            [{"x": f_reach_x, "z": f_reach_z}, {"x": f_block_x, "z": f_block_z}],
            width=w,
            height=h,
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["index"], 0)

        # 4. Long >600-tile U-shaped corridor must remain reachable (no 600-tile cutoff)
        u_pass = np.ones((3, 360), dtype=np.uint8)
        u_pass[1, :359] = 0
        u_dist = compute_geodesic_distance(u_pass, np.zeros_like(u_pass), (0, 0))
        self.assertTrue(math.isfinite(float(u_dist[2, 0])), "long reachable U-corridor must not be cut off")
        self.assertGreater(float(u_dist[2, 0]), 700.0)

        # 5. Out-of-bounds frontier must be rejected rather than clamped onto edge
        ranked_oob = rank_frontiers_for_target(
            prob, fog, dist_sealed, (20, 20), [{"x": 99999.0, "z": 99999.0}], width=w, height=h
        )
        self.assertEqual(ranked_oob, [])

        # 6. Uniform fog floor (e.g. 0.08 across map) must NOT drown out a distant elevated peak (0.28)
        bg_h, bg_w = 240, 240
        bg_pass = np.ones((bg_h, bg_w), dtype=np.uint8)
        bg_dist = compute_geodesic_distance(bg_pass, np.zeros_like(bg_pass), (120, 120))
        bg_fog = np.ones((bg_h, bg_w), dtype=np.float32)
        bg_fog[110:130, 110:130] = 0.0
        bg_prob = np.full((bg_h, bg_w), 0.08, dtype=np.float32)
        bg_prob[115:125, 220:230] = 0.28  # distant peak to the east
        # Frontier east (toward distant peak, slightly further walk) vs west (closer walk, huge empty fog)
        fe_x, fe_z = tile_to_world(142, 120, bg_w, bg_h)
        fw_x, fw_z = tile_to_world(108, 120, bg_w, bg_h)
        ranked_bg = rank_frontiers_for_target(
            bg_prob,
            bg_fog,
            bg_dist,
            (120, 120),
            [{"x": fw_x, "z": fw_z}, {"x": fe_x, "z": fe_z}],
            width=bg_w,
            height=bg_h,
        )
        self.assertEqual(len(ranked_bg), 2)
        self.assertEqual(ranked_bg[0]["index"], 1, "frontier toward distant peak must beat closer empty-fog frontier")
        self.assertGreater(ranked_bg[0]["score"], ranked_bg[1]["score"] * 1.3)

        # 7. Zero-probability fog map produces zero scores cleanly without NaN
        ranked_zero = rank_frontiers_for_target(
            np.zeros((h, w), dtype=np.float32),
            fog,
            dist_sealed,
            (20, 20),
            [{"x": f_reach_x, "z": f_reach_z}],
            width=w,
            height=h,
        )
        self.assertEqual(len(ranked_zero), 1)
        self.assertEqual(ranked_zero[0]["score"], 0.0)

        # 8. Sparse boundary fog block (1 fog tile at 0.95) must NOT be dropped by unrelated dense empty fog (F-201)
        sp_h, sp_w = 16, 16
        sp_pass = np.ones((sp_h, sp_w), dtype=np.uint8)
        sp_dist = compute_geodesic_distance(sp_pass, np.zeros_like(sp_pass), (8, 8))
        sp_fog = np.zeros((sp_h, sp_w), dtype=np.float32)
        sp_fog[0:4, 0:4] = 1.0  # unrelated dense empty fog block
        sp_fog[12, 12] = 1.0  # single isolated fog tile holding a 0.95 peak
        sp_prob = np.zeros((sp_h, sp_w), dtype=np.float32)
        sp_prob[12, 12] = 0.95
        sp_near_x, sp_near_z = tile_to_world(11, 11, sp_w, sp_h)
        sp_far_x, sp_far_z = tile_to_world(4, 4, sp_w, sp_h)
        ranked_sp = rank_frontiers_for_target(
            sp_prob,
            sp_fog,
            sp_dist,
            (8, 8),
            [{"x": sp_far_x, "z": sp_far_z}, {"x": sp_near_x, "z": sp_near_z}],
            width=sp_w,
            height=sp_h,
        )
        self.assertEqual(len(ranked_sp), 2)
        self.assertEqual(ranked_sp[0]["index"], 1)
        self.assertGreater(ranked_sp[0]["score"], 0.0)
        self.assertGreater(ranked_sp[0]["score"], ranked_sp[1]["score"])

        # 9. Uniform non-zero fog map falls back cleanly and prefers closer reachable frontier
        uni_prob = np.full((sp_h, sp_w), 0.4, dtype=np.float32)
        uni_fog = np.ones((sp_h, sp_w), dtype=np.float32)
        uni_fog[6:10, 6:10] = 0.0
        u_close_x, u_close_z = tile_to_world(9, 8, sp_w, sp_h)
        u_far_x, u_far_z = tile_to_world(14, 14, sp_w, sp_h)
        ranked_uni = rank_frontiers_for_target(
            uni_prob,
            uni_fog,
            sp_dist,
            (8, 8),
            [{"x": u_far_x, "z": u_far_z}, {"x": u_close_x, "z": u_close_z}],
            width=sp_w,
            height=sp_h,
        )
        self.assertEqual(ranked_uni[0]["index"], 1)
        self.assertGreater(ranked_uni[0]["score"], ranked_uni[1]["score"])

        # 10. Non-finite prob_map or fog_mask must fail fast with ValueError (F-202)
        nan_prob = sp_prob.copy()
        nan_prob[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "prob_map must contain only finite"):
            rank_frontiers_for_target(
                nan_prob, sp_fog, sp_dist, (8, 8), [{"x": sp_near_x, "z": sp_near_z}], width=sp_w, height=sp_h
            )
        nan_fog = sp_fog.copy()
        nan_fog[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "fog_mask must contain only finite"):
            rank_frontiers_for_target(
                sp_prob, nan_fog, sp_dist, (8, 8), [{"x": sp_near_x, "z": sp_near_z}], width=sp_w, height=sp_h
            )

        peaks = extract_top_peaks(prob, fog, width=w, height=h, top_k=2)
        self.assertEqual(len(peaks), 1)
        self.assertGreater(peaks[0]["probability"], 0.85)

        with tempfile.TemporaryDirectory() as td:
            png = render_prediction_preview(
                1 - fog.astype(np.uint8), partial, prob, (20, 20), peaks, Path(td) / "preview.png"
            )
            self.assertTrue(png.is_file())
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_eval_travel_bf16_capability_and_arg_validation(self) -> None:
        # Unsupported CUDA/MPS BF16 must fall back to FP32 instead of enabling autocast (F-203)
        self.assertFalse(_supports_bf16(torch.device("cpu")))
        with mock.patch("torch.backends.mps.is_available", return_value=True):
            self.assertTrue(_supports_bf16(torch.device("mps")))
        with mock.patch("torch.backends.mps.is_available", return_value=False):
            self.assertFalse(_supports_bf16(torch.device("mps")))

        # Heterogeneous multi-GPU check: cuda:0 supports BF16, cuda:1 does not
        active_idx = [0]

        @contextlib.contextmanager
        def _fake_cuda_device(dev):
            prev = active_idx[0]
            active_idx[0] = dev.index if isinstance(dev, torch.device) and dev.index is not None else 0
            try:
                yield
            finally:
                active_idx[0] = prev

        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.device", side_effect=_fake_cuda_device
        ), mock.patch("torch.cuda.is_bf16_supported", side_effect=lambda: active_idx[0] == 0):
            self.assertTrue(_supports_bf16(torch.device("cuda:0")))
            self.assertFalse(_supports_bf16(torch.device("cuda:1")))
            self.assertEqual(active_idx[0], 0)

        # Reverse heterogeneous multi-GPU check: BF16 supported only on cuda:1; verify autocast
        # stays active during forward, unsupported GPU stays FP32, and exceptions restore device (F-402)
        observed = []
        autocast_active = [False]

        @contextlib.contextmanager
        def _fake_autocast(device_type, dtype):
            autocast_active[0] = True
            observed.append(("autocast_enter", device_type, dtype, active_idx[0]))
            try:
                yield
            finally:
                autocast_active[0] = False
                observed.append(("autocast_exit", active_idx[0]))

        class _DummyModel:
            config = {"cont_channels": 8}

            def __init__(self, fail: bool = False) -> None:
                self.fail = fail

            def __call__(self, tv, cf):
                observed.append(("forward", active_idx[0], autocast_active[0]))
                if self.fail:
                    raise RuntimeError("boom")
                return tv, cf

        eng = object.__new__(MapPredictionEngine)
        eng.device = torch.device("cuda:1")
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.device", side_effect=_fake_cuda_device
        ), mock.patch("torch.cuda.is_bf16_supported", side_effect=lambda: active_idx[0] == 1), mock.patch(
            "torch.amp.autocast", side_effect=_fake_autocast
        ):
            eng._forward_model(_DummyModel(), torch.zeros(1), torch.zeros(1))
            self.assertEqual(active_idx[0], 0)
            self.assertFalse(autocast_active[0])
            with self.assertRaisesRegex(RuntimeError, "boom"):
                eng._forward_model(_DummyModel(fail=True), torch.zeros(1), torch.zeros(1))
            self.assertEqual(active_idx[0], 0)
            self.assertFalse(autocast_active[0])
        self.assertEqual(
            observed[:3],
            [("autocast_enter", "cuda", torch.bfloat16, 1), ("forward", 1, True), ("autocast_exit", 1)],
        )

        # Unsupported selected CUDA GPU skips autocast while staying scoped to cuda:1
        observed.clear()
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.device", side_effect=_fake_cuda_device
        ), mock.patch("torch.cuda.is_bf16_supported", return_value=False), mock.patch(
            "torch.amp.autocast", side_effect=_fake_autocast
        ):
            eng._forward_model(_DummyModel(), torch.zeros(1), torch.zeros(1))
            self.assertEqual(active_idx[0], 0)
        self.assertEqual(observed, [("forward", 1, False)])

        # Warmup synchronizes accelerator before returning and propagates sync errors (F-401)
        synced = []
        with mock.patch.object(eng, "_forward_model", return_value=(None, None)), mock.patch(
            "torch.zeros", return_value=None
        ), mock.patch("torch.cuda.synchronize", side_effect=lambda d: synced.append(d)):
            eng._warmup_model(_DummyModel())
        self.assertEqual(synced, [torch.device("cuda:1")])
        with mock.patch.object(eng, "_forward_model", return_value=(None, None)), mock.patch(
            "torch.zeros", return_value=None
        ), mock.patch("torch.cuda.synchronize", side_effect=RuntimeError("async cuda failure")):
            with self.assertRaisesRegex(RuntimeError, "async cuda failure"):
                eng._warmup_model(_DummyModel())

        eng_mps = object.__new__(MapPredictionEngine)
        eng_mps.device = torch.device("mps")
        mps_synced = []
        with mock.patch.object(eng_mps, "_forward_model", return_value=(None, None)), mock.patch(
            "torch.zeros", return_value=None
        ), mock.patch("torch.mps.synchronize", side_effect=lambda: mps_synced.append("mps")):
            eng_mps._warmup_model(_DummyModel())
        self.assertEqual(mps_synced, ["mps"])

        # Negative and zero --max-steps / --maps must be rejected by CLI parser (F-204)
        parser = _build_arg_parser()
        ok_args = parser.parse_args(["--shard", "surface", "--maps", "5", "--max-steps", "1"])
        self.assertEqual(ok_args.maps, 5)
        self.assertEqual(ok_args.max_steps, 1)
        for bad in (
            ["--shard", "surface", "--max-steps", "0"],
            ["--shard", "surface", "--max-steps", "-5"],
            ["--shard", "surface", "--maps", "0"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(bad)

        # Invalid explicit DST_GAME_DIR must fail fast instead of falling back to default Steam (F-502)
        with tempfile.TemporaryDirectory() as td:
            fake_default = Path(td) / "default_dst_bin"
            fake_default.write_bytes(b"bin")
            empty_override = Path(td) / "invalid_override"
            empty_override.mkdir()
            with mock.patch("map_model.generate_maps.DEFAULT_DST_MAC", fake_default), mock.patch.dict(
                "os.environ", {"DST_GAME_DIR": str(empty_override)}, clear=False
            ):
                with self.assertRaisesRegex(FileNotFoundError, "DST_GAME_DIR"):
                    resolve_dst_server_bin()
            # Unset override falls back cleanly to default binary
            with mock.patch("map_model.generate_maps.DEFAULT_DST_MAC", fake_default), mock.patch.dict(
                "os.environ", {"DST_GAME_DIR": ""}, clear=False
            ), mock.patch("map_model.generate_maps.os.name", "posix"):
                self.assertEqual(resolve_dst_server_bin(), fake_default)

        # Windows launcher-exit watchdog interrupts and forces exit when parent handle signals (F-501)
        events = []
        done = threading.Event()
        try:
            with mock.patch.dict("os.environ", {"DST_MAP_LAUNCHER_PID": "999999"}, clear=False):
                t = arm_parent_exit_watchdog(
                    grace_sec=0.0,
                    _wait_fn=lambda pid: (events.append(("wait", pid)) or True),
                    _interrupt_fn=lambda: events.append(("interrupt",)),
                    _force_exit_fn=lambda code: (events.append(("exit", code)), done.set()),
                )
                self.assertIsNotNone(t)
                self.assertTrue(done.wait(timeout=2.0))
            self.assertEqual(events, [("wait", 999999), ("interrupt",), ("exit", 1)])
            with mock.patch.dict("os.environ", {"DST_MAP_LAUNCHER_PID": ""}, clear=False):
                self.assertIsNone(arm_parent_exit_watchdog(_wait_fn=lambda _pid: True))
        finally:
            _reset_shutdown_state()

    def test_watchdog_forced_exit_terminates_threaded_grandchild(self) -> None:
        # Verify Win32 Job Object struct matches exact Win32 ABI size (144B x64 / 112B x86)
        expected_job_size = 144 if ctypes.sizeof(ctypes.c_void_p) == 8 else 112
        self.assertEqual(ctypes.sizeof(_JOBOBJECT_EXTENDED_LIMIT_INFORMATION), expected_job_size)

        # Verify ensure_win32_process_job preserves original Win32 error codes BEFORE CloseHandle
        # and prevents descendant launch when job attachment fails (F-511).
        for fail_step, expected_err in (
            ("create", 8),
            ("set", 87),
            ("assign", 5),
        ):
            state = {"last_error": 0, "closed": []}

            class _FakeKernel32:
                def CreateJobObjectW(self, _attr, _name):
                    if fail_step == "create":
                        state["last_error"] = expected_err
                        return 0
                    return 0x1234

                def SetInformationJobObject(self, _job, _cls, _info, _size):
                    if fail_step == "set":
                        state["last_error"] = expected_err
                        return 0
                    return 1

                def GetCurrentProcess(self):
                    return 0xFFFF

                def AssignProcessToJobObject(self, _job, _proc):
                    if fail_step == "assign":
                        state["last_error"] = expected_err
                        return 0
                    return 1

                def CloseHandle(self, handle):
                    state["closed"].append(handle)
                    # Simulate Win32 CloseHandle overwriting thread-local LastError with 0
                    state["last_error"] = 0
                    return 1

            with self.assertRaises(OSError) as cm:
                ensure_win32_process_job(
                    _kernel32=_FakeKernel32(),
                    _get_last_error=lambda: state["last_error"],
                )
            self.assertEqual(getattr(cm.exception, "winerror", None), expected_err)
            if fail_step == "create":
                self.assertEqual(state["closed"], [])
            else:
                self.assertEqual(state["closed"], [0x1234])

        # Failed Win32 job attachment must block descendant spawning before Popen runs
        popen_called = []
        with mock.patch("map_model._lifecycle.os.name", "nt"), mock.patch(
            "map_model._lifecycle.ensure_win32_process_job",
            side_effect=OSError("job attach failed"),
        ):
            with self.assertRaisesRegex(OSError, "job attach failed"):
                spawn_child_process(
                    [sys.executable, "-c", "pass"],
                    _popen=lambda *a, **k: popen_called.append((a, k)),
                )
        self.assertEqual(popen_called, [])

        # Termination arriving during the spawn-to-registration interval must still capture,
        # kill, and reap the in-flight child before forced exit (F-511).
        in_popen = threading.Event()
        exit_done = threading.Event()
        spawned: list[subprocess.Popen] = []
        alive_at_force_exit: list[bool] = []
        try:
            def _slow_popen(cmd, **kw):
                proc = subprocess.Popen(cmd, **kw)
                spawned.append(proc)
                in_popen.set()
                time.sleep(0.04)
                return proc

            with mock.patch.dict("os.environ", {"DST_MAP_LAUNCHER_PID": "999999"}, clear=False):
                wd = arm_parent_exit_watchdog(
                    grace_sec=0.15,
                    _wait_fn=lambda _pid: in_popen.wait(timeout=3.0),
                    _interrupt_fn=lambda: None,
                    _force_exit_fn=lambda _code: (
                        alive_at_force_exit.append(spawned[0].poll() is None if spawned else True),
                        exit_done.set(),
                    ),
                )
                self.assertIsNotNone(wd)
                with self.assertRaisesRegex(RuntimeError, "shutdown"):
                    spawn_child_process(
                        [sys.executable, "-c", "import time; time.sleep(20)"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=(os.name != "nt"),
                        _popen=_slow_popen,
                    )
                self.assertTrue(exit_done.wait(timeout=3.0))
                self.assertEqual(alive_at_force_exit, [False])
                self.assertEqual(len(spawned), 1)
                self.assertIsNotNone(spawned[0].poll())
        finally:
            for p in spawned:
                stop_child_process(p, graceful_timeout=0.0)
            _reset_shutdown_state()

        # A permanently stalled Popen blocked beyond grace_sec must NOT block shutdown,
        # interrupt delivery, or forced exit (F-517).
        stall_entered = threading.Event()
        release_stall = threading.Event()
        stall_interrupted = threading.Event()
        stall_forced_exit = threading.Event()
        stalled_result: list[object] = []
        stalled_proc: list[subprocess.Popen] = []
        try:
            def _stalled_popen(cmd, **kw):
                stall_entered.set()
                release_stall.wait(timeout=5.0)
                p = subprocess.Popen(cmd, **kw)
                stalled_proc.append(p)
                return p

            def _run_stalled_spawn() -> None:
                try:
                    spawn_child_process(
                        [sys.executable, "-c", "import time; time.sleep(20)"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=(os.name != "nt"),
                        _popen=_stalled_popen,
                    )
                except BaseException as exc:
                    stalled_result.append(exc)

            spawn_t = threading.Thread(target=_run_stalled_spawn, daemon=True)
            spawn_t.start()
            self.assertTrue(stall_entered.wait(timeout=3.0))

            t_trigger = time.monotonic()
            with mock.patch.dict("os.environ", {"DST_MAP_LAUNCHER_PID": "999999"}, clear=False):
                wd = arm_parent_exit_watchdog(
                    grace_sec=0.02,
                    _wait_fn=lambda _pid: True,
                    _interrupt_fn=lambda: stall_interrupted.set(),
                    _force_exit_fn=lambda _code: stall_forced_exit.set(),
                )
                self.assertIsNotNone(wd)
                self.assertTrue(stall_interrupted.wait(timeout=0.5), "interrupt must fire while Popen is stalled")
                self.assertTrue(is_shutting_down(), "shutdown flag must flip immediately while Popen is stalled")
                self.assertTrue(
                    stall_forced_exit.wait(timeout=0.5),
                    "forced exit must fire within grace window even while Popen remains blocked",
                )
                self.assertLess(time.monotonic() - t_trigger, 0.5)
                self.assertTrue(spawn_t.is_alive(), "Popen was still blocked when forced exit fired")

            # Releasing the stalled Popen afterwards must still immediately reap the late child
            release_stall.set()
            spawn_t.join(timeout=3.0)
            self.assertFalse(spawn_t.is_alive())
            self.assertEqual(len(stalled_result), 1)
            self.assertIsInstance(stalled_result[0], RuntimeError)
            if stalled_proc:
                self.assertIsNotNone(stalled_proc[0].poll())
        finally:
            release_stall.set()
            for p in stalled_proc:
                stop_child_process(p, graceful_timeout=0.0)
            _reset_shutdown_state()

        # Registering a new child once shutdown is active must immediately kill & reap it
        dummy = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(15)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
        )
        try:
            request_shutdown()
            with self.assertRaisesRegex(RuntimeError, "shutdown"):
                register_child_process(dummy)
            self.assertIsNotNone(dummy.poll(), "child spawned during shutdown must be terminated immediately")
        finally:
            stop_child_process(dummy, graceful_timeout=0.0)
            _reset_shutdown_state()

        # Reproduce forced watchdog os._exit(1) while generate_one_map runs in a ThreadPoolExecutor:
        # the spawned dummy grandchild must be terminated instead of orphaned (F-511).
        repo_root = Path(__file__).resolve().parents[2]
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(5.0)
        port = srv.getsockname()[1]

        conns: list[socket.socket] = []
        worker: subprocess.Popen | None = None
        gc_pid: int | None = None

        worker_code = r"""
import concurrent.futures, os, socket, subprocess, sys, tempfile
from pathlib import Path
import map_model.generate_maps as gm
from map_model._lifecycle import arm_parent_exit_watchdog

port = int(sys.argv[1])
wsock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
wsock.settimeout(None)
wsock.sendall(b"WORKER_READY\n")

gc_code = "\n".join([
    "import os, socket, sys",
    "s = socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=5.0)",
    "s.sendall(('GRANDCHILD_PID:' + str(os.getpid()) + chr(10)).encode())",
    "s.settimeout(20.0)",
    "try:",
    "    s.recv(1)",
    "except OSError:",
    "    pass",
    "s.close()",
])

orig_popen = gm.subprocess.Popen
def _fake_popen(_cmd, **_kwargs):
    return orig_popen(
        [sys.executable, "-c", gc_code, str(port)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=(os.name != "nt"),
    )

gm.subprocess.Popen = _fake_popen
# Force generate_one_map to stay active inside ThreadPoolExecutor so the watchdog's
# grace timer expires and triggers the real os._exit(1) path.
gm.is_shutting_down = lambda: False

os.environ["DST_MAP_LAUNCHER_PID"] = "999999"
arm_parent_exit_watchdog(
    grace_sec=0.05,
    _wait_fn=lambda _pid: bool(wsock.recv(16)),
)

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            gm.generate_one_map,
            Path(sys.executable),
            td_path / "out.npz",
            td_path,
            "surface",
            11002,
            30.0,
        )
        fut.result()
"""

        def _read_line(conn: socket.socket) -> str:
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(256)
                if not chunk:
                    break
                buf += chunk
            return buf.decode("utf-8", errors="replace").splitlines()[0].strip() if buf else ""

        try:
            worker = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(port)],
                cwd=str(repo_root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            worker_conn: socket.socket | None = None
            gc_conn: socket.socket | None = None
            for _ in range(2):
                c, _ = srv.accept()
                c.settimeout(5.0)
                conns.append(c)
                line = _read_line(c)
                if line == "WORKER_READY":
                    worker_conn = c
                elif line.startswith("GRANDCHILD_PID:"):
                    gc_pid = int(line.split(":", 1)[1])
                    gc_conn = c
                else:
                    self.fail(f"Unexpected control line: {line!r}")

            self.assertIsNotNone(worker_conn)
            self.assertIsNotNone(gc_conn)
            self.assertIsNotNone(gc_pid)
            assert worker_conn is not None and gc_conn is not None and gc_pid is not None

            # Trigger simulated parent-launcher exit -> watchdog must kill grandchild and os._exit(1)
            worker_conn.sendall(b"EXIT\n")
            rc = worker.wait(timeout=5.0)
            self.assertEqual(rc, 1, f"expected watchdog os._exit(1), got {rc}")

            # Grandchild's owned TCP socket must close promptly once terminated
            # (Windows Job Object termination raises WinError 10054 ConnectionResetError).
            gc_conn.settimeout(3.0)
            try:
                eof = gc_conn.recv(1)
            except ConnectionResetError:
                eof = b""
            self.assertEqual(eof, b"", "dummy grandchild must terminate when watchdog forces worker exit")
            if os.name != "nt":
                with self.assertRaises(ProcessLookupError):
                    os.kill(gc_pid, 0)
        finally:
            for c in conns:
                try:
                    c.close()
                except OSError:
                    pass
            try:
                srv.close()
            except OSError:
                pass
            if worker is not None:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=2.0)
                if worker.stdout:
                    worker.stdout.close()
                if worker.stderr:
                    worker.stderr.close()

    def test_interrupted_generate_shard_holds_host_lock_until_workers_finish(self) -> None:
        # Interruption (including a second SIGINT during cleanup, e.g., TTY + launcher
        # forwarding) must wait for active workers (mid-NPZ write) before releasing
        # `_host_port_lock()`, preventing restarted generators from colliding on `.tmp.npz` (F-514).
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        test_port = probe.getsockname()[1]
        probe.close()

        def _run_triple_interrupt(use_interrupt_main: bool, pre_delay_sec: float = 0.0) -> None:
            _reset_shutdown_state()
            write_started = threading.Event()
            wake_main = threading.Event()
            allow_write_finish = threading.Event()
            calls: list[Path] = []
            probe_errors: list[str] = []
            cleanup_entry_sigint_sent: list[bool] = []

            def _fake_generate_one_map(dst_bin, out_path, tmp_parent, shard, port, timeout_sec=90.0):
                calls.append(out_path)
                if out_path.name == "map_00000.npz":
                    # Controlled wake-up worker so `_thread.interrupt_main()` on Windows
                    # deterministically wakes `as_completed()` even after its C wait begins (F-901).
                    wake_main.wait(timeout=5.0)
                    return True, 0.01, "ok"
                # Simulate an active worker that already reached save_parsed_map() before interruption
                write_started.set()
                allow_write_finish.wait(timeout=5.0)
                return True, 0.01, "ok"

            def _deliver_sigint() -> None:
                if use_interrupt_main:
                    _thread.interrupt_main()
                else:
                    os.kill(os.getpid(), signal.SIGINT)

            def _driver() -> None:
                try:
                    if not write_started.wait(timeout=5.0):
                        probe_errors.append("worker never entered write phase")
                        return
                    if pre_delay_sec > 0.0:
                        time.sleep(pre_delay_sec)
                    # First interruption on the main thread (plus controlled wake-up for interrupt_main)
                    _deliver_sigint()
                    if use_interrupt_main:
                        wake_main.set()
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and not is_shutting_down():
                        time.sleep(0.01)
                    if not is_shutting_down():
                        probe_errors.append("interrupted generate_shard did not request shutdown")
                        return
                    # Host lock must remain held after first interruption + cleanup-entry SIGINT
                    try:
                        with _host_port_lock(test_port):
                            probe_errors.append("host lock released prematurely after cleanup-entry SIGINT")
                            return
                    except RuntimeError:
                        pass
                    # Deliver a THIRD SIGINT while pool.shutdown(wait=True) is draining
                    _deliver_sigint()
                    time.sleep(0.08)
                    try:
                        with _host_port_lock(test_port):
                            probe_errors.append("host lock released prematurely after drain-phase SIGINT")
                            return
                    except RuntimeError:
                        pass
                finally:
                    wake_main.set()
                    allow_write_finish.set()

            try:
                with tempfile.TemporaryDirectory() as td:
                    with mock.patch("map_model.generate_maps.generate_one_map", side_effect=_fake_generate_one_map):
                        driver_t = threading.Thread(target=_driver, daemon=True)
                        driver_t.start()
                        sys.settrace(_make_cleanup_entry_tracer(KeyboardInterrupt, cleanup_entry_sigint_sent, _deliver_sigint))
                        try:
                            with self.assertRaises(KeyboardInterrupt):
                                with contextlib.redirect_stdout(io.StringIO()), _host_port_lock(test_port):
                                    generate_shard(Path(sys.executable), Path(td), "surface", count=4, workers=2)
                        finally:
                            sys.settrace(None)
                        driver_t.join(timeout=5.0)
                        self.assertFalse(driver_t.is_alive())
                        self.assertEqual(cleanup_entry_sigint_sent, [True])
                        self.assertEqual(probe_errors, [])
                        self.assertNotIn(
                            "map_00003.npz",
                            [p.name for p in calls],
                            "queued futures must be cancelled on interruption",
                        )
                        with _host_port_lock(test_port):
                            pass
            finally:
                wake_main.set()
                allow_write_finish.set()

        def _deliver_platform_sigint() -> None:
            if os.name == "nt":
                _thread.interrupt_main()
            else:
                os.kill(os.getpid(), signal.SIGINT)

        def _make_cleanup_entry_tracer(
            target_exc_type: type[BaseException],
            sent_flag: list[bool],
            deliver_fn=_deliver_platform_sigint,
        ):
            """Inject a real SIGINT on the exact first cleanup line in generate_shard BEFORE latch/request_shutdown."""
            armed = [False]

            def _trace(frame, event, arg):
                if sent_flag:
                    return None
                name = frame.f_code.co_name
                if name == "generate_shard":
                    if event == "exception" and isinstance(arg[1], target_exc_type):
                        armed[0] = True
                    elif armed[0] and event == "line":
                        sent_flag.append(True)
                        sys.settrace(None)
                        deliver_fn()
                        return None
                return _trace

            return _trace

        prev_sigint = signal.getsignal(signal.SIGINT) if os.name != "nt" else None
        try:
            if os.name != "nt":
                signal.signal(signal.SIGINT, signal.default_int_handler)
                # 1a. POSIX os.kill(SIGINT) path (F-514, F-702)
                _run_triple_interrupt(use_interrupt_main=False)
            # 1b. Windows `_thread.interrupt_main()` path with 50ms pre-delivery delay (F-901)
            _run_triple_interrupt(use_interrupt_main=True, pre_delay_sec=0.05)

            # 2. Ordinary exception (BrokenPipeError) + FIRST SIGINT injected at inner-finally entry
            # BEFORE state["interrupted"] is latched must STILL drain active workers before releasing host lock (F-701).
            _reset_shutdown_state()
            bp_write_started = threading.Event()
            bp_allow_finish = threading.Event()
            bp_worker_exited = threading.Event()
            bp_sigint_sent: list[bool] = []
            bp_errors: list[str] = []

            def _bp_generate_one_map(dst_bin, out_path, tmp_parent, shard, port, timeout_sec=90.0):
                if out_path.name == "map_00000.npz":
                    return True, 0.01, "ok"
                bp_write_started.set()
                bp_allow_finish.wait(timeout=5.0)
                bp_worker_exited.set()
                return True, 0.01, "ok"

            class _BrokenPipeStdout(io.StringIO):
                def write(self, s: str) -> int:
                    if "1/2 ok" in s:
                        bp_write_started.wait(timeout=5.0)
                        raise BrokenPipeError("broken stdout pipe")
                    return super().write(s)

            def _bp_verifier() -> None:
                try:
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and not (bp_sigint_sent and is_shutting_down()):
                        time.sleep(0.01)
                    if not bp_sigint_sent or not is_shutting_down():
                        bp_errors.append(
                            f"cleanup did not run after BrokenPipeError+SIGINT (sent={bp_sigint_sent}, shut={is_shutting_down()})"
                        )
                        return
                    try:
                        with _host_port_lock(test_port):
                            bp_errors.append("host lock released while active worker still paused after BrokenPipeError+SIGINT")
                            return
                    except RuntimeError:
                        pass
                finally:
                    bp_allow_finish.set()

            with tempfile.TemporaryDirectory() as td2:
                try:
                    with mock.patch("map_model.generate_maps.generate_one_map", side_effect=_bp_generate_one_map):
                        ver_t = threading.Thread(target=_bp_verifier, daemon=True)
                        ver_t.start()
                        sys.settrace(_make_cleanup_entry_tracer(BrokenPipeError, bp_sigint_sent))
                        try:
                            with self.assertRaises(KeyboardInterrupt):
                                with contextlib.redirect_stdout(_BrokenPipeStdout()), _host_port_lock(test_port):
                                    generate_shard(Path(sys.executable), Path(td2), "surface", count=2, workers=2)
                        finally:
                            sys.settrace(None)
                        ver_t.join(timeout=5.0)
                        self.assertFalse(ver_t.is_alive())
                        self.assertEqual(bp_sigint_sent, [True])
                        self.assertTrue(bp_worker_exited.is_set(), "paused worker must have finished BEFORE host lock released")
                        self.assertEqual(bp_errors, [])
                        with _host_port_lock(test_port):
                            pass
                finally:
                    bp_allow_finish.set()
        finally:
            if os.name != "nt" and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            _reset_shutdown_state()

    def test_serve_bounds_reject_oversized_collections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model = MapUNet(
                cont_channels=6 + len(SURFACE_POIS_V3),
                num_biomes=len(SURFACE_BIOMES_V3),
                num_pois=len(SURFACE_POIS_V3),
                channels=(8, 16, 32, 48, 64),
                bottleneck_layers=1,
            )
            save_checkpoint_v3(Path(td) / "surface_unet_v3.pt", model, "surface", 1, {"val_loss": 1.0})
            eng = MapPredictionEngine(model_dir=Path(td), device="cpu")
            with self.assertRaisesRegex(ValueError, "frontiers must be a list"):
                eng.predict({
                    "shard": "surface",
                    "revealed_tiles": [],
                    "witnessed_pois": [],
                    "frontiers": [{"x": 0, "z": 0}] * (MAX_FRONTIERS + 1),
                })
            with self.assertRaisesRegex(ValueError, "targets must be a list"):
                eng.predict({
                    "shard": "surface",
                    "revealed_tiles": [],
                    "witnessed_pois": [],
                    "targets": ["grass"] * (MAX_TARGETS + 1),
                })
            # Boundary-value valid request succeeds via real HTTP handler (verifies @torch.no_grad)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, 0))
            port = server.server_address[1]
            # Rebind handler with exact chosen port for Host header check
            server.RequestHandlerClass = make_handler(eng, port)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                body = json.dumps({
                    "shard": "surface",
                    "revealed_tiles": [[256, 256, 6, 1, 0]],
                    "witnessed_pois": [],
                    "frontiers": [{"x": 0, "z": 0, "heading_x": 1.0, "heading_z": 0.0}],
                    "targets": ["grass", "livingtree"],
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/predict",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    parsed = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(parsed["format_version"], 3)
                    self.assertEqual(parsed["taxonomy_hash"], TAXONOMY_HASH_V3)
                    self.assertIn("grass", parsed["predictions"])
                    self.assertEqual(parsed["predictions"]["livingtree"]["channel"], "poi_livingtree")
                    self.assertEqual(parsed["backend"], "http")
                    self.assertIn("alternative_frontiers", parsed["predictions"]["grass"])
            finally:
                server.shutdown()
                server.server_close()

    def test_frontier_branch_decay_void_penalty_and_return_cost(self) -> None:
        # Run 3-style 3-region / chasm scenario:
        # Player at (60, 60) with two frontiers:
        #   - Frontier A (east peninsula, x=80, y=60): faces a strong peak at (110, 60)
        #     DIRECTLY ACROSS a wide revealed void/chasm (x=82..102), pinched by void on 3 sides.
        #   - Frontier B (north side fork, x=60, y=48): open fog path without revealed void crossing
        #     toward a slightly closer/comparable northern peak at (60, 20).
        h, w = 128, 128
        passable = np.ones((h, w), dtype=np.uint8)
        revealed = np.zeros((h, w), dtype=np.uint8)
        revealed[55:66, 55:82] = 1   # east corridor to peninsula tip
        revealed[46:66, 55:66] = 1   # north side fork
        # Wide revealed void chasm east of peninsula (x=82..102) and flanking void walls
        revealed[48:72, 82:102] = 1
        passable[48:72, 82:102] = 0
        revealed[52:55, 72:82] = 1
        passable[52:55, 72:82] = 0
        revealed[66:69, 72:82] = 1
        passable[66:69, 72:82] = 0

        roads = np.zeros((h, w), dtype=np.uint8)
        dist = compute_geodesic_distance(passable & revealed, roads, (60, 60))
        fog = (1 - revealed).astype(np.float32)

        prob = np.zeros((h, w), dtype=np.float32)
        prob[56:64, 104:112] = 0.85  # peak behind revealed chasm east of peninsula
        prob[16:24, 56:64] = 0.80    # peak in open fog north of side fork

        fa_x, fa_z = tile_to_world(80, 60, w, h)
        fb_x, fb_z = tile_to_world(60, 48, w, h)
        frontiers = [
            {"x": fa_x, "z": fa_z, "heading_x": 1.0, "heading_z": 0.0},
            {"x": fb_x, "z": fb_z, "heading_x": 0.0, "heading_z": -1.0},
        ]

        ranked = rank_frontiers_for_target(
            prob,
            fog,
            dist,
            (60, 60),
            frontiers,
            width=w,
            height=h,
            passable=passable,
            revealed=revealed,
        )
        self.assertEqual(len(ranked), 2)
        # Open side fork (index 1) MUST beat chasm-facing dead-end peninsula (index 0)
        self.assertEqual(ranked[0]["index"], 1)
        peninsula = next(r for r in ranked if r["index"] == 0)
        side_fork = next(r for r in ranked if r["index"] == 1)
        self.assertGreater(peninsula["void_crossed"], 0.25)
        self.assertEqual(side_fork["void_crossed"], 0.0)
        self.assertGreater(peninsula["backtrack_risk"], side_fork["backtrack_risk"])
        self.assertIn("void gap", peninsula["rationale"])
        # Verify rich Agent-summary metadata keys
        for item in ranked:
            for key in ("x", "z", "dir", "dist", "score", "walk_tiles", "backtrack_risk", "branch_id", "rationale"):
                self.assertIn(key, item)
        self.assertEqual(peninsula["dir"], "E")
        self.assertEqual(side_fork["dir"], "S")

        # Explored-branch decay: marking the winning north branch as visited/exhausted flips preference cleanly
        bid_north = side_fork["branch_id"]
        self.assertEqual(bid_north, branch_id_for_world(fb_x, fb_z))
        # Equal symmetric open peaks to isolate dead-branch decay cleanly
        sym_pass = np.ones((h, w), dtype=np.uint8)
        sym_rev = np.zeros((h, w), dtype=np.uint8)
        sym_rev[46:75, 46:75] = 1
        sym_dist = compute_geodesic_distance(sym_pass & sym_rev, roads, (60, 60))
        sym_fog = (1 - sym_rev).astype(np.float32)
        sym_prob = np.zeros((h, w), dtype=np.float32)
        sym_prob[56:64, 96:104] = 0.80  # east peak
        sym_prob[56:64, 16:24] = 0.80   # west peak
        fe_x, fe_z = tile_to_world(73, 60, w, h)
        fw_x, fw_z = tile_to_world(47, 60, w, h)
        sym_frontiers = [{"x": fe_x, "z": fe_z}, {"x": fw_x, "z": fw_z}]

        before_decay = rank_frontiers_for_target(
            sym_prob, sym_fog, sym_dist, (60, 60), sym_frontiers, width=w, height=h, passable=sym_pass, revealed=sym_rev
        )
        self.assertAlmostEqual(before_decay[0]["score"], before_decay[1]["score"], delta=0.05)

        after_decay = rank_frontiers_for_target(
            sym_prob,
            sym_fog,
            sym_dist,
            (60, 60),
            sym_frontiers,
            width=w,
            height=h,
            passable=sym_pass,
            revealed=sym_rev,
            visited_branches=[{"x": fe_x, "z": fe_z, "visits": 2, "exhausted": True}],
        )
        self.assertEqual(after_decay[0]["index"], 1, "unvisited west fork must beat decayed east branch")
        decayed_east = next(r for r in after_decay if r["index"] == 0)
        self.assertGreaterEqual(decayed_east["branch_decay"], 0.15)
        self.assertLess(decayed_east["branch_decay"], 0.40)
        self.assertIn("explored decay", decayed_east["rationale"])

        # select_alternative_frontiers deduplicates clustered points on the same branch
        clustered = [
            {"index": 0, "x": 100.0, "z": 0.0, "score": 10.0, "branch_id": "b:1:0"},
            {"index": 1, "x": 108.0, "z": 4.0, "score": 9.8, "branch_id": "b:1:0"},
            {"index": 2, "x": -120.0, "z": 10.0, "score": 6.0, "branch_id": "b:-2:0"},
            {"index": 3, "x": 0.0, "z": 140.0, "score": 5.0, "branch_id": "b:0:1"},
        ]
        alts = select_alternative_frontiers(clustered, max_items=3)
        self.assertEqual([a["index"] for a in alts], [0, 2, 3])

    def test_serve_pure_v3_channels_aliases_and_no_v2_fallback(self) -> None:
        # Both v2 (MobileUNet) and v3 taxonomy hashes remain deterministic and distinct.
        self.assertEqual(TAXONOMY_HASH, "3ad1b680272899b5")
        self.assertEqual(TAXONOMY_HASH_V3, "f45853067b132027")

        # Pure v3 server MUST NOT load legacy v2 surface_unet.pt checkpoints!
        with tempfile.TemporaryDirectory() as v2_td:
            v2_model = MapUNet(
                cont_channels=6 + len(SURFACE_POIS),
                num_biomes=len(SURFACE_BIOMES),
                num_pois=len(SURFACE_POIS),
                channels=(8, 16, 32, 48, 64),
                bottleneck_layers=1,
            )
            save_checkpoint(Path(v2_td) / "surface_unet.pt", v2_model, "surface", 1, {"val_loss": 1.0})
            v2_eng = MapPredictionEngine(model_dir=Path(v2_td), device="cpu")
            self.assertEqual(v2_eng.health()["loaded_shards"], [])
            with self.assertRaisesRegex(ValueError, "surface_unet_v3\\.pt"):
                v2_eng.predict({"shard": "surface", "revealed_tiles": [], "witnessed_pois": []})

        with tempfile.TemporaryDirectory() as td:
            s_model = MapUNet(
                cont_channels=6 + len(SURFACE_POIS_V3),
                num_biomes=len(SURFACE_BIOMES_V3),
                num_pois=len(SURFACE_POIS_V3),
                channels=(8, 16, 32, 48, 64),
                bottleneck_layers=1,
            )
            c_model = MapUNet(
                cont_channels=6 + len(CAVES_POIS_V3),
                num_biomes=len(CAVES_BIOMES_V3),
                num_pois=len(CAVES_POIS_V3),
                channels=(8, 16, 32, 48, 64),
                bottleneck_layers=1,
            )
            save_checkpoint_v3(Path(td) / "surface_unet_v3.pt", s_model, "surface", 29, {"val_loss": 0.51})
            save_checkpoint_v3(Path(td) / "caves_unet_v3.pt", c_model, "caves", 30, {"val_loss": 0.57})
            eng = MapPredictionEngine(model_dir=Path(td), device="cpu")
            health = eng.health()
            self.assertEqual(health["format_version"], 3)
            self.assertEqual(health["taxonomy_hash"], TAXONOMY_HASH_V3)
            self.assertEqual(health["loaded_shards"], ["caves", "surface"])

            # Surface v3 channels + aliases (forest subtypes, livingtree, mandrake, junkyard, terrarium, ocean POIs)
            s_res = eng.predict({
                "shard": "surface",
                "revealed_tiles": [[256, 256, 6, 1, 0], [257, 256, 6, 1, 0]],
                "witnessed_pois": [[256, 256, "livingtree"], [257, 256, "mandrake_planted"]],
                "player": {"x": 0.0, "z": 0.0},
                "frontiers": [{"x": 4.0, "z": 0.0}],
                "visited_branches": [{"x": 4.0, "z": 0.0, "visits": 2}],
                "targets": [
                    "pig village",
                    "livingtree",
                    "mandrake",
                    "scrappy werepig",
                    "terrarium",
                    "moonstone forest",
                    "mandrake forest",
                    "forest",
                    "crab king",
                    "pearl",
                    "moon quay",
                    "mangroves",
                ],
                "oracle_overlay": True,
            })
            self.assertEqual(s_res["backend"], "http")
            self.assertEqual(s_res["format_version"], 3)
            self.assertEqual(s_res["taxonomy_hash"], TAXONOMY_HASH_V3)
            self.assertEqual(s_res["predictions"]["pig village"]["channel"], "biome_pig_village")
            self.assertEqual(s_res["predictions"]["livingtree"]["channel"], "poi_livingtree")
            self.assertEqual(s_res["predictions"]["mandrake"]["channel"], "poi_mandrake")
            self.assertEqual(s_res["predictions"]["scrappy werepig"]["channel"], "poi_junkyard")
            self.assertEqual(s_res["predictions"]["terrarium"]["channel"], "poi_terrarium")
            self.assertEqual(s_res["predictions"]["moonstone forest"]["channel"], "biome_moonstone_forest")
            self.assertEqual(s_res["predictions"]["mandrake forest"]["channel"], "biome_mandrake_forest")
            self.assertEqual(s_res["predictions"]["forest"]["channel"], "biome_forest_all")
            self.assertEqual(s_res["predictions"]["crab king"]["channel"], "poi_crabking")
            self.assertEqual(s_res["predictions"]["pearl"]["channel"], "poi_pearl")
            self.assertEqual(s_res["predictions"]["moon quay"]["channel"], "poi_moon_quay")
            self.assertEqual(s_res["predictions"]["mangroves"]["channel"], "poi_mangroves")
            self.assertEqual(len(s_res["predictions"]["pig village"]["alternative_frontiers"]), 1)
            self.assertIsInstance(s_res["predictions"]["livingtree"]["heat"], list)

            # Caves v3 channels + aliases (labyrinth gateway, labyrinth approach, toadstool splits, ruins sub-biomes)
            c_res = eng.predict({
                "shard": "caves",
                "revealed_tiles": [[256, 256, 17, 1, 0], [257, 256, 17, 1, 0]],
                "witnessed_pois": [],
                "player": {"x": 0.0, "z": 0.0},
                "frontiers": [{"x": 4.0, "z": 0.0}],
                "targets": [
                    "labyrinth gateway",
                    "labyrinth approach",
                    "toadstool mud",
                    "toadstool cave",
                    "ruins sacred",
                    "ruins military",
                    "ruins wilds",
                    "ruins village",
                    "blue mushroom",
                    "ancient guardian",
                    "ancient altar",
                    "toadstool",
                ],
            })
            self.assertEqual(c_res["predictions"]["labyrinth gateway"]["channel"], "poi_labyrinth_gateway")
            self.assertEqual(c_res["predictions"]["labyrinth approach"]["channel"], "biome_labyrinth_approach")
            self.assertEqual(c_res["predictions"]["toadstool mud"]["channel"], "biome_toadstool_mud")
            self.assertEqual(c_res["predictions"]["toadstool cave"]["channel"], "biome_toadstool_cave")
            self.assertEqual(c_res["predictions"]["ruins sacred"]["channel"], "biome_ruins_sacred")
            self.assertEqual(c_res["predictions"]["ruins military"]["channel"], "biome_ruins_military")
            self.assertEqual(c_res["predictions"]["ruins wilds"]["channel"], "biome_ruins_wilds")
            self.assertEqual(c_res["predictions"]["ruins village"]["channel"], "biome_ruins_village")
            self.assertEqual(c_res["predictions"]["blue mushroom"]["channel"], "biome_blue_mushtree")
            self.assertEqual(c_res["predictions"]["ancient guardian"]["channel"], "poi_ancient_guardian")
            self.assertEqual(c_res["predictions"]["ancient altar"]["channel"], "poi_ancient_altar")
            self.assertEqual(c_res["predictions"]["toadstool"]["channel"], "poi_toadstool")

            # Bounds validation on visited_branches
            with self.assertRaisesRegex(ValueError, "visited_branches"):
                eng.predict({
                    "shard": "caves",
                    "revealed_tiles": [],
                    "witnessed_pois": [],
                    "visited_branches": [{"x": 0.0, "z": 0.0}] * (MAX_VISITED_BRANCHES + 1),
                    "targets": ["biome_mud"],
                })
            with self.assertRaisesRegex(ValueError, "visited_branches"):
                eng.predict({
                    "shard": "caves",
                    "revealed_tiles": [],
                    "witnessed_pois": [],
                    "visited_branches": [{"visits": 1}],
                    "targets": ["biome_mud"],
                })


if __name__ == "__main__":
    unittest.main()
