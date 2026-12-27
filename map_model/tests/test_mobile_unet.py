"""Unit & DST Lua 5.1.4 parity tests for `MobileUNet` and `export_lua`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from map_model.export_lua import export_mobile_unet_to_lua, verify_lua_bundle_in_dst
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
    TILE_VOCAB_SIZE,
)
from map_model.unet import count_parameters


def _has_dst_bin() -> bool:
    try:
        resolve_dst_server_bin()
        return True
    except FileNotFoundError:
        return False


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
            res = verify_lua_bundle_in_dst(m, out_lua, budget_ms=1.5, port=11016)
            self.assertEqual(res["lua_version"], "Lua 5.1")
            self.assertFalse(res["has_jit"])
            self.assertEqual(res["sliced_vs_sync_err"], 0.0)
            self.assertLess(res["biome_max_err"], 1e-4)
            self.assertLess(res["poi_max_err"], 1e-4)
            self.assertEqual(res["poi_argmax_match"], res["poi_channels"])
            self.assertLess(res["ram_mb"], 35.0)
            self.assertLessEqual(res["gc_sync_kb"], 4.0)
            self.assertLessEqual(res["p95_slice_ms"], 3.0)
            self.assertLessEqual(res["max_slice_ms"], 4.0)


if __name__ == "__main__":
    unittest.main()
