"""Lua-Native Depthwise-Separable `MobileUNet-64` & 9.76M Teacher Knowledge Distillation + QAT.

Designed specifically for pure-Lua 5.1.4 `int8 RK` coroutine-sliced inference inside
Don't Starve Together (`<= 3 ms/frame`, `< 35 MB` RAM, `< 250 KB` zipped for both shards,
zero external processes / zero IPC lag):

- Operates on a `64x64` (`8x8`-tile pooled = `32x32` world-unit) map grid derived from the
  exact zero-leakage `512x512` client-revealed inputs (`avg_pool(8)` for dense revealed/land/void
  fractions and tile embeddings; `max_pool(8)` for sparse roads, spawn, player, and witnessed POIs).
- 4-stage Depthwise-Separable (`DW 3x3` + `PW 1x1`) UNet (`channels=(24, 32, 48, 64)`,
  `2` blocks/stage, linear residuals when `in_ch == out_ch`) + 2-layer 2D Global Self-Attention
  at the `8x8` bottleneck (`64` tokens, `d=64`, `4` heads, 2D sinusoidal positional embeddings).
- Foldable `BatchNorm2d` during FP32 warm-up (`fold_bn()` merges BN algebraically into conv
  weights/biases with zero runtime overhead in Lua), followed by hardware-exact per-output-channel
  symmetric `int8` STE QAT (`set_fake_int8(True)`) matching compiled Lua `int8 RK` bytecode.
- Multi-view 9.76M teacher Knowledge Distillation (dense spatial soft-target BCE + SoftDice +
  peak-preserving `0.5*mean + 0.5*max` POI KD + spatial fog-distribution KL + ground-truth loss).

Usage:
  .local/venv/bin/python -m map_model.mobile_unet train \\
      --shard surface \\
      --teacher .local/map_model/surface_unet.pt \\
      --out .local/map_model/surface_mobile_unet.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ._lifecycle import arm_parent_exit_watchdog
from .fog_sim import DSTMapDataset
from .taxonomy import PAD_SIZE, TAXONOMY_HASH, TILE_VOCAB_SIZE, get_shard_spec
from .train import (
    DEFAULT_DATASET_DIR,
    DEFAULT_MODEL_DIR,
    PoiTargetSmoother,
    _configure_cuda_device,
    _sanitize_history_row,
    evaluate_fog_metrics,
    load_checkpoint as load_teacher_checkpoint,
    make_lr_lambda,
    select_device,
    supports_bf16,
)
from .unet import count_parameters

MOBILE_UNET_KIND = "mobile_unet"
DEFAULT_GRID_SIZE = 64
DEFAULT_CHANNELS: Tuple[int, int, int, int] = (24, 32, 48, 64)


# ---------------------------------------------------------------------------
# Hardware-Exact Per-Row Symmetric `int8` STE Fake-Quantization
# ---------------------------------------------------------------------------


def quantize_rowwise_int8_tensors(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-row `int8` quantization: `q in [-127, 127]`, `scale > 0`."""
    w2d = w.detach().float().reshape(w.shape[0], -1)
    max_abs = w2d.abs().amax(dim=1)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.round(w2d / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(w.shape), scale


def fake_quant_rowwise_int8(w: torch.Tensor) -> torch.Tensor:
    """STE per-output-row symmetric `int8` fake quantization matching Lua `int8 RK` bytecode."""
    q, scale = quantize_rowwise_int8_tensors(w)
    w_q = q.to(dtype=w.dtype) * scale.to(dtype=w.dtype).view(-1, *([1] * (w.ndim - 1)))
    return w + (w_q - w).detach()


class QEmbedding(nn.Embedding):
    """Embedding table with strict `padding_idx=0` zeroing and optional per-row `int8` STE QAT."""

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int = 0) -> None:
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.fake_int8: bool = False

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if self.fake_int8 else self.weight
        if self.padding_idx is not None:
            mask = torch.ones((w.shape[0], 1), dtype=w.dtype, device=w.device)
            mask[self.padding_idx, 0] = 0.0
            w = w * mask
        if dtype is not None and w.dtype != dtype:
            w = w.to(dtype=dtype)
        return w

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(idx, self.effective_weight())


class QConv2d(nn.Conv2d):
    """Conv2d (both `1x1` PW and `3x3` DW) with optional per-output-channel `int8` STE QAT."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.fake_int8: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if self.fake_int8 else self.weight
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QLinear(nn.Linear):
    """Linear layer with optional per-output-row symmetric `int8` STE QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.fake_int8: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if self.fake_int8 else self.weight
        return F.linear(x, w, self.bias)


# ---------------------------------------------------------------------------
# MobileUNet-64 Building Blocks
# ---------------------------------------------------------------------------


class ConvBNAct(nn.Module):
    """Conv2d + foldable BatchNorm2d + optional ReLU (folds to pure Conv2d+ReLU for QAT/Lua)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int,
        padding: int = 0,
        groups: int = 1,
        act: bool = True,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv = QConv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            padding=padding,
            groups=groups,
            bias=True,
        )
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_ch) if use_bn else None
        self.act = bool(act)

    @torch.no_grad()
    def fold_bn(self) -> None:
        """Algebraically absorb BatchNorm2d into `conv.weight` and `conv.bias` (exact inference parity)."""
        if self.bn is None:
            return
        bn = self.bn
        w = self.conv.weight.detach().float()
        b = (
            self.conv.bias.detach().float()
            if self.conv.bias is not None
            else torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
        )
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = bn.weight.detach().float()
        beta = bn.bias.detach().float()
        scale = gamma / torch.sqrt(var + float(bn.eps))
        w_fused = w * scale.view(-1, 1, 1, 1)
        b_fused = beta + (b - mean) * scale
        self.conv.weight.copy_(w_fused.to(dtype=self.conv.weight.dtype))
        if self.conv.bias is None:
            self.conv.bias = nn.Parameter(b_fused.to(dtype=self.conv.weight.dtype))
        else:
            self.conv.bias.copy_(b_fused.to(dtype=self.conv.bias.dtype))
        self.bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.bn is not None:
            y = self.bn(y)
        if self.act:
            y = F.relu(y)
        return y


class DWSepBlock(nn.Module):
    """Depthwise `3x3` + ReLU + Pointwise `1x1` (+ residual add when `in_ch == out_ch`)."""

    def __init__(self, in_ch: int, out_ch: int, *, use_bn: bool = True) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.use_res = self.in_ch == self.out_ch
        self.dw = ConvBNAct(
            self.in_ch,
            self.in_ch,
            kernel_size=3,
            padding=1,
            groups=self.in_ch,
            act=True,
            use_bn=use_bn,
        )
        self.pw = ConvBNAct(
            self.in_ch,
            self.out_ch,
            kernel_size=1,
            padding=0,
            groups=1,
            act=(not self.use_res),
            use_bn=use_bn,
        )

    def fold_bn(self) -> None:
        self.dw.fold_bn()
        self.pw.fold_bn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw(x))
        if self.use_res:
            return x + h
        return h


class MobileAttnLayer(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + ReLU FFN with `int8` QAT (1:1 Lua parity)."""

    def __init__(self, dim: int, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.ffn_mult = int(ffn_mult)

        self.norm1 = nn.LayerNorm(self.dim, eps=1e-5)
        self.qkv = QLinear(self.dim, 3 * self.dim, bias=True)
        self.out_proj = QLinear(self.dim, self.dim, bias=True)
        self.norm2 = nn.LayerNorm(self.dim, eps=1e-5)
        self.ff1 = QLinear(self.dim, self.dim * self.ffn_mult, bias=True)
        self.ff2 = QLinear(self.dim * self.ffn_mult, self.dim, bias=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        h = self.norm1(tokens)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, NH, N, HD]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        weights = F.softmax(scores.float(), dim=-1).to(dtype=v.dtype)
        attn_out = torch.matmul(weights, v).transpose(1, 2).reshape(b, n, d)

        tokens = tokens + self.out_proj(attn_out)
        tokens = tokens + self.ff2(F.relu(self.ff1(self.norm2(tokens))))
        return tokens


class MobileBottleneckAttention(nn.Module):
    """2D global self-attention over the `8x8` (`64`-token) bottleneck feature map."""

    def __init__(self, dim: int, num_heads: int = 4, num_layers: int = 2, ffn_mult: int = 2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.ffn_mult = int(ffn_mult)
        self.layers = nn.ModuleList(
            [MobileAttnLayer(self.dim, num_heads=self.num_heads, ffn_mult=self.ffn_mult) for _ in range(self.num_layers)]
        )
        self.norm = nn.LayerNorm(self.dim, eps=1e-5)

    @staticmethod
    def pos_embed_2d(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = dim // 2
        quarter = half // 2
        omega = torch.exp(
            torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(quarter, 1))
        )
        ys = torch.arange(h, device=device, dtype=torch.float32)[:, None] * omega[None, :]
        xs = torch.arange(w, device=device, dtype=torch.float32)[:, None] * omega[None, :]
        emb_y = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1)  # [H, half]
        emb_x = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1)  # [W, half]
        emb = torch.cat(
            [
                emb_y[:, None, :].expand(h, w, half),
                emb_x[None, :, :].expand(h, w, half),
            ],
            dim=-1,
        )
        return emb.reshape(1, h * w, dim).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        tokens = tokens + self.pos_embed_2d(h, w, c, x.device, tokens.dtype)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.norm(tokens)
        return tokens.transpose(1, 2).reshape(b, c, h, w)


# ---------------------------------------------------------------------------
# Input Pooling (`512x512 -> 64x64`) & `MobileUNet`
# ---------------------------------------------------------------------------


def pool_cont_to_grid(cont_feats: torch.Tensor, stride: int) -> torch.Tensor:
    """Downsample `512x512` `cont_feats` to `64x64`: avg for revealed/land/void, max for sparse signals."""
    if stride == 1:
        return cont_feats
    dense = F.avg_pool2d(cont_feats[:, :3], kernel_size=stride, stride=stride)
    sparse = F.max_pool2d(cont_feats[:, 3:], kernel_size=stride, stride=stride)
    return torch.cat([dense, sparse], dim=1)


def compute_tile_vocab_counts(
    tile_vocab: torch.Tensor,
    stride: int,
    vocab_size: int = TILE_VOCAB_SIZE,
) -> torch.Tensor:
    """Compute exact integer per-cell tile histogram `uint8[B, V, H/stride, W/stride]` (`0..stride^2`)."""
    b, h, w = tile_vocab.shape
    gh, gw = h // stride, w // stride
    # Reshape [B, gh, stride, gw, stride] -> [B, gh, gw, stride*stride]
    blocks = tile_vocab.reshape(b, gh, stride, gw, stride).permute(0, 1, 3, 2, 4).reshape(b, gh * gw, stride * stride)
    counts = torch.zeros((b, gh * gw, vocab_size), dtype=torch.int32, device=tile_vocab.device)
    ones = torch.ones_like(blocks, dtype=torch.int32)
    counts.scatter_add_(2, blocks.clamp(0, vocab_size - 1), ones)
    return counts.transpose(1, 2).reshape(b, vocab_size, gh, gw).to(torch.uint8)


class MobileUNet(nn.Module):
    """Depthwise-Separable `MobileUNet-64` for pure-Lua 5.1.4 DST map prediction."""

    def __init__(
        self,
        *,
        cont_channels: int,
        num_biomes: int,
        num_pois: int,
        grid_size: int = DEFAULT_GRID_SIZE,
        tile_vocab_size: int = TILE_VOCAB_SIZE,
        tile_embed_dim: int = 8,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        blocks_per_stage: int = 2,
        bottleneck_layers: int = 2,
        num_heads: int = 4,
        ffn_mult: int = 2,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        chs = tuple(int(c) for c in channels)
        if len(chs) < 2:
            raise ValueError(f"channels must have >= 2 stages, got {chs}")
        if PAD_SIZE % int(grid_size) != 0:
            raise ValueError(f"PAD_SIZE={PAD_SIZE} must be divisible by grid_size={grid_size}")
        if int(grid_size) % (2 ** (len(chs) - 1)) != 0:
            raise ValueError(f"grid_size={grid_size} must be divisible by 2^{len(chs)-1}")

        self.cont_channels = int(cont_channels)
        self.num_biomes = int(num_biomes)
        self.num_pois = int(num_pois)
        self.grid_size = int(grid_size)
        self.input_stride = PAD_SIZE // self.grid_size
        self.tile_vocab_size = int(tile_vocab_size)
        self.tile_embed_dim = int(tile_embed_dim)
        self.channels = chs
        self.blocks_per_stage = int(blocks_per_stage)
        self.bottleneck_layers = int(bottleneck_layers)
        self.num_heads = int(num_heads)
        self.ffn_mult = int(ffn_mult)
        self.bn_folded = not bool(use_bn)

        self.tile_emb = QEmbedding(self.tile_vocab_size, self.tile_embed_dim, padding_idx=0)
        in_ch = self.cont_channels + self.tile_embed_dim

        self.stem = ConvBNAct(in_ch, chs[0], kernel_size=1, padding=0, groups=1, act=True, use_bn=use_bn)

        # Encoder stages
        self.enc_stages = nn.ModuleList()
        cur_c = chs[0]
        for c_out in chs:
            stage = nn.ModuleList()
            for _ in range(self.blocks_per_stage):
                stage.append(DWSepBlock(cur_c, c_out, use_bn=use_bn))
                cur_c = c_out
            self.enc_stages.append(stage)

        # Global 2D Self-Attention Bottleneck at (grid_size // 2^(n-1))
        self.bot_attn = MobileBottleneckAttention(
            chs[-1],
            num_heads=self.num_heads,
            num_layers=self.bottleneck_layers,
            ffn_mult=self.ffn_mult,
        )

        # Decoder stages (from n-2 down to 0, stored in decoding order!)
        self.dec_stages = nn.ModuleList()
        for s_idx in range(len(chs) - 2, -1, -1):
            c_skip = chs[s_idx]
            c_in = cur_c + c_skip
            stage = nn.ModuleList()
            for b_idx in range(self.blocks_per_stage):
                stage.append(DWSepBlock(c_in if b_idx == 0 else c_skip, c_skip, use_bn=use_bn))
            self.dec_stages.append(stage)
            cur_c = c_skip

        # Dual 1x1 output heads
        self.biome_head = QConv2d(chs[0], self.num_biomes, kernel_size=1, bias=True)
        self.poi_head = QConv2d(chs[0], self.num_pois, kernel_size=1, bias=True)
        nn.init.constant_(self.poi_head.bias, -3.0)

        self.config: Dict[str, Any] = self.config_dict()

    def config_dict(self) -> Dict[str, Any]:
        return {
            "kind": MOBILE_UNET_KIND,
            "cont_channels": self.cont_channels,
            "num_biomes": self.num_biomes,
            "num_pois": self.num_pois,
            "grid_size": self.grid_size,
            "tile_vocab_size": self.tile_vocab_size,
            "tile_embed_dim": self.tile_embed_dim,
            "channels": list(self.channels),
            "blocks_per_stage": self.blocks_per_stage,
            "bottleneck_layers": self.bottleneck_layers,
            "num_heads": self.num_heads,
            "ffn_mult": self.ffn_mult,
            "bn_folded": self.bn_folded,
        }

    def fold_bn(self) -> None:
        """Fold all BatchNorm2d layers algebraically into Conv2d weights/biases."""
        if self.bn_folded:
            return
        was_training = self.training
        self.eval()
        self.stem.fold_bn()
        for stage in self.enc_stages:
            for blk in stage:
                blk.fold_bn()
        for stage in self.dec_stages:
            for blk in stage:
                blk.fold_bn()
        self.bn_folded = True
        self.config["bn_folded"] = True
        if was_training:
            self.train()

    def set_fake_int8(self, enabled: bool) -> None:
        flag = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, (QConv2d, QLinear, QEmbedding)):
                mod.fake_int8 = flag

    def is_fake_int8(self) -> bool:
        return bool(self.poi_head.fake_int8)

    def encode_grid(self, tile_vocab: torch.Tensor, cont_feats: torch.Tensor) -> torch.Tensor:
        """Downsample `512x512` `(tile_vocab, cont_feats)` -> `[B, C_in, 64, 64]` exact grid tensor."""
        stride = tile_vocab.shape[-1] // self.grid_size
        if tile_vocab.shape[-1] != tile_vocab.shape[-2] or tile_vocab.shape[-1] % self.grid_size != 0:
            raise ValueError(
                f"Expected square input divisible by grid_size={self.grid_size}, got {tuple(tile_vocab.shape)}"
            )
        cont_g = pool_cont_to_grid(cont_feats, stride)
        emb_full = self.tile_emb(tile_vocab).permute(0, 3, 1, 2).to(dtype=cont_feats.dtype)
        emb_g = F.avg_pool2d(emb_full, kernel_size=stride, stride=stride) if stride > 1 else emb_full
        return torch.cat([cont_g, emb_g], dim=1)

    def encode_from_prepooled(self, tile_counts: torch.Tensor, cont_grid: torch.Tensor) -> torch.Tensor:
        """Exact `encode_grid` equivalent from cached `uint8[B, V, 64, 64]` tile counts + `cont_grid`."""
        denom = float(self.input_stride * self.input_stride)
        w_emb = self.tile_emb.effective_weight(dtype=cont_grid.dtype)  # [V, E]
        # [B, V, H, W] x [V, E] -> [B, E, H, W]
        fracs = tile_counts.to(dtype=cont_grid.dtype) * (1.0 / denom)
        emb_g = torch.einsum("bvhw,ve->behw", fracs, w_emb)
        return torch.cat([cont_grid, emb_g], dim=1)

    def forward_grid(self, x_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `64x64` core MobileUNet forward pass (1:1 identical to pure-Lua 5.1.4 export)."""
        x = self.stem(x_grid)
        skips: List[torch.Tensor] = []
        n_stages = len(self.enc_stages)
        for s_idx, stage in enumerate(self.enc_stages):
            for blk in stage:
                x = blk(x)
            skips.append(x)
            if s_idx < n_stages - 1:
                x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = self.bot_attn(x)

        for d_idx, stage in enumerate(self.dec_stages):
            skip = skips[n_stages - 2 - d_idx]
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = torch.cat([x, skip], dim=1)
            for blk in stage:
                x = blk(x)

        return self.biome_head(x), self.poi_head(x)

    def forward_prepooled(
        self, tile_counts: torch.Tensor, cont_grid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_grid(self.encode_from_prepooled(tile_counts, cont_grid))

    def forward(
        self, tile_vocab: torch.Tensor, cont_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Drop-in `512x512` compatible forward pass for `eval_travel.py` and `evaluate_fog_metrics`."""
        x_grid = self.encode_grid(tile_vocab, cont_feats)
        b_grid, p_grid = self.forward_grid(x_grid)
        out_hw = tile_vocab.shape[-2:]
        if b_grid.shape[-2:] != out_hw:
            b_full = F.interpolate(b_grid, size=out_hw, mode="bilinear", align_corners=False)
            p_full = F.interpolate(p_grid, size=out_hw, mode="bilinear", align_corners=False)
            return b_full, p_full
        return b_grid, p_grid


# ---------------------------------------------------------------------------
# Checkpoint Save / Load (Schema- & Taxonomy-Locked)
# ---------------------------------------------------------------------------


def save_mobile_checkpoint(
    path: str | Path,
    model: MobileUNet,
    shard: str,
    epoch: int,
    metrics: Dict[str, float],
    *,
    teacher_info: Optional[Dict[str, Any]] = None,
) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    spec = get_shard_spec(shard)
    payload: Dict[str, Any] = {
        "kind": MOBILE_UNET_KIND,
        "shard": spec.shard,
        "taxonomy_hash": TAXONOMY_HASH,
        "pad_size": PAD_SIZE,
        "biomes": list(spec.biomes),
        "pois": list(spec.pois),
        "model_config": model.config_dict(),
        "fake_int8": model.is_fake_int8(),
        "epoch": int(epoch),
        "metrics": dict(metrics),
        "teacher_info": dict(teacher_info or {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp = dest.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(dest)


def load_mobile_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    expected_shard: Optional[str] = None,
) -> Tuple[MobileUNet, Dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("kind") != MOBILE_UNET_KIND:
        raise ValueError(f"Checkpoint {path} is not a {MOBILE_UNET_KIND!r} checkpoint.")
    if ckpt.get("taxonomy_hash") != TAXONOMY_HASH:
        raise ValueError(
            f"Checkpoint taxonomy_hash {ckpt.get('taxonomy_hash')!r} != current {TAXONOMY_HASH!r}"
        )
    if int(ckpt.get("pad_size", -1)) != PAD_SIZE:
        raise ValueError(f"Checkpoint pad_size {ckpt.get('pad_size')!r} != current {PAD_SIZE!r}")
    shard = str(ckpt.get("shard", ""))
    spec = get_shard_spec(shard)
    if expected_shard is not None and spec.shard != expected_shard:
        raise ValueError(f"Checkpoint {path} is for shard {spec.shard!r}, expected {expected_shard!r}.")
    if tuple(ckpt.get("biomes", ())) != spec.biomes or tuple(ckpt.get("pois", ())) != spec.pois:
        raise ValueError(f"Checkpoint {path} channel ordering does not match {spec.shard!r} taxonomy.")
    cfg = ckpt["model_config"]
    if (
        int(cfg["num_biomes"]) != len(spec.biomes)
        or int(cfg["num_pois"]) != len(spec.pois)
        or int(cfg["cont_channels"]) != 6 + len(spec.pois)
        or int(cfg["tile_vocab_size"]) != TILE_VOCAB_SIZE
    ):
        raise ValueError(f"Checkpoint {path} model_config dimensions mismatch {spec.shard!r}.")

    model = MobileUNet(
        cont_channels=int(cfg["cont_channels"]),
        num_biomes=int(cfg["num_biomes"]),
        num_pois=int(cfg["num_pois"]),
        grid_size=int(cfg["grid_size"]),
        tile_vocab_size=int(cfg["tile_vocab_size"]),
        tile_embed_dim=int(cfg["tile_embed_dim"]),
        channels=tuple(int(c) for c in cfg["channels"]),
        blocks_per_stage=int(cfg["blocks_per_stage"]),
        bottleneck_layers=int(cfg["bottleneck_layers"]),
        num_heads=int(cfg["num_heads"]),
        ffn_mult=int(cfg["ffn_mult"]),
        use_bn=(not bool(cfg.get("bn_folded", False))),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.set_fake_int8(bool(ckpt.get("fake_int8", False)))
    model.to(device)
    model.eval()
    return model, ckpt


def load_any_map_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    expected_shard: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load either a `MobileUNet` or a `MapUNet` checkpoint transparently."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and ckpt.get("kind") == MOBILE_UNET_KIND:
        return load_mobile_checkpoint(path, device=device, expected_shard=expected_shard)
    return load_teacher_checkpoint(path, device=device, expected_shard=expected_shard)


# ---------------------------------------------------------------------------
# Distillation Loss (Spatial Teacher Soft Targets + Fog Peak KL + Ground Truth)
# ---------------------------------------------------------------------------


def pool_targets_to_grid(
    t_biome_probs_512: torch.Tensor,
    t_poi_probs_512: torch.Tensor,
    gt_biome_512: torch.Tensor,
    gt_poi_smooth_512: torch.Tensor,
    valid_512: torch.Tensor,
    rev_512: torch.Tensor,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool 512x512 teacher & GT targets to 64x64 with peak-preserving `0.5*mean + 0.5*max` POI pooling."""
    if stride == 1:
        return t_biome_probs_512, t_poi_probs_512, gt_biome_512, gt_poi_smooth_512, valid_512, rev_512
    t_b = F.avg_pool2d(t_biome_probs_512, kernel_size=stride, stride=stride)
    # Match frontier_planner.py's exact 0.5*mean + 0.5*max pooling so sharp teacher POI peaks stay bright!
    t_p = 0.5 * F.avg_pool2d(t_poi_probs_512, kernel_size=stride, stride=stride) + 0.5 * F.max_pool2d(
        t_poi_probs_512, kernel_size=stride, stride=stride
    )
    gt_b = F.avg_pool2d(gt_biome_512, kernel_size=stride, stride=stride)
    gt_p = F.max_pool2d(gt_poi_smooth_512, kernel_size=stride, stride=stride)
    val_g = F.avg_pool2d(valid_512.unsqueeze(1), kernel_size=stride, stride=stride).squeeze(1)
    rev_g = F.avg_pool2d(rev_512.unsqueeze(1), kernel_size=stride, stride=stride).squeeze(1)
    return t_b, t_p, gt_b, gt_p, val_g, rev_g


def compute_distill_loss(
    s_biome_logits: torch.Tensor,
    s_poi_logits: torch.Tensor,
    t_biome_probs: torch.Tensor,
    t_poi_probs: torch.Tensor,
    gt_biome: torch.Tensor,
    gt_poi: torch.Tensor,
    valid_mask: torch.Tensor,
    revealed_mask: torch.Tensor,
    *,
    fog_weight: float = 4.0,
    kd_alpha: float = 0.70,
    poi_peak_boost: float = 6.0,
    spatial_kl_weight: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined Knowledge Distillation + Ground-Truth fog-weighted loss on the `64x64` grid."""
    unrevealed = (1.0 - revealed_mask).clamp(0.0, 1.0) * valid_mask
    spatial_w = valid_mask * (1.0 + (fog_weight - 1.0) * unrevealed)
    w_exp = spatial_w.unsqueeze(1)  # [B, 1, H, W]
    w_denom = w_exp.sum().clamp_min(1.0)

    s_b_f = s_biome_logits.float()
    s_p_f = s_poi_logits.float()
    t_b_f = t_biome_probs.float().clamp(1e-5, 1.0 - 1e-5)
    t_p_f = t_poi_probs.float().clamp(1e-5, 1.0 - 1e-5)
    gt_b_f = gt_biome.float().clamp(0.0, 1.0)
    gt_p_f = gt_poi.float().clamp(0.0, 1.0)

    # 1. Biome KD + GT (BCE + SoftDice)
    s_b_prob = torch.sigmoid(s_b_f)
    kd_b_bce = (F.binary_cross_entropy_with_logits(s_b_f, t_b_f, reduction="none") * w_exp).sum() / (
        w_denom * s_b_f.shape[1]
    )
    inter_kd = (s_b_prob * t_b_f * w_exp).sum(dim=(0, 2, 3))
    denom_kd = ((s_b_prob + t_b_f) * w_exp).sum(dim=(0, 2, 3)) + 1.0
    kd_b_dice = (1.0 - (2.0 * inter_kd + 1.0) / denom_kd).mean()

    gt_b_bce = (F.binary_cross_entropy_with_logits(s_b_f, gt_b_f, reduction="none") * w_exp).sum() / (
        w_denom * s_b_f.shape[1]
    )
    inter_gt = (s_b_prob * gt_b_f * w_exp).sum(dim=(0, 2, 3))
    denom_gt = ((s_b_prob + gt_b_f) * w_exp).sum(dim=(0, 2, 3)) + 1.0
    gt_b_dice = (1.0 - (2.0 * inter_gt + 1.0) / denom_gt).mean()

    biome_loss = kd_alpha * (kd_b_bce + 0.5 * kd_b_dice) + (1.0 - kd_alpha) * (gt_b_bce + 0.5 * gt_b_dice)

    # 2. POI KD (peak-boosted BCE matching teacher probabilities in fog & revealed regions)
    kd_p_raw = F.binary_cross_entropy_with_logits(s_p_f, t_p_f, reduction="none")
    kd_p_w = (1.0 + poi_peak_boost * t_p_f) * w_exp
    kd_p_bce = (kd_p_raw * kd_p_w).sum() / (w_denom * s_p_f.shape[1])

    # 3. POI Spatial Distribution KL over Unrevealed Fog (directly optimizes peak ranking!)
    fog_bool = (unrevealed > 0.25).unsqueeze(1)  # [B, 1, H, W]
    fog_f = fog_bool.to(dtype=torch.float32)
    b_sz, n_pois, gh, gw = s_p_f.shape
    n_cells = gh * gw
    fog_flat = fog_f.reshape(b_sz, 1, n_cells)
    t_mass = (t_p_f.reshape(b_sz, n_pois, n_cells) * fog_flat).clamp_min(0.0)
    t_sum = t_mass.sum(dim=-1, keepdim=True)
    active = (t_sum > 1e-3).squeeze(-1)  # [B, P]
    if active.any():
        t_dist = t_mass / t_sum.clamp_min(1e-6)
        s_masked = s_p_f.reshape(b_sz, n_pois, n_cells).masked_fill(fog_flat < 0.5, -1e9)
        s_log_dist = F.log_softmax(s_masked, dim=-1)
        # KL(t_dist || s_dist) = sum t_dist * (log(t_dist) - s_log_dist)
        kl_per_ch = (t_dist * (torch.log(t_dist.clamp_min(1e-8)) - s_log_dist)).sum(dim=-1)
        spatial_kl = (kl_per_ch * active.float()).sum() / active.float().sum().clamp_min(1.0)
    else:
        spatial_kl = s_p_f.new_tensor(0.0)

    # 4. Ground-Truth POI Focal BCE (keeps true target localization anchored even where teacher is uncertain)
    gt_p_raw = F.binary_cross_entropy_with_logits(s_p_f, gt_p_f, reduction="none")
    s_p_prob = torch.sigmoid(s_p_f)
    focal_mod = (gt_p_f - s_p_prob).abs().pow(2.0)
    pos_boost = 1.0 + 9.0 * gt_p_f
    gt_p_focal = (gt_p_raw * focal_mod * pos_boost * w_exp).sum() / (w_denom * s_p_f.shape[1])

    total = biome_loss + 3.0 * kd_p_bce + spatial_kl_weight * spatial_kl + 1.0 * gt_p_focal
    return total, {
        "total": float(total.detach().item()),
        "biome": float(biome_loss.detach().item()),
        "kd_poi_bce": float(kd_p_bce.detach().item()),
        "kd_poi_kl": float(spatial_kl.detach().item()),
        "gt_poi_focal": float(gt_p_focal.detach().item()),
    }


# ---------------------------------------------------------------------------
# Multi-View 9.76M Teacher Soft-Target Cache (Ultra-Fast MPS Distillation)
# ---------------------------------------------------------------------------


def build_or_load_kd_cache(
    *,
    cache_dir: Path,
    shard: str,
    train_paths: Sequence[Path],
    teacher_path: Path,
    views: int,
    grid_size: int,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 16,
    workers: int = 4,
) -> Path:
    """Precompute multi-view 9.76M teacher `64x64` soft-target memmap arrays (reused if intact)."""
    spec = get_shard_spec(shard)
    meta_path = cache_dir / "meta.json"
    teacher_model, teacher_ckpt = load_teacher_checkpoint(teacher_path, device=device, expected_shard=shard)
    teacher_epoch = int(teacher_ckpt.get("epoch", -1))
    n_maps = len(train_paths)
    n_total = n_maps * views
    expected_meta = {
        "shard": spec.shard,
        "taxonomy_hash": TAXONOMY_HASH,
        "grid_size": int(grid_size),
        "n_maps": n_maps,
        "views": int(views),
        "n_total": n_total,
        "teacher_epoch": teacher_epoch,
        "cont_channels": 6 + len(spec.pois),
        "num_biomes": len(spec.biomes),
        "num_pois": len(spec.pois),
        "tile_vocab_size": TILE_VOCAB_SIZE,
    }
    req_files = (
        "tile_counts.npy",
        "cont_64.npy",
        "t_biome_64.npy",
        "t_poi_64.npy",
        "gt_biome_64.npy",
        "gt_poi_64.npy",
        "valid_64.npy",
    )
    if meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing == expected_meta and all((cache_dir / f).is_file() for f in req_files):
                print(
                    f"[{shard}] Reusing existing KD cache at {cache_dir} "
                    f"({n_total:,d} views = {n_maps} maps x {views} fog masks, teacher ep={teacher_epoch})",
                    flush=True,
                )
                del teacher_model
                return cache_dir
        except (OSError, ValueError):
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    stride = PAD_SIZE // grid_size
    c_cont = 6 + len(spec.pois)
    n_b = len(spec.biomes)
    n_p = len(spec.pois)

    print(
        f"[{shard}] Generating {views}-view 9.76M teacher KD cache ({n_total:,d} samples @ {grid_size}x{grid_size}) "
        f"from teacher ep={teacher_epoch} -> {cache_dir}",
        flush=True,
    )
    t0 = time.monotonic()

    mm_tc = np.lib.format.open_memmap(
        cache_dir / "tile_counts.npy", mode="w+", dtype=np.uint8, shape=(n_total, TILE_VOCAB_SIZE, grid_size, grid_size)
    )
    mm_cf = np.lib.format.open_memmap(
        cache_dir / "cont_64.npy", mode="w+", dtype=np.float16, shape=(n_total, c_cont, grid_size, grid_size)
    )
    mm_tb = np.lib.format.open_memmap(
        cache_dir / "t_biome_64.npy", mode="w+", dtype=np.float16, shape=(n_total, n_b, grid_size, grid_size)
    )
    mm_tp = np.lib.format.open_memmap(
        cache_dir / "t_poi_64.npy", mode="w+", dtype=np.float16, shape=(n_total, n_p, grid_size, grid_size)
    )
    mm_gb = np.lib.format.open_memmap(
        cache_dir / "gt_biome_64.npy", mode="w+", dtype=np.float16, shape=(n_total, n_b, grid_size, grid_size)
    )
    mm_gp = np.lib.format.open_memmap(
        cache_dir / "gt_poi_64.npy", mode="w+", dtype=np.float16, shape=(n_total, n_p, grid_size, grid_size)
    )
    mm_vm = np.lib.format.open_memmap(
        cache_dir / "valid_64.npy", mode="w+", dtype=np.uint8, shape=(n_total, grid_size, grid_size)
    )

    smoother = PoiTargetSmoother(spec.poi_sigmas).to(device)
    teacher_model.eval()
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16 and device.type in ("mps", "cuda")
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    write_idx = 0
    with torch.no_grad():
        for v_idx in range(views):
            v_t0 = time.monotonic()
            # Deterministic distinct fog seed per view; D4 dihedral aug + POI dropout applied dynamically during training!
            view_seed = 100_000 + v_idx * 100_000
            ds = DSTMapDataset(train_paths, shard, augment=False, poi_obs_dropout=0.0, fixed_seed=view_seed)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                persistent_workers=False,
                pin_memory=False,
            )
            for b_idx, batch in enumerate(loader):
                tv = batch["tile_vocab"].to(device)
                cf = batch["cont_feats"].to(device)
                bt = batch["biome_target"].to(device)
                pt = smoother(batch["poi_target"].to(device))
                vm = batch["valid_mask"].to(device)
                rm = batch["revealed_mask"].to(device)

                with autocast_ctx:
                    tb_logits, tp_logits = teacher_model(tv, cf)

                tb_prob = torch.sigmoid(tb_logits.float())
                tp_prob = torch.sigmoid(tp_logits.float())
                tb_g, tp_g, gb_g, gp_g, vm_g, _ = pool_targets_to_grid(tb_prob, tp_prob, bt, pt, vm, rm, stride)
                cf_g = pool_cont_to_grid(cf, stride)
                # Compute exact tile counts on CPU (uint8 scatter is fast and avoids MPS int32 scatter quirks)
                tc_g = compute_tile_vocab_counts(batch["tile_vocab"], stride, TILE_VOCAB_SIZE)

                bsz = tv.shape[0]
                sl = slice(write_idx, write_idx + bsz)
                mm_tc[sl] = tc_g.numpy()
                mm_cf[sl] = cf_g.cpu().to(torch.float16).numpy()
                mm_tb[sl] = tb_g.cpu().to(torch.float16).numpy()
                mm_tp[sl] = tp_g.cpu().to(torch.float16).numpy()
                mm_gb[sl] = gb_g.cpu().to(torch.float16).numpy()
                mm_gp[sl] = gp_g.cpu().to(torch.float16).numpy()
                mm_vm[sl] = torch.round(vm_g.cpu() * float(stride * stride)).clamp(0, stride * stride).to(torch.uint8).numpy()
                write_idx += bsz

                if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(loader):
                    dt_v = time.monotonic() - v_t0
                    print(
                        f"  [{shard}] cache view {v_idx+1}/{views}: {write_idx}/{n_total} "
                        f"({dt_v:.1f}s, {(b_idx+1)*batch_size/max(dt_v,1e-3):.1f} maps/s)",
                        flush=True,
                    )

    for mm in (mm_tc, mm_cf, mm_tb, mm_tp, mm_gb, mm_gp, mm_vm):
        mm.flush()
    del mm_tc, mm_cf, mm_tb, mm_tp, mm_gb, mm_gp, mm_vm, teacher_model
    meta_path.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[{shard}] KD cache ready in {time.monotonic() - t0:.1f}s ({n_total:,d} samples).", flush=True)
    return cache_dir


class CachedKDDistillDataset(Dataset):
    """Fast `64x64` teacher-distillation dataset with dynamic 8-way D4 symmetry & POI obs dropout.

    Opens NumPy memmaps lazily per worker process so macOS/Windows `spawn` DataLoader workers
    never pickle multi-GB memmap arrays over IPC pipes.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        augment: bool = True,
        poi_obs_dropout: float = 0.25,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.n_total = int(meta["n_total"])
        self.grid_size = int(meta["grid_size"])
        self.stride_sq = float((PAD_SIZE // self.grid_size) ** 2)
        self.augment = bool(augment)
        self.poi_obs_dropout = float(poi_obs_dropout)
        self._mmaps: Optional[Dict[str, np.ndarray]] = None

    def _ensure_open(self) -> Dict[str, np.ndarray]:
        if self._mmaps is None:
            self._mmaps = {
                "tile_counts": np.load(self.cache_dir / "tile_counts.npy", mmap_mode="r"),
                "cont_64": np.load(self.cache_dir / "cont_64.npy", mmap_mode="r"),
                "t_biome_64": np.load(self.cache_dir / "t_biome_64.npy", mmap_mode="r"),
                "t_poi_64": np.load(self.cache_dir / "t_poi_64.npy", mmap_mode="r"),
                "gt_biome_64": np.load(self.cache_dir / "gt_biome_64.npy", mmap_mode="r"),
                "gt_poi_64": np.load(self.cache_dir / "gt_poi_64.npy", mmap_mode="r"),
                "valid_64": np.load(self.cache_dir / "valid_64.npy", mmap_mode="r"),
            }
        return self._mmaps

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_mmaps"] = None
        return state

    def __len__(self) -> int:
        return self.n_total

    @staticmethod
    def _d4(arr: np.ndarray, k_rot: int, flip_h: bool) -> np.ndarray:
        out = arr
        if k_rot:
            out = np.rot90(out, k=k_rot, axes=(-2, -1))
        if flip_h:
            out = np.flip(out, axis=-1)
        return np.ascontiguousarray(out)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        mm = self._ensure_open()
        tc = np.array(mm["tile_counts"][idx], copy=True)
        cf = np.array(mm["cont_64"][idx], dtype=np.float32, copy=True)
        tb = np.array(mm["t_biome_64"][idx], dtype=np.float32, copy=True)
        tp = np.array(mm["t_poi_64"][idx], dtype=np.float32, copy=True)
        gb = np.array(mm["gt_biome_64"][idx], dtype=np.float32, copy=True)
        gp = np.array(mm["gt_poi_64"][idx], dtype=np.float32, copy=True)
        vm = np.array(mm["valid_64"][idx], dtype=np.float32, copy=True) * (1.0 / self.stride_sq)

        if self.augment:
            rng = np.random.default_rng()
            if self.poi_obs_dropout > 0.0 and cf.shape[0] > 6:
                keep = (rng.random(cf[6:].shape) >= self.poi_obs_dropout).astype(np.float32)
                cf[6:] *= keep
            k_rot = int(rng.integers(0, 4))
            flip_h = bool(rng.integers(0, 2))
            if k_rot or flip_h:
                tc = self._d4(tc, k_rot, flip_h)
                cf = self._d4(cf, k_rot, flip_h)
                tb = self._d4(tb, k_rot, flip_h)
                tp = self._d4(tp, k_rot, flip_h)
                gb = self._d4(gb, k_rot, flip_h)
                gp = self._d4(gp, k_rot, flip_h)
                vm = self._d4(vm, k_rot, flip_h)

        return {
            "tile_counts": torch.from_numpy(tc),
            "cont_64": torch.from_numpy(cf),
            "t_biome_64": torch.from_numpy(tb),
            "t_poi_64": torch.from_numpy(tp),
            "gt_biome_64": torch.from_numpy(gb),
            "gt_poi_64": torch.from_numpy(gp),
            "valid_64": torch.from_numpy(vm),
            "rev_64": torch.from_numpy(cf[0].copy()),
        }


# ---------------------------------------------------------------------------
# Distillation + `fake_int8` QAT Training Loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def recalibrate_bn(
    model: MobileUNet,
    loader: DataLoader,
    device: torch.device,
    *,
    cached: bool = True,
    max_batches: int = 40,
) -> None:
    """Recompute exact cumulative FP32 BatchNorm2d running stats (prevents MPS BN drift before eval/fold)."""
    bn_mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_mods:
        return
    saved_momentums = [m.momentum for m in bn_mods]
    for m in bn_mods:
        m.reset_running_stats()
        m.momentum = None
    was_training = model.training
    model.train()
    try:
        for b_idx, batch in enumerate(loader):
            if cached:
                model.forward_prepooled(batch["tile_counts"].to(device), batch["cont_64"].to(device))
            else:
                model.forward_grid(model.encode_grid(batch["tile_vocab"].to(device), batch["cont_feats"].to(device)))
            if (b_idx + 1) >= max_batches:
                break
    finally:
        for m, mom in zip(bn_mods, saved_momentums):
            m.momentum = mom
        model.train(was_training)


def train_mobile_unet(args: argparse.Namespace) -> int:
    splits_file = args.dataset_dir / "splits.json"
    if not splits_file.is_file():
        raise FileNotFoundError(f"Missing {splits_file}")
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    if splits.get("taxonomy_hash") != TAXONOMY_HASH:
        raise ValueError(f"Splits taxonomy_hash {splits.get('taxonomy_hash')!r} != {TAXONOMY_HASH!r}")

    shard_dir = args.dataset_dir / args.shard
    train_paths = [shard_dir / name for name in splits[args.shard]["train"]]
    val_paths = [shard_dir / name for name in splits[args.shard]["val"]]
    if args.smoke:
        train_paths = train_paths[:16]
        val_paths = val_paths[:4]
        args.fp_epochs = 2
        args.qat_epochs = 2
        args.batch_size = min(args.batch_size, 4)
        args.cache_views = min(args.cache_views, 1)
        args.eval_every = 1

    device = select_device(args.device)
    _configure_cuda_device(device)
    use_bf16 = (not args.no_bf16) and supports_bf16(device)
    spec = get_shard_spec(args.shard)
    grid_size = int(args.grid_size)
    stride = PAD_SIZE // grid_size

    val_ds = DSTMapDataset(val_paths, args.shard, augment=False, poi_obs_dropout=0.0, fixed_seed=9001)
    val_loader = DataLoader(
        val_ds,
        batch_size=min(16, max(1, len(val_ds))),
        shuffle=False,
        num_workers=min(2, args.workers),
        persistent_workers=False,
        pin_memory=False,
    )
    smoother = PoiTargetSmoother(spec.poi_sigmas).to(device)

    teacher_path = args.teacher or (DEFAULT_MODEL_DIR / f"{args.shard}_unet.pt")
    teacher_model = None
    teacher_info: Dict[str, Any] = {"path": str(teacher_path)}

    if args.cache_views > 0:
        cache_dir = args.cache_dir or (args.out.parent / f"kd_cache_{args.shard}_g{grid_size}_v{args.cache_views}")
        build_or_load_kd_cache(
            cache_dir=cache_dir,
            shard=args.shard,
            train_paths=train_paths,
            teacher_path=teacher_path,
            views=args.cache_views,
            grid_size=grid_size,
            device=device,
            use_bf16=use_bf16,
            batch_size=args.teacher_batch_size,
            workers=args.workers,
        )
        cache_meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        teacher_info["teacher_epoch"] = cache_meta.get("teacher_epoch")
        teacher_info["cache_views"] = args.cache_views
        train_ds: Dataset = CachedKDDistillDataset(cache_dir, augment=True, poi_obs_dropout=0.25)
        recalib_ds: Dataset = CachedKDDistillDataset(cache_dir, augment=False, poi_obs_dropout=0.0)
    else:
        teacher_model, teacher_ckpt = load_teacher_checkpoint(teacher_path, device=device, expected_shard=args.shard)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        teacher_info["teacher_epoch"] = teacher_ckpt.get("epoch")
        teacher_info["cache_views"] = 0
        train_ds = DSTMapDataset(train_paths, args.shard, augment=True, poi_obs_dropout=0.25)
        recalib_ds = DSTMapDataset(train_paths, args.shard, augment=False, poi_obs_dropout=0.0, fixed_seed=7777)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=False,
        drop_last=len(train_ds) >= args.batch_size,
    )
    recalib_loader = DataLoader(
        recalib_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(2, args.workers),
        persistent_workers=False,
        pin_memory=False,
    )

    channels = tuple(int(c) for c in args.channels.split(","))
    model = MobileUNet(
        cont_channels=6 + len(spec.pois),
        num_biomes=len(spec.biomes),
        num_pois=len(spec.pois),
        grid_size=grid_size,
        tile_embed_dim=args.tile_embed_dim,
        channels=channels,
        blocks_per_stage=args.blocks_per_stage,
        bottleneck_layers=args.bottleneck_layers,
        num_heads=args.num_heads,
        use_bn=True,
    ).to(device)

    print(
        f"[{args.shard}] MobileUNet-{grid_size} params={count_parameters(model):,} "
        f"(channels={channels}, blks={args.blocks_per_stage}, bot_attn={args.bottleneck_layers}L) | "
        f"device={device} bf16={use_bf16} | samples={len(train_ds):,} bs={args.batch_size} "
        f"fp_ep={args.fp_epochs} qat_ep={args.qat_epochs}",
        flush=True,
    )

    history: List[Dict[str, Any]] = []
    hist_path = args.out.with_name(f"{args.shard}_mobile_history.json")
    fp_ckpt_path = args.out.with_name(f"{args.shard}_mobile_fp.pt")

    def _run_train_epoch(
        optimizer: torch.optim.Optimizer,
        epoch_label: str,
        enable_bf16: bool,
    ) -> Dict[str, float]:
        model.train()
        running = {"total": 0.0, "biome": 0.0, "kd_poi_bce": 0.0, "kd_poi_kl": 0.0, "gt_poi_focal": 0.0}
        n_steps = 0
        autocast_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
            if enable_bf16 and device.type in ("mps", "cuda")
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if args.cache_views > 0:
                tc = batch["tile_counts"].to(device)
                cf_g = batch["cont_64"].to(device)
                tb_g = batch["t_biome_64"].to(device)
                tp_g = batch["t_poi_64"].to(device)
                gb_g = batch["gt_biome_64"].to(device)
                gp_g = batch["gt_poi_64"].to(device)
                vm_g = batch["valid_64"].to(device)
                rm_g = batch["rev_64"].to(device)
                with autocast_ctx:
                    sb_logits, sp_logits = model.forward_prepooled(tc, cf_g)
                    loss, parts = compute_distill_loss(sb_logits, sp_logits, tb_g, tp_g, gb_g, gp_g, vm_g, rm_g)
            else:
                assert teacher_model is not None
                tv = batch["tile_vocab"].to(device)
                cf = batch["cont_feats"].to(device)
                bt = batch["biome_target"].to(device)
                pt = smoother(batch["poi_target"].to(device))
                vm = batch["valid_mask"].to(device)
                rm = batch["revealed_mask"].to(device)
                with torch.no_grad():
                    with autocast_ctx:
                        tb_logits, tp_logits = teacher_model(tv, cf)
                    tb_g, tp_g, gb_g, gp_g, vm_g, rm_g = pool_targets_to_grid(
                        torch.sigmoid(tb_logits.float()),
                        torch.sigmoid(tp_logits.float()),
                        bt,
                        pt,
                        vm,
                        rm,
                        stride,
                    )
                with autocast_ctx:
                    x_g = model.encode_grid(tv, cf)
                    sb_logits, sp_logits = model.forward_grid(x_g)
                    loss, parts = compute_distill_loss(sb_logits, sp_logits, tb_g, tp_g, gb_g, gp_g, vm_g, rm_g)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite distillation loss at {epoch_label}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Nonfinite grad_norm at {epoch_label}: {grad_norm.item()}")
            optimizer.step()
            for k, v in parts.items():
                running[k] += v
            n_steps += 1
        return {k: v / max(n_steps, 1) for k, v in running.items()}

    def _save_history() -> None:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = hist_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(hist_path)

    # ---- Phase 1: Pure-FP32 Knowledge Distillation (BN active; BF16 reserved for 9.76M teacher only) ----
    # Note: MobileUNet-64 is only 11 MMACs (DataLoader-bound on MPS), so pure FP32 matches BF16 speed
    # while eliminating MPS BF16 BatchNorm2d running-stat drift completely!
    best_fp_val = float("inf")
    if args.fp_epochs > 0:
        opt_fp = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched_fp = torch.optim.lr_scheduler.LambdaLR(
            opt_fp, lr_lambda=make_lr_lambda(args.fp_epochs, warmup_epochs=min(3, max(0, args.fp_epochs - 1)))
        )
        for ep in range(1, args.fp_epochs + 1):
            t0 = time.monotonic()
            lr_now = float(opt_fp.param_groups[0]["lr"])
            tr = _run_train_epoch(opt_fp, f"fp-ep{ep}", enable_bf16=False)
            sched_fp.step()
            dt = time.monotonic() - t0

            do_eval = (ep == 1) or (ep % args.eval_every == 0) or (ep == args.fp_epochs)
            val_metrics: Dict[str, float] = {}
            if do_eval:
                recalibrate_bn(model, recalib_loader, device, cached=(args.cache_views > 0), max_batches=40)
                val_metrics = evaluate_fog_metrics(model, val_loader, device, args.shard, smoother, use_bf16=False)
                if val_metrics["val_loss"] < best_fp_val:
                    best_fp_val = val_metrics["val_loss"]
                    save_mobile_checkpoint(fp_ckpt_path, model, args.shard, ep, val_metrics, teacher_info=teacher_info)
                peaks = " ".join(
                    f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
                    for k, v in val_metrics.items()
                    if k.startswith("peak_dist_")
                )
                print(
                    f"[{args.shard} FP] ep {ep:02d}/{args.fp_epochs} ({dt:.1f}s) lr={lr_now:.2e} "
                    f"kd={tr['total']:.4f} val={val_metrics['val_loss']:.4f} "
                    f"mIoU={val_metrics['fog_biome_miou']:.3f} {peaks}",
                    flush=True,
                )
            else:
                print(
                    f"[{args.shard} FP] ep {ep:02d}/{args.fp_epochs} ({dt:.1f}s) lr={lr_now:.2e} "
                    f"kd={tr['total']:.4f} (b={tr['biome']:.3f} p_bce={tr['kd_poi_bce']:.4f} kl={tr['kd_poi_kl']:.3f})",
                    flush=True,
                )
            history.append(_sanitize_history_row({"phase": "fp", "epoch": ep, "lr": lr_now, "sec": round(dt, 1), **tr, **val_metrics}))
            _save_history()

        if fp_ckpt_path.is_file():
            model, _ = load_mobile_checkpoint(fp_ckpt_path, device=device, expected_shard=args.shard)

    # ---- Phase 2: Exact BN Recalibration + BN Folding + Hardware-Exact `fake_int8=True` QAT ----
    recalibrate_bn(model, recalib_loader, device, cached=(args.cache_views > 0), max_batches=60)
    model.fold_bn()
    model.set_fake_int8(True)
    # Always verify baseline folded+int8 metrics before QAT steps
    init_qat_val = evaluate_fog_metrics(model, val_loader, device, args.shard, smoother, use_bf16=False)
    best_qat_val = float(init_qat_val["val_loss"])
    save_mobile_checkpoint(args.out, model, args.shard, args.fp_epochs, init_qat_val, teacher_info=teacher_info)
    init_peaks = " ".join(
        f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
        for k, v in init_qat_val.items()
        if k.startswith("peak_dist_")
    )
    print(
        f"[{args.shard} QAT-INIT] folded+fake_int8 val={best_qat_val:.4f} "
        f"mIoU={init_qat_val['fog_biome_miou']:.3f} {init_peaks} (params={count_parameters(model):,})",
        flush=True,
    )

    if args.qat_epochs > 0:
        opt_qat = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=1e-5)
        sched_qat = torch.optim.lr_scheduler.LambdaLR(
            opt_qat, lr_lambda=make_lr_lambda(args.qat_epochs, warmup_epochs=min(2, max(0, args.qat_epochs - 1)))
        )
        for q_ep in range(1, args.qat_epochs + 1):
            global_ep = args.fp_epochs + q_ep
            t0 = time.monotonic()
            lr_now = float(opt_qat.param_groups[0]["lr"])
            # Run QAT in exact FP32 so STE int8 rounding has full gradient precision
            tr = _run_train_epoch(opt_qat, f"qat-ep{q_ep}", enable_bf16=False)
            sched_qat.step()
            dt = time.monotonic() - t0

            do_eval = (q_ep == 1) or (q_ep % args.eval_every == 0) or (q_ep == args.qat_epochs)
            val_metrics = {}
            if do_eval:
                val_metrics = evaluate_fog_metrics(model, val_loader, device, args.shard, smoother, use_bf16=False)
                if val_metrics["val_loss"] < best_qat_val:
                    best_qat_val = float(val_metrics["val_loss"])
                    save_mobile_checkpoint(args.out, model, args.shard, global_ep, val_metrics, teacher_info=teacher_info)
                peaks = " ".join(
                    f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
                    for k, v in val_metrics.items()
                    if k.startswith("peak_dist_")
                )
                print(
                    f"[{args.shard} QAT] ep {q_ep:02d}/{args.qat_epochs} ({dt:.1f}s) lr={lr_now:.2e} "
                    f"kd={tr['total']:.4f} val={val_metrics['val_loss']:.4f} "
                    f"mIoU={val_metrics['fog_biome_miou']:.3f} {peaks}",
                    flush=True,
                )
            else:
                print(
                    f"[{args.shard} QAT] ep {q_ep:02d}/{args.qat_epochs} ({dt:.1f}s) lr={lr_now:.2e} "
                    f"kd={tr['total']:.4f}",
                    flush=True,
                )
            history.append(_sanitize_history_row({"phase": "qat", "epoch": global_ep, "lr": lr_now, "sec": round(dt, 1), **tr, **val_metrics}))
            _save_history()

    print(f"[{args.shard}] Best QAT val_loss={best_qat_val:.4f} saved to {args.out}", flush=True)
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MobileUNet-64 Distillation + fake_int8 QAT trainer.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="Distill 9.76M MapUNet teacher into MobileUNet-64 with fake_int8 QAT.")
    tr.add_argument("--shard", choices=("surface", "caves"), required=True)
    tr.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    tr.add_argument("--teacher", type=Path, default=None)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--cache-dir", type=Path, default=None)
    tr.add_argument("--cache-views", type=int, default=3, help="Number of precomputed teacher fog views (0=online).")
    tr.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    tr.add_argument("--channels", type=str, default="24,32,48,64")
    tr.add_argument("--blocks-per-stage", type=int, default=2)
    tr.add_argument("--bottleneck-layers", type=int, default=2)
    tr.add_argument("--num-heads", type=int, default=4)
    tr.add_argument("--tile-embed-dim", type=int, default=8)
    tr.add_argument("--fp-epochs", type=int, default=40)
    tr.add_argument("--qat-epochs", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=64)
    tr.add_argument("--teacher-batch-size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=2.5e-3)
    tr.add_argument("--qat-lr", type=float, default=5.0e-4)
    tr.add_argument("--eval-every", type=int, default=5)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--device", type=str, default="auto")
    tr.add_argument("--no-bf16", action="store_true")
    tr.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    args = _build_arg_parser().parse_args(argv)
    if args.cmd == "train":
        return train_mobile_unet(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
