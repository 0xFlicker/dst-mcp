"""1:1 tile-resolution Multi-Scale Residual UNet with Global Bottleneck Attention.

Designed for 512x512 (16 * 32) DST maps on Apple Silicon MPS / CUDA:
  - Learned tile embedding (padding_idx=0 guarantees fog tiles map to zero)
  - 5-stage residual encoder/decoder with GroupNorm + SiLU
  - 2-layer Transformer self-attention at the 16x16 bottleneck (256 tokens)
    so unrevealed fog tiles reason globally over the entire revealed map layout
  - Dual prediction heads for exact biome masks and POI/resource heatmaps
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .taxonomy import PAD_SIZE, TILE_VOCAB_SIZE


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _gn(out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class BottleneckTransformer(nn.Module):
    """2D self-attention over the 16x16 bottleneck feature map."""

    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 2) -> None:
        super().__init__()
        self.dim = dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def _pos_embed_2d(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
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
        )  # [H, W, dim]
        return emb.reshape(1, h * w, dim).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        pos = self._pos_embed_2d(h, w, c, x.device, tokens.dtype)
        out = self.norm(self.encoder(tokens + pos))
        return out.transpose(1, 2).reshape(b, c, h, w)


class MapUNet(nn.Module):
    """1:1 tile-resolution UNet predicting biomes and POIs from fog-of-war inputs."""

    def __init__(
        self,
        *,
        cont_channels: int,
        num_biomes: int,
        num_pois: int,
        tile_vocab_size: int = TILE_VOCAB_SIZE,
        tile_embed_dim: int = 16,
        channels: Tuple[int, int, int, int, int] = (32, 64, 128, 192, 256),
        bottleneck_layers: int = 2,
    ) -> None:
        super().__init__()
        self.config: Dict[str, Any] = {
            "cont_channels": cont_channels,
            "num_biomes": num_biomes,
            "num_pois": num_pois,
            "tile_vocab_size": tile_vocab_size,
            "tile_embed_dim": tile_embed_dim,
            "channels": list(channels),
            "bottleneck_layers": bottleneck_layers,
        }
        c1, c2, c3, c4, c5 = channels
        self.tile_emb = nn.Embedding(tile_vocab_size, tile_embed_dim, padding_idx=0)
        in_ch = cont_channels + tile_embed_dim

        # Encoder (512 -> 256 -> 128 -> 64 -> 32 -> 16)
        self.enc1 = ResBlock(in_ch, c1)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=2, stride=2)
        self.enc2 = ResBlock(c1, c2)
        self.down2 = nn.Conv2d(c2, c2, kernel_size=2, stride=2)
        self.enc3 = ResBlock(c2, c3)
        self.down3 = nn.Conv2d(c3, c3, kernel_size=2, stride=2)
        self.enc4 = ResBlock(c3, c4)
        self.down4 = nn.Conv2d(c4, c4, kernel_size=2, stride=2)
        self.enc5 = ResBlock(c4, c5)
        self.down5 = nn.Conv2d(c5, c5, kernel_size=2, stride=2)

        # Global bottleneck at 16x16
        self.bot_conv1 = ResBlock(c5, c5)
        self.bot_attn = BottleneckTransformer(c5, num_heads=8, num_layers=bottleneck_layers)
        self.bot_conv2 = ResBlock(c5, c5)

        # Decoder (16 -> 32 -> 64 -> 128 -> 256 -> 512)
        self.dec5 = ResBlock(c5 + c5, c5)
        self.dec4 = ResBlock(c5 + c4, c4)
        self.dec3 = ResBlock(c4 + c3, c3)
        self.dec2 = ResBlock(c3 + c2, c2)
        self.dec1 = ResBlock(c2 + c1, c1)

        # Dual heads
        self.biome_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, num_biomes, kernel_size=1),
        )
        self.poi_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, num_pois, kernel_size=1),
        )
        # Initialize rare POI head bias to -3.0 (sigmoid ≈ 0.047) for stable early focal loss
        nn.init.constant_(self.poi_head[-1].bias, -3.0)

    def forward(
        self, tile_vocab: torch.Tensor, cont_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # tile_vocab: [B, H, W] int64 -> [B, E, H, W]
        emb = self.tile_emb(tile_vocab).permute(0, 3, 1, 2).to(dtype=cont_feats.dtype)
        x = torch.cat([cont_feats, emb], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        e5 = self.enc5(self.down4(e4))

        b = self.down5(e5)
        b = self.bot_conv1(b)
        b = self.bot_attn(b)
        b = self.bot_conv2(b)

        d5 = self.dec5(torch.cat([F.interpolate(b, size=e5.shape[-2:], mode="bilinear", align_corners=False), e5], dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d5, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        return self.biome_head(d1), self.poi_head(d1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
