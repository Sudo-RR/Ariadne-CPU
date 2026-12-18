"""Learned evolution in Ariadne's latent space: window k -> window k+1 (assumptions E1-E4).

A window's state is its 32 x 32 grid of token latents z (9 channels: 8 morphology + 1 amplitude), laid out as
(channel, x-patch, t-patch). The model is a small convolutional ResNet with circular padding along x (periodic box,
E3) and zero padding along t; it is trained with plain MSE on z (no physics in the loss, E4). Predictions are snapped to
valid tokens (nearest codebook direction by cosine for morphology, nearest of the 1,024 levels for amplitude), so a
rollout stays on the tokenizer's discrete state space and can be decoded by Ariadne.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

GRID = 32
CH = 9


def ids_to_latents(codec, morph, amp) -> np.ndarray:
    """(..., 1024) token ids -> (..., 9, 32, 32) latents, leaf b = bi * 32 + bj -> [bi (x), bj (t)]."""
    morph, amp = np.asarray(morph), np.asarray(amp)
    flat_m, flat_a = morph.reshape(-1, 1024), amp.reshape(-1, 1024)
    out = np.stack([codec.latents(m.astype(np.int64), a.astype(np.int64)).numpy() for m, a in zip(flat_m, flat_a,
                                                                                                    strict=True)])
    out = out.reshape(-1, GRID, GRID, CH).transpose(0, 3, 1, 2)
    return out.reshape(*morph.shape[:-1], CH, GRID, GRID).astype(np.float32)


class Quantizer:
    """Snap latents to tokens with the checkpoint's own codebook / amplitude levels."""

    def __init__(self, codec):
        tok = codec.model.tok
        mq = tok.morph_q
        if not hasattr(mq, "embed"):
            raise NotImplementedError("snapping implemented for the cosine-VQ morphology codebook")
        self.embed = (mq.embed / mq.scale * tok.fsq_scale).detach().float()          # (8192, 8): latents of codes
        self.amp_levels = int(tok.amp_L)

    def ids(self, z: torch.Tensor):
        """z (B, 9, 32, 32) -> morph, amp (B, 1024) int64 in leaf order."""
        zl = z.permute(0, 2, 3, 1).reshape(-1, CH)
        zm = nn.functional.normalize(zl[:, :8], dim=-1)
        morph = (zm @ nn.functional.normalize(self.embed, dim=-1).T).argmax(-1)
        half = self.amp_levels // 2
        amp = torch.clamp(torch.round(zl[:, 8] * half) + half, 0, self.amp_levels - 1).long()
        B = z.shape[0]
        return morph.reshape(B, -1), amp.reshape(B, -1)

    def snap(self, z: torch.Tensor) -> torch.Tensor:
        m, a = self.ids(z)
        zm = self.embed[m.reshape(-1)]
        half = self.amp_levels // 2
        za = ((a.reshape(-1).float() - half) / half)[:, None]
        B = z.shape[0]
        return torch.cat([zm, za], -1).reshape(B, GRID, GRID, CH).permute(0, 3, 1, 2).contiguous()


class PeriodicXConv(nn.Module):
    """3x3 convolution with circular padding along x (dim -2) and zero padding along t (dim -1)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=0)

    def forward(self, x):
        x = torch.cat([x[..., -1:, :], x, x[..., :1, :]], dim=-2)
        x = nn.functional.pad(x, (1, 1, 0, 0))
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = PeriodicXConv(c, c), PeriodicXConv(c, c)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        h = self.c1(nn.functional.gelu(self.n1(x)))
        h = self.c2(nn.functional.gelu(self.n2(h)))
        return x + h


class LatentEvolution(nn.Module):
    def __init__(self, width=64, depth=8):
        super().__init__()
        self.stem = PeriodicXConv(CH, width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.head = nn.Sequential(nn.GroupNorm(8, width), nn.GELU(), PeriodicXConv(width, CH))

    def forward(self, z):
        return z + self.head(self.blocks(self.stem(z)))           # predict the change of the latent grid


def rollout(model, quantizer, z0: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """z0 (B, 9, 32, 32) snapped latents -> [z1, ..., z_steps], each snapped to valid tokens before the next step."""
    out, z = [], z0
    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            z = quantizer.snap(model(z))
            out.append(z)
    return out
