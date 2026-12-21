"""Modification C2 (docs/curve_hypothesis.md, Section 6): self-supervised, theory-agnostic conservation loss.

K learned window functionals f_k(z) = mean over patches of a small MLP of each patch latent (an additive density, as a
conserved charge is). The loss asks each f_k to be constant within a trajectory relative to its spread across
trajectories, and the K functionals to be decorrelated (otherwise all K can collapse onto one quantity). No Lax
operator or equation is named.
"""
from __future__ import annotations

import torch
from torch import nn

EPS = 1e-8


class Heads(nn.Module):
    def __init__(self, z_dim: int = 9, k: int = 12, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, width), nn.GELU(), nn.Linear(width, k))

    def forward(self, z):                       # z (L, z_dim) -> (K,)
        return self.net(z).mean(0)


def conservation_loss(F, traj):
    """F (N, K) functionals of N windows, traj (N,) integer trajectory ids (>= 2 distinct) -> (ratio, decorrelation).
    ratio: mean over k of within-trajectory variance / total variance (0 = conserved, ~1 = no trajectory structure).
    decorrelation: mean squared off-diagonal correlation of the K functionals over the N windows."""
    ids, inv = torch.unique(traj, return_inverse=True)
    if len(ids) < 2:
        raise ValueError("need windows from at least two trajectories")
    mean_t = torch.zeros(len(ids), F.shape[1], dtype=F.dtype).index_add_(0, inv, F)
    mean_t = mean_t / torch.bincount(inv, minlength=len(ids)).unsqueeze(1).to(F.dtype)
    within = ((F - mean_t[inv]) ** 2).mean(0)
    Fc = F - F.mean(0)
    total = (Fc ** 2).mean(0)
    ratio = (within / (total + EPS)).mean()
    Fs = Fc / (total.sqrt() + EPS)
    C = Fs.T @ Fs / F.shape[0]
    k = F.shape[1]
    dec = (C ** 2).sum() - (torch.diagonal(C) ** 2).sum()
    return ratio, dec / max(k * (k - 1), 1)
