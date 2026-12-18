#!/usr/bin/env python
"""Figure: one soliton test trajectory, truth vs Ariadne reconstruction (oracle) vs learned rollout, x-t panels.

    python scripts/kdv_plot_example.py benchmarks/results/kdv_evolution/pilot
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def main():
    d = Path(sys.argv[1])
    z = np.load(d / "example_soliton.npz")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("truth", z["truth"]), ("Ariadne reconstruction of the truth (oracle)", z["oracle"]),
              ("learned rollout (window 0 encoded, windows 1-7 predicted)", z["model"]),
              ("rollout - truth", z["model"] - z["truth"])]
    vmax = float(np.abs(z["truth"]).max())
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 9), dpi=120, sharex=True)
    T = z["truth"].shape[1] * 0.05
    for ax, (title, u) in zip(axes, panels, strict=True):
        diff = title.startswith("rollout -")
        im = ax.imshow(u, origin="lower", aspect="auto", extent=(0, T, -20, 20),
                       cmap="RdBu_r" if diff else "Blues", vmin=-vmax if diff else min(0.0, float(u.min())),
                       vmax=vmax)
        for k in range(1, 8):
            ax.axvline(k * 6.4, color="#666666", linewidth=0.6)
        ax.set_title(title, fontsize=9, loc="left", color="#191919")
        ax.set_ylabel("x", fontsize=8, color="#666666")
        ax.tick_params(labelsize=7, colors="#666666")
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
    axes[-1].set_xlabel("t (grey lines: window boundaries, 6.4 time units)", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(d / "example_soliton.png")


if __name__ == "__main__":
    main()
