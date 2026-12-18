# Evaluation datasets

All fields are 128×128 scalar arrays. Nothing is resized or cropped: every public array used here is natively
128×128 (read from its HDF5 header), so no boundary condition or conservation property is altered by cropping.

## Distribution classes

Assigned by **provenance** (what the data is relative to the checkpoint's 22 training datasets), never by results.
An unseen dataset is not evidence of out-of-distribution generalisation, and "out-of-distribution physical system"
means only that the system is absent from the training mixture.

| class | meaning |
|---|---|
| `training_distribution` | the same dataset and split family the checkpoint was trained on (not used here) |
| `heldout_known` | held-out trajectories of a dataset the checkpoint was trained on |
| `unseen_dataset` | not used in training; the training mixture may contain similar data |
| `ood_physical_system` | a physical system absent from the training mixture |

## Synthetic corpus (`ariadne_cpu.datasets.synthetic`)

14 parameterised families, seeded and deterministic, with disjoint splits (pilot 5, calibration 8, evaluation 60
fields per family). Categories: **analytical** (exact closed forms, verified against their PDEs by finite differences
in `tests/test_synthetic.py`), **numerical** (pseudo-spectral solver, convergence-tested), **stress** (no governing
equation).

| family | category | class | notes |
|---|---|---|---|
| kdv_1/2/3_soliton | analytical | ood_physical_system | Hirota N-soliton of u_t + 6uu_x + u_xxx = 0, x–t window |
| burgers_cole_hopf | analytical | ood_physical_system | exact viscous Burgers (Cole–Hopf), multi-plateau shocks |
| burgers_spectral | numerical | ood_physical_system | periodic viscous Burgers, IF-RK4, 256 modes, 2/3 dealiasing |
| heat_xt, heat_2d | analytical | ood_physical_system | Fourier-mode solutions of the heat equation |
| waves_xt | analytical | unseen_dataset | standing / travelling waves; the wave equation is in training as 2D snapshots |
| wave_packet, multiscale_fourier, smooth_random | stress | unseen_dataset | Gaussian packets, power-law and Gaussian-covariance random fields |
| discontinuous | stress | unseen_dataset | piecewise constant (half-planes, discs) |
| near_constant | stress | unseen_dataset | offset + smooth noise 1e-6…1e-2 relative |
| high_dynamic_range | stress | unseen_dataset | log-normal, dynamic range up to ~1e8 |

## Public subsets (`ariadne_cpu.datasets.public`)

Licences checked before any data was downloaded (2026-12-18), via the hosts' metadata APIs. Slices are read with
HTTP range requests; only the selected 128×128 slices (≈64 KB each) are stored locally
(`.cache/ariadne_cpu/public`, limit 5 GB).

| dataset | source | licence | class | splits (trajectory / sample index) |
|---|---|---|---|---|
| PDEBench 2D CFD M1.0 η=ζ=0.01 (density, pressure, Vx, Vy) | DaRUS doi:10.18419/darus-2986 v8 | CC BY 4.0 | heldout_known | calibration 240–359 (val), pilot 0–19, evaluation 20–239 (test); the checkpoint trained on 1000–9999 |
| PDEBench 2D shallow water, radial dam break (h) | same | CC BY 4.0 | ood_physical_system | 0–99 / 100–119 / 120–999 |
| PDEBench 2D diffusion–reaction (u, v) | same | CC BY 4.0 | ood_physical_system | 0–99 / 100–119 / 120–999 |
| PDEBench 2D Darcy β=1.0 (coefficient ν, solution u) | same | CC BY 4.0 | ood_physical_system | 0–999 / 1000–1099 / 1100–9999 |
| The Well Gray–Scott, 6 (F, k) regimes, test split (A, B) | HF polymathic-ai/gray_scott_reaction_diffusion | CC BY 4.0 | ood_physical_system | trajectories 0–3 / 4 / 5–19 of each regime file |

Splits are by trajectory or sample, never by time within a trajectory, so no simulation contributes to two splits.
Times within a trajectory are drawn uniformly with a fixed seed. Axis convention: PDEBench / The Well arrays are
stored as `[..., x, y]` and used as stored (axis 0 = x).

Not used: upstream's held-out `alc2d_sin` (no public source or licence could be identified); PDEBench 2D CFD at 512²
and the incompressible NS files (512², would need resizing); other The Well 2D sets (not 128×128; cropping deferred).

Citations: Takamoto et al., *PDEBench*, NeurIPS 2022 Datasets & Benchmarks; Ohana et al., *The Well*, NeurIPS 2024
Datasets & Benchmarks.
