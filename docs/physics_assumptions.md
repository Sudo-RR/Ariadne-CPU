# Physics assumptions of the integrable-field-theory application

Every assumption the KdV pipeline makes, so each can be removed later and its effect measured. "Where" names the
code that encodes it; "removal test" is how its necessity would be checked once a working model exists.

## Physics and data generation (`ariadne_cpu.physics`, `ariadne_cpu.integrable`)

| # | assumption | where | why | removal test |
|---|---|---|---|---|
| P1 | KdV in the convention u_t + 6uu_x + u_xxx = 0 | `physics/kdv.py` | standard normalisation; soliton amplitude 2κ², speed 4κ² | other conventions are rescalings of u, x, t: change and re-run |
| P2 | periodic box [−L/2, L/2), L = 40 | `physics/kdv.solve`, trajectory generator | spectral solver; translation symmetry exact | Dirichlet / larger box; check edge effects |
| P3 | initial conditions: exact N-soliton profiles (1–3 solitons, κ ∈ [0.45, 1.05]) or smooth random bumps (solitons + radiation) | trajectory generator | covers clean soliton dynamics and generic data | other IC families (e.g. cnoidal, noise) |
| P4 | ground truth = ETDRK4 at 512 points, Δt_solver = 1e-3, point-sampled at 128 cell centres | `kdv.solve`, `kdv.sample_to_grid` | measured error ≤ 6e-8; charges drift ~1e-9 | — (numerical, validated in tests) |
| P5 | time sampling Δt = 0.05 per window row (window duration T = 128 Δt = 6.4) | `integrable/kdv_data.py` | fastest soliton (speed 4.4) moves < 1 cell per row; a κ = 1 soliton passes a point in ≈ 5 rows | vary Δt; measure tokenisation error vs Δt |

## Representation (tokenisation)

| # | assumption | where | why | removal test |
|---|---|---|---|---|
| R1 | the state is presented to Ariadne as a 2D x–t window (axis 0 = x, axis 1 = t), 128 × 128 | `integrable/windows.py` | Ariadne tokenizes 2D fields; agreed design | alternatives listed in the design discussion (rejected for locality / redundancy reasons) |
| R2 | one affine normalisation per dataset, fitted on calibration trajectories | `evaluation.fit_normalisations` | the checkpoint was trained on dataset-level z-scores | per-trajectory normalisation |
| R3 | window stride: to be decided by the window benchmark (T, T/2 or T/4) | `integrable/windows.py` | seam / edge effects vs cost | the benchmark itself |
| R4 | overlapping windows are blended with Hann weights (sin² of the in-window row position) | `integrable/windows.stitch` | weights vanish at window edges, sum to a constant for stride T/2 | other weights; keep-centre stitching |

## Learned evolution model (to be added; mild priors, accepted for now)

| # | assumption | why | removal test |
|---|---|---|---|
| E1 | evolution in Ariadne's latent space z (32 × 32 × 9 per window), re-quantised to valid tokens | Ariadne is the representation; no physics surrogate | evolve decoded fields instead (comparison only) |
| E2 | convolutional architecture (translation equivariance in x and t) | generic image-model prior; matches KdV's translation symmetry | MLP / transformer without weight sharing |
| E3 | periodic padding in x | the domain is periodic (P2) | zero padding |
| E4 | no physics in the loss (no conservation, residual or Lax terms) | physics only in evaluation | — (already the minimal choice) |
