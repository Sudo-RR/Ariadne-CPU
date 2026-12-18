# Physics assumptions of the integrable-field-theory application

Every assumption the KdV pipeline makes, so each can be removed later and its effect measured. "Where" names the
code that encodes it; "removal test" is how its necessity would be checked once a working model exists.

## Physics and data generation (`ariadne_cpu.physics`, `ariadne_cpu.integrable`)

| # | assumption | where | why | removal test |
|---|---|---|---|---|
| P1 | KdV in the convention u_t + 6uu_x + u_xxx = 0 | `physics/kdv.py` | standard normalisation; soliton amplitude 2κ², speed 4κ² | other conventions are rescalings of u, x, t: change and re-run |
| P2 | periodic box [−L/2, L/2), L = 40 | `physics/kdv.solve`, trajectory generator | spectral solver; translation symmetry exact | Dirichlet / larger box; check edge effects |
| P3 | initial conditions: exact N-soliton profiles (1–3 solitons, κ ∈ [0.45, 1.05]) or smooth random bumps (solitons + radiation) | trajectory generator | covers clean soliton dynamics and generic data | other IC families (e.g. cnoidal, noise) |
| P4 | ground truth = ETDRK4 at 512 points, Δt_solver = 5e-3, point-sampled at 128 cell centres | `kdv.solve`, `kdv.sample_to_grid` | vs Δt = 1e-3 over 38.4 time units: max deviation 2.6e-4 (soliton ICs) / 1.3e-7 (bumps), charge drift ≤ 6e-6, i.e. ≥ 700x below the tokenizer's error (max 0.19, charges 2e-3–1e-2); 10x cheaper than 1e-3 | — (numerical; tests validate the solver at 1e-3) |
| P5 | time sampling Δt = 0.05 per window row (window duration T = 128 Δt = 6.4) | `integrable/kdv_data.py` | fastest soliton (speed 4.4) moves < 1 cell per row; a κ = 1 soliton passes a point in ≈ 5 rows | vary Δt; measure tokenisation error vs Δt |

## Representation (tokenisation)

| # | assumption | where | why | removal test |
|---|---|---|---|---|
| R1 | the state is presented to Ariadne as a 2D x–t window (axis 0 = x, axis 1 = t), 128 × 128 | `integrable/windows.py` | Ariadne tokenizes 2D fields; agreed design | alternatives listed in the design discussion (rejected for locality / redundancy reasons) |
| R2 | one affine normalisation per dataset, fitted on calibration trajectories | `evaluation.fit_normalisations` | the checkpoint was trained on dataset-level z-scores | per-trajectory normalisation |
| R3 | non-overlapping, time-ordered windows (stride T = 128 rows = 6.4 time units): the state sequence is a Markov chain of windows | `integrable/windows.py` | user decision; cheapest; benchmark: seams give a 5.1x u_t error spike at boundaries, pointwise error 1.25 % vs 1.21 % with half-overlap (`benchmarks/results/kdv_windows/pilot`) | seam fixes to compare after first rollouts: continuity correction, variational stitching, overlapping computation with non-overlapping tokens |
| R4 | overlapping windows are blended with Hann weights (sin² of the in-window row position) | `integrable/windows.stitch` | weights vanish at window edges, sum to a constant for stride T/2 | other weights; keep-centre stitching |

## Learned evolution model (to be added; mild priors, accepted for now)

| # | assumption | why | removal test |
|---|---|---|---|
| E1 | evolution in Ariadne's latent space z (32 × 32 × 9 per window), re-quantised to valid tokens | Ariadne is the representation; no physics surrogate | evolve decoded fields instead (comparison only) |
| E2 | convolutional architecture (translation equivariance in x and t) | generic image-model prior; matches KdV's translation symmetry | MLP / transformer without weight sharing |
| E3 | periodic padding in x | the domain is periodic (P2) | zero padding |
| E4 | no physics in the loss (no conservation, residual or Lax terms) | physics only in evaluation | — (already the minimal choice) |
