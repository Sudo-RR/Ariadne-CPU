# KdV with Ariadne: tokenised dynamics (first working pipeline, pilot results)

Goal (revised specification, part 2): represent KdV dynamics with Ariadne tokens and evolve them with a separate,
lightweight learned model; evaluate against exact and numerical solutions with physical diagnostics.
Assumptions: [`physics_assumptions.md`](physics_assumptions.md) (P1–P5, R1–R4, E1–E4).

## Pipeline

1. **Physics** (`ariadne_cpu.physics.kdv`, independent of Ariadne): u_t + 6uu_x + u_xxx = 0 on a periodic box
   L = 40; ETDRK4 pseudo-spectral solver (validated against exact 1- and 2-soliton solutions to 6e-8, charges against
   closed forms to 5e-12), conserved charges I1–I3, Lax spectrum (bound states of −∂² − u give each soliton's κ),
   soliton detection.
2. **Data** (`ariadne_cpu.integrable.kdv_data`): trajectories from periodic sech² soliton ICs (1–3 solitons, κ ∈
   [0.45, 1.05]) and Gaussian-bump ICs (break into solitons + radiation); 128 points in x, Δt = 0.05 per row.
3. **Tokenisation** (`integrable.windows`, `integrable.token_data`): non-overlapping, time-ordered 128 × 128 x–t
   windows (6.4 time units each) → 1,024 Ariadne tokens per window (official checkpoint, FP32, one affine
   normalisation from calibration trajectories). Dataset: 300 train trajectories × 6 windows, 40 val × 6, 60 test × 8.
4. **Evolution** (`integrable.evolution`): convolutional ResNet on the 9 × 32 × 32 latent grid of a window, periodic
   padding in x, trained with MSE on latents only (no physics in the loss); predictions snapped to valid tokens
   (nearest codebook direction, nearest amplitude level) so rollouts stay on Ariadne's discrete states.
5. **Evaluation** (`scripts/kdv_evaluate_rollouts.py`): window 0 encoded from the truth, windows 1–7 predicted
   autoregressively and decoded by Ariadne; compared per horizon with the **oracle** (Ariadne's reconstruction of the
   true window: the floor of any token-space model) and **persistence** (repeat window 0).

## Window stride (benchmark, `benchmarks/results/kdv_windows/pilot`)

Non-overlapping windows show seams (u_t error 5.1× at window boundaries); half-overlap removes them (rel-L1 1.25 % →
1.21 %, u_t error 11.2 % → 9.6 %); quarter-overlap is identical to half because Ariadne is nearly shift-equivariant for
patch-aligned shifts (interior disagreement 0.5 % of the error). Non-overlapping windows were kept (user decision);
seam corrections are to be compared later.

## Evolution model: pilot results

Model: width 32, depth 6, 117k parameters, 80 epochs (29 min on the laptop CPU; `benchmarks/results/kdv_evolution/
train_w32_d6.json`). Validation, one step: latent MSE 0.0132 vs persistence 0.146 (11× lower); mean amplitude-level
error 15.6 vs 71.3 levels; exact token matches are rare (morphology 10.7 %, amplitude 3.8 %): predictions land near,
not on, the right codes.

Rollouts on 20 test trajectories (10 soliton + 10 bump ICs; medians; `benchmarks/results/kdv_evolution/pilot`):

| horizon (windows / time) | model rel-L1 | oracle rel-L1 | persistence rel-L1 | model I1 / I2 / I3 rel. error | model κ error (count match) | model speed error (largest soliton) |
|---|---|---|---|---|---|---|
| 1 / 6.4 | **28 %** | 1.2 % | 158 % | 5 % / 9 % / 14 % | 0.034 (100 %) | 0.03 |
| 2 / 12.8 | 57 % | 1.1 % | 146 % | 10 % / 12 % / 21 % | 0.034 (80 %) | 0.16 |
| 4 / 25.6 | 130 % | 1.1 % | 159 % | 17 % / 29 % / 57 % | 0.12 (55 %) | 0.56 |
| 7 / 44.8 | 152 % | 1.2 % | 159 % | 23 % / 43 % / 84 % | 0.13 (30 %) | 0.67 |

![example rollout](../benchmarks/results/kdv_evolution/pilot/example_soliton.png)

**Reading.**

- The tokenizer is not the bottleneck: the oracle stays at ~1.2 % error with charges within 0.2–0.8 % and κ within
  0.001 at every horizon.
- The learned model captures one step of the dynamics: soliton count and κ are right at horizon 1 (κ error 0.034,
  100 % count match) and the main soliton continues at roughly the right speed. Its field error (28 %), however, is
  ~25× the tokenizer floor.
- Errors compound through the autoregressive rollout: by 4 windows the field error approaches the persistence level,
  solitons bend, slow and fragment, the charges drift by tens of percent and patch-scale noise accumulates.
- Persistence keeps charges and κ almost exactly (it repeats a valid state of the same trajectory) and even has a
  small speed error (its window contains the correct motion), while being in the wrong place: conserved quantities
  alone do not validate a dynamical model.

**Status:** a complete, reproducible pipeline with a weak first model. This pilot is a baseline, not a result about
learnability.

## Next steps (in order of expected value)

1. More capacity and training: the pilot model was still improving at epoch 80; the 600k-parameter model was stopped
   for cost (≈ 3 h on this CPU).
2. Multi-step (rollout) training: train on k-step unrolls so the model sees its own errors (standard remedy for
   compounding error).
3. Continuous-latent rollouts (no snapping between steps), snapping only for decoding: tests whether re-quantisation
   amplifies drift (assumption E1).
4. Seam corrections (see stride benchmark) once the model error approaches the seam error.
5. Ablations of the physics priors E2/E3 once a model is good enough for differences to be measurable.

Long runs on GitHub's free CPU runners: workflow `KdV evolution training (CPU, long)` (`.github/workflows/train-kdv.yml`,
manual dispatch) rebuilds the token dataset on the runner and trains for a wall-time budget (`--max-minutes`, cosine
learning rate over time); model, training curve, log and a token manifest (to compare with
`benchmarks/results/kdv_evolution/token_manifest_laptop.json`) are run artifacts.

Reproduce: `scripts/kdv_build_tokens.py` (≈ 36 min), `scripts/kdv_train_evolution.py --width 32 --depth 6
--epochs 80`, `scripts/kdv_evaluate_rollouts.py --model <best.pt> --n 10`, `scripts/kdv_plot_example.py <out>`.
