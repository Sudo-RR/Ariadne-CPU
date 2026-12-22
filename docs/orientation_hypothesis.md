# Pre-registration: is Ariadne's blindness to kink velocity an orientation effect? (B1)

Written 2026-12-22, before any transposed window was encoded. Part B of the plan after the project review: remove the
space–time mismatch. Ariadne was trained on 2-D *spatial* snapshots; every probe so far fed it $x$–$t$ windows
(axis 0 = space, axis 1 = time). B1 is the cheap first check; B2 (an in-distribution 2-D integrable case, e.g. KP-II
line solitons against a non-integrable 2-D control) is pre-registered separately before it is built.

## What is known before B1

`docs/latent_hypothesis.md`: kink velocity is carried by Ariadne's pre-quantisation state ($k$NN $R^2 = 0.970$) but
not by its tokens ($0.106$), so the encoder sees it and quantisation loses it. The question for B1 is whether that
loss depends on which axis carries time.

## Design

The same kink-theory `eval` split, every window transposed ($t$ on axis 0, $x$ on axis 1) before encoding, tokens and
encoder states of the official checkpoint and the untrained control, analysed by `scripts/latent_analyse.py
--transpose` with core patches transposed accordingly. References recomputed on the transposed windows (raw patches,
PatchVQ).

| ID | Probe | Rule (as LA1 / LA2) | Untransposed (frozen) | Predicted |
|---|---|---|---|---|
| **B1a** | kink velocity, token latent $z$ | $k$NN $R^2 \ge 0.80$ for both theories | 0.106 | fail |
| **B1b** | kink velocity, $z_{\text{pre}}$ | as B1a, and untrained $z_{\text{pre}}$ below 0.80 | 0.970 (pass) | pass |
| **B1c** | conservation spectrum, pooled token $z$ | sine-Gordon and φ⁴ $\lambda_3$ intervals disjoint (`--d 10`) | 0.374 vs 0.391 (fail) | fail |

**Interpretation, fixed in advance.** B1a or B1c passes → the token-level loss is an orientation effect (the
quantiser treats the time axis differently from space), and the earlier negatives are partly an artefact of the
$x$–$t$ layout. Both fail → orientation does not explain them; B2 then tests the stronger version of the mismatch
(spatial snapshots of a genuinely 2-D system).

## Results (confirmatory, 2026-12-22)

GitHub Actions run 51031617228 (kink-theory `eval`, 280 trajectories, every window transposed; analysis 2 min).
File: `benchmarks/results/latent/kg_T/results.json`.

| Row | Transposed | Untransposed | Verdict |
|---|---|---|---|
| B1a kink velocity, token $z$ | $R^2$ 0.289 | 0.106 | **fail** |
| B1b kink velocity, $z_{\text{pre}}$ | $R^2$ 0.926 (untrained 0.556) | 0.970 (untrained 0.354) | **pass**, selective |
| B1c conservation spectrum, token $z$ | $\lambda_3$ 0.402 [0.335, 0.489] vs 0.466 [0.379, 0.582] | 0.374 vs 0.391 | **fail** (overlap) |

Also measured: $z_{\text{pre}}$ pooled $\lambda_3$ 0.327 vs 0.425 (overlap, as untransposed); raw patches identical
to the untransposed run (their kNN and pooled features do not depend on patch orientation).

**Interpretation (fixed in advance).** B1a and B1c both fail: which axis carries time does not explain the
token-level loss. Transposing raises the tokens' kink-velocity $R^2$ from 0.11 to 0.29, far below both the bar and
the pre-quantisation state (0.93), so the loss is a property of quantisation in either orientation.

**Caveat (unexpected).** PatchVQ collapses on transposed windows (kink velocity $R^2$ 0.24 instead of 0.96;
$\lambda_3$ 0.48 vs 0.60, overlapping) because its k-means codebook was fitted on untransposed codebook windows;
transposed patches lie outside the fitted distribution. It is therefore not a valid control in this run, and no
conclusion about Ariadne is drawn from it.

## Deviations

None.
