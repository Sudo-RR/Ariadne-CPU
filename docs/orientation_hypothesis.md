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

## Deviations

None yet.
