# Pre-registration: do Ariadne's continuous encoder states carry what its tokens lose?

Written 2026-12-21, before any of the quantities below was computed. Follows the negative results of
`docs/integrability.md` (H1–H3), `docs/curve_hypothesis.md` (spectral curve, SC4, C2) and an external review of the
project, which named this the one untested probe that could change the headline.

## Question

Every probe so far read Ariadne through its **tokens**: the token ids, or the latent $z$ rebuilt from them (9 numbers
per patch). Ariadne's encoder computes richer states first. Per $4\times4$ patch (leaf $p$):

- $f_c(p) \in \mathbb R^{130}$: the patch features after the encoder's context (message-passing) layers;
- $z_{\text{pre}}(p) \in \mathbb R^{9}$: the encoder head's output, which the quantizers round to the token
  ($z = \operatorname{quantize}(z_{\text{pre}})$; morphology by a cosine codebook of 8,192 entries, amplitude by a
  1,024-level scalar quantizer).

Where tokens failed and a context-free control passed, is the missing information already present before quantisation
(then quantisation destroys it), or absent from the encoder altogether?

## Rows (only those with headroom)

A row is tested only if raw patches or PatchVQ pass it, so that a pass is possible.

| ID | Probe | Data | Metric and rule (as for the original row) | Token result (frozen) | Predicted |
|---|---|---|---|---|---|
| **LA1** | Blind conservation spectrum, sine-Gordon vs φ⁴ (H3b) | kink-theory `eval` split, pair + mixed windows | held-out $\lambda_3$ of the key direction, `--d 10`, bootstrap 95 % intervals over trajectories; **pass** if the sine-Gordon and φ⁴ intervals are disjoint | Ariadne $z$ 0.375 vs 0.391 (overlap); raw 0.014 vs 0.123 and PatchVQ 0.061 vs 0.240 (disjoint) | $z_{\text{pre}}$: fail; $f_c$: uncertain |
| **LA2** | Kink velocity from one core patch (H1) | kink-theory `eval` split, single windows | 5-fold kNN $R^2$ of the core-patch vector, folds stratified as in H1; **pass** if $R^2 \ge 0.80$ for both theories | Ariadne $z$ 0.18 / 0.10; PatchVQ 0.846; raw 0.986 | $z_{\text{pre}}$: fail; $f_c$: uncertain |
| **LA3** | Patch-local, compositional curve (SC2) | `spectral` splits of KdV and of the kink theories, $g_\theta$ trained on `codebook` | $e$ = median RMS error of $q$ per region; **pass** if $e(z_{\text{pre}}) \le 2\,e(\text{raw})$ and $e(z_{\text{pre}})$ is below untrained Ariadne's $z_{\text{pre}}$ with disjoint CIs; per system and region ($\Lambda_b$, $\Lambda_c$; $Z_b$, $Z_c$) | Ariadne $z$: KdV 5.2× / 3.7× (fail); kink 1.98× (pass) / 2.20× (fail) | uncertain |

Features: LA1 uses the pooled features of H3 (mean of $v$ and of $v_iv_j$, $i \le j$) for $z_{\text{pre}}$, and the
mean of $f_c$ over patches (linear; the quadratic version has 8,515 dimensions). LA2 uses the per-patch vector as for
$z$. LA3 uses $z_{\text{pre}}$ in place of $z$ with the same MLP (3 hidden layers of 512, 30 epochs), training and
evaluation rows; $f_c$ is not tested in LA3 (storage). KdV's hidden charge $T_4$ is not tested: raw patches fail it.

**Controls.** Untrained Ariadne's $z_{\text{pre}}$ and $f_c$ (same architecture, random weights, seed 0) for every
row, as a selectivity control: a pass counts as information in the *trained* encoder only if untrained Ariadne does
not also pass. Raw patches and PatchVQ as computed in the same run where available.

**Interpretation, fixed in advance.**
- A row passes with $z_{\text{pre}}$ or $f_c$ where $z$ failed → the information reaches the encoder and is lost in
  quantisation (or, for $f_c$ only, in the 9-number head).
- It fails with both → the encoder does not carry it in a form these probes read, and the token-level negative stands
  for the encoder too.

**Protocol.** Encoder states are computed on GitHub Actions in the same pass as the tokens (identical model call), on
freshly regenerated splits with the existing seeds, and analysed once. Nine verdicts are reported (LA1 × 2 features,
LA2 × 2 features, LA3 × 4 regions) plus the controls; no correction for multiple comparisons is applied, and all are
reported, passes and failures alike. Thresholds are those of the original rows and are frozen here.

## Results (confirmatory, 2026-12-22)

Runs on GitHub Actions, once each: LA1/LA2 run 50923729540 (kink-theory `eval`, 280 trajectories, analysis 37 s);
LA3 runs 50924055683 (KdV `spectral`, 700 trajectories) and 50924061779 (kink-theory `spectral`, 280). Files:
`benchmarks/results/latent/kg/results.json`, `benchmarks/results/spectral/{eval_latents, sg_eval_latents}/
{results.json, latent_la3.json}`. The token-level rows recomputed in the same runs reproduce the frozen verdicts
(SC1–SC4 and H1 unchanged; raw patches identical to the last digit).

| Row | Feature | Result | Untrained control | Verdict |
|---|---|---|---|---|
| LA1 | $z_{\text{pre}}$ pooled | $\lambda_3$ 0.310 [0.260, 0.404] vs 0.420 [0.380, 0.482] | 0.413 vs 0.428 | **fail** (overlap) |
| LA1 | $f_c$ mean | 0.390 [0.312, 0.482] vs 0.255 [0.197, 0.352] | 0.491 vs 0.474 | **fail** (overlap; φ⁴ lower) |
| LA2 | $z_{\text{pre}}$ | kNN $R^2$ **0.970** (both theories) | 0.354 | **pass**, selective |
| LA2 | $f_c$ | $R^2$ 0.970 | **0.992** | pass, **not selective** (does not count) |
| LA3 KdV | $z_{\text{pre}}$, $\Lambda_b$ | $3.0\times10^{-3}$ = **2.02** × raw | $5.6\times10^{-3}$ (disjoint) | **fail** (narrowly) |
| LA3 KdV | $z_{\text{pre}}$, $\Lambda_c$ | $2.9\times10^{-4}$ = **2.06** × raw | $5.1\times10^{-4}$ (disjoint) | **fail** (narrowly) |
| LA3 kink | $z_{\text{pre}}$, $Z_b$ | $2.1\times10^{-2}$ = **0.88** × raw | $4.7\times10^{-2}$ (disjoint) | **pass** |
| LA3 kink | $z_{\text{pre}}$, $Z_c$ | $3.2\times10^{-3}$ = **0.91** × raw | $8.5\times10^{-3}$ (disjoint) | **pass** |

For comparison, the token latent $z$ in the same runs: LA2 $R^2$ 0.106; LA3 KdV 5.2 × / 3.7 × raw, kink 1.98 × /
2.20 × raw; LA1 0.374 vs 0.391.

**Interpretation (fixed in advance).** Where $z_{\text{pre}}$ passes and $z$ failed, the information reaches the
encoder and is **lost in quantisation**. That is the case for kink velocity (from $R^2$ 0.97 to 0.11) and for the
sine-Gordon curve in the patch-local probe (from 0.9 × to about 2 × raw). For KdV the curve is nearly present before
quantisation (2.0 × raw against 5.2 × / 3.7 × for $z$), just outside the bar. The blind conservation spectrum fails
with every encoder state: the additive (pooled) functionals of the encoder do not separate the theories, before or
after quantisation, while those of raw patches do.

**Caveats.** (i) $z_{\text{pre}}$ is computed after the encoder's context (message-passing) layers, as $z$ is, so
each patch's state already carries information from neighbouring patches; raw patches and PatchVQ do not. Beating
the raw-patch bar (kink LA3) is therefore partly a context effect, which plausibly supplies the time derivative
$\chi_t$ that the sine-Gordon operator needs. (ii) $f_c$ of untrained Ariadne carries kink velocity even better
than the trained encoder, so 130 random features of a patch and its neighbours suffice; only $z_{\text{pre}}$ is a
selective result. (iii) Nine verdicts, no multiple-comparison correction (as pre-registered).

## Deviations

1. **Reference values misquoted (2026-12-22, after the results; no rule affected).** The "token result" column of
   LA2 quoted Ariadne 0.18 / 0.10 and PatchVQ 0.846. Those are the H1 *code lookup* $R^2$ (and an older pooled
   value); the kNN $R^2$ that LA2's rule uses were, in `benchmarks/results/integrability/kg_eval/results.json`,
   Ariadne 0.100, PatchVQ 0.962, raw 0.986 for both theories (single windows of the two theories are identical by
   construction). The threshold ($R^2 \ge 0.80$ for both theories) and every verdict are unchanged.
