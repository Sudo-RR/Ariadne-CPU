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

## Deviations

None yet.
