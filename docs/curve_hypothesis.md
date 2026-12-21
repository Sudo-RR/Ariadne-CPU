# Research hypothesis: is the classical spectral curve encoded in Ariadne's tokens?

**Status: pre-registered 2026-12-20, before any spectral quantity has been computed on these data.** The hypotheses,
predictions, metrics and pass/fail thresholds below are fixed. The pilot may set only the items explicitly marked
*pilot-fixed*; those values are committed before the final evaluation is run. Any later deviation is listed under
[Deviations](#deviations) with its reason. Negative outcomes are reported as such.

Context: the H1–H3 studies ([`integrability.md`](integrability.md), [report](report/integrability_report.pdf)) found
no evidence that Ariadne's tokens encode integrable structure through *additive* features, and found that raw patches
and a context-free k-means tokenizer identify sine-Gordon vs φ⁴ blind where Ariadne does not. This study asks a
weaker and more geometric question:

> **Q.** Given the classical spectral curve of an integrable field theory, is that geometry encoded in Ariadne's
> token space, and if not, can Ariadne be modified so that it is?

## 1. Plain-language background on Ariadne (the only non-mathematical part)

Ariadne is a pretrained *tokenizer*: it cuts a 128 × 128 array into 1,024 patches of 4 × 4 samples and replaces each
patch by two integers, a *shape code* (one of 8,192) and an *amplitude level* (one of 1,024), 23 bits in total. Each
token corresponds to a 9-dimensional vector $z_p$ (its *latent*), and a learned *decoder* turns the 1,024 latents back
into an approximate field (about 1 % error). The encoder looks at neighbouring patches, so a patch's token depends on
its context. We use the published weights unchanged unless a step below says otherwise. As before, a space–time
window $u(x,t)$ with $x$ along axis 0 (one full spatial period, 128 points) and $t$ along axis 1 (128 rows,
$\Delta t = 0.05$) is fed to Ariadne as if it were a 2-D image; Ariadne is told nothing about the equation.

## 2. The object

**KdV.** $u_t + 6uu_x + u_{xxx} = 0$ on the periodic box $[-20, 20)$, $L = 40$, with Lax operator
$\mathcal L = -\partial_x^2 - u$. Write the eigenvalue problem $\mathcal L\psi = \lambda\psi$ as $Y' = A(x,\lambda)Y$,

```math
A(x,\lambda) = \begin{pmatrix} 0 & 1 \\ -(u(x)+\lambda) & 0 \end{pmatrix}, \qquad
M(\lambda) = \mathcal P \exp \int_{-L/2}^{L/2} A\,dx \in SL(2), \qquad
\Delta(\lambda) = \operatorname{tr} M(\lambda) = 2\cos\big(p(\lambda)L\big).
```

The spectral curve is $\Gamma = \{(\lambda,\mu) : \mu^2 = \Delta(\lambda)^2 - 4\}$, with branch points at the band
edges $\lambda_0 < \lambda_1 \le \lambda_2 < \dots$ (periodic and antiperiodic eigenvalues, $\Delta = \pm 2$).
Under KdV $\Delta(\cdot\,;t)$ is independent of $t$ (isospectrality). The curve carries the integrable structure: the
large-$k$ expansion of the quasi-momentum $p(k)$, $\lambda = k^2$, generates the KdV charges; the $a$-periods of
$p\,d\lambda$ are the actions; the angles live on the Jacobian $J(\Gamma)$ and move linearly. On our box the curve is
nearly degenerate: a soliton of parameter $\kappa$ gives an exponentially thin band at $\lambda \approx -\kappa^2$,
radiation opens small gaps in the continuous spectrum $\lambda > 0$.

**Patch factorisation.** With patches of width $h = 4\,\delta x = 1.25$ along $x$,

```math
M(\lambda) = T_{32}(\lambda)\,T_{31}(\lambda)\cdots T_1(\lambda), \qquad
T_p(\lambda) = \mathcal P \exp \int_{x_p}^{x_p+h} A\,dx ,
```

and $T_p$ depends only on $u$ restricted to patch $p$. Each of a window's 128 time rows therefore has its own
complete curve, assembled from 32 local factors; KdV requires all 128 to coincide.

**The control family.** $E_\varepsilon$: $u_t + 6uu_x + (1-\varepsilon)u_{xxx} - \varepsilon u_{xxt} = 0$,
$\varepsilon \in \{0.05, 0.2, 0.5, 0.9\}$, has no Lax pair. Its fields still have a well-defined *KdV* curve; it is
simply not conserved. A second, static difference follows analytically. The $E_\varepsilon$ solitary wave is
$u = 2\kappa^2\operatorname{sech}^2(\beta\xi)$ with $\beta = \kappa/\sqrt{D}$, $D = 1 + \varepsilon(4\kappa^2 - 1)$:
a Pöschl–Teller well with $\nu(\nu+1) = 2D$. Only $\nu = 1$ ($D = 1$, i.e. KdV or $\kappa = 1/2$) is reflectionless.
On the line its bound states are $\lambda_n = -\beta^2(\nu - n)^2$, $0 \le n < \nu$; for example

| ε | κ | ν | bound states of $\mathcal L$ |
|---|---|---|---|
| 0 | any | 1 | $-\kappa^2$ only |
| 0.05 | 1.2 | 1.151 | −1.541, −0.027 |
| 0.2 | 1.0 | 1.357 | −1.152, −0.080 |
| 0.9 | 1.2 | 2.789 | −2.120, −0.872, −0.170 |

So a single $E_\varepsilon$ snapshot already has extra bound states and open gaps that a KdV soliton does not. We
therefore separate a **static** witness (the curve of one row) from a **dynamic** witness (its drift in $t$).

**Sine-Gordon** ($\varphi_{tt} - \varphi_{xx} + \sin\varphi = 0$) has a 2 × 2 Faddeev–Takhtajan Lax operator
$\psi_x = U(\lambda;\varphi,\varphi_t)\psi$ whose coefficients involve $\varphi_t$. Kink rapidities are spectral data.
φ⁴ has no Lax pair; the sine-Gordon curve of a φ⁴ field serves as the non-integrable control. The exact form of $U$
used is fixed in the implementation and validated against exact kink and breather spectra before use.

## 3. Three levels of "encoded"

| Level | Definition | What it tests |
|---|---|---|
| **L1 Information** | $\Gamma$ computed from the decoded field $D(\tau)$ | how much error token rounding puts into the curve |
| **L2 Local, compositional** | a *patch-local* map $g_\theta : z_p \mapsto T_p(\lambda)$ whose ordered product reproduces $\Delta$ on held-out windows | whether the geometry lives in the tokens, assembled by the exact group law, with nothing learned globally |
| **L3 Invariant (witness)** | the L1 or L2 curve is constant in $t$ for KdV and drifts for $E_\varepsilon$ | whether integrability is *visible* through the representation |

L2 is the natural notion of a tokenizer "encoding" a curve. It is strictly stronger than the earlier H3 probes:
those allowed additive pooled features, while L2 allows any nonlinear map per patch, combined multiplicatively.
$g_\theta$ is a small MLP (size *pilot-fixed*) that outputs $T_p$ in the interaction picture relative to the free
transfer matrix, so that no learned factor has to represent fast free rotation. It is trained on the codebook split
against $T_p$ computed from the true field on the 256-point solver grid.

## 4. Representations compared

Exactly the H1–H3 set, on identical windows and identical probes:
- **Ariadne** (official weights, FP32);
- **raw 4 × 4 patches** (ceiling: the same $g_\theta$ applied to the patch values);
- **PatchVQ** (context-free 23-bit k-means tokenizer);
- **untrained Ariadne** (same architecture, random weights, seed 0).

Plus two non-learned references:
- **truth**: the curve of the 256-point solver field;
- **sampled truth**: the curve of the true field sampled on the 128-point grid with the same interpolation used for
  decoded fields. Any quantity the sampled truth cannot resolve is reported as *unresolvable at 128²*, and no
  representation is scored on it.

## 5. Hypotheses, metrics, thresholds and predictions

Curve coordinates per row: the bound eigenvalues $\{\lambda < -\delta_b\}$ (reported as $\kappa = \sqrt{-\lambda}$),
the first $G$ resolvable gap widths $\gamma_j$ in $\lambda > 0$, and the quasi-momentum $q(\lambda) =
L^{-1}\operatorname{arccosh}(\Delta(\lambda)/2)$ on a grid $\Lambda = \Lambda_b \cup \Lambda_c$ (bound region,
continuum). $q$ is used instead of $\Delta$ because $|\Delta| \sim e^{\kappa L}$ in gaps. *Pilot-fixed:* $\delta_b$,
$G$ (only gaps wider than 10 × the reference's KdV row drift count as resolvable), and the grid $\Lambda$.

| ID | Hypothesis | Metric | Pass if | Predicted |
|---|---|---|---|---|
| **SC0** | The reference is valid (a gate: if it fails, the study stops) | (i) one-soliton $\kappa$; (ii) KdV row-to-row curve drift on the solver grid; (iii) Hill-matrix band edges vs the Magnus discriminant; (iv) $E_\varepsilon$ solitary-wave bound states vs the table above | (i) $\le 10^{-6}$; (ii) $\le 10^{-6}$ relative; (iii) agree to $10^{-6}$; (iv) agree to the finite-box correction, reported | pass |
| **SC1a** | L1: the soliton part of the curve survives Ariadne | correct bound-state count; relative $\kappa$ error | count correct on ≥ 95 % of rows and median relative error ≤ 1 % | pass |
| **SC1b** | L1: the fine structure survives Ariadne | relative error of resolvable gap widths $\gamma_j$ | median ≤ 25 % | **fail** (background tokens flip at perturbations ~10⁻⁴) |
| **SC2** | L2: the curve is encoded locally and compositionally | $e_\Delta$ = median over held-out rows of RMS$_{\lambda\in\Lambda}|\hat q - q|$, separately on $\Lambda_b$ and $\Lambda_c$ | $e_\Delta^{\text{Ariadne}} \le 2\,e_\Delta^{\text{raw}}$ and below untrained Ariadne with disjoint bootstrap 95 % CIs | pass on $\Lambda_b$, **fail** on $\Lambda_c$ |
| **SC3s** | Static witness: one row tells KdV from $E_\varepsilon$ | AUC of the number and positions of bound states, single-wave windows | AUC ≥ 0.9 with CI lower bound > 0.5 at ε ≥ 0.2 | truth: pass; Ariadne: pass at ε ≥ 0.5, uncertain at 0.2 |
| **SC3d** | Dynamic witness: isospectral drift tells KdV from $E_\varepsilon$ | per-trajectory drift score = within-trajectory / total variance of the curve coordinates (pair and mixed families) | as SC3s | truth: pass at ε ≥ 0.2; Ariadne: **fail** at ε ≤ 0.2 |
| **SC4** | Sine-Gordon vs φ⁴: SC1–SC3 with the sine-Gordon curve | as above | as above | Ariadne **fails** SC2 (its Lax operator needs $\varphi_t$; Ariadne recovers kink velocity with R² ≈ 0.1); raw and PatchVQ pass |

Interpretation, fixed in advance:
- SC2 passes for Ariadne → **the curve is naturally encoded** (locally, compositionally).
- SC1 passes but SC2 fails → **encoded only as information**, recoverable through the decoder but not present in
  the tokens' local structure.
- SC3 fails while the truth passes → integrability is **not visible** through Ariadne at that ε.

## 6. Modifications (if the curve is not naturally encoded)

Reported separately from the natural-encoding results of Section 5, since they change the question from "naturally
encodes" to "can be made to encode".

| ID | Modification | Training | Pass if | Predicted |
|---|---|---|---|---|
| **A** | Spectral adapter: L2 itself | readout only | = SC2 | as SC2 |
| **B** | Spectral codebook: two-stage residual k-means (13 + 10 bits = 23 bits, Ariadne's budget) on interaction-picture features of $T_p(\lambda)$, $\lambda \in \Lambda$; each code also stores the mean field patch of its members for decoding | none (k-means) | SC1a, SC1b and SC2 criteria met by exact composition; field error reported, no threshold | curve: pass; field error worse than Ariadne |
| **C1** | Fine-tune Ariadne with a KdV spectral loss $\mathcal L_{\text{rec}} + \alpha\,\lVert q_{D(\tau)} - q_{\text{true}}\rVert^2$ (differentiable Magnus product) | CPU or GitHub Actions | passes SC2 on $\Lambda_c$ and SC3d at ε = 0.2, while pooled rel-L1 on the original 12-field corpus stays ≤ 0.80 % | uncertain |
| **C2** | Fine-tune Ariadne with a self-supervised, theory-agnostic conservation loss: learned window functionals $f_k(z)$, penalising within-trajectory variance relative to total variance (no Lax operator named) | as C1 | (i) H3b conservation spectrum separates KdV from $E_{0.2}$ with disjoint CIs; (ii) **transfer**: separates sine-Gordon from φ⁴, which C2 never saw | (i) uncertain; (ii) likely **fail** |
| **D** | Action–angle tokens: $g$ global tokens for the actions $J_j$ and angles on $J(\Gamma)$, with Ariadne coding the residual | new model | exploratory, KdV only, no pass criterion | — |

C1 and C2 are trained on KdV only (and C2 never sees a Lax operator); the fine-tuned checkpoints derive from the
CC BY-NC 4.0 weights and are distributed, if at all, only as workflow artifacts with attribution.

## 7. Protocol

- **Splits.** Development (pilot-fixed choices, model sizes, bugs) on the existing `codebook` and `pilot` splits.
  Final evaluation on a **fresh split `spectral`** (new seeds, n = 40 / 40 / 60 per ε or theory), run **once** per
  representation and modification. C1/C2 train on a fresh `spectral_train` split.
- **No threshold changes** after this commit. Pilot results may change only the *pilot-fixed* items.
- **Uncertainty.** Bootstrap 95 % CIs over trajectories (not rows), 1,000 resamples, fixed seed.
- **Caching** by (dataset, field, checkpoint hash, normalisation, representation, implementation version), as before.
- **Known confounds, measured and reported:** Ariadne's x-edge effect (its grid is not periodic, so $T_1$ and $T_{32}$
  may be degraded); discretisation error of the 128-point grid (via sampled truth); finite-box corrections to the
  line spectra.
- **Compute (estimates, to be replaced by measurements).** Reference and L1–L3: under 1 h of CPU. Tokenising the
  `spectral` split: about 2 h. B: minutes. C1/C2: one 6-hour GitHub Actions run each, plus about 1 h re-tokenising.

## 8. Deliverables

- `physics/spectral.py` (Ariadne-free): Magnus discriminant, Hill-matrix band edges, quasi-momentum, curve
  coordinates, sine-Gordon Lax operator; tests against exact spectra.
- Probe and modification code under `integrable/`; results in `benchmarks/results/spectral/`.
- A spectral explorer (self-contained HTML): $q(\lambda)$ animated over $t$ for KdV vs $E_\varepsilon$, spectral
  worldlines (bound states vs $t$ through collisions), the real section of $\Gamma$, and the patch-by-patch assembly
  of $M(\lambda)$, for truth and each representation.
- A new section of the mathematical report, with the outcome of every row of Sections 5 and 6, passes and failures
  alike.

## Pilot (development only, not confirmatory)

Pilot split, 130 trajectories × 5 ε (`benchmarks/results/spectral/pilot/results.json`). Reported so that later
readers can see what was known before the final run. The thresholds were not changed.

- **SC0** passes (tests). The 128-point sampled truth reproduces the curve to ~10⁻⁸, so nothing is unresolvable at
  128². The SC1b resolvability floor is 2.7 × 10⁻⁶.
- **L1** (decoded fields), all ε: Ariadne count correct 98.6 %, κ error 0.12 %, gap error 3.7 % (17 % for KdV's
  small radiation gaps) → SC1a and SC1b pass. PatchVQ is indistinguishable (99.0 %, 0.11 %, 4.5 %); untrained
  Ariadne fails everything. **The SC1b prediction (fail) was wrong on the pilot.**
- **L2** (patch-local composition), RMS error of q: raw 1.28 × 10⁻³ (bound) / 1.37 × 10⁻⁴ (continuum); PatchVQ
  1.98 × 10⁻³ / 3.17 × 10⁻⁴; Ariadne 7.0 × 10⁻³ / 5.1 × 10⁻⁴ (5.5× / 3.7× the raw ceiling); untrained 3.9 × 10⁻² /
  6.4 × 10⁻³. → SC2 **fails** for Ariadne in both regions (predicted: pass in the bound region).
- **L3.** The truth separates KdV from every ε with AUC = 1 (static and dynamic). Ariadne: static AUC 0.84 / 0.86 /
  0.92 and dynamic (L1) 0.79 / 0.83 / 0.88 at ε = 0.2 / 0.5 / 0.9. PatchVQ is the same or slightly better. Only
  Ariadne's static witness at ε = 0.9 clears the bar.
- **Option B** (spectral codebook, 23 bits): L2-type error 2.8 × 10⁻³ / 1.7 × 10⁻⁴ (bound fails 2× raw narrowly,
  continuum passes); its decoded field fails SC1a (82 % counts); its dynamic witness (L1) passes at ε = 0.2 and 0.5.

## Final evaluation: KdV (confirmatory, 2026-12-21)

Fresh `spectral` split, 700 trajectories (single / pair / mixed = 40 / 40 / 60 per ε), solver step $10^{-3}$
(Deviation 1), run once on GitHub Actions (run 50691149001, 16 shards plus analysis; the analysis took 35 min on a
runner). Files: `benchmarks/results/spectral/eval/{results.json, analyse.log, explorer.html}`; full tables in the
report (`docs/report/`, generated by `scripts/spectral_report_tables.py`). Medians with bootstrap 95 % CIs over
trajectories. Thresholds as frozen above; verdicts as computed by `verdicts()` in `scripts/spectral_analyse.py`.

| Row | Ariadne result | Verdict | Predicted |
|---|---|---|---|
| SC0 | tests pass (i, iii, iv); (ii) on the evaluated data: max relative κ drift $5.6\times10^{-8}$, max $\lvert\Delta q\rvert / \max\lvert q\rvert$ $2.6\times10^{-7}$ (the 18 KdV trajectories of shards 0 and 4); sampled truth reproduces κ to $1.9\times10^{-8}$ | **pass** | pass |
| SC1a | count correct 99.0 %, κ error 0.13 % [0.12, 0.14] | **pass** | pass |
| SC1b | gap error 3.6 % [3.3, 3.9] pooled over all ε | **pass** (see note) | fail |
| SC2, $\Lambda_b$ | $e = 7.8\times10^{-3}$ = 5.2 × raw ($1.5\times10^{-3}$); below untrained, disjoint CIs | **fail** | pass |
| SC2, $\Lambda_c$ | $e = 5.2\times10^{-4}$ = 3.7 × raw ($1.4\times10^{-4}$); below untrained, disjoint CIs | **fail** | fail |
| SC3s | AUC 0.981 / 0.994 / 0.999 at ε = 0.2 / 0.5 / 0.9 (CI lower bounds ≥ 0.94) | **pass** at all three | pass at ε ≥ 0.5, uncertain at 0.2 |
| SC3d (L1) | AUC 0.901 [0.851] / 0.968 / 0.972 | **pass** at all three (at 0.2 by 0.001) | fail at ε ≤ 0.2 |
| SC3d (L2) | AUC 0.825 [0.764] / 0.925 / 0.935 | **fail** at 0.2, pass at 0.5, 0.9 | — |

Truth and sampled truth pass every witness with AUC = 1. Untrained Ariadne fails every row. At ε = 0.05
(reported, not scored) Ariadne's witnesses are 0.92 (static), 0.65 (L1 dynamic) and 0.60 (L2 dynamic).

**Controls.** PatchVQ, the context-free 23-bit k-means tokenizer, is as good as or better than Ariadne on every row:
L1 99.1 % / 0.14 % / 5.5 %, L2 1.7 × / 2.7 × raw, SC3s 0.980 / 0.994 / 0.999, SC3d (L1) 0.911 / 0.972 / 0.977,
SC3d (L2) 0.886 / 0.968 / 0.971.

**Option B** (spectral codebook): SC1a **fails** (82.6 % counts), SC1b passes (8.0 %), SC2 **fails** narrowly on
$\Lambda_b$ (2.09 × raw) and passes on $\Lambda_c$ (1.28 × raw). Its dynamic witness (L1) is 0.889 / 0.960 / 0.963,
so it no longer passes at ε = 0.2 as it did on the pilot.

**Note on SC1b (unexpected).** The pooled median passes because four fifths of the trajectories are $E_\varepsilon$
controls, whose gaps are of order $10^{-2}$. On the KdV trajectories alone the median relative gap error is 505
(sampled truth: 0.16): KdV's radiation gaps are about $2\times10^{-6}$ wide (median over shards 0 and 4), and the
decoded Ariadne field opens them to about $1\times10^{-3}$. PatchVQ (485) and option B (548) do the same. These gaps are
scored here, but were not on the pilot, because the resolvability floor is tied to the truth's row-to-row drift: the
finer solver step of Deviation 1 lowered it from $2.7\times10^{-6}$ to $3.1\times10^{-9}$. The verdict stands as the
frozen rule gives it. Read literally, it means Ariadne preserves the fine structure of the *non-integrable* curves
but not KdV's own, which is consistent with the prediction behind the "fail" (perturbations of about $10^{-4}$ are
below the token resolution).

**Interpretation (fixed in advance).** SC1 passes and SC2 fails: the KdV spectral curve is **encoded only as
information**. It can be recovered through Ariadne's decoder, but it is not present in the tokens' patch-local
structure to within the 2 × raw-patch bar. Integrability is visible through Ariadne's decoded fields at ε ≥ 0.2 (L1),
and through the patch-local curve only at ε ≥ 0.5 (L2). Since a context-free k-means tokenizer matches or beats
Ariadne everywhere, nothing here is specific to Ariadne's learned representation: what the curve sees is
reconstruction accuracy. Changes from the pilot: Ariadne's static witness now passes at ε = 0.2 and 0.5 (pilot 0.84,
0.86) and its L1 dynamic witness at all three ε (pilot 0.79 to 0.88); the pilot had 130 trajectories at solver step
$5\times10^{-3}$.

## Pilot: SC4 (development only, not confirmatory)

Kink-theory `pilot` split, 52 trajectories (single / pair / mixed = 8 / 8 / 10 per theory), analysed on GitHub
Actions (run 50699486615, Deviation 7 definitions, analysis 6 min). File:
`benchmarks/results/spectral/sg_pilot/results.json`. Reported before the evaluation results existed; it changed
no pilot-fixed item, and the evaluation run had already been dispatched with the same code.

- **Gap floor** $4.5\times10^{-3}$ (Deviation 7).
- **L1**, all trajectories: Ariadne count correct 55.8 %, eigenvalue error 3.7 %, gap error 43 %; PatchVQ 60.4 %,
  6.1 %, 43 %. The 128-point sampled truth gets the count right on 99.0 % of sine-Gordon rows but only 60.2 % of φ⁴
  rows, so the φ⁴ bound-state count is partly *unresolvable at 128²* (Section 4). On sine-Gordon alone, where it is
  resolvable, Ariadne still fails (66.2 %, 3.7 %). The noise reference (white noise at Ariadne's per-window RMS
  error) loses almost every bound state (0.1 %), so Ariadne's error is far smoother than white noise of the same size.
- **L2**: Ariadne $4.7\times10^{-2}$ / $7.0\times10^{-3}$ = 2.02 × / 2.03 × the raw ceiling (just over the bar of 2);
  PatchVQ 1.17 × / 1.12 ×; untrained 3.6 × / 5.4 ×.
- **L3**: static witness near chance for every representation, the truth included (0.38), as known from the
  construction. Dynamic witness on the pair family: truth, sampled truth and Ariadne (L1) 1.000; PatchVQ 0.86;
  untrained Ariadne 0.08. On L2 curves: raw 1.000, Ariadne 0.63, PatchVQ 0.77, and *untrained Ariadne 0.95*
  (unexpected; with 8 pair trajectories per theory, CI lower bound 0.81).

## Final evaluation: SC4 sine-Gordon vs φ⁴ (confirmatory, 2026-12-21)

Fresh kink-theory `spectral` split, 280 trajectories (single / pair / mixed = 40 / 40 / 60 per theory), run once on
GitHub Actions (run 50699501615, 20 shards plus analysis; the analysis took 7.4 min on a runner). Files:
`benchmarks/results/spectral/sg_eval/{results.json, analyse.log, explorer.html}`; full tables in the report
(`docs/report/generated/spectral_sg.tex`). Definitions of Deviations 6 and 7; gap floor $5.1\times10^{-3}$.
Thresholds as frozen; verdicts as computed by `verdicts()` in `scripts/sg_spectral_analyse.py`.

| Row | Ariadne result | Verdict | Predicted |
|---|---|---|---|
| SC0 analogue | gate tests pass (Deviation 6); on the evaluated sine-Gordon trajectories the unlifted curve drifts by a median max $\lvert\Delta q\rvert$ of $1.7\times10^{-7}$ (pair); the lift changes $q$ by $8.6\times10^{-6}$ (bound) / $3.5\times10^{-7}$ (continuum) | **pass** | pass |
| SC1a | count correct 55.3 %, eigenvalue error 3.9 % [3.7, 4.0] | **fail** | — |
| SC1b | gap error 43 % [42, 45] | **fail** | — |
| SC2, $Z_b$ | $e = 4.8\times10^{-2}$ = **1.98** × raw ($2.4\times10^{-2}$); below untrained, disjoint CIs | **pass** | **fail** |
| SC2, $Z_c$ | $e = 7.8\times10^{-3}$ = 2.20 × raw ($3.6\times10^{-3}$); below untrained, disjoint CIs | **fail** | **fail** |
| SC3s | AUC 0.507 [0.386]; truth 0.458 | **fail** (cannot pass by construction) | — |
| SC3d (L1), pair | AUC 1.000 [1.000] | **pass** | — |
| SC3d (L2), pair | AUC 0.679 [0.565] | **fail** | — |

Reported, not scored: the mixed family's dynamic witness, truth 0.972, Ariadne 0.945 (L1) and 0.842 (L2).

**Resolvability of SC1.** The 128-point sampled truth gets the bound-state count right on 98.0 % of sine-Gordon rows
but on only 61.2 % of φ⁴ rows (gap error 2.3 % vs 22 %), so the φ⁴ half of SC1 is partly *unresolvable at 128²*
(Section 4). The verdicts above follow `verdicts()`, which pools both theories. On sine-Gordon alone, where both
quantities are resolvable, Ariadne also fails (count 65.7 %, eigenvalue error 3.6 %, gap error 49 %), so the
verdicts stand either way.

**Controls.** PatchVQ: L1 60.1 % / 5.9 % / 44 % (fails SC1 like Ariadne), L2 1.14 × / 1.22 × raw (passes SC2 in both
regions, as predicted for it), SC3d 0.905 [0.837] (L1, pass) and 0.868 (L2, fail). Untrained Ariadne fails SC1, SC2
and the L1 dynamic witness (0.175). The noise reference (sampled χ plus white noise at Ariadne's per-window RMS
error) loses nearly every bound state (0.2 %) yet passes the L1 dynamic witness (0.924): φ⁴'s lifted curve drifts
two orders of magnitude more than sine-Gordon's (median max $\lvert\Delta q\rvert$ $2.3\times10^{-3}$ for
sine-Gordon pairs after the lift), so on this pair the dynamic witness is a coarse test.

**Unexpected.** (i) SC2 passes in the bound region, against the prediction (Ariadne's Lax operator needs
$\varphi_t$), by a small margin: 1.98 × raw here, 2.02 × on the pilot. The raw-patch ceiling is itself coarse in this
system (its L2 error, $2.4\times10^{-2}$, exceeds Ariadne's L1 error, $1.9\times10^{-2}$), because the lift turns
errors of size $\delta$ near a vacuum into errors of size $\sqrt\delta$. (ii) Untrained Ariadne passes the L2 dynamic
witness (0.954 [0.904]) while trained Ariadne fails it (0.679); this replicates the pilot (0.95 vs 0.63). Since
untrained Ariadne's L2 curves are far from the truth (3.3 × / 5.5 × raw), what it detects is that φ⁴ windows change
in time and sine-Gordon pair windows barely do, not the curve; we have not checked this mechanism. (iii) Ariadne beats
PatchVQ on the L1 dynamic witness (1.000 vs 0.905), the only witness row in either system where it does.

**Interpretation.** None of the three readings fixed in advance applies cleanly. SC1 fails, SC2 passes only in the
bound region (narrowly) and fails in the continuum. Read literally, the kink part of the sine-Gordon curve is
present in Ariadne's patch-local structure to within the 2 × raw bar, but neither the decoded field (SC1) nor the
tokens (continuum) carry the curve to the pre-registered accuracy. The context-free k-means tokenizer PatchVQ is
better than Ariadne on L2 (both regions) and the bound-state count, about equal on gaps, and worse on the eigenvalue
error and the L1 dynamic witness. Integrability is visible through Ariadne's
decoded fields (L1 dynamic witness) but not through its patch-local curve (L2), and given the noise reference, the L1
pass says little about the curve itself.

## Modification C2: evaluation (confirmatory, 2026-12-21)

Training (Deviation 8): GitHub Actions run 50793869425, 200 steps in 300 min (3.8 s per window per step). On the 6
held-out KdV trajectories the within/total ratio of the learned functionals was 0.039 at step 0 (untrained heads) and
0.030 at step 200 (0.018 to 0.054 along the way, no trend); decorrelation 0.55 → 0.54; reconstruction rel-L1
0.88 % → 2.37 %. Evaluation: the H1–H3 analysis of `scripts/integrability_analyse.py` (`--d 10`, as for the official
results) on the existing `eval` and kink-theory `eval` splits re-tokenised with the last checkpoint (runs 50864789883
and 50864795016). Files: `benchmarks/results/integrability/c2_{kdv,kg}/results.json`. A first pair of runs
(50854316027, 50854321681) used the script default `--d 12` by mistake and is not used.

Held-out λ of the key conservation direction (λ₄ for KdV, λ₃ for the kink theories), with bootstrap 95 % intervals:

| Criterion | Representation | integrable | control | Verdict |
|---|---|---|---|---|
| (i) KdV vs $E_{0.2}$ | **C2** | 0.057 [0.037, 0.104] | 0.077 [0.050, 0.130] | **fail** (overlap) |
| | official Ariadne | 0.071 [0.041, 0.135] | 0.109 [0.076, 0.163] | overlap |
| | raw patches | 0.087 [0.058, 0.142] | 0.163 [0.120, 0.252] | overlap |
| | oracle | 0.000 | 0.002 [0.001, 0.003] | disjoint |
| (ii) sine-Gordon vs φ⁴ | **C2** | 0.406 [0.310, 0.531] | 0.496 [0.345, 0.771] | **fail** (overlap) |
| | official Ariadne | 0.375 [0.305, 0.462] | 0.391 [0.331, 0.480] | overlap |
| | raw patches | 0.014 [0.009, 0.024] | 0.123 [0.082, 0.189] | disjoint |
| | PatchVQ | 0.036 [0.027, 0.050] | 0.216 [0.134, 0.322] | disjoint |

Predicted: (i) uncertain, (ii) likely fail. Raw-patch and untrained-Ariadne values reproduce the official results
exactly. PatchVQ is refitted on each runner and its k-means is not reproducible between runs (kink theories 0.061 in
the official and first runner fits, 0.036 here; KdV 0.092 vs 0.121); this affects only that control.

**Interpretation.** C2 fails both criteria. (a) Its objective was nearly met before training: additive functionals of
KdV windows are already almost constant within a trajectory relative to the spread between trajectories, which is
dominated by trajectory identity (soliton sizes), so the loss gave little signal. (b) Criterion (i) asks for a gap
the oracle puts at λ₄ = 0.002, against a spread of 0.04–0.16 for every token representation, raw patches included.
C2 lowered Ariadne's λ₄ at both ε alike (0.071 → 0.057 and 0.109 → 0.077), which makes everything look more
conserved without separating the theories. (c) It did not transfer to the kink theories, where Ariadne's failure is
already known to come from its weak encoding of kink velocity (H1). (d) It cost reconstruction accuracy (rel-L1
×2.7). A self-supervised, theory-agnostic conservation loss of this form does not make integrability visible in
Ariadne's tokens.

## Deviations

Logged in order, each before the evaluation it affects.

1. **SC0 (ii) and the solver time step (2026-12-20, SC0 run).** At the time step used for the existing pilot and
   codebook data ($\Delta t_{\text{solver}} = 5\times10^{-3}$) the KdV band edges drift by up to
   $6\times10^{-5}$ ($4\times10^{-4}$ relative), which is time-discretisation error of the solver, not of the
   spectral code. At $\Delta t = 10^{-3}$ the drift is $1.2\times10^{-7}$ relative, and SC0 (ii) passes there
   (`tests/test_spectral.py`). Consequence: the fresh `spectral` evaluation split is generated at
   $\Delta t = 10^{-3}$, so SC0 (ii) holds on the evaluated data. Pilot data stay at $5\times10^{-3}$; its drift is
   far below the $E_\varepsilon$ effects (KdV gaps $\sim10^{-6}$, $E_{0.05}$ gaps $\sim10^{-2}$).
2. **Score definitions made concrete (before any representation was scored).** Static witness SC3s: per window
   the mean over rows of $\sum_{n\ge 2}\kappa_n + \sum_{j\le G}\gamma_j$, which is zero for a reflectionless
   wave; it uses the positions of all bound states and gaps beyond the first, from L1 curves. Dynamic witness SC3d:
   per trajectory $\sum_i \operatorname{Var}_t(c_i) / \sum_i \operatorname{Var}_{\text{all}}(c_i)$ with
   $c = (\operatorname{Re} q, \operatorname{Im} q)$ on $\Lambda$, the total variance taken over all trajectories of
   the comparison (KdV together with $E_\varepsilon$), for L1 and L2 curves. The SC1b resolvability floor is
   10 × the median over KdV pair and mixed trajectories of the truth's maximal row-to-row gap drift.
3. **Pilot-fixed values.** $\delta_b = 0.01$, $G = 8$, $\Lambda_b$ = 32 points in $[-1.6, -0.02]$, $\Lambda_c$ =
   32 points in $[0.01, 4]$, 32 probed rows per window (4 rows of each of 8 time blocks), $g_\theta$ = MLP with
   3 hidden layers of width 512, 30 epochs. **Frozen unchanged after the pilot** (2026-12-20), before the
   `spectral` split was tokenised.
4. **Codebook tokens.** The `codebook` split had only been used to fit PatchVQ and had no Ariadne tokens; it was
   tokenised (official and untrained Ariadne) for L2 training, without refitting PatchVQ (its file hash is
   unchanged).
5. **Option B scoring.** The spectral codebook stores transfer data only on $\Lambda$, so band edges cannot be found
   from its composed monodromy. Its SC1 numbers use its *decoded field* (the mean member patch per code), and its
   SC2 number uses the exact composition of its code centroids. Its SC2 threshold is the same as Ariadne's (2 × the
   raw-patch L2 error); the untrained-Ariadne comparison does not apply to it.
6. **SC4 made concrete (2026-12-20, before any SC4 representation was scored).** Recorded with the reference code
   (`physics/sg_spectral.py`, `integrable/sg_probe.py`, gate tests in `tests/test_sg_spectral.py`).
   - *Lax operator.* With $\xi = (x+t)/2$, $\eta = (t-x)/2$ the equation is $\varphi_{\xi\eta} = -\sin\varphi$,
     with the AKNS pair $A = \begin{psmallmatrix}-i\zeta & -a/2\\ a/2 & i\zeta\end{psmallmatrix}$,
     $B = -\tfrac{i}{4\zeta}\begin{psmallmatrix}\cos\varphi & \sin\varphi\\ \sin\varphi & -\cos\varphi\end{psmallmatrix}$,
     $a = \varphi_t + \varphi_x$ (zero curvature verified symbolically), and $U = (A - B)/2$ in the laboratory
     frame. Continuum: real $\zeta$; kink of velocity $v$: $\zeta = \tfrac i2\sqrt{(1-v)/(1+v)}$; breather at
     rest: $\zeta = \tfrac12(\pm\omega + i\sqrt{1-\omega^2})$. Gate (SC0 analogue), passed: these eigenvalues
     to $\le 10^{-6}$ (independent Fourier quadratic-eigenvalue solver), $\Delta = \pm 2$ at the periodic and
     antiperiodic eigenvalues to $10^{-5}$, free-space $\Delta$, and $\Delta$ conserved to $< 10^{-6}$ under
     sine-Gordon but drifting by $> 10^{-2}$ under φ⁴.
   - *The observable.* Tokens see $\chi = -\cos(\varphi/2)$ (sine-Gordon) or $\chi = \varphi$ (φ⁴), which
     loses the sign of $\sin(\varphi/2)$. The curve is computed on the field lifted from $\chi$:
     $\cos\tilde\varphi = 2\chi^2 - 1$, $\sin\tilde\varphi = -2\chi s$, $\tilde a = 2(\chi_t + \chi_x)\,
     s/(s^2 + \eta^2)$, $s = \sqrt{1-\chi^2}$, $\eta = 10^{-3}$ (a 0/0 guard), with $\chi$ clipped to $[-1, 1]$.
     For sine-Gordon this equals the true operator up to a local $\sigma_3$ gauge wherever $\sin(\varphi/2) < 0$:
     exact when that sign is constant along a row, broken where $\varphi$ passes a vacuum with
     $\varphi_t \ne 0$ (breathers, radiation). For φ⁴ the lift *defines* the control's sine-Gordon curve. Truth =
     lifted 256-point solver field with exact $\chi_t$; decoded windows use $\chi_t$ from 4th-order differences
     along rows. Unscored references: *sampled* (128-point $\chi$), *unlifted* (the curve of $\varphi$ itself,
     sine-Gordon only, which measures what the observable hides), and *noise* (sampled $\chi$ plus white noise with
     the per-window RMS of Ariadne's error), which separates the conditioning of the lift (errors of size $\delta$ in
     $\chi$ near a vacuum become errors of size $\sqrt{\delta}$ in $\tilde\varphi$) from the tokenizer's
     structure.
   - *Coordinates.* $q = (|\operatorname{Re} w| + i|\operatorname{Im} w|)/L$, $w = \operatorname{arccosh}(\Delta/2)$:
     branch-invariant, because $\Delta$ is complex here and the principal branch otherwise flips between $w$, $-w$
     and $\bar w$, which reads as a spurious drift of up to $2\pi/L$. Grid $Z = Z_b \cup Z_c$: $Z_b$ = 24 points
     $i[0.15, 1.6]$ (kinks) and 8 on the arc $|\zeta| = 1/2$ (breathers at rest); $Z_c$ = 32 points geometric in
     $[0.05, 5]$ (centred on $k = 0$ at $\zeta = 1/2$). Bound states (SC1a analogue): eigenvalues with
     $\operatorname{Im}\zeta > 0.05$, counted with multiplicity (periodic and antiperiodic), compared sorted by
     $(-\operatorname{Im}, \operatorname{Re})$ by relative error $|\Delta\zeta|/|\zeta|$; computed on the first
     row of each probed time block (8 rows per window: the eigenvalue solve dominates the cost). Gaps (SC1b
     analogue): eigenvalues with $|\operatorname{Im}\zeta| < 0.05$, $\operatorname{Re}\zeta \ge 1/2$, sorted and
     paired, widths of the first 8 pairs; floor 10 × the median sine-Gordon (pair, mixed) row-to-row drift, as for
     KdV. SC3s: the summed gap width of single-family rows; SC3d: the KdV drift score on $q$. L2: as for KdV, with
     complex residuals ($T_p = F(I + R_p)$, $F$ the free transfer). Thresholds unchanged.
   - *Known in advance from the construction.* The map $\chi$ turns a φ⁴ kink into an exact sine-Gordon kink, so
     single-family windows of the two theories have the same lifted curve and SC3s cannot pass even for the truth;
     it is reported, not interpreted. Option B is KdV-specific and is not part of SC4.
   - *Splits.* Development on the existing kink-theory `pilot` and `codebook` splits (the codebook split was
     tokenised for L2 training without refitting PatchVQ); final evaluation once on a fresh kink-theory
     `spectral` split, n = 40 / 40 / 60 per theory, at the existing solver step (the unlifted sine-Gordon curve is
     conserved to ~10⁻⁷ at $\Delta t = 5\times10^{-3}$ on the pilot).
7. **SC4 gap floor and family-separated dynamic witnesses (2026-12-20, after the SC4 pilot curves, before any
   evaluation-split data existed; approved by the project owner).** Gap widths scale with the reflection of the
   potential: a degenerate band edge $k_n = n\pi/L$ of the vacuum ($\Delta = 2\cos kL$) splits by
   $\delta k_n \approx 2|q_n|$, $q_n$ the Fourier coefficient at $2k_n$ of the off-diagonal coupling. Kinks and
   breathers are reflectionless, so with the true $\varphi$ their gaps are exponentially small in the box
   ($\propto e^{-\gamma d}$) and conserved; φ⁴ radiation of amplitude $A$ opens gaps $\propto A$. The $\chi$ lift
   loses the sign of $\sin(\varphi/2)$; a breather changes that sign every half-period, so its lifted field has
   corners, reflects, and has gaps that are neither small nor conserved. Measured on the pilot truth (ε = 0 vs
   φ⁴): median gap widths single $6\times10^{-6}$ vs $2\times10^{-6}$, pair $8\times10^{-5}$ vs $4\times10^{-2}$,
   mixed $2\times10^{-2}$ vs $5\times10^{-2}$; median max $q$ drift at ε = 0, lifted vs unlifted: pair
   $3.6\times10^{-3}$ vs $1.8\times10^{-7}$, mixed $0.19$ vs $2.3\times10^{-7}$. Pooling pair and mixed therefore
   mixed noise with an observable artefact of radiation size: the floor of Deviation 6 came out at 0.663 and
   excluded nearly every gap. Changes: (i) the gap floor is 10 × the median over the ε = 0 **pair** trajectories of
   the truth's max row-to-row gap drift (pilot value $4.5\times10^{-3}$); gap errors are still scored on all
   families, since truth and reconstruction share the lift. (ii) The dynamic witnesses SC3d (L1 and L2) are scored
   on the **pair** family; the mixed family is reported separately (`"mixed"` in `results.json`) and is not
   scored, because at ε = 0 it is not an isospectral baseline after the lift. Drift scores are normalised within
   each family. The static witness stays on the single family (Deviation 6). Thresholds are unchanged. The pilot
   results file of the cloud run of 2026-12-20 still uses the Deviation 6 definitions.
8. **C2 made concrete (2026-12-21, after a 2-step smoke run on GitHub Actions, run 50783883935, before any C2
   evaluation data existed; approved by the project owner).** Code: `ariadne_cpu.integrable.c2` (loss, tested in
   `tests/test_c2_loss.py`), `scripts/c2_finetune.py`, `.github/workflows/finetune-c2.yml`.
   - *Functionals.* $K = 12$; $f_k(z) = $ mean over the 1,024 patches of an MLP $9 \to 64 \to 12$ (GELU) of each
     patch latent, i.e. an additive density, as a conserved charge is. Discarded after training.
   - *Loss.* $\mathcal L = \mathcal L_{\text{rec}} + \alpha\,\overline{\operatorname{Var}_{\text{within}}(f_k) /
     \operatorname{Var}_{\text{total}}(f_k)} + \beta\,\overline{C_{kl}^2}_{k\ne l}$ over all windows of a batch, with
     $\mathcal L_{\text{rec}}$ the relative MSE of the context decode and $C$ the correlation matrix of the $f_k$
     across the batch's windows; $\alpha = \beta = 1$. The gradient is computed exactly in two passes (one window's
     graph at a time).
   - *Training.* Trainable: the encoder (tokenizer group, including its two stat heads) and the encoder context,
     4.49 M parameters; the codebook and both decoders are frozen, so fine-tuned tokens decode with the official
     decoder.
     Adam, encoder learning rate $10^{-5}$, heads $10^{-3}$; batch = all windows of 4 trajectories; seed 0;
     wall-time budget 300 min on one GitHub-hosted runner (measured 5.5 s per window per step, so about 110 steps,
     an estimate). Data: fresh split `spectral_train`, KdV only (ε = 0), single / pair / mixed = 20 / 20 / 30, of
     which 6 (random, seed 0) are held out for validation. C2 never sees $E_\varepsilon$, sine-Gordon or φ⁴.
   - *Evaluated checkpoint.* The last one. Pass criteria (i) and (ii) unchanged, scored with the H3b conservation
     spectrum of `scripts/integrability_analyse.py` on the existing `eval` (KdV) and `kg_eval` splits re-tokenised
     with the fine-tuned checkpoint; reconstruction rel-L1 is reported, not scored.
