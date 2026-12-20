# Does Ariadne's tokenisation encode integrable structure?

Two controlled studies, each pairing an integrable theory with a non-integrable one that shares initial data and
coherent structures, tokenised as 128 × 128 x–t windows by the official Ariadne checkpoint and by three
physics-agnostic controls (raw 4×4 patches, **PatchVQ**: a context-free 23-bit k-means tokenizer, and Ariadne's
architecture with random weights):

| study | integrable | control(s) | shared by both | differs |
|---|---|---|---|---|
| 1 | KdV | KdV–BBM family E_ε, ε ∈ {0.05, 0.2, 0.5, 0.9} | sech² solitary waves, M, P, H | KdV's hidden charges (T₄, …), elastic collisions |
| 2 | sine-Gordon | φ⁴ | identical tanh kinks in the observable χ, E, P | spin-3 charges Q₃±, elastic collisions |

Full mathematical report (methods, proofs, tables, figures): [`report/integrability_report.pdf`](report/integrability_report.pdf).
Interactive explorers (self-contained HTML; download and open locally):
[`KdV`](../benchmarks/results/integrability/eval/explorer.html),
[`sine-Gordon vs φ⁴`](../benchmarks/results/integrability/kg_eval/explorer.html).

## Findings (evaluation splits: 40 single / 40 pair / 60 mixed trajectories per theory or ε)

- **H1, solitons as words.** KdV: one core patch determines κ in every representation (kNN R² 0.99); Ariadne's
  morphology codes form a graded vocabulary (R² 0.945 vs 0.794 for k-means), equally for the non-integrable controls.
  Kinks: Ariadne barely encodes velocity (R² 0.18 / 0.10) where PatchVQ and raw patches do (0.85 / 0.99).
- **H2, elastic scattering.** Post-collision tokens are unchanged for KdV (5 %) and sine-Gordon (0.2 %) and change
  massively for the controls (40–99 %), but a same-spectrum random-phase surrogate changes as many tokens (KdV–BBM)
  or far more (sine-Gordon): tokens register the size and location of a deviation, not its dynamical origin. Vacuum
  tokens flip at perturbations ~10⁻⁴, soliton tokens at ~10⁻².
- **H3, conservation.** A blind conservation spectrum (within- vs total-variance generalised eigenproblem) with a
  physical-density oracle recovers exactly 3 vs 4 conserved directions (KdV–BBM vs KdV, with T₄ breaking
  monotonically in ε) and 2 vs 4 (φ⁴ vs sine-Gordon). With token features: for KdV no representation resolves the
  hidden charge (its breaking is below every noise floor), and Ariadne even blurs the Noether charges; for
  sine-Gordon vs φ⁴ **raw patches and PatchVQ identify the integrable theory blind** (disjoint intervals), **Ariadne
  does not**.

**Verdict:** no evidence that Ariadne's tokens encode integrable structure beyond, or even as well as, what is in the
field. Integrability can be identified blind from tokenised fields by counting conserved additive functionals, but
in these studies a physics-agnostic tokenizer is the better lens.

## Next: the spectral curve

A follow-up study, pre-registered before any computation, asks whether the classical spectral curve (monodromy,
band edges, quasi-momentum) is encoded locally and compositionally in Ariadne's tokens, and whether Ariadne can be
modified so that it is: [`curve_hypothesis.md`](curve_hypothesis.md).

## Reproduce

```
python scripts/integrability_build.py   [--system kg] --split codebook --n 10,10,20 --no-tokens
python scripts/integrability_build.py   [--system kg] --split pilot    --n 8,8,10
python scripts/integrability_build.py   [--system kg] --split eval     --n 40,40,60
python scripts/integrability_analyse.py [--system kg] --split eval --d 10 --out benchmarks/results/integrability/{eval,kg_eval}
python scripts/integrability_figures.py --split eval --results <results dir> --out docs/report/figures/{kdv,kg}
python scripts/integrability_report_tables.py --results <results dir> --out docs/report/generated/tables_{kdv,kg}.tex
python scripts/integrability_explorer.py --split eval --results <results dir> --out <results dir>/explorer.html
tectonic docs/report/integrability_report.tex
```
About 2 h (KdV) and 1 h (sine-Gordon vs φ⁴) of CPU on a 12-thread laptop, almost all of it Ariadne encoding. Code:
`physics/kdv_bbm.py`, `physics/klein_gordon.py`, `integrable/{probe_data,kg_data,systems,controls,probing,probe_store}.py`.
Tokens and figures derive from the CC BY-NC 4.0 Ariadne weights (non-commercial use).
