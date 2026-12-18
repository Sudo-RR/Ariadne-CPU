# Results

All numbers below were measured on one machine and come from files in `benchmarks/results/`:
`baseline_fp32.{json,csv,md}` (`ariadne-cpu benchmark`), `optim_experiments.json`
(`scripts/optim_experiments.py`), `profile_t4.txt` (`scripts/profile_cpu.py`) and the Gate A reference run
(`scripts/reference_upstream.py`). Nothing here is estimated or taken from the paper.

**Setup.** Intel Core Ultra 7 155U (12 cores: 2 P + 8 E + 2 LP-E, 14 threads, 15 W), 32 GB, Windows 11 (build
26200), on AC power, Balanced power mode; Python 3.11.9, torch 2.16.0+cpu (MKL, oneDNN 3.14), NumPy 2.4.6, SciPy
1.17.1. Checkpoint `ariadne_final.pt`, SHA256 `6d3738e7…2348bd`; upstream commit `a982ee1`. FP32 unless stated.
Timing protocol: 5 warm-up + 20 measured runs, thread counts interleaved within each round; medians and p95.

## Parity with the unmodified upstream model

On the 12-field corpus (6 analytical fixtures × 2 parameter seeds, identity normalisation), against upstream's own
eval path at the same threads and precision:

| quantity | result |
|---|---|
| morphology and amplitude ids | identical on 12/12 fields (100.00 % / 100.00 %) |
| rebuilt latent z vs upstream z | max abs ≤ 7.5e-9 (float32 rounding of the straight-through term) |
| reconstruction vs upstream | max abs ≤ 4.8e-7 (normalised units); tolerance in tests: atol 1e-5, rtol 1e-4 |
| geometry / batch tensors | bitwise equal |
| token ids for 1, 2, 4, 8, 12 threads | identical on 12/12 fields |
| decode from file in a separate process vs in memory | ≤ 1e-6 |

## Accuracy (codec vs the true field)

| field | seed 0 rel-L1 | seed 0 max abs | seed 1 rel-L1 | seed 1 max abs |
|---|---|---|---|---|
| constant | 0.59 % | 6.9e-3 | 0.45 % | 3.2e-3 |
| near-constant | 0.30 % | 4.2e-3 | 0.39 % | 7.3e-3 |
| sinusoid | 0.64 % | 2.3e-2 | 0.99 % | 6.7e-2 |
| asymmetric Gaussian | 1.53 % | 8.6e-3 | 1.60 % | 9.6e-3 |
| KdV soliton | 1.77 % | 3.9e-2 | 1.84 % | 4.6e-2 |
| KdV two-soliton | 1.57 % | 8.5e-2 | 2.00 % | 8.2e-2 |

Pooled rel-L1 over the corpus: **0.73 %**. Field amplitudes are O(1) (KdV peaks 0.5–2.4), so max-abs errors are a
few percent of the peak, located at the soliton crests. These are FP32 CPU numbers on synthetic fields, not the
paper's evaluation protocol (BF16, public datasets).

## Size

| | bytes | vs 65,536 B float32 field |
|---|---|---|
| token payload (1,024 × 23 bit) | 2,944 | 22.26× |
| whole `.acpu` file (header ~0.7 KB + payload) | 3,654–3,662 | 17.9× |
| checkpoint (shared, not per field) | 62,049,699 | — |

## Latency (128×128 field)

Per stage at 4 threads (median / p95, seconds):

| stage | median | p95 |
|---|---|---|
| model load (SHA256 check + weights-only load + build) | 0.278 | 0.333 |
| geometry, cold (once per process) | 0.042 | 0.087 |
| per-field batch build (window + collate) | 0.040 | 0.083 |
| encode (API, incl. batch build) | 0.895 | 0.984 |
| decode (API, incl. latent rebuild + scatter) | 1.644 | 1.767 |
| pack / unpack 1,024 tokens | 0.0002 / 0.0001 | |
| end to end: encode → write file → read → decode | 2.489 | 2.575 |
| peak memory, fresh process (load + encode + decode) | 658 MiB | |

Thread sweep (interleaved), seconds, median:

| threads | encode | decode | encode + decode | fields / s | upstream `reconstruct` pipeline |
|---|---|---|---|---|---|
| 1 | 1.252 | 2.241 | 3.493 | 0.29 | 3.382 |
| 2 | 0.826 | 1.619 | 2.445 | 0.41 | 2.445 |
| 4 | 0.895 | 1.644 | 2.539 | 0.39 | 2.484 |
| 8 | 0.782 | 1.451 | 2.233 | 0.45 | 2.178 |
| 12 | 0.759 | 1.390 | 2.149 | 0.47 | 2.118 |

- Our package is as fast as upstream's eval path (within 0–3 %; ours runs encode and decode as two separate calls
  and rebuilds the latents from ids). It is not a speedup and is not claimed as one.
- Scaling is weak: 1 → 12 threads gives 1.6×, and 4 threads is no faster than 2. The profile shows decode is
  dominated by dense matrix multiplies (`addmm` ≈ 67 % of decode, ≈ 47 % of encode) at roughly 120 GFLOP/s, so
  the limit is the chip (2 performance cores, efficiency cores, 15 W budget), not Python overhead. On this
  machine the torch default (12 threads) is the fastest setting.

## BF16 (experimental)

Same inputs and CPU, 4 threads, 1 warm-up + 5 runs: encode 8.64 s and decode 17.22 s (medians), about **10× slower
than FP32** — the 155U has no native BF16 instructions (no AVX512-BF16 / AMX). Token agreement with FP32: morphology
98.8–100 %, amplitude 97.4–100 %; rel-L1 changes by −0.07 to +0.17 percentage points. BF16 is not recommended on
this class of CPU.

## Optimisations tried

Measured against the shipped path, 5 + 20 interleaved runs at 4 threads (`optim_experiments.json`):

| variant | encode median | decode median | parity | adopted |
|---|---|---|---|---|
| baseline | 0.893 s | 1.660 s | — | — |
| reuse the fixed grid's collated tensors, fill values only | 0.881 s (−1.4 %) | 1.659 s | bitwise-identical batch | no: within noise (p95 higher) |
| `torch.set_flush_denormal(True)` | 0.881 s (−1.3 %) | 1.657 s | tokens 100 %, rec diff 0 | no: within noise |

No optimisation was adopted: both gains are inside run-to-run variance. The remaining cost is the model's own dense
compute (FiLM field on 36,100 point–patch pairs, two 512-wide graph mixers over 12,864 edges); reducing it would mean
changing the model, which is out of scope.

## Reproduction (Phase II, step A1)

The full benchmark was re-run on the same machine with the same protocol
(`benchmarks/results/phase2A_repro_fp32.json`) and compared with rules fixed beforehand
(`scripts/compare_benchmarks.py`, report `benchmarks/results/phase2A_repro_comparison.md`):

- Deterministic quantities reproduced exactly: file and payload sizes, all accuracy metrics on the 12 fields,
  100 % token agreement with upstream, identical tokens across 1-12 threads, pooled rel-L1 0.007312.
- Every inference latency (encode, decode, upstream pipeline at 1/2/4/8/12 threads) and the end-to-end time
  reproduced within +1.6 % (tolerances 5-33 %). Peak memory 658.8 MiB (was 657.9).
- **Not reproduced under the pre-set rule: model load**, +23.2 % (0.342 s vs 0.278 s; tolerance 19.9 %). Its samples
  are bimodal (first 7 at the reference level, then a step up; same minimum), consistent with a mid-run change of
  system state. A separate re-measurement of model load alone gave 0.272 s (-2.0 %). The verdict is left as recorded.

## Dataset evaluation (Phase II, step B)

1,232 evaluation fields: 840 synthetic (14 families × 60) and 392 slices of public datasets (PDEBench, The Well),
described with provenance, licences and distribution classes in [`datasets.md`](datasets.md). Normalisation: one
affine transform per dataset, fitted on a separate calibration split (208 fields) and applied unchanged. The pilot
split (110 fields) was used for development; the evaluation split was run once and its thresholds were not tuned.
Report: `benchmarks/results/datasets/evaluation/report.{md,json}` and `rel_l2_anomaly.png`.

| distribution class | fields | median rel-L1 | p95 rel-L1 | median rel-L2 anomaly |
|---|---|---|---|---|
| held-out trajectories of a training dataset (PDEBench CNS M1.0) | 100 | 0.39 % | 0.84 % | 0.77 % |
| physical systems absent from training (KdV, Burgers, heat, shallow water, diffusion–reaction, Darcy, Gray–Scott) | 712 | 0.70 % | 4.5 % | 1.2 % |
| unseen synthetic datasets incl. stress tests | 420 | 1.04 % | 26 % | 2.6 % |

`rel-L2 anomaly` = ‖error‖ / ‖field − mean‖ (error relative to the field's variation). The lower error on held-out
trajectories of a trained dataset is expected; the classes are provenance labels, and these numbers do not by
themselves establish out-of-distribution generalisation.

Failure cases (all kept in the report):

- **Near-constant fields**: variation of 1e-6…1e-2 (relative) lies below the codec's resolution (~1e-2 in normalised
  units): rel-L2 anomaly up to ~2,800 while rel-L1 stays at 0.1–3 % because of the offset. A degenerate Burgers sample
  (two nearly equal plateaus, field range 2e-5) shows the same.
- **High dynamic range (log-normal)**: with one affine normalisation per dataset, the largest fields reach
  |y| = 50–14,000 (9 of 60 above the warning level) and lose most structure (rel-L2 anomaly up to 0.99). Pooled
  rel-L1 over the whole corpus (0.66) is dominated by these fields and is not a meaningful summary.
- **Multiscale Fourier fields** (energy up to wavenumber 60 on 128 points, i.e. below the 4×4 patch scale):
  rel-L1 up to 29 % (p95).
- **Gray–Scott species B**: 5.2 % median rel-L1, rel-L2 anomaly ~8 % (sharp reaction fronts).
- **Discontinuities** are smeared: per-field max-abs error median 0.83, p95 1.46, max 1.66, for jumps of up to 2
  (several can overlap).

Metric note: the first full run exposed Gray–Scott B fields with values ~1e-21 (species extinct), giving rel-L1 ~1e18.
Relative metrics are now NA when the reference norm is below 1e-6 × the dataset's normalisation scale (9 fields; 4
all-NA, 5 constant fields with only the anomaly metric NA); absolute errors are always reported. The reports were
re-scored from the cached reconstructions; the model was not re-run.

Performance across the 1,232 fields (12 threads): encode median 0.80 s (p95 0.94), decode median 1.39 s
(p95 1.60); files 3,723 B median (3,726 B max). Public data: 246.5 MiB transferred by range requests (calibration +
evaluation); 36 MB of extracted slices cached locally.

## Compression comparison (Phase II, step C — closed)

Competitive compression is no longer a project objective (revised specification); these are the final measured
results. Report: `benchmarks/results/compression/evaluation/report.md` and figures. Same 1,232 fields as above,
identical float32 inputs; complete byte strings for every method (Ariadne: its real `.acpu` file); matching on rel-L1
with bisection only on monotone brackets and dense sweeps otherwise; achieved points reported.

| baseline (library) | bytes needed for Ariadne's rel-L1, median [p5–p95] × Ariadne | fields where smaller than Ariadne |
|---|---|---|
| SZ3 absolute bound (pysz) | 0.36 [0.05–1.03] | 94.2 % |
| wavelet bior4.4 + quantisation + zstd | 0.34 [0.02–1.09] | 93.0 % |
| ZFP fixed accuracy (zfpy) | 1.40 [0.43–2.09] | 31.0 % |
| ZFP fixed rate (zfpy) | 1.66 [0.83–2.08] | 8.7 % |
| DCT truncation + zstd | 1.67 [0.01–16.3] | 33.5 % |
| Zstandard (lossless) | 16.1 × | — |

At matched rel-L1, SZ3 also has a lower max-abs error (median 0.16× Ariadne's) and a hard error bound. With the
62 MB checkpoint counted once, Ariadne beats raw float32 after ~1,004 fields and never amortises against SZ3 or the
wavelet codec. Warm encode + decode on the KdV field (fresh process, 10 runs): SZ3 1.2 ms, ZFP 0.2–0.5 ms, wavelet
11 ms, Ariadne 2.4 s (12 threads); peak memory 30–50 MiB vs 778 MiB. Ariadne is a tokenizer: its fixed 23-bit tokens are designed for learned models, not for storage
efficiency, and as a general-purpose compressor it is not competitive with SZ3 or wavelet coding. MGARD: no wheels
(unsupported).
