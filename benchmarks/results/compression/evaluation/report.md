# Compression benchmark: split `evaluation` (2026-12-18T20:23:34)

1232 fields (Phase B corpus, identical float32 inputs in physical units). Ariadne: its actual .acpu files and reconstructions from the Phase B run (implementation `80eb422ec2282dcf`, FP32, 12 threads). Baselines: complete self-describing byte strings; single-threaded libraries. Matching metric: rel-L1 (RMSE where rel-L1 is NA). Sizes and errors are deterministic; millisecond baseline latencies are indicative where the run shared the CPU with other work (the evaluation-split run did).

## Matched error: bytes a baseline needs to be at least as accurate as Ariadne (rel-L1 ≤ Ariadne's)

| compressor | matched | unmatched | non-monotone | bytes / Ariadne bytes, median [p5–p95] | smaller than Ariadne | achieved err / target (median) | max-abs / Ariadne max-abs (median) |
|---|---|---|---|---|---|---|---|
| sz3_abs | 1232 | 0 | 904 | 0.359 [0.050–1.029] | 94.2 % | 0.883 | 0.160 |
| zfp_accuracy | 1232 | 0 | 8 | 1.402 [0.434–2.090] | 31.0 % | 0.703 | 0.279 |
| zfp_rate | 1232 | 0 | 38 | 1.655 [0.830–2.077] | 8.7 % | 0.963 | 1.016 |
| wavelet_bior4.4 | 1232 | 0 | 794 | 0.338 [0.017–1.090] | 93.0 % | 0.989 | 0.391 |
| dct_truncate | 1232 | 0 | 75 | 1.665 [0.008–16.333] | 33.5 % | 0.943 | 0.652 |

Lossless reference (zstd level 19 on raw float32): median 60073 B (16.134× Ariadne's file).

## Matched size: error a baseline reaches within Ariadne's file size

| compressor | matched | unmatched | rel-L1 / Ariadne rel-L1, median [p5–p95] | lower error than Ariadne |
|---|---|---|---|---|
| sz3_abs | 1232 | 0 | 0.042 [0.00e+00–1.098] | 92.9 % |
| zfp_accuracy | 1213 | 19 | 2.929 [0.047–12.198] | 31.2 % |
| zfp_rate | 1232 | 0 | 5.329 [0.488–9.741] | 8.1 % |
| wavelet_bior4.4 | 1232 | 0 | 0.059 [5.67e-06–1.083] | 92.7 % |
| dct_truncate | 1232 | 0 | 1.912 [0.002–9.918] | 33.2 % |

## By distribution class (matched error: median bytes / Ariadne bytes)

| class | n | sz3_abs | zfp_accuracy | zfp_rate | wavelet_bior4.4 | dct_truncate |
|---|---|---|---|---|---|---|
| ood_physical_system | 712 | 0.368 | 1.368 | 1.689 | 0.367 | 1.990 |
| unseen_dataset | 420 | 0.323 | 1.186 | 1.606 | 0.272 | 0.927 |
| heldout_known | 100 | 0.405 | 1.605 | 1.553 | 0.297 | 1.162 |

## By dataset (matched error: median bytes / Ariadne bytes; < 1 means the baseline is smaller)

| dataset | n | Ariadne median rel-L1 | sz3_abs | zfp_accuracy | zfp_rate | wavelet_bior4.4 | dct_truncate |
|---|---|---|---|---|---|---|---|
| pdebench/2d_cfd_m1.0_eta0.01/Vx | 25 | 0.0040 | 0.394 | 1.561 | 1.516 | 0.275 | 1.060 |
| pdebench/2d_cfd_m1.0_eta0.01/Vy | 25 | 0.0043 | 0.341 | 1.603 | 1.586 | 0.281 | 1.059 |
| pdebench/2d_cfd_m1.0_eta0.01/density | 25 | 0.0025 | 0.746 | 1.712 | 1.760 | 0.678 | 2.753 |
| pdebench/2d_cfd_m1.0_eta0.01/pressure | 25 | 0.0016 | 0.302 | 1.484 | 1.450 | 0.214 | 0.606 |
| pdebench/2d_darcy_beta1.0/nu | 40 | 0.0051 | 0.162 | 0.989 | 2.241 | 0.711 | 16.424 |
| pdebench/2d_darcy_beta1.0/u | 40 | 0.0018 | 0.276 | 1.563 | 1.517 | 0.284 | 3.790 |
| pdebench/2d_diff_react/u | 40 | 0.0110 | 0.793 | 2.067 | 1.826 | 0.841 | 0.933 |
| pdebench/2d_diff_react/v | 40 | 0.0069 | 0.634 | 1.783 | 1.756 | 0.760 | 0.658 |
| pdebench/2d_rdb/h | 60 | 7.72e-04 | 0.363 | 1.196 | 1.827 | 0.400 | 1.754 |
| synthetic/burgers_cole_hopf | 60 | 0.0033 | 0.149 | 1.048 | 1.104 | 0.147 | 0.792 |
| synthetic/burgers_spectral | 60 | 0.0026 | 0.280 | 1.527 | 1.585 | 0.310 | 2.395 |
| synthetic/discontinuous | 60 | 0.0089 | 0.198 | 1.008 | 1.862 | 0.600 | 16.214 |
| synthetic/heat_2d | 60 | 0.0132 | 0.648 | 1.941 | 1.826 | 0.526 | 1.496 |
| synthetic/heat_xt | 60 | 0.0035 | 0.193 | 1.512 | 1.551 | 0.296 | 1.108 |
| synthetic/high_dynamic_range | 60 | 0.0856 | 0.218 | 0.741 | 0.882 | 0.182 | 0.578 |
| synthetic/kdv_1_soliton | 60 | 0.0189 | 0.304 | 0.385 | 1.621 | 0.234 | 2.134 |
| synthetic/kdv_2_soliton | 60 | 0.0122 | 0.423 | 0.691 | 1.792 | 0.388 | 2.268 |
| synthetic/kdv_3_soliton | 60 | 0.0089 | 0.489 | 0.918 | 1.965 | 0.532 | 2.663 |
| synthetic/multiscale_fourier | 60 | 0.0392 | 0.923 | 1.720 | 1.552 | 0.967 | 3.120 |
| synthetic/near_constant | 60 | 0.0027 | 0.038 | 0.933 | 0.899 | 0.013 | 0.008 |
| synthetic/smooth_random | 60 | 0.0035 | 0.467 | 1.846 | 1.741 | 0.306 | 1.679 |
| synthetic/wave_packet | 60 | 0.0186 | 0.465 | 0.995 | 1.774 | 0.320 | 0.564 |
| synthetic/waves_xt | 60 | 0.0081 | 0.535 | 1.988 | 1.938 | 0.115 | 0.329 |
| the_well/gray_scott/A | 36 | 0.0145 | 1.006 | 1.888 | 1.759 | 0.985 | 2.753 |
| the_well/gray_scott/B | 36 | 0.0522 | 1.107 | 1.670 | 1.689 | 1.169 | 3.895 |

## Storage amortisation (checkpoint 62,049,699 B counted once)

Ariadne mean file 3722 B. Break-even against raw float32 after 1004 fields.

| vs | mean bytes per field | break-even (fields) | per-field: never breaks even |
|---|---|---|---|
| zfp_accuracy (matched error) | 4938 | 51030 | 31.0 % |
| zfp_rate (matched error) | 5974 | 27545 | 8.7 % |
| sz3_abs (matched error) | 1634 | never | 94.2 % |
| dct_truncate (matched error) | 10497 | 9158 | 33.5 % |
| wavelet_bior4.4 (matched error) | 1631 | never | 93.0 % |
| zstd (lossless) | 46037 | 1466 | n/a |

## Latency and memory (fresh process per compressor, KdV soliton field)

| compressor | knob | cold total (import + setup + first encode/decode) | warm encode | warm decode | peak memory |
|---|---|---|---|---|---|
| ariadne | none | 5.753 s | 909.377 ms | 1509.604 ms | 777.9 MiB |
| sz3_abs | 0.006358374816738734 | 0.259 s | 0.958 ms | 0.283 ms | 30.8 MiB |
| zfp_accuracy | 0.1 | 0.250 s | 0.131 ms | 0.069 ms | 30.2 MiB |
| zfp_rate | 3.0074519062048335 | 0.274 s | 0.324 ms | 0.161 ms | 30.2 MiB |
| wavelet_bior4.4 | 0.034807005884284065 | 0.366 s | 9.499 ms | 1.719 ms | 36.7 MiB |
| dct_truncate | 42.0 | 0.722 s | 0.618 ms | 0.169 ms | 49.9 MiB |
| zstd | none | 0.233 s | 8.169 ms | 0.088 ms | 31.2 MiB |

Python + NumPy interpreter alone: 28.5 MiB. Ariadne runs with 12 threads; the baselines are single-threaded libraries (thread budgets differ and are stated).

Unsupported: mgard: MGARD: no binary wheels for Windows/Python 3.11 (pip finds no distribution); building from source is outside the project's dependency policy. Reported as unsupported, not dropped.
