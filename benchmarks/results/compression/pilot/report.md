# Compression benchmark: split `pilot` (2026-12-18T20:24:20)

110 fields (Phase B corpus, identical float32 inputs in physical units). Ariadne: its actual .acpu files and reconstructions from the Phase B run (implementation `80eb422ec2282dcf`, FP32, 12 threads). Baselines: complete self-describing byte strings; single-threaded libraries. Matching metric: rel-L1 (RMSE where rel-L1 is NA). Sizes and errors are deterministic; millisecond baseline latencies are indicative where the run shared the CPU with other work (the evaluation-split run did).

## Matched error: bytes a baseline needs to be at least as accurate as Ariadne (rel-L1 ≤ Ariadne's)

| compressor | matched | unmatched | non-monotone | bytes / Ariadne bytes, median [p5–p95] | smaller than Ariadne | achieved err / target (median) | max-abs / Ariadne max-abs (median) |
|---|---|---|---|---|---|---|---|
| sz3_abs | 110 | 0 | 76 | 0.446 [0.081–1.088] | 88.2 % | 0.894 | 0.162 |
| zfp_accuracy | 110 | 0 | 1 | 1.430 [0.459–2.105] | 30.0 % | 0.709 | 0.269 |
| zfp_rate | 110 | 0 | 4 | 1.689 [0.933–2.110] | 6.4 % | 0.968 | 0.958 |
| wavelet_bior4.4 | 110 | 0 | 70 | 0.439 [0.055–1.196] | 88.2 % | 0.987 | 0.414 |
| dct_truncate | 110 | 0 | 8 | 1.822 [0.103–16.321] | 30.0 % | 0.941 | 0.630 |

Lossless reference (zstd level 19 on raw float32): median 59938 B (16.097× Ariadne's file).

## Matched size: error a baseline reaches within Ariadne's file size

| compressor | matched | unmatched | rel-L1 / Ariadne rel-L1, median [p5–p95] | lower error than Ariadne |
|---|---|---|---|---|
| sz3_abs | 110 | 0 | 0.064 [0.00e+00–1.306] | 87.3 % |
| zfp_accuracy | 108 | 2 | 2.979 [0.071–12.789] | 31.5 % |
| zfp_rate | 110 | 0 | 5.547 [0.900–9.421] | 5.5 % |
| wavelet_bior4.4 | 108 | 2 | 0.095 [3.80e-06–1.164] | 89.8 % |
| dct_truncate | 110 | 0 | 2.505 [0.006–9.078] | 30.0 % |

## By distribution class (matched error: median bytes / Ariadne bytes)

| class | n | sz3_abs | zfp_accuracy | zfp_rate | wavelet_bior4.4 | dct_truncate |
|---|---|---|---|---|---|---|
| ood_physical_system | 63 | 0.399 | 1.419 | 1.723 | 0.487 | 1.997 |
| unseen_dataset | 35 | 0.527 | 1.429 | 1.620 | 0.364 | 1.111 |
| heldout_known | 12 | 0.344 | 1.490 | 1.483 | 0.247 | 0.998 |

## By dataset (matched error: median bytes / Ariadne bytes; < 1 means the baseline is smaller)

| dataset | n | Ariadne median rel-L1 | sz3_abs | zfp_accuracy | zfp_rate | wavelet_bior4.4 | dct_truncate |
|---|---|---|---|---|---|---|---|
| pdebench/2d_cfd_m1.0_eta0.01/Vx | 3 | 0.0030 | 0.316 | 1.524 | 1.585 | 0.279 | 1.059 |
| pdebench/2d_cfd_m1.0_eta0.01/Vy | 3 | 0.0035 | 0.372 | 1.405 | 1.448 | 0.214 | 0.938 |
| pdebench/2d_cfd_m1.0_eta0.01/density | 3 | 0.0016 | 0.578 | 1.729 | 1.760 | 0.581 | 2.351 |
| pdebench/2d_cfd_m1.0_eta0.01/pressure | 3 | 0.0012 | 0.185 | 1.306 | 1.278 | 0.146 | 0.351 |
| pdebench/2d_darcy_beta1.0/nu | 3 | 0.0042 | 0.134 | 0.987 | 2.241 | 0.571 | 16.449 |
| pdebench/2d_darcy_beta1.0/u | 3 | 0.0018 | 0.275 | 1.640 | 1.551 | 0.305 | 4.169 |
| pdebench/2d_diff_react/u | 3 | 0.0068 | 0.767 | 2.080 | 1.930 | 0.833 | 0.708 |
| pdebench/2d_diff_react/v | 3 | 0.0047 | 0.689 | 1.904 | 1.859 | 0.790 | 0.560 |
| pdebench/2d_rdb/h | 4 | 6.51e-04 | 0.497 | 1.350 | 1.930 | 0.504 | 1.857 |
| synthetic/burgers_cole_hopf | 5 | 0.0025 | 0.146 | 1.025 | 1.036 | 0.142 | 0.660 |
| synthetic/burgers_spectral | 5 | 0.0026 | 0.241 | 1.512 | 1.516 | 0.305 | 2.024 |
| synthetic/discontinuous | 5 | 0.0096 | 0.299 | 1.006 | 2.034 | 0.790 | 16.441 |
| synthetic/heat_2d | 5 | 0.0105 | 0.670 | 1.895 | 1.860 | 0.487 | 1.826 |
| synthetic/heat_xt | 5 | 0.0029 | 0.190 | 1.577 | 1.585 | 0.284 | 0.718 |
| synthetic/high_dynamic_range | 5 | 0.0489 | 0.251 | 0.770 | 1.002 | 0.214 | 1.110 |
| synthetic/kdv_1_soliton | 5 | 0.0169 | 0.282 | 0.434 | 1.552 | 0.209 | 1.819 |
| synthetic/kdv_2_soliton | 5 | 0.0146 | 0.459 | 0.662 | 1.792 | 0.433 | 2.564 |
| synthetic/kdv_3_soliton | 5 | 0.0091 | 0.464 | 0.894 | 1.965 | 0.521 | 2.673 |
| synthetic/multiscale_fourier | 5 | 0.1003 | 1.073 | 1.649 | 1.483 | 1.094 | 3.519 |
| synthetic/near_constant | 5 | 0.0166 | 0.038 | 0.761 | 0.727 | 0.013 | 0.008 |
| synthetic/smooth_random | 5 | 0.0119 | 0.857 | 1.844 | 1.689 | 0.728 | 1.513 |
| synthetic/wave_packet | 5 | 0.0164 | 0.635 | 0.741 | 1.860 | 0.232 | 0.668 |
| synthetic/waves_xt | 5 | 0.0086 | 0.586 | 2.336 | 2.077 | 0.106 | 0.923 |
| the_well/gray_scott/A | 6 | 0.0132 | 0.987 | 1.924 | 1.776 | 0.925 | 2.915 |
| the_well/gray_scott/B | 6 | 0.0691 | 1.088 | 1.497 | 1.723 | 1.198 | 4.025 |

## Storage amortisation (checkpoint 62,049,699 B counted once)

Ariadne mean file 3722 B. Break-even against raw float32 after 1004 fields.

| vs | mean bytes per field | break-even (fields) | per-field: never breaks even |
|---|---|---|---|
| zfp_accuracy (matched error) | 5044 | 46928 | 30.9 % |
| zfp_rate (matched error) | 6037 | 26805 | 6.4 % |
| sz3_abs (matched error) | 1869 | never | 88.2 % |
| dct_truncate (matched error) | 10587 | 9039 | 30.0 % |
| wavelet_bior4.4 (matched error) | 1842 | never | 88.2 % |
| zstd (lossless) | 48073 | 1399 | n/a |

## Latency and memory (fresh process per compressor, KdV soliton field)

| compressor | knob | cold total (import + setup + first encode/decode) | warm encode | warm decode | peak memory |
|---|---|---|---|---|---|
| ariadne | none | 5.937 s | 871.247 ms | 1473.620 ms | 782.7 MiB |
| sz3_abs | 0.006506288748655567 | 0.237 s | 0.894 ms | 0.267 ms | 30.5 MiB |
| zfp_accuracy | 0.1 | 0.229 s | 0.118 ms | 0.075 ms | 30.2 MiB |
| zfp_rate | 3.0622314593371307 | 0.237 s | 0.346 ms | 0.169 ms | 29.9 MiB |
| wavelet_bior4.4 | 0.032552170079526384 | 0.301 s | 7.440 ms | 1.472 ms | 36.6 MiB |
| dct_truncate | 44.0 | 0.604 s | 0.697 ms | 0.173 ms | 50.2 MiB |
| zstd | none | 0.241 s | 7.828 ms | 0.071 ms | 31.4 MiB |

Python + NumPy interpreter alone: 28.4 MiB. Ariadne runs with 12 threads; the baselines are single-threaded libraries (thread budgets differ and are stated).

Unsupported: mgard: MGARD: no binary wheels for Windows/Python 3.11 (pip finds no distribution); building from source is outside the project's dependency policy. Reported as unsupported, not dropped.
