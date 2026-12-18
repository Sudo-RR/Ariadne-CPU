# Ariadne-CPU benchmark (2026-12-18T16:02:31)

CPU Intel(R) Core(TM) Ultra 7 155U (12 cores / 14 threads), 31.5 GB, Windows-10-10.0.26200-SP0; Python 3.11.9, torch 2.16.0+cpu; AC power: True.
Checkpoint SHA256 `6d3738e7af2680d270db579d7ece4c09bf9b7351f23c75abdbd13820fa2348bd`; upstream `a982ee125cff`. Precision FP32 unless stated. 5 warm-up + 20 measured runs per entry; field `sinusoid` 128x128.

## Latency (seconds, default threads = 4)

| stage | median | p95 | n |
|---|---|---|---|
| model_load | 0.2775 | 0.3327 | 20 |
| checkpoint_sha256 | 0.0731 | 0.0731 | 1 |
| geometry_cold | 0.0418 | 0.0867 | 20 |
| encode_batch_per_field | 0.0404 | 0.0833 | 20 |
| decode_batch_cached | 0.0000 | 0.0000 | 20 |
| pack | 0.0002 | 0.0003 | 20 |
| unpack | 0.0001 | 0.0001 | 20 |
| file_write | 0.0005 | 0.0008 | 20 |
| file_read | 0.0017 | 0.0022 | 20 |
| end_to_end_with_file_io | 2.4894 | 2.5753 | 20 |

## Thread sweep (interleaved; seconds, median / p95)

| threads | encode | decode | encode+decode | fields/s | upstream reconstruct |
|---|---|---|---|---|---|
| 1 | 1.252 / 1.401 | 2.241 / 2.589 | 3.493 | 0.29 | 3.382 / 3.573 |
| 2 | 0.826 / 0.865 | 1.619 / 1.681 | 2.445 | 0.41 | 2.445 / 2.587 |
| 4 | 0.895 / 0.984 | 1.644 / 1.767 | 2.539 | 0.39 | 2.484 / 2.711 |
| 8 | 0.782 / 0.808 | 1.451 / 1.494 | 2.233 | 0.45 | 2.178 / 2.243 |
| 12 | 0.759 / 0.793 | 1.390 / 1.432 | 2.149 | 0.47 | 2.118 / 2.167 |

## Size

Payload 2944 B, file 3662 B (header 718 B), float32 field 65536 B: ratio 22.26x (payload), 17.90x (whole file). Checkpoint weights (shared) excluded.

## Accuracy (identity normalisation)

Pooled rel-L1 over the corpus: 0.00731

| field | rel-L1 | rel-L2 | MAE | max abs | tokens = upstream | max abs vs upstream | tokens same for all thread counts |
|---|---|---|---|---|---|---|---|
| constant/s0 | 0.00585 | 0.00590 | 4.10e-03 | 6.85e-03 | 100.00% / 100.00% | 0.0e+00 | yes |
| near_constant/s0 | 0.00303 | 0.00310 | 2.12e-03 | 4.20e-03 | 100.00% / 100.00% | 2.4e-07 | yes |
| sinusoid/s0 | 0.00637 | 0.00658 | 2.58e-03 | 2.34e-02 | 100.00% / 100.00% | 2.4e-07 | yes |
| asym_gaussian/s0 | 0.01528 | 0.00867 | 1.35e-03 | 8.60e-03 | 100.00% / 100.00% | 2.4e-07 | yes |
| kdv_soliton/s0 | 0.01772 | 0.00938 | 1.42e-03 | 3.93e-02 | 100.00% / 100.00% | 3.6e-07 | yes |
| kdv_two_soliton/s0 | 0.01568 | 0.01706 | 2.51e-03 | 8.51e-02 | 100.00% / 100.00% | 4.2e-07 | yes |
| constant/s1 | 0.00449 | 0.00458 | 2.02e-03 | 3.17e-03 | 100.00% / 100.00% | 0.0e+00 | yes |
| near_constant/s1 | 0.00390 | 0.00509 | 1.76e-03 | 7.26e-03 | 100.00% / 100.00% | 1.2e-07 | yes |
| sinusoid/s1 | 0.00986 | 0.01136 | 4.00e-03 | 6.71e-02 | 100.00% / 100.00% | 3.0e-07 | yes |
| asym_gaussian/s1 | 0.01602 | 0.00794 | 1.19e-03 | 9.59e-03 | 100.00% / 100.00% | 3.0e-07 | yes |
| kdv_soliton/s1 | 0.01844 | 0.01052 | 1.49e-03 | 4.57e-02 | 100.00% / 100.00% | 3.6e-07 | yes |
| kdv_two_soliton/s1 | 0.01996 | 0.01517 | 2.77e-03 | 8.24e-02 | 100.00% / 100.00% | 4.8e-07 | yes |

## BF16 (experimental) vs FP32, same inputs

Timing at 4 threads (1 warm-up + 5 runs): encode 8.635 s, decode 17.220 s (medians).

| field | morph agree | amp agree | rel-L1 fp32 | rel-L1 bf16 | max abs bf16 vs fp32 |
|---|---|---|---|---|---|
| constant/s0 | 100.00% | 100.00% | 0.00585 | 0.00603 | 7.35e-04 |
| near_constant/s0 | 99.02% | 100.00% | 0.00303 | 0.00292 | 2.57e-03 |
| sinusoid/s0 | 99.22% | 99.61% | 0.00637 | 0.00636 | 1.61e-02 |
| asym_gaussian/s0 | 99.32% | 98.63% | 0.01528 | 0.01699 | 1.10e-02 |
| kdv_soliton/s0 | 99.71% | 98.63% | 0.01772 | 0.01782 | 1.22e-02 |
| kdv_two_soliton/s0 | 99.61% | 99.12% | 0.01568 | 0.01584 | 1.27e-02 |
| constant/s1 | 99.80% | 100.00% | 0.00449 | 0.00438 | 1.30e-03 |
| near_constant/s1 | 99.32% | 99.22% | 0.00390 | 0.00449 | 5.60e-03 |
| sinusoid/s1 | 98.83% | 99.32% | 0.00986 | 0.00988 | 2.91e-02 |
| asym_gaussian/s1 | 99.71% | 97.36% | 0.01602 | 0.01622 | 5.75e-03 |
| kdv_soliton/s1 | 99.02% | 98.34% | 0.01844 | 0.01775 | 1.76e-02 |
| kdv_two_soliton/s1 | 98.93% | 98.44% | 0.01996 | 0.02084 | 4.06e-02 |

Peak memory (fresh process: load + encode + decode): 657.9 MiB (peak_wset).
