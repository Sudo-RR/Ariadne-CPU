# Dataset evaluation: split `evaluation` (2026-12-18T19:08:29)

1232 fields; checkpoint `6d3738e7af26`; implementation `80eb422ec2282dcf`; backend torch FP32, 12 threads; Intel(R) Core(TM) Ultra 7 155U; torch 2.16.0+cpu. Re-scored from cached reconstructions of that implementation (model not re-run).
Normalisation: one affine transform per dataset fitted on its calibration split (208 fields), applied unchanged. Errors are in physical units.

`rel_l2_anomaly` = ||error|| / ||field − mean(field)||: error relative to the field's variation (rel-L1 and rel-L2 are relative to the field's magnitude, which hides structural loss on fields with a large offset). Relative metrics are NA when the reference norm is below 1e-6 x the dataset's normalisation scale (numerically zero); absolute errors are always given.

Pooled rel-L1 over the whole corpus is dominated by the largest-magnitude fields (high-dynamic-range stress test) and is not a useful summary: overall 0.6628. Use the per-dataset and per-class rows.

## By dataset (median [p5–p95])

| dataset | class | category | n | pooled rel-L1 | rel-L1 | rel-L2 anomaly | max abs | |y|>50 | amp-saturated |
|---|---|---|---|---|---|---|---|---|---|
| pdebench/2d_cfd_m1.0_eta0.01/Vx | heldout_known | public | 25 | 0.0039 | 0.0040 [0.0027–0.0079] | 0.0046 [0.0030–0.0080] | 0.0073 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/Vy | heldout_known | public | 25 | 0.0056 | 0.0043 [0.0034–0.0069] | 0.0048 [0.0036–0.0075] | 0.0080 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/density | heldout_known | public | 25 | 0.0032 | 0.0025 [0.0013–0.0072] | 0.0323 [0.0151–0.0703] | 0.1556 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/pressure | heldout_known | public | 25 | 0.0016 | 0.0016 [6.76e-04–0.0084] | 0.0147 [0.0063–0.0823] | 0.2763 | 0 | 0 |
| pdebench/2d_darcy_beta1.0/nu | ood_physical_system | public | 40 | 0.0052 | 0.0051 [0.0041–0.0099] | 0.0267 [0.0184–0.0390] | 0.5793 | 0 | 0 |
| pdebench/2d_darcy_beta1.0/u | ood_physical_system | public | 40 | 0.0017 | 0.0018 [0.0014–0.0022] | 0.0050 [0.0039–0.0088] | 0.0057 | 0 | 0 |
| pdebench/2d_diff_react/u | ood_physical_system | public | 40 | 0.0159 | 0.0110 [0.0048–0.0763] | 0.0125 [0.0068–0.0789] | 0.0117 | 0 | 0 |
| pdebench/2d_diff_react/v | ood_physical_system | public | 40 | 0.0096 | 0.0069 [0.0037–0.0295] | 0.0078 [0.0051–0.0301] | 0.0032 | 0 | 0 |
| pdebench/2d_rdb/h | ood_physical_system | public | 60 | 8.37e-04 | 7.72e-04 [6.45e-04–0.0013] | 0.0240 [0.0192–0.0388] | 0.0484 | 0 | 0 |
| synthetic/burgers_cole_hopf | ood_physical_system | analytical | 60 | 0.0038 | 0.0033 [0.0010–0.0124] | 0.0094 [0.0030–0.2822] | 0.0135 | 0 | 0 |
| synthetic/burgers_spectral | ood_physical_system | numerical | 60 | 0.0027 | 0.0026 [0.0021–0.0036] | 0.0034 [0.0025–0.0099] | 0.0253 | 0 | 0 |
| synthetic/discontinuous | unseen_dataset | stress | 60 | 0.0083 | 0.0089 [0.0037–0.0228] | 0.0336 [0.0211–0.0850] | 0.8316 | 0 | 0 |
| synthetic/heat_2d | ood_physical_system | analytical | 60 | 0.0129 | 0.0132 [0.0043–0.0658] | 0.0159 [0.0054–0.0691] | 0.0635 | 0 | 0 |
| synthetic/heat_xt | ood_physical_system | analytical | 60 | 0.0032 | 0.0035 [0.0017–0.0083] | 0.0040 [0.0021–0.0109] | 0.0209 | 0 | 0 |
| synthetic/high_dynamic_range | unseen_dataset | stress | 60 | 0.7458 | 0.0856 [0.0195–0.6617] | 0.0608 [0.0083–0.8475] | 8.5904 | 9 | 0 |
| synthetic/kdv_1_soliton | ood_physical_system | analytical | 60 | 0.0191 | 0.0189 [0.0151–0.0236] | 0.0117 [0.0072–0.0184] | 0.0495 | 0 | 0 |
| synthetic/kdv_2_soliton | ood_physical_system | analytical | 60 | 0.0127 | 0.0122 [0.0084–0.0169] | 0.0129 [0.0064–0.0193] | 0.0734 | 0 | 0 |
| synthetic/kdv_3_soliton | ood_physical_system | analytical | 60 | 0.0090 | 0.0089 [0.0059–0.0118] | 0.0134 [0.0085–0.0166] | 0.1079 | 0 | 0 |
| synthetic/multiscale_fourier | unseen_dataset | stress | 60 | 0.0775 | 0.0392 [0.0077–0.2863] | 0.0416 [0.0087–0.3018] | 0.2155 | 0 | 0 |
| synthetic/near_constant | unseen_dataset | stress | 60 | 0.0031 | 0.0027 [0.0010–0.0292] | 24.1992 [0.3677–1651.3511] | 0.0124 | 0 | 0 |
| synthetic/smooth_random | unseen_dataset | stress | 60 | 0.0052 | 0.0035 [0.0020–0.0163] | 0.0041 [0.0027–0.0187] | 0.0420 | 0 | 0 |
| synthetic/wave_packet | unseen_dataset | stress | 60 | 0.0198 | 0.0186 [0.0045–0.0524] | 0.0182 [0.0028–0.0682] | 0.0404 | 0 | 0 |
| synthetic/waves_xt | unseen_dataset | analytical | 60 | 0.0097 | 0.0081 [0.0028–0.0208] | 0.0110 [0.0031–0.0250] | 0.0655 | 0 | 0 |
| the_well/gray_scott/A | ood_physical_system | public | 36 | 0.0111 | 0.0145 [0.0011–0.0184] | 0.0748 [0.0352–0.0927] | 0.0880 | 0 | 0 |
| the_well/gray_scott/B | ood_physical_system | public | 36 | 0.0596 | 0.0522 [0.0370–0.0902] | 0.0809 [0.0716–0.1193] | 0.0877 | 0 | 0 |

## By distribution class

| class | n | pooled rel-L1 | median rel-L2 anomaly |
|---|---|---|---|
| heldout_known | 100 | 0.0018 | 0.0077 |
| ood_physical_system | 712 | 0.0064 | 0.0121 |
| unseen_dataset | 420 | 0.7285 | 0.0261 |

## Performance

Per field, as measured when each result was computed (12 threads): encode median 0.799 s (p95 0.944), decode median 1.392 s (p95 1.601), n = 1232. This report's wall time: 4 s.
File size: 3723 B median (max 3726 B).

## Failure cases: 15 worst fields by rel-L2 anomaly

| field | rel-L2 anomaly | rel-L1 | max abs | field std |
|---|---|---|---|---|
| synthetic/near_constant/evaluation-0009 | 2826.5860 | 0.0030 | 0.0184 | 3.37e-06 |
| synthetic/near_constant/evaluation-0025 | 2400.3459 | 0.0035 | 0.0150 | 4.33e-06 |
| synthetic/near_constant/evaluation-0050 | 2254.8581 | 0.0041 | 0.0135 | 4.51e-06 |
| synthetic/burgers_cole_hopf/evaluation-0025 | 1821.8423 | 0.1087 | 0.0120 | 6.00e-06 |
| synthetic/near_constant/evaluation-0058 | 1584.2948 | 0.0023 | 0.0115 | 4.18e-06 |
| synthetic/near_constant/evaluation-0003 | 1047.9219 | 0.0023 | 0.0068 | 3.37e-06 |
| synthetic/near_constant/evaluation-0023 | 952.0091 | 0.0037 | 0.0070 | 6.13e-06 |
| synthetic/near_constant/evaluation-0029 | 922.8204 | 0.0080 | 0.0095 | 8.25e-06 |
| synthetic/near_constant/evaluation-0016 | 878.1568 | 0.0035 | 0.0133 | 9.17e-06 |
| synthetic/near_constant/evaluation-0039 | 845.7401 | 0.0022 | 0.0186 | 7.35e-06 |
| synthetic/near_constant/evaluation-0028 | 697.4005 | 0.0044 | 0.0152 | 1.24e-05 |
| synthetic/near_constant/evaluation-0014 | 696.7698 | 0.0082 | 0.0096 | 9.39e-06 |
| synthetic/near_constant/evaluation-0015 | 544.2969 | 0.0151 | 0.0061 | 9.36e-06 |
| synthetic/near_constant/evaluation-0027 | 417.7434 | 0.0037 | 0.0064 | 9.97e-06 |
| synthetic/near_constant/evaluation-0021 | 370.2365 | 0.0048 | 0.0073 | 1.48e-05 |

Fields with relative metrics NA (numerically zero reference): 9.
- synthetic/near_constant/evaluation-0052: RMSE 0.0021, max abs 0.0076; rel-L2-anomaly NA: below 1e-06 x dataset scale 1.62 (rms 0.962, std 1.12e-06)
- pdebench/2d_darcy_beta1.0/nu/evaluation-nu-m02497-t0000: RMSE 0.0013, max abs 0.0022; rel-L2-anomaly NA: below 1e-06 x dataset scale 0.45 (rms 0.1, std 0)
- the_well/gray_scott/A/evaluation-gliders_F_0.014_k_0.054-A-m00018-t0924: RMSE 0.0011, max abs 0.0016; rel-L2-anomaly NA: below 1e-06 x dataset scale 0.251 (rms 1, std 0)
- the_well/gray_scott/A/evaluation-gliders_F_0.014_k_0.054-A-m00015-t0476: RMSE 0.0011, max abs 0.0016; rel-L2-anomaly NA: below 1e-06 x dataset scale 0.251 (rms 1, std 0)
- the_well/gray_scott/A/evaluation-gliders_F_0.014_k_0.054-A-m00012-t0273: RMSE 0.0011, max abs 0.0016; rel-L2-anomaly NA: below 1e-06 x dataset scale 0.251 (rms 1, std 0)
- the_well/gray_scott/B/evaluation-gliders_F_0.014_k_0.054-B-m00015-t0544: RMSE 1.36e-04, max abs 5.45e-04; rel-L1, rel-L2 and rel-L2-anomaly NA: below 1e-06 x dataset scale 0.127 (rms 0, std 0)
- the_well/gray_scott/B/evaluation-gliders_F_0.014_k_0.054-B-m00012-t0086: RMSE 1.36e-04, max abs 5.45e-04; rel-L1, rel-L2 and rel-L2-anomaly NA: below 1e-06 x dataset scale 0.127 (rms 1.63e-22, std 1.56e-22)
- the_well/gray_scott/B/evaluation-gliders_F_0.014_k_0.054-B-m00017-t0738: RMSE 1.36e-04, max abs 5.45e-04; rel-L1, rel-L2 and rel-L2-anomaly NA: below 1e-06 x dataset scale 0.127 (rms 0, std 0)
- the_well/gray_scott/B/evaluation-gliders_F_0.014_k_0.054-B-m00018-t0299: RMSE 1.36e-04, max abs 5.45e-04; rel-L1, rel-L2 and rel-L2-anomaly NA: below 1e-06 x dataset scale 0.127 (rms 0, std 0)

Fields with normalised |y| > 50 or saturated amplitude codes: 9.
- synthetic/high_dynamic_range/evaluation-0001: |y|max 51.7, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.0529
- synthetic/high_dynamic_range/evaluation-0005: |y|max 105, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.3397
- synthetic/high_dynamic_range/evaluation-0007: |y|max 639, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.8716
- synthetic/high_dynamic_range/evaluation-0011: |y|max 78, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.2122
- synthetic/high_dynamic_range/evaluation-0016: |y|max 229, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.6144
- synthetic/high_dynamic_range/evaluation-0025: |y|max 57.3, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.0991
- synthetic/high_dynamic_range/evaluation-0040: |y|max 62.8, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.1229
- synthetic/high_dynamic_range/evaluation-0043: |y|max 1.42e+04, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.9943
- synthetic/high_dynamic_range/evaluation-0044: |y|max 66.5, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.1599
