# Dataset evaluation: split `pilot` (2026-12-18T19:07:41)

110 fields; checkpoint `6d3738e7af26`; implementation `80eb422ec2282dcf`; backend torch FP32, 12 threads; Intel(R) Core(TM) Ultra 7 155U; torch 2.16.0+cpu. Re-scored from cached reconstructions of that implementation (model not re-run).
Normalisation: one affine transform per dataset fitted on its calibration split (208 fields), applied unchanged. Errors are in physical units.

`rel_l2_anomaly` = ||error|| / ||field − mean(field)||: error relative to the field's variation (rel-L1 and rel-L2 are relative to the field's magnitude, which hides structural loss on fields with a large offset). Relative metrics are NA when the reference norm is below 1e-6 x the dataset's normalisation scale (numerically zero); absolute errors are always given.

Pooled rel-L1 over the whole corpus is dominated by the largest-magnitude fields (high-dynamic-range stress test) and is not a useful summary: overall 0.4183. Use the per-dataset and per-class rows.

## By dataset (median [p5–p95])

| dataset | class | category | n | pooled rel-L1 | rel-L1 | rel-L2 anomaly | max abs | |y|>50 | amp-saturated |
|---|---|---|---|---|---|---|---|---|---|
| pdebench/2d_cfd_m1.0_eta0.01/Vx | heldout_known | public | 3 | 0.0051 | 0.0030 [0.0026–0.0068] | 0.0044 [0.0038–0.0099] | 0.0077 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/Vy | heldout_known | public | 3 | 0.0053 | 0.0035 [0.0033–0.0081] | 0.0041 [0.0039–0.0067] | 0.0050 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/density | heldout_known | public | 3 | 0.0016 | 0.0016 [0.0012–0.0039] | 0.0201 [0.0184–0.0724] | 0.1204 | 0 | 0 |
| pdebench/2d_cfd_m1.0_eta0.01/pressure | heldout_known | public | 3 | 0.0016 | 0.0012 [0.0011–0.0040] | 0.0235 [0.0168–0.0282] | 0.1421 | 0 | 0 |
| pdebench/2d_darcy_beta1.0/nu | ood_physical_system | public | 3 | 0.0045 | 0.0042 [0.0041–0.0055] | 0.0207 [0.0153–0.0273] | 0.3623 | 0 | 0 |
| pdebench/2d_darcy_beta1.0/u | ood_physical_system | public | 3 | 0.0017 | 0.0018 [0.0016–0.0020] | 0.0048 [0.0042–0.0053] | 0.0050 | 0 | 0 |
| pdebench/2d_diff_react/u | ood_physical_system | public | 3 | 0.0077 | 0.0068 [0.0064–0.0104] | 0.0081 [0.0079–0.0120] | 0.0111 | 0 | 0 |
| pdebench/2d_diff_react/v | ood_physical_system | public | 3 | 0.0083 | 0.0047 [0.0044–0.0324] | 0.0061 [0.0058–0.0337] | 0.0048 | 0 | 0 |
| pdebench/2d_rdb/h | ood_physical_system | public | 4 | 6.68e-04 | 6.51e-04 [6.14e-04–7.43e-04] | 0.0208 [0.0175–0.0236] | 0.0358 | 0 | 0 |
| synthetic/burgers_cole_hopf | ood_physical_system | analytical | 5 | 0.0028 | 0.0025 [0.0021–0.0048] | 0.0063 [0.0030–0.0409] | 0.0111 | 0 | 0 |
| synthetic/burgers_spectral | ood_physical_system | numerical | 5 | 0.0026 | 0.0026 [0.0025–0.0029] | 0.0033 [0.0030–0.0037] | 0.0257 | 0 | 0 |
| synthetic/discontinuous | unseen_dataset | stress | 5 | 0.0088 | 0.0096 [0.0046–0.0406] | 0.0425 [0.0292–0.0664] | 1.2293 | 0 | 0 |
| synthetic/heat_2d | ood_physical_system | analytical | 5 | 0.0092 | 0.0105 [0.0045–0.0176] | 0.0126 [0.0052–0.0195] | 0.0422 | 0 | 0 |
| synthetic/heat_xt | ood_physical_system | analytical | 5 | 0.0036 | 0.0029 [0.0025–0.0078] | 0.0034 [0.0029–0.0082] | 0.0239 | 0 | 0 |
| synthetic/high_dynamic_range | unseen_dataset | stress | 5 | 0.4709 | 0.0489 [0.0422–0.5360] | 0.0171 [0.0130–0.7697] | 27.3220 | 2 | 0 |
| synthetic/kdv_1_soliton | ood_physical_system | analytical | 5 | 0.0173 | 0.0169 [0.0152–0.0191] | 0.0088 [0.0072–0.0122] | 0.0316 | 0 | 0 |
| synthetic/kdv_2_soliton | ood_physical_system | analytical | 5 | 0.0133 | 0.0146 [0.0103–0.0152] | 0.0148 [0.0090–0.0184] | 0.0814 | 0 | 0 |
| synthetic/kdv_3_soliton | ood_physical_system | analytical | 5 | 0.0092 | 0.0091 [0.0081–0.0105] | 0.0135 [0.0119–0.0157] | 0.1200 | 0 | 0 |
| synthetic/multiscale_fourier | unseen_dataset | stress | 5 | 0.0965 | 0.1003 [0.0190–0.1883] | 0.1054 [0.0198–0.1978] | 0.6527 | 0 | 0 |
| synthetic/near_constant | unseen_dataset | stress | 5 | 0.0139 | 0.0166 [0.0049–0.1819] | 70.2619 [11.7293–833.3833] | 0.0151 | 0 | 0 |
| synthetic/smooth_random | unseen_dataset | stress | 5 | 0.0124 | 0.0119 [0.0031–0.0210] | 0.0165 [0.0037–0.0260] | 0.1648 | 0 | 0 |
| synthetic/wave_packet | unseen_dataset | stress | 5 | 0.0151 | 0.0164 [0.0125–0.0231] | 0.0186 [0.0141–0.0222] | 0.0394 | 0 | 0 |
| synthetic/waves_xt | unseen_dataset | analytical | 5 | 0.0084 | 0.0086 [0.0030–0.0164] | 0.0117 [0.0041–0.0205] | 0.1933 | 0 | 0 |
| the_well/gray_scott/A | ood_physical_system | public | 6 | 0.0101 | 0.0132 [0.0025–0.0177] | 0.0725 [0.0363–0.0892] | 0.0932 | 0 | 0 |
| the_well/gray_scott/B | ood_physical_system | public | 6 | 0.0590 | 0.0691 [0.0396–0.1014] | 0.0862 [0.0732–0.1047] | 0.0872 | 0 | 0 |

## By distribution class

| class | n | pooled rel-L1 | median rel-L2 anomaly |
|---|---|---|---|
| heldout_known | 12 | 0.0017 | 0.0133 |
| ood_physical_system | 63 | 0.0065 | 0.0126 |
| unseen_dataset | 35 | 0.4599 | 0.0247 |

## Performance

Per field, as measured when each result was computed (12 threads): encode median 0.810 s (p95 0.949), decode median 1.430 s (p95 1.538), n = 110. This report's wall time: 0 s.
File size: 3723 B median (max 3726 B).

## Failure cases: 15 worst fields by rel-L2 anomaly

| field | rel-L2 anomaly | rel-L1 | max abs | field std |
|---|---|---|---|---|
| synthetic/near_constant/pilot-0002 | 875.9272 | 0.0166 | 0.0151 | 1.42e-05 |
| synthetic/near_constant/pilot-0003 | 663.2078 | 0.2178 | 0.0174 | 2.46e-05 |
| synthetic/near_constant/pilot-0004 | 70.2619 | 0.0049 | 0.0101 | 9.52e-05 |
| synthetic/near_constant/pilot-0001 | 14.3355 | 0.0049 | 0.0126 | 4.82e-04 |
| synthetic/near_constant/pilot-0000 | 11.0778 | 0.0384 | 0.0192 | 0.0011 |
| synthetic/high_dynamic_range/pilot-0001 | 0.8699 | 0.6145 | 228872.5469 | 7411.3904 |
| synthetic/high_dynamic_range/pilot-0003 | 0.3688 | 0.2219 | 25209.8594 | 1716.0703 |
| synthetic/multiscale_fourier/pilot-0003 | 0.2142 | 0.2041 | 0.9230 | 1.0000 |
| synthetic/multiscale_fourier/pilot-0001 | 0.1323 | 0.1248 | 0.9064 | 1.0000 |
| the_well/gray_scott/B/pilot-spots_F_0.03_k_0.062-B-m00004-t0204 | 0.1078 | 0.0841 | 0.0967 | 0.1109 |
| synthetic/multiscale_fourier/pilot-0002 | 0.1054 | 0.1003 | 0.6527 | 1.0000 |
| the_well/gray_scott/B/pilot-worms_F_0.058_k_0.065-B-m00004-t0433 | 0.0956 | 0.0743 | 0.1560 | 0.1365 |
| the_well/gray_scott/A/pilot-spots_F_0.03_k_0.062-A-m00004-t0932 | 0.0929 | 0.0183 | 0.0899 | 0.1701 |
| the_well/gray_scott/B/pilot-bubbles_F_0.098_k_0.057-B-m00004-t0193 | 0.0921 | 0.1071 | 0.1477 | 0.0629 |
| the_well/gray_scott/B/pilot-maze_F_0.029_k_0.057-B-m00004-t0495 | 0.0803 | 0.0367 | 0.0462 | 0.0971 |

Fields with relative metrics NA (numerically zero reference): 0.

Fields with normalised |y| > 50 or saturated amplitude codes: 2.
- synthetic/high_dynamic_range/pilot-0001: |y|max 786, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.8699
- synthetic/high_dynamic_range/pilot-0003: |y|max 131, amplitude codes at 0/1023: 0.0 %, rel-L2 anomaly 0.3688
