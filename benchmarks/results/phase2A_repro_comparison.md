# Reproduction check: `phase2A_repro_fp32.json` vs `baseline_fp32.json`

Reference created 2026-12-18T16:02:31, new created 2026-12-18T16:51:30; same protocol: True.

## Deterministic quantities (must match exactly)

| quantity | reference | new | match |
|---|---|---|---|
| payload_bytes | 2944 | 2944 | yes |
| file_bytes | 3662 | 3662 | yes |
| accuracy metrics, 12 fields x 3 | | | yes |
| tokens = upstream, all fields | 100 % | 100 % | yes |
| tokens identical across threads | yes | yes | yes |
| pooled rel-L1 | 0.007312 | 0.007312 | |

## Latency medians (tolerance = max(5 %, reference spread, new spread))

| stage | threads | ref median (s) | new median (s) | change | tolerance | reproduced |
|---|---|---|---|---|---|---|
| model_load | 4 | 0.2775 | 0.3418 | +23.2 % | 19.9 % | NO |
| checkpoint_sha256 | 4 | 0.07306 | 0.06839 | | | not judged |
| geometry_cold | 4 | 0.0418 | 0.0493 | +17.8 % | 112.6 % | yes |
| encode_batch_per_field | 4 | 0.0404 | 0.0507 | +25.4 % | 107.1 % | yes |
| decode_batch_cached | 4 | 8e-07 | 8e-07 | | | not judged |
| pack | 4 | 0.0001676 | 0.0001637 | | | not judged |
| unpack | 4 | 9.915e-05 | 9.755e-05 | | | not judged |
| file_write | 4 | 0.0005372 | 0.0005445 | | | not judged |
| file_read | 4 | 0.0017 | 0.0017 | +4.1 % | 34.7 % | yes |
| end_to_end_with_file_io | 4 | 2.4894 | 2.4981 | +0.4 % | 5.0 % | yes |
| encode | 1 | 1.2518 | 1.2596 | +0.6 % | 23.4 % | yes |
| decode | 1 | 2.2412 | 2.2466 | +0.2 % | 33.0 % | yes |
| upstream_reconstruct | 1 | 3.3823 | 3.3621 | -0.6 % | 8.0 % | yes |
| encode | 2 | 0.8256 | 0.8315 | +0.7 % | 13.5 % | yes |
| decode | 2 | 1.6189 | 1.6360 | +1.1 % | 5.0 % | yes |
| upstream_reconstruct | 2 | 2.4449 | 2.4699 | +1.0 % | 5.8 % | yes |
| encode | 4 | 0.8950 | 0.9022 | +0.8 % | 10.0 % | yes |
| decode | 4 | 1.6442 | 1.6454 | +0.1 % | 7.5 % | yes |
| upstream_reconstruct | 4 | 2.4836 | 2.5221 | +1.6 % | 9.1 % | yes |
| encode | 8 | 0.7820 | 0.7900 | +1.0 % | 5.0 % | yes |
| decode | 8 | 1.4505 | 1.4657 | +1.0 % | 5.0 % | yes |
| upstream_reconstruct | 8 | 2.1780 | 2.1912 | +0.6 % | 5.0 % | yes |
| encode | 12 | 0.7586 | 0.7573 | -0.2 % | 5.8 % | yes |
| decode | 12 | 1.3900 | 1.4040 | +1.0 % | 9.7 % | yes |
| upstream_reconstruct | 12 | 2.1183 | 2.1468 | +1.3 % | 5.0 % | yes |
| bf16 encode (n=5) | 4 | 8.635 | 8.503 | | | not judged |
| bf16 decode (n=5) | 4 | 17.220 | 17.206 | | | not judged |

Peak memory: reference 657.9 MiB, new 658.8 MiB.

## Verdict

NOT REPRODUCED: latency model_load@4

## Diagnostic follow-up (does not change the verdict above)

The one failing stage, `model_load` (+23.2 % vs a 19.9 % tolerance), is bimodal in the new run: samples 1-7 are
0.257-0.294 s (as in the reference), samples 8-20 jump to 0.328-0.406 s; the minimum is unchanged (0.257 s vs 0.256 s).
That pattern points to a change of system state during the run (power/thermal state, background disk or antivirus
activity on the 62 MB file), not to the code, which did not change for this stage. A separate re-measurement of
`model_load` alone with the same 5 + 20 protocol (`phase2A_model_load_recheck.json`) gives median 0.272 s, p95 0.297 s
(-2.0 % vs reference). Model load is a one-off 0.3 s per process; every inference stage reproduced within 1.6 %.
