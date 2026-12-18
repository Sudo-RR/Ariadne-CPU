# KdV window-stride benchmark

12 pilot trajectories x 512 rows (dt 0.05, L 40.0); official checkpoint FP32; one affine normalisation from 8 calibration trajectories. Medians over trajectories.

| stride | overlap | windows / 128 rows | s / 128 rows | rel-L1 | rel-L2 | max abs (median / max) | u_t rel-L2 | seam/interior u_t error | I1 / I2 / I3 rel err |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 0 % | 1.00 | 1.94 | 1.245 % | 1.640 % | 0.1868 / 0.3683 | 11.22 % | 5.08 | 1.9e-03 / 4.6e-03 / 9.7e-03 |
| 64 | 50 % | 1.75 | 3.39 | 1.206 % | 1.521 % | 0.1572 / 0.3683 | 9.55 % | n/a | 1.8e-03 / 4.4e-03 / 9.0e-03 |
| 32 | 75 % | 3.25 | 6.27 | 1.206 % | 1.521 % | 0.1571 / 0.3683 | 9.55 % | n/a | 1.8e-03 / 4.4e-03 / 9.1e-03 |

In-window edge effects (mean |error| over all tokenised windows):

- by time row: first 4 rows 0.0033, last 4 rows 0.0030, interior (rows 16-111) 0.0018
- by x column: first 4 0.0033, last 4 0.0033, interior (16-111) 0.0018

Shift equivariance: for windows 32 rows (8 patches) apart, the mean |difference| of their reconstructions on common interior rows, relative to their mean |error| there: median 0.005, p95 0.012 (0 = identical interiors: overlap only replaces edge rows).
