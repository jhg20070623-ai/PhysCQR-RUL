# PhysCQR-RUL v6.2 Gate-4: four-subset, five-seed synthesis

Analysis date: 2026-12-04. Scope: FD001-FD004; five seeds and ten variants per subset.

## Executive summary

- The four Gate-4 main tables contain 200 rows (4 subsets × 5 seeds × 10 variants), with unique subset/seed/variant keys.
- All four manifests use the same frozen source SHA-256 and the same main training configuration, including P3 physical weights and CPU execution.
- A5 remains the designated primary architecture under the approved protocol; its test performance is not uniformly superior across the four subsets.
- A5 improves both physical-violation metrics relative to A0 in all four subsets, but the macro point-prediction and interval metrics do not improve uniformly.
- A3 reduces Rise_MVR and Rate_Env_VR in every subset, with an RMSE trade-off in FD003 and FD004.
- In the clean A1 topology comparison, A1_SoftGasBias has lower mean RMSE than A1_RandTopo on FD001, FD002 and FD004, but reverses on FD003; paired seed wins are 3/5, 5/5, 1/5 and 5/5 respectively.
- A5_NoFiLM vs A5 is also subset-dependent; the results do not justify replacing the pre-designated A5 primary architecture based only on test results.

## 1. Integrity and protocol

- Combined main rows: 200; unique keys: 200.
- Frozen source hash: c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7; local source hash: c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7.
- Seeds: 42, 102, 202, 302, 402. Ten variants. CPU-only.
- Training: Stage-1 20 epochs + Stage-2 5 epochs. Main checkpoint is best_all: minimum validation val_Composite over epochs 1-25.
- Protocol disclosure: the 2026-12-03 amendment was approved after FD001/FD002 test summaries had been reviewed and before FD003/FD004 runs. It is retrospective for FD001/FD002 and must not be described as original preregistration.
- Gate-4 main runs disabled the MC25 and UQ/Guard supplements; do not imply these are included in the Gate-4 main table.



Total Kaggle CPU wall time across the four sequential subset runs: 21.19 hours (76296.70 seconds).

### Per-subset run and archive checks

| Subset | Runtime (h) | Test engines/seed | Clusters | ZIP entries | Pred CSV | Epoch logs | Best ckpt | Meta JSON | Table 1B/1C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FD001 | 2.47 | 100 | 1 | 269 | 50 | 50 | 50 | 50 | 40/40 |
| FD002 | 7.66 | 259 | 6 | 269 | 50 | 50 | 50 | 50 | 40/40 |
| FD003 | 2.23 | 100 | 1 | 269 | 50 | 50 | 50 | 50 | 40/40 |
| FD004 | 8.83 | 248 | 6 | 269 | 50 | 50 | 50 | 50 | 40/40 |

## 2. Main results: mean ± sample SD by subset

RMSE, NASA Score, MPIW and Winkler are lower-is-better; PICP is higher-is-better; Rise_MVR and Rate_Env_VR are lower-is-better. Values are five-seed mean ± sample SD.

### FD001

| Variant | RMSE ↓ | NASA Score ↓ | Rise_MVR ↓ | Rate_Env_VR ↓ | PICP_90 ↑ | MPIW_90 ↓ | Winkler_90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_iTransformer | 14.925 ± 2.385 | 488.058 ± 331.905 | 28.03% ± 5.03% | 52.91% ± 9.23% | 93.80% ± 6.26% | 72.446 ± 29.724 | 78.862 ± 25.866 |
| A1_SoftGasBias | 14.336 ± 0.619 | 365.231 ± 96.076 | 30.10% ± 5.14% | 57.06% ± 8.50% | 94.20% ± 6.34% | 62.057 ± 16.869 | 69.597 ± 12.937 |
| A1_RandTopo | 14.450 ± 0.345 | 382.035 ± 45.646 | 28.20% ± 4.24% | 52.96% ± 6.31% | 93.00% ± 7.71% | 65.614 ± 23.079 | 72.365 ± 17.927 |
| A2_RegimeFiLM | 14.058 ± 1.748 | 394.808 ± 231.196 | 33.43% ± 3.49% | 61.74% ± 5.83% | 90.60% ± 4.56% | 52.621 ± 5.964 | 63.210 ± 4.457 |
| A3_TwoSidedPhys | 14.744 ± 0.784 | 451.836 ± 107.490 | 18.58% ± 4.31% | 35.64% ± 5.03% | 97.40% ± 1.82% | 67.941 ± 12.075 | 72.769 ± 12.496 |
| A4_GasBias_FiLM | 15.196 ± 1.383 | 511.380 ± 184.098 | 30.53% ± 3.88% | 57.15% ± 6.86% | 92.00% ± 6.20% | 59.213 ± 10.858 | 69.032 ± 4.773 |
| A5_GasBias_FiLM_Phys | 14.198 ± 0.807 | 399.732 ± 106.563 | 20.57% ± 3.13% | 39.39% ± 4.42% | 93.20% ± 3.77% | 56.249 ± 1.386 | 63.071 ± 3.585 |
| A5_NoFiLM | 15.034 ± 1.100 | 482.163 ± 196.316 | 20.89% ± 6.33% | 38.82% ± 8.22% | 96.40% ± 2.97% | 74.716 ± 23.989 | 78.875 ± 21.850 |
| A6_Full_AsymFT | 14.282 ± 0.811 | 406.746 ± 101.040 | 20.02% ± 2.92% | 38.54% ± 3.69% | 92.40% ± 3.71% | 55.044 ± 2.374 | 61.925 ± 3.738 |
| A7_RandomTopology | 15.552 ± 1.765 | 575.220 ± 292.689 | 18.21% ± 4.51% | 36.44% ± 7.76% | 92.20% ± 3.56% | 54.966 ± 3.003 | 64.218 ± 3.369 |

### FD002

| Variant | RMSE ↓ | NASA Score ↓ | Rise_MVR ↓ | Rate_Env_VR ↓ | PICP_90 ↑ | MPIW_90 ↓ | Winkler_90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_iTransformer | 15.745 ± 0.515 | 1534.217 ± 217.520 | 31.49% ± 1.26% | 57.50% ± 2.02% | 88.11% ± 5.07% | 58.286 ± 3.614 | 73.457 ± 3.984 |
| A1_SoftGasBias | 15.348 ± 0.906 | 1515.796 ± 364.177 | 30.53% ± 2.98% | 56.50% ± 4.06% | 88.49% ± 5.07% | 58.704 ± 3.405 | 70.706 ± 0.662 |
| A1_RandTopo | 15.649 ± 1.049 | 1647.161 ± 451.829 | 31.32% ± 1.67% | 58.22% ± 4.10% | 89.34% ± 4.11% | 59.900 ± 3.031 | 72.330 ± 3.153 |
| A2_RegimeFiLM | 15.676 ± 0.623 | 1802.843 ± 483.406 | 31.88% ± 2.35% | 58.34% ± 4.29% | 87.03% ± 5.40% | 57.493 ± 2.878 | 71.605 ± 5.911 |
| A3_TwoSidedPhys | 15.642 ± 0.974 | 1750.125 ± 488.501 | 15.08% ± 1.84% | 29.55% ± 3.25% | 88.96% ± 2.97% | 59.882 ± 1.518 | 70.011 ± 1.876 |
| A4_GasBias_FiLM | 15.631 ± 0.687 | 1610.850 ± 530.149 | 30.30% ± 1.15% | 56.88% ± 1.75% | 88.73% ± 2.71% | 57.221 ± 3.999 | 69.144 ± 3.161 |
| A5_GasBias_FiLM_Phys | 15.562 ± 0.688 | 1613.287 ± 251.259 | 17.97% ± 1.45% | 34.38% ± 3.06% | 88.80% ± 4.02% | 60.873 ± 3.828 | 72.273 ± 4.080 |
| A5_NoFiLM | 15.481 ± 1.096 | 1528.685 ± 344.379 | 16.17% ± 2.80% | 31.89% ± 4.66% | 90.12% ± 3.66% | 62.385 ± 5.561 | 71.774 ± 6.045 |
| A6_Full_AsymFT | 15.238 ± 0.361 | 1506.966 ± 194.156 | 18.83% ± 1.22% | 36.55% ± 3.01% | 88.03% ± 4.02% | 58.628 ± 5.136 | 70.186 ± 3.411 |
| A7_RandomTopology | 15.502 ± 0.374 | 1666.636 ± 260.139 | 17.71% ± 1.33% | 34.72% ± 3.39% | 91.51% ± 3.77% | 61.112 ± 6.059 | 70.101 ± 4.019 |

### FD003

| Variant | RMSE ↓ | NASA Score ↓ | Rise_MVR ↓ | Rate_Env_VR ↓ | PICP_90 ↑ | MPIW_90 ↓ | Winkler_90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_iTransformer | 12.766 ± 0.523 | 350.206 ± 77.672 | 24.78% ± 3.73% | 44.54% ± 5.28% | 96.20% ± 1.64% | 51.576 ± 4.430 | 55.523 ± 4.569 |
| A1_SoftGasBias | 13.486 ± 0.926 | 388.267 ± 75.118 | 23.39% ± 4.94% | 42.43% ± 7.22% | 92.80% ± 1.92% | 50.839 ± 5.946 | 57.521 ± 5.737 |
| A1_RandTopo | 12.734 ± 0.683 | 326.217 ± 76.292 | 25.29% ± 4.86% | 44.78% ± 6.53% | 94.00% ± 2.24% | 51.518 ± 6.562 | 55.474 ± 5.600 |
| A2_RegimeFiLM | 13.968 ± 0.620 | 458.031 ± 149.937 | 22.59% ± 2.85% | 41.17% ± 4.52% | 93.20% ± 4.82% | 61.477 ± 19.266 | 69.290 ± 14.450 |
| A3_TwoSidedPhys | 13.266 ± 0.352 | 554.069 ± 288.006 | 14.26% ± 2.39% | 28.40% ± 3.38% | 95.80% ± 2.68% | 55.882 ± 7.053 | 61.324 ± 4.677 |
| A4_GasBias_FiLM | 14.391 ± 2.398 | 473.623 ± 311.723 | 24.16% ± 4.52% | 43.24% ± 7.91% | 92.00% ± 4.47% | 56.569 ± 9.360 | 62.209 ± 9.739 |
| A5_GasBias_FiLM_Phys | 14.111 ± 1.344 | 717.257 ± 468.169 | 16.80% ± 0.96% | 32.04% ± 1.65% | 94.80% ± 5.59% | 64.455 ± 22.141 | 70.976 ± 19.582 |
| A5_NoFiLM | 13.079 ± 0.834 | 366.253 ± 137.634 | 13.76% ± 2.42% | 27.66% ± 3.38% | 94.40% ± 0.89% | 51.740 ± 5.177 | 56.491 ± 5.094 |
| A6_Full_AsymFT | 13.876 ± 1.345 | 539.814 ± 300.340 | 16.88% ± 0.93% | 31.96% ± 1.65% | 95.00% ± 5.15% | 63.697 ± 22.926 | 69.616 ± 20.349 |
| A7_RandomTopology | 14.544 ± 0.886 | 796.329 ± 495.279 | 15.48% ± 2.81% | 30.26% ± 4.75% | 93.40% ± 3.21% | 56.075 ± 9.148 | 64.628 ± 7.836 |

### FD004

| Variant | RMSE ↓ | NASA Score ↓ | Rise_MVR ↓ | Rate_Env_VR ↓ | PICP_90 ↑ | MPIW_90 ↓ | Winkler_90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_iTransformer | 15.318 ± 0.388 | 1450.515 ± 151.574 | 21.30% ± 1.90% | 39.22% ± 2.55% | 89.68% ± 5.15% | 55.536 ± 5.211 | 73.130 ± 2.885 |
| A1_SoftGasBias | 15.075 ± 0.591 | 1560.821 ± 454.996 | 20.34% ± 2.83% | 37.45% ± 4.16% | 87.18% ± 3.12% | 52.931 ± 5.778 | 73.670 ± 6.936 |
| A1_RandTopo | 16.147 ± 0.563 | 1559.033 ± 91.946 | 21.71% ± 2.36% | 39.68% ± 3.75% | 84.44% ± 6.32% | 57.618 ± 4.557 | 84.504 ± 10.722 |
| A2_RegimeFiLM | 15.943 ± 0.665 | 1589.593 ± 213.231 | 27.51% ± 1.92% | 46.63% ± 2.92% | 87.90% ± 5.33% | 53.142 ± 4.114 | 74.126 ± 6.536 |
| A3_TwoSidedPhys | 15.938 ± 0.950 | 1824.666 ± 479.648 | 14.22% ± 4.00% | 27.02% ± 4.68% | 91.94% ± 2.33% | 59.765 ± 3.821 | 73.677 ± 5.131 |
| A4_GasBias_FiLM | 15.600 ± 0.351 | 1467.402 ± 125.151 | 23.92% ± 1.35% | 41.74% ± 1.53% | 87.74% ± 3.49% | 53.039 ± 4.411 | 73.983 ± 5.339 |
| A5_GasBias_FiLM_Phys | 15.877 ± 0.605 | 1532.242 ± 103.910 | 16.40% ± 3.53% | 31.35% ± 4.64% | 88.23% ± 4.22% | 55.969 ± 4.029 | 75.723 ± 5.669 |
| A5_NoFiLM | 15.919 ± 0.608 | 1893.849 ± 297.692 | 12.63% ± 2.17% | 25.95% ± 3.29% | 85.00% ± 4.62% | 54.072 ± 3.402 | 78.615 ± 8.763 |
| A6_Full_AsymFT | 15.877 ± 0.605 | 1532.242 ± 103.910 | 16.40% ± 3.53% | 31.35% ± 4.64% | 88.23% ± 4.22% | 55.969 ± 4.029 | 75.723 ± 5.669 |
| A7_RandomTopology | 15.911 ± 0.394 | 1802.232 ± 365.555 | 14.51% ± 1.91% | 27.91% ± 1.58% | 87.26% ± 4.69% | 54.978 ± 4.803 | 77.270 ± 8.089 |

## 2A. Equal-weight macro summary across subsets

Each value is the arithmetic mean of the four subset-level five-seed means. It is not pooled by test-engine count or cycle count.

| Variant | Macro RMSE (lower) | Macro NASA Score (lower) | Macro Rise_MVR (lower) | Macro Rate_Env_VR (lower) | Macro PICP_90 (higher) | Macro MPIW_90 (lower) | Macro Winkler_90 (lower) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_iTransformer | 14.689 | 955.7 | 26.40% | 48.54% | 91.95% | 59.46 | 70.24 |
| A1_SoftGasBias | 14.561 | 957.5 | 26.09% | 48.36% | 90.67% | 56.13 | 67.87 |
| A1_RandTopo | 14.745 | 978.6 | 26.63% | 48.91% | 90.19% | 58.66 | 71.17 |
| A3_TwoSidedPhys | 14.897 | 1145.2 | 15.53% | 30.15% | 93.52% | 60.87 | 69.45 |
| A5_GasBias_FiLM_Phys | 14.937 | 1065.6 | 17.94% | 34.29% | 91.26% | 59.39 | 70.51 |
| A5_NoFiLM | 14.878 | 1067.7 | 15.86% | 31.08% | 91.48% | 60.73 | 71.44 |
| A6_Full_AsymFT | 14.819 | 996.4 | 18.03% | 34.60% | 90.91% | 58.33 | 69.36 |
| A7_RandomTopology | 15.377 | 1210.1 | 16.48% | 32.34% | 91.09% | 56.78 | 69.05 |

Across-subset macro A5 minus A0: RMSE +0.248; NASA Score +109.9; Rise_MVR -8.46 pp; Rate_Env_VR -14.25 pp; PICP -0.69 pp; MPIW -0.07; Winkler +0.27.

Across the 20 paired subset-seed comparisons, A5 wins on RMSE in only 8/20 pairs, while it wins on lower Rise_MVR in 18/20 and lower Rate_Env_VR in 19/20. This supports a robust physical-regularity effect, not a robust point-prediction gain. This macro result is important: the primary A5 architecture trades worse average point error and NASA Score for substantially lower physical-violation rates. Its FD001 mean RMSE improvement is not robust across seeds (mean paired ? -0.727, median +0.549, only 2/5 seed wins; one large seed improvement drives the mean). FD002 is more consistent (mean ? -0.183, median -0.179, 4/5 wins); FD003 and FD004 favor A0 on RMSE (1/5 A5 wins each).
## 3. Paired seed contrasts

Delta is A minus B. For lower-is-better metrics, negative favors A; for PICP, positive favors A. The table shows mean and median paired RMSE deltas and RMSE wins (n=5).

| Comparison | Subset | Mean dRMSE | Median dRMSE | RMSE wins | dScore | dRise (pp) | dRate (pp) | dPICP (pp) | dMPIW | dWinkler |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A5 vs A0 primary architecture contrast | FD001 | -0.727 | +0.549 | 2/5 | -88.3 | -7.46 | -13.52 | -0.60 | -16.20 | -15.79 |
| A5 vs A0 primary architecture contrast | FD002 | -0.183 | -0.179 | 4/5 | +79.1 | -13.51 | -23.11 | +0.69 | +2.59 | -1.18 |
| A5 vs A0 primary architecture contrast | FD003 | +1.345 | +1.143 | 1/5 | +367.1 | -7.98 | -12.50 | -1.40 | +12.88 | +15.45 |
| A5 vs A0 primary architecture contrast | FD004 | +0.559 | +0.472 | 1/5 | +81.7 | -4.90 | -7.87 | -1.45 | +0.43 | +2.59 |
| A1 pure topology control | FD001 | -0.114 | -0.202 | 3/5 | -16.8 | +1.90 | +4.11 | +1.20 | -3.56 | -2.77 |
| A1 pure topology control | FD002 | -0.300 | -0.220 | 5/5 | -131.4 | -0.78 | -1.72 | -0.85 | -1.20 | -1.62 |
| A1 pure topology control | FD003 | +0.752 | +0.184 | 1/5 | +62.0 | -1.91 | -2.36 | -1.20 | -0.68 | +2.05 |
| A1 pure topology control | FD004 | -1.072 | -1.074 | 5/5 | +1.8 | -1.37 | -2.23 | +2.74 | -4.69 | -10.83 |
| FiLM removal within A5 family | FD001 | +0.836 | +0.574 | 0/5 | +82.4 | +0.33 | -0.57 | +3.20 | +18.47 | +15.80 |
| FiLM removal within A5 family | FD002 | -0.082 | -0.250 | 4/5 | -84.6 | -1.81 | -2.49 | +1.31 | +1.51 | -0.50 |
| FiLM removal within A5 family | FD003 | -1.032 | -0.539 | 3/5 | -351.0 | -3.04 | -4.38 | -0.40 | -12.71 | -14.49 |
| FiLM removal within A5 family | FD004 | +0.042 | -0.101 | 3/5 | +361.6 | -3.77 | -5.40 | -3.23 | -1.90 | +2.89 |
| Two-sided physics vs baseline | FD001 | -0.181 | +0.973 | 1/5 | -36.2 | -9.45 | -17.27 | +3.60 | -4.50 | -6.09 |
| Two-sided physics vs baseline | FD002 | -0.103 | -0.266 | 3/5 | +215.9 | -16.41 | -27.95 | +0.85 | +1.60 | -3.45 |
| Two-sided physics vs baseline | FD003 | +0.499 | +0.439 | 0/5 | +203.9 | -10.52 | -16.14 | -0.40 | +4.31 | +5.80 |
| Two-sided physics vs baseline | FD004 | +0.620 | +0.705 | 1/5 | +374.2 | -7.08 | -12.20 | +2.26 | +4.23 | +0.55 |
| Full architecture vs random-topology variant; not isolated topology | FD001 | -1.355 | -1.012 | 4/5 | -175.5 | +2.36 | +2.95 | +1.00 | +1.28 | -1.15 |
| Full architecture vs random-topology variant; not isolated topology | FD002 | +0.061 | -0.169 | 3/5 | -53.3 | +0.27 | -0.34 | -2.70 | -0.24 | +2.17 |
| Full architecture vs random-topology variant; not isolated topology | FD003 | -0.433 | -0.591 | 4/5 | -79.1 | +1.32 | +1.78 | +1.40 | +8.38 | +6.35 |
| Full architecture vs random-topology variant; not isolated topology | FD004 | -0.034 | -0.013 | 3/5 | -270.0 | +1.89 | +3.43 | +0.97 | +0.99 | -1.55 |
| Asymmetric FT variant vs A5; not clean Stage-2 causal effect | FD001 | +0.085 | +0.000 | 0/5 | +7.0 | -0.55 | -0.85 | -0.80 | -1.21 | -1.15 |
| Asymmetric FT variant vs A5; not clean Stage-2 causal effect | FD002 | -0.324 | +0.000 | 2/5 | -106.3 | +0.86 | +2.16 | -0.77 | -2.25 | -2.09 |
| Asymmetric FT variant vs A5; not clean Stage-2 causal effect | FD003 | -0.235 | +0.000 | 1/5 | -177.4 | +0.07 | -0.08 | +0.20 | -0.76 | -1.36 |
| Asymmetric FT variant vs A5; not clean Stage-2 causal effect | FD004 | +0.000 | +0.000 | 0/5 | +0.0 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |

## 4. Interpretation across subsets

### A5 primary architecture vs A0 baseline

- FD001: ΔRMSE -0.727; ΔNASA Score -88.3; ΔRise_MVR -7.46 pp; ΔRate_Env_VR -13.52 pp.
- FD002: ΔRMSE -0.183; ΔNASA Score +79.1; ΔRise_MVR -13.51 pp; ΔRate_Env_VR -23.11 pp.
- FD003: ΔRMSE +1.345; ΔNASA Score +367.1; ΔRise_MVR -7.98 pp; ΔRate_Env_VR -12.50 pp.
- FD004: ΔRMSE +0.559; ΔNASA Score +81.7; ΔRise_MVR -4.90 pp; ΔRate_Env_VR -7.87 pp.

Interpretation: A5 reduces both physical-violation rates in all four subsets, but improves capped RMSE only in FD001/FD002 and worsens it in FD003/FD004. NASA Score, interval width and Winkler also vary by subset. The defensible claim is a multi-objective trade-off with a consistent physical-regularity signal, not universal predictive superiority.

### Pure topology control

Across all 20 paired seed comparisons, A1_SoftGasBias wins RMSE in 14/20; the three-subset favorable mean therefore must be qualified by the FD003 reversal. Use A1_SoftGasBias vs A1_RandTopo as the clean topology contrast. Mean paired ?RMSE (A1_SoftGasBias ? A1_RandTopo) is -0.114, -0.300, +0.752 and -1.072 for FD001?FD004, with 3/5, 5/5, 1/5 and 5/5 seed wins. The average effect is favorable in three subsets but clearly reverses in FD003; report the heterogeneity and avoid a universal topology claim. A5 vs A7 is not an isolated topology test because the full variants differ in more than topology.

### FiLM removal

Across all 20 paired comparisons, A5_NoFiLM wins on RMSE in 10/20, lower Rise_MVR in 16/20 and lower Rate_Env_VR in 18/20. A5_NoFiLM vs A5 changes direction by subset and metric. FD002/FD003 favor removal on several measures, whereas FD001/FD004 show mixed or adverse effects. Even within FD004, the mean RMSE difference is slightly unfavorable to A5_NoFiLM (+0.042) while its median paired difference is -0.101 and it wins 3/5 seeds, illustrating sensitivity to a small number of runs. Do not replace the designated A5 primary model based solely on these test results.

### Two-sided physics

Across all 20 paired comparisons, A3 wins on RMSE in 5/20, while it wins on lower Rise_MVR in 18/20 and lower Rate_Env_VR in 19/20. A3 vs A0 reduces Rise_MVR and Rate_Env_VR in all four subsets; mean RMSE improves slightly in FD001/FD002 but paired wins are only 1/5 and 3/5, while FD003/FD004 have higher mean RMSE and only 0/5 and 1/5 wins. This is a cross-subset physical-smoothness signal with an explicit accuracy trade-off.

## 5. Checkpoint selection and stage diagnostics

- Main tables use best_all over epochs 1-25, selected only by validation val_Composite; test metrics are not used for within-run checkpoint selection.
- The amendment is retrospective for FD001/FD002 and prospective only relative to FD003/FD004 runs. Disclose this distinction in Methods / limitations.
- Stage-matched tables are restricted to the saved A5/A6 and A5/A5_NoFiLM comparisons; do not generalize stage sensitivity to other variants.
- Main-table rows selected at epochs 21-25: FD001: 5/50, FD002: 4/50, FD003: 3/50, FD004: 2/50.

## 6. Limitations and manuscript safeguards

1. Five seeds per subset provide robustness evidence but still leave uncertainty; show per-subset mean ± sample SD and paired seed deltas.
2. Test fleet sizes differ across subsets. Do not pool raw cycles or treat the equal-weight macro mean as a population-weighted estimate.
3. Interpret PICP, interval width and Winkler jointly; none alone establishes calibration quality.
4. Sim_PdM_Cost_Hypothetical is a hypothetical cost model, not observed maintenance savings.
5. Gate-4 main runs omit MC25 and UQ/Guard supplements. Report Gate-2/Gate-3 supplement results separately with their own protocol and split definitions.
6. Do not select a new architecture post hoc from test metrics. A5 remains the designated primary architecture; alternatives need independent confirmation.

## 7. Integrity exceptions

- None detected in the specified checks.

## Reproducibility files

- combined_gate4_main_200rows.csv
- subset_variant_mean_sd.csv
- macro_four_subset_summary.csv
- paired_seed_contrasts.csv
- stage_matched_diagnostics_320rows.csv and stage_diagnostic_summary.csv
- compute_cost_summary.csv
- integrity_audit.json