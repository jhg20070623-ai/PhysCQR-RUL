# Gate-5 Results Audit — 2026-12-04

## 1. Execution and provenance

- Gate: final inference-only supplement; no retraining.
- Runtime: 262.26 s (CPU).
- Frozen Gate-4 source SHA-256: \`c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7\`.
- All four Gate-4 ZIP archives passed CRC checks before execution.
- All 20 source subset/seed splits were restored from the archived \`split_manifest\` files.
- A0 and A5 checkpoints were loaded unchanged; A5 Stage-1/Stage-2/last checkpoints were also preflight-verified.
- Post-run SHA-256 checks confirmed that all four Gate-4 ZIP archives are byte-identical to their pre-run versions.
- Training functions, the Gate-4 runner and \`main()\` were hard-blocked in the imported module. No optimizer was created and no training was executed.
- Gate-4 main results, model weights and checkpoint-selection protocol remain frozen.

## 2. Deliverables and integrity checks

| Artifact | Rows |
|---|---:|
| A5 UQ decomposition and sensitivity | 560 |
| A5 sequence-level Sensor Guard audit | 140 |
| A0/A5 cross-domain calibration metrics | 120 |
| Shift and clipping diagnostics | 30 |
| Per-sensor clipping diagnostics | 210 |
| Per-engine cross-domain predictions | 24,280 |

All expected row counts passed. Duplicate-key checks returned zero for UQ, Guard, cross-domain metrics and shift diagnostics. Forty UQ rows are explicitly marked \`PostHoc_Diagnostic_Only=True\` and must not be used as prospective or deployable calibration results.

## 3. Cross-domain transfer

Protocol: source-domain training units fit the normalizer and Shift Probe; the source-domain validation split is used for Shift Probe scale estimation; the source-domain calibration split supplies calibration predictions and labels. Target-domain train data are not used for cross-domain fitting, calibration or prediction. Target test covariates are transformed and scored; target RUL labels are used only for final evaluation metrics.

### 3.1 Standardization clipping and Shift-score saturation

| Source → Target | Clipped sensor values | Target units with any clipping | Mean Shift score | Shift score saturated at 3 |
|---|---:|---:|---:|---:|
| FD001 → FD002 | 74.23% | 100.0% | 3.000 | 100.0% |
| FD001 → FD003 | 1.36% | 31.4% | 1.082 | 25.6% |
| FD003 → FD004 | 74.17% | 100.0% | 3.000 | 100.0% |

The two six-condition target transfers exhibit severe source-normalizer mismatch: approximately three quarters of standardized sensor values are clipped and every target engine has at least one clipped value. The Shift score saturates at its upper bound for all target engines. FD001 → FD003 is materially milder by clipping rate, although approximately one quarter of its Shift scores also saturate.

Interpretation: the Shift score is informative as an alarm in these transfers, but its bounded output loses resolution in the two severe-shift routes. Do not interpret a saturated score as a calibrated measure of relative shift severity.

### 3.2 Interval results

Means across five seeds. Point RMSE is unchanged across interval methods; interval metrics change.

| Source → Target | Model | RMSE | PICP raw | PICP shift-only | PICP shift+CRC | Late warning raw | Late warning shift-only |
|---|---|---:|---:|---:|---:|---:|---:|
| FD001 → FD002 | A0 | 62.135 | 0.535 | 0.625 | 0.629 | 0.422 | 0.333 |
| FD001 → FD002 | A5 | 66.872 | 0.483 | 0.565 | 0.565 | 0.498 | 0.418 |
| FD001 → FD003 | A0 | 19.298 | 0.772 | 0.814 | 0.844 | 0.010 | 0.008 |
| FD001 → FD003 | A5 | 20.740 | 0.692 | 0.752 | 0.764 | 0.008 | 0.008 |
| FD003 → FD004 | A0 | 56.094 | 0.386 | 0.468 | 0.483 | 0.331 | 0.273 |
| FD003 → FD004 | A5 | 62.808 | 0.511 | 0.580 | 0.590 | 0.473 | 0.406 |

Shift-only improves empirical target coverage in all six model/transfer combinations and reduces late-warning rate in five of six; the remaining FD001 → FD003 A5 case is unchanged. However, target coverage remains substantially below the nominal 90% on the severe-shift transfers. The A5 point RMSE is higher than A0 on all three transfer routes; Gate-4's in-domain results must not be generalized to unseen operating-condition transfer.

### 3.3 CRC interpretation

At the default \`crc_risk=0.10\`, the CRC multiplier is zero in every cross-domain CRC-bearing run. It is also zero in the five-seed in-domain UQ audit at this risk target.

Important implementation detail: the frozen \`crc_only\` method combines the lower-bound CRC component with upper CQR; \`shift_plus_crc\` combines Shift adaptation, lower-bound CRC and upper CQR. Since the estimated CRC multiplier is zero at risk 0.10, observed changes from \`crc_only\` or \`shift_plus_crc\` cannot be attributed to an activated lower-bound CRC correction; upper CQR and/or Shift adaptation remain active. This distinction must be explicit in Methods and Results.

### 3.4 In-domain CRC risk sensitivity

Across 40 runs per risk target (four subsets × five seeds × two calibration protocols):

| Risk target | Finite positive λ | Feasible runs | Mean PICP, Inductive | Mean PICP, Transductive |
|---|---:|---:|---:|---:|
| 0.02 | 13/40 (20 additional λ=∞) | 20/40 | 0.922 | 0.899 |
| 0.05 | 7/40 | 40/40 | 0.914 | 0.892 |
| 0.10 | 0/40 | 40/40 | 0.913 | 0.892 |

At risk 0.02, half of the runs are infeasible; 13/40 have finite positive multipliers, 20/40 return an infinite multiplier with infeasibility, and the remaining feasible runs have zero multipliers. The infeasible cases must be reported rather than discarded. At risk 0.05, the multiplier activates in only 7/40 runs. At risk 0.10 it never activates. This is evidence of a narrow, calibration-sample-dependent activation region, not evidence that CRC robustly controls risk under arbitrary shift.

## 4. Sensor Guard trade-offs

Paired Guard ON minus Guard OFF differences across 20 subset/seed pairs per fault type:

| Fault | ΔRMSE | ΔPICP | ΔMPIW | ΔLate-warning rate | ΔLate-CVaR |
|---|---:|---:|---:|---:|---:|
| Spike 15% | -0.321 | -0.0250 | -5.942 | +0.0045 | +0.305 |
| Drift 20% | -3.753 | +0.0783 | +2.072 | +0.0014 | +0.251 |
| Dropout 20% | +0.151 | +0.0041 | +0.318 | +0.0040 | +0.512 |

- Drift: Guard reduced RMSE in 20/20 pairs and improved PICP in 20/20 pairs, but slightly increased late-warning rate and Late-CVaR.
- Spike: Guard reduced MPIW in 20/20 pairs, but worsened PICP in 15/20 pairs and increased late-warning rate in 16/20 pairs.
- Dropout: effects were mixed; RMSE worsened in 9/20 pairs (and improved in 11/20), while late-warning rate increased in 16/20 pairs.

Conclusion: Sensor Guard is fault-type dependent. Do not claim universal robustness or uniformly safer predictions. Report the complete positive and negative trade-offs.

## 5. RESS manuscript implications

1. Gate-4 remains the primary five-seed model comparison; Gate-5 is a supplementary inference-only audit.
2. The defensible transfer claim is that Shift adaptation improved empirical coverage in all six model/transfer combinations and reduced late-warning rate in five of six (the remaining case was unchanged), while severe shifts still caused substantial undercoverage and score saturation.
3. The CRC component should be described as a calibrated lower-bound risk adjustment whose multiplier was inactive at the default 0.10 target in this audit. Its activation at stricter targets was intermittent, and the 0.02 target was infeasible in half of the runs.
4. Sensor Guard should be presented as a fault-specific preprocessing intervention with explicit trade-offs, not as a universal safety guarantee.
5. The 2×2 FD001–FD004 topology interpretation remains exploratory and separate from this transfer audit. Neither five seeds nor the three transfer directions establish broad external validity.
6. Limitations should explicitly include severe source-normalizer clipping, Shift-score saturation, default CRC non-activation, and absence of independent external engine data.

## 6. Output files

- \`inference_only_gate5.py\`: standalone inference-only runner.
- \`gate5_manifest.json\`: provenance, hashes, split restoration and protocol.
- \`gate5_console.log\`: execution log.
- \`gate5_a5_uq_decomposition.csv\`
- \`gate5_a5_sensor_guard.csv\`
- \`gate5_cross_domain_metrics.csv\`
- \`gate5_shift_and_clip_diagnostics.csv\`
- \`gate5_clip_by_sensor.csv\`
- \`cross_domain_predictions.csv\`

**Final disposition:** Gate-5 complete. Freeze all experiments and proceed to Methods / Results drafting. Do not retrain or alter Gate-4.
