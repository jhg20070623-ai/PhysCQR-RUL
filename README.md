# PhysCQR-RUL (V3.3 — EAAI Submission Package)

**Physics-Guided Quantile Regression with Gas-Path Topology and Asymmetric Risk Calibration for Turbofan Remaining Useful Life Prediction**

## Scope & Publicly Archived Artifacts
This repository archives the frozen training/audit source code, C-MAPSS engine-level split manifests (20 splits across FD001–FD004 × 5 seeds), aggregated experimental CSVs across all **340 runs** (Gates 4, 5, 5B, 6A, 6B, 7, and 8), V3.2 publication figures, and a **SHA-256-verified LF-normalized per-engine test prediction table** (`results/gate8_v32_audit/gate8_per_engine_predictions_707x5.csv`, enforced via `.gitattributes`: `*.csv text eol=lf`).

- **Frozen C-MAPSS PyTorch checkpoints**: available from the corresponding author upon reasonable request.
- **N-CMAPSS Gate-6B checkpoints**: not archived after summary extraction.

## One-Command CSV-Only Replication (Zero Weights, Zero GPU)
Verify the SHA-256 checksum of the per-engine prediction table and reproduce the primary stratified engine-clustered paired bootstrap contrasts (707 independent C-MAPSS test engines, $B=10{,}000$, seed `20261206`) and four-subset macro UQ summaries (including the per-engine exact-width symmetric control `per_engine_eqw_sym`) directly from CSV:

```bash
pip install -r requirements.txt
python scripts/reproduce_gate7_gate8_from_csv.py
```

## Key V3.3 Audit Updates
- **Per-engine exact-width symmetric control (`per_engine_eqw_sym`)**: Added to `scripts/reproduce_gate7_gate8_from_csv.py` using each engine's `shift_plus_crc` width $W_i = U_i - L_i$ re-centered around its predicted median $m_i$ with lower truncation at $0$ shifted rightward ($L_i'=\max(0, m_i - W_i/2)$, $U_i'=L_i'+W_i$) to preserve exact per-engine width (`MPIW = 60.72` cycles). Cuts `Late_CVaR` from `2.774` to `1.512` cycles (`-45.5%`) and `Late_Warn` by `1.53 pp` (`95% CI [-2.10, -0.99] pp`), alongside `UpperMiss` `5.43% -> 7.19%` and `Crit30` `84.33% -> 82.83%`.
- **Cross-platform LF line-ending fix**: Added `.gitattributes` (`*.csv text eol=lf`), re-saved `gate8_per_engine_predictions_707x5.csv` with LF (`\n`), and regenerated `gate8_per_engine_predictions_707x5.sha256` so SHA-256 verification succeeds identically across Windows, macOS, and Linux checkouts.
- **Attribution & theoretical boundary clarity**: At the default risk threshold (`crc_risk = 0.10`), CRC selects `lambda = 0` in 20/20 runs; `shift_only` (`MPIW = 59.57`, `Crit30 = 86.79%`, `Late_Warn = 1.33%`, `Late_CVaR = 1.512`) is the most parsimonious default configuration, while CRC serves as a strict-budget (`0.02/0.05`) feasibility and safety backstop.

## Key V3.2 Audit Updates (Gate-8)
- **Floating-point boundary tolerance (`RATE_TOL = 1e-9`)**: Fixes IEEE-754 strict `>6` rounding artifact on 5-step hard causal rate limiting (`A0_Causal_RateLimiter` corrected `Rate_Env_VR = 0.00%`), verified by unit test.
- **Robinson (2026) Split Asymmetric CQR & Fixed-Offset Decomposition**: Evaluates `raw_qr`, `sym_cqr`, `robinson_asym_cqr` ($r=2$ FD001/003, $r=3$ FD002/004), `cal_fixed_asym_offset`, `shift_only`, `shift_plus_crc`, and equal-width comparators across `A5_NoFiLM`, `A3_TwoSidedPhys`, and `Ext_TCN` on the same frozen quantile heads.
- **Dependencies**: Added `h5py` to `requirements.txt` for N-CMAPSS Gate-6B scripts.

## License
MIT License.
