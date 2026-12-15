# PhysCQR-RUL (V3.2 — EAAI Submission Package)

**Physics-Guided Quantile Regression with Gas-Path Topology and Asymmetric Risk Calibration for Turbofan Remaining Useful Life Prediction**

## Scope & Publicly Archived Artifacts
This repository archives the frozen training/audit source code, C-MAPSS engine-level split manifests (20 splits across FD001–FD004 × 5 seeds), aggregated experimental CSVs across all **340 runs** (Gates 4, 5, 5B, 6A, 6B, 7, and 8), V3.2 publication figures, and a **SHA-256-verified per-engine test prediction table** (`results/gate8_v32_audit/gate8_per_engine_predictions_707x5.csv`).

- **Frozen C-MAPSS PyTorch checkpoints**: available from the corresponding author upon reasonable request.
- **N-CMAPSS Gate-6B checkpoints**: not archived after summary extraction.

## One-Command CSV-Only Replication (Zero Weights, Zero GPU)
Verify the SHA-256 checksum of the per-engine prediction table and independently recompute all stratified engine-clustered paired bootstrap 95% CIs (707 independent C-MAPSS test engines, $B=10{,}000$, seed `20261206`) directly from CSV:

```bash
pip install -r requirements.txt
python scripts/reproduce_gate7_gate8_from_csv.py
```

## Key V3.2 Audit Updates (Gate-8)
- **Floating-point boundary tolerance (`RATE_TOL = 1e-9`)**: Fixes IEEE-754 strict `>6` rounding artifact on 5-step hard causal rate limiting (`A0_Causal_RateLimiter` corrected `Rate_Env_VR = 0.00%`), verified by unit test.
- **Robinson (2026) Split Asymmetric CQR & Fixed-Offset Decomposition**: Evaluates `raw_qr`, `sym_cqr`, `robinson_asym_cqr` ($r=2$ FD001/003, $r=3$ FD002/004), `cal_fixed_asym_offset`, `shift_only`, `shift_plus_crc`, and equal-width comparators across `A5_NoFiLM`, `A3_TwoSidedPhys`, and `Ext_TCN`, explicitly reporting `Upper_Miss_Rate`, `Cond_Late_Severity`, and `Crit_PICP_90`.
- **Dependencies**: Added `h5py` to `requirements.txt` for N-CMAPSS Gate-6B scripts.

## License
MIT License.
