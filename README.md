# PhysCQR-RUL

**Physics-Guided Quantile Regression with Gas-Path Topology and Shift-Aware Risk Calibration for Turbofan Remaining Useful Life Prediction**

This repository archives the frozen experimental source code, engine-level split manifests, aggregated multi-seed results, cross-domain / sensor-fault audit outputs, and publication figures for the *Reliability Engineering & System Safety (RESS)* manuscript.

## Repository Structure

- `src/physcqr_rul_v6_2_gate4.py`: Frozen Gate-4 training & evaluation pipeline (SHA-256: `c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7`), covering 10 ablation variants (`A0`–`A7`, `A1_RandTopo`, `A5_NoFiLM`) across NASA C-MAPSS `FD001`–`FD004` and 5 random seeds (`42, 102, 202, 302, 402`; 200 model runs total).
- `src/inference_only_gate5.py`: Frozen Gate-5 inference-only audit script for 5-seed A5 uncertainty decomposition, CRC risk-target sensitivity (`0.02, 0.05, 0.10`), sequence-level sensor fault stress testing (`spike_15`, `drift_20`, `dropout_20`; Guard OFF/ON), and zero-shot cross-domain transfer (`FD001->FD002`, `FD001->FD003`, `FD003->FD004`).
- `src/analyze_gate4_cross_subset.py`: Cross-subset statistical aggregation, paired seed contrast analysis, and figure generation script.
- `src/gate4_smoke_test.py`: Automated verification suite (topology rewiring, shared parameter initialization, exact finite-sample conformal quantile, pure-inductive equal-width calibration).
- `results/gate4/`: Complete 200-row main table (`combined_gate4_main_200rows.csv`), subset & macro summaries, paired contrasts, stage-matched diagnostics, Excel workbook (`Gate4_cross_subset_tables.xlsx`), 4 subset `run_manifest_*.json` files, and all 20 engine-level `split_manifests/`.
- `results/gate5/`: Complete Gate-5 UQ decomposition, Sensor Guard audit, cross-domain metrics, source-normalizer clipping diagnostics, and `GATE5_RESULTS_AUDIT_20261204.md`.
- `figures/`: Publication figures (`fig1`–`fig5`).
- `docs/`: Formal protocol amendment record (`GATE4_PROTOCOL_AMENDMENT_20261203.md`) and full cross-subset results analysis (`SCI_results_analysis_20261204.md`).

## Dataset

The NASA C-MAPSS Turbofan Engine Degradation Simulation dataset (`FD001`–`FD004`) is publicly available from the [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (and mirrored on Kaggle as `behrad3d/nasa-cmaps`). Raw C-MAPSS text files are not redistributed here.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run automated verification suite
python src/gate4_smoke_test.py

# 2. Reproduce a subset (e.g., FD001 across all 5 seeds and 10 variants)
python src/physcqr_rul_v6_2_gate4.py \
  --data_dir /path/to/CMAPSSData \
  --output_dir ./outputs_FD001 \
  --subsets FD001 \
  --seeds 42,102,202,302,402 \
  --epochs_stage1 20 --epochs_stage2 5 \
  --no_mc25 --no_uq_guard
```

## License

Released under the [MIT License](LICENSE).
