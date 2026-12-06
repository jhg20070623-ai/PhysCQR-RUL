# PhysCQR-RUL: Physics-Guided Quantile Regression with Gas-Path Topology and Asymmetric Risk Calibration for Turbofan RUL Prediction

Official reproducible code, engine-level split manifests, aggregated experimental tables, and figures for the manuscript *"Physics-Guided Quantile Regression with Gas-Path Topology and Asymmetric Risk Calibration for Turbofan Remaining Useful Life Prediction"* (V3.1.1, prepared for submission to *Engineering Applications of Artificial Intelligence*, Elsevier).

## Experimental Scope (340 Total Runs + Zero-Retraining Audits)

All C-MAPSS experiments use a strictly zero-leakage, engine-level split protocol (`65%` train / `15%` validation / `20%` calibration) across 4 subsets (`FD001`–`FD004`) and 5 fixed random seeds (`42, 102, 202, 302, 402`), with training-only regime normalization:

- **Gate-4 (`200` runs)**: 10 internal inverted-Transformer ablation variants (`A0`–`A7`, `A1_RandTopo`, `A5_NoFiLM`) with identical shared backbone initialization across `FD001`–`FD004` × 5 seeds.
- **Gate-6A (`80` runs)**: 4 protocol-matched external PHM baselines (`BiLSTM`, `CNN1D-Attn`, `TCN`, `PatchTST`) under the exact same 20 engine splits, 25-epoch budget, and ordered 3-quantile head.
- **Gate-6B (`60` runs)**: External benchmark validation on NASA N-CMAPSS (`DS02` and `DS03`, Arias Chao et al., 2021) across 6 models (`Ext_TCN`, `A0`, `A1_RandTopo`, `A1_SoftGasBias`, `A3_TwoSidedPhys`, `A5_NoFiLM`) × 5 seeds under an adapted small-sample cycle-level protocol (`18` tokens, `W=15`, `80` epochs, window-level two-tailed quantile calibration).
- **Gate-5, Gate-5B, and Gate-7 (Zero-Retraining Audits)**:
  - Equal-width UQ decomposition (both inductive and post-hoc symmetric baselines) and finite-sample Conformal Risk Control (CRC) feasibility sweep (`alpha_risk` ∈ `{0.02, 0.05, 0.10}`).
  - Zero-shot cross-domain transfer (`FD001→FD002`, `FD001→FD003`, `FD003→FD004`) and sequence-level Hampel/MAD Sensor Guard stress tests (`spike_15`, `drift_20`, `dropout_20`).
  - Causal post-processing controls on frozen `A0` (`EMA 0.3/0.5`, `1D Causal Kalman`, `Hard Causal RateLimiter`) vs. training-time `A5_NoFiLM`.
  - Leakage-free 5-way shift-probe ablation (`Fixed_Padding_CalMean` computed strictly from calibration-set mean shift).
  - Stratified engine-clustered paired Bootstrap (`707` independent C-MAPSS test engines, `B = 10,000`, seed `20261206`, preserving within-engine 5-seed correlation) for `Late_Warn`, `Late_Depth`, `Late_CVaR_5pct`, `MSE`, and `RMSE`.
  - Full 20-checkpoint (`4 subsets × 5 seeds`) sensor occlusion sensitivity on frozen `A5_NoFiLM` (`Early: RUL > 60` vs. `Near-Failure: RUL <= 30`).

## Repository Structure

```text
├── scripts/
│   ├── physcqr_rul_v6_2_gate4.py        # Frozen Gate-4 core training & calibration pipeline
│   ├── gate5b_v3_evidence_audit.py      # Gate-5B causal post-processing & A5_NoFiLM UQ audit
│   ├── gate6a_external_baselines.py     # Gate-6A 4 external PHM baselines (80 runs)
│   ├── gate6b_ncmapss.py                # Gate-6B NASA N-CMAPSS DS02/DS03 pipeline (60 runs)
│   └── gate7_clustered_audit.py         # Gate-7 707-engine clustered bootstrap (B=10,000) & 20-ckpt occlusion
├── splits/                              # 20 frozen engine-level split manifests (FD001-FD004 x 5 seeds)
├── results/
│   ├── gate4/                           # 200-run internal ablation tables & diagnostics
│   ├── gate5/                           # Equal-width UQ, CRC sensitivity, transfer & Sensor Guard CSVs
│   ├── gate5b_v3_audit/                 # Causal post-processing & A5_NoFiLM UQ CSVs
│   ├── gate6a_external/                 # Combined 280-row C-MAPSS external vs. internal summaries
│   ├── gate6b_ncmapss/                  # 60-row NASA N-CMAPSS DS02/DS03 results & manifest
│   └── gate7_submission_audit/          # Clustered bootstrap (B=10,000), cal-mean shift ablation & 20-ckpt occlusion
└── figures/
    ├── fig1_A5_vs_A0_RMSE.png
    ├── fig2_A5_vs_A0_RiseMVR.png
    ├── fig3_A5_vs_A0_RateEnvVR.png
    ├── fig4_topology_paired_delta.png
    ├── fig5_coverage_width_tradeoff.png
    ├── fig6_external_baselines_macro.png
    ├── fig7_causal_postproc_and_shift_ablation.png
    ├── fig8_occlusion_sensitivity_sensors.png
    └── fig9_ncmapss_independent_validation.png
```

## Archive & Availability Policy

- **Publicly archived here**: All frozen training/audit scripts, 20 C-MAPSS engine-level split manifests, aggregated experimental CSVs across all 340 runs, and publication figures (`fig1`–`fig9`) under the MIT License.
- **Not stored in this public repository**: The submitted manuscript PDF and journal Cover Letter (submitted via the Elsevier editorial portal) and large raw model checkpoint binaries. Frozen C-MAPSS checkpoints are available from the corresponding author upon reasonable request; N-CMAPSS Gate-6B checkpoints were not archived after summary extraction.
