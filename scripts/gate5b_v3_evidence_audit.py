"""
PhysCQR-RUL Gate-5B: Zero-Retraining V3 Evidence-Chain Audit.

Strictly inference-only (zero retraining, zero modification to Gate-4/Gate-5).
Delivers 4 high-priority reviewer & advisor evidence tables in ~3 minutes on CPU:
1. A5_NoFiLM Gate-5 UQ Decomposition + CRC Sensitivity (0.02/0.05/0.10) + 5-Way Shift Probe Ablation
   (Maha_Only, PhysDrift_Only, Combined_Shift, Shuffled_Shift, Fixed_Padding)
2. A0 + 3 Causal Post-Processing Filters (EMA, Causal Rate-Limiter, 1D Causal Kalman) vs A5_NoFiLM
   (endpoint RMSE, critical-region RMSE<=30, Rise_MVR, Rate_Env_VR)
3. Engine-Level Paired Bootstrap 95% CIs (2,000 resamples) for key comparisons
4. Per-Sensor Occlusion Sensitivity Attribution on A5_NoFiLM (early RUL>60 vs late RUL<=30)
"""

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

G4_DIR = r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\gate4_10_variants"
DATA_DIR = r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\cmapss_data\CMaps"
OUT_DIR = r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\gate5b_v3_evidence_audit"
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, G4_DIR)

import physcqr_rul_v6_2_gate4 as g4

SUBSET_CKPT_DIRS = {
    "FD001": os.path.join(G4_DIR, "outputs_gate4_FD001_v4", "extracted", "checkpoints"),
    "FD002": os.path.join(G4_DIR, "kaggle_output_FD002_live", "extracted", "checkpoints"),
    "FD003": os.path.join(G4_DIR, "kaggle_output_FD003_v2", "extracted", "checkpoints"),
    "FD004": os.path.join(G4_DIR, "kaggle_output_FD004_v2", "extracted", "checkpoints"),
}
SEEDS = (42, 102, 202, 302, 402)
DEVICE = torch.device("cpu")


def load_frozen_model(subset: str, seed: int, variant: str, cfg: g4.Config) -> g4.GasPathiTransformer:
    spec = g4.VARIANT_SPECS[variant]
    rand_adj14, _ = g4.build_degree_preserving_random_adj_14x14(g4.GAS_PATH_ADJ_14, seed=seed)
    adj17 = g4.expand_adjacency_14_to_17(rand_adj14) if spec["rand_topo"] else g4.GAS_PATH_ADJ_17
    model = g4.GasPathiTransformer(
        window_size=cfg.window_size, d_model=cfg.d_model, nhead=cfg.nhead,
        num_layers=cfg.num_layers, dropout=cfg.dropout,
        use_gas_bias=bool(spec["gas_bias"]), use_film=bool(spec["film"]), adj17=adj17,
    )
    ckpt_path = os.path.join(SUBSET_CKPT_DIRS[subset], f"{subset}_seed{seed}_{variant}_best.pt")
    assert os.path.isfile(ckpt_path), f"Missing checkpoint: {ckpt_path}"
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def score_shift_ablation(probe: g4.LabelFreeShiftProbe, x: np.ndarray, prev_m: np.ndarray, curr_m: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    em = np.maximum(0.0, probe._maha(probe._summarize(x)) / probe.maha_q90 - 1.0)
    ep = np.maximum(0.0, probe._phys_drift(prev_m, curr_m) / probe.phys_q90 - 1.0)
    if mode == "Maha_Only":
        return np.clip(em, 0.0, 3.0)
    if mode == "PhysDrift_Only":
        return np.clip(ep, 0.0, 3.0)
    if mode == "Combined_Shift":
        return np.clip(0.6 * em + 0.4 * ep, 0.0, 3.0)
    if mode == "Shuffled_Shift":
        s = np.clip(0.6 * em + 0.4 * ep, 0.0, 3.0)
        return rng.permutation(s)
    if mode == "Fixed_Padding":
        s = np.clip(0.6 * em + 0.4 * ep, 0.0, 3.0)
        return np.full_like(s, float(np.mean(s)))
    raise ValueError(mode)


def apply_causal_filter(med: np.ndarray, mode: str) -> np.ndarray:
    out = np.empty_like(med, dtype=np.float64)
    if len(med) == 0:
        return out
    if mode == "Raw":
        return med.astype(np.float64).copy()
    if mode.startswith("EMA_"):
        alpha = float(mode.split("_")[1])
        out[0] = med[0]
        for t in range(1, len(med)):
            out[t] = alpha * med[t] + (1.0 - alpha) * out[t - 1]
        return out
    if mode == "Causal_RateLimiter":
        # Enforce per-cycle bounds: no rise (>0) and drop <= 1.2 cycles/step
        out[0] = med[0]
        for t in range(1, len(med)):
            lo = max(0.0, out[t - 1] - 1.2)
            hi = out[t - 1]
            out[t] = float(np.clip(med[t], lo, hi))
        return out
    if mode == "Causal_Kalman_1D":
        # 1D constant-degradation-rate (-1 cycle/step) causal Kalman filter
        x_est = float(med[0])
        P = 10.0
        Q = 1.5
        R = 25.0
        out[0] = x_est
        for t in range(1, len(med)):
            x_pred = max(0.0, x_est - 1.0)
            P_pred = P + Q
            K = P_pred / (P_pred + R)
            x_est = max(0.0, x_pred + K * (float(med[t]) - x_pred))
            P = (1.0 - K) * P_pred
            out[t] = x_est
        return out
    raise ValueError(mode)


def eval_trajectory_filtering(
    model: g4.GasPathiTransformer,
    test_df: pd.DataFrame,
    rul_cap: np.ndarray,
    window_size: int,
    modes: Tuple[str, ...],
) -> Dict[str, Dict[str, float]]:
    units = sorted(test_df["unit"].unique())
    acc = {m: {"end_pred": [], "rises": 0, "drops": 0, "steps": 0} for m in modes}
    for idx_u, uid in enumerate(units):
        sub = test_df[test_df["unit"] == uid].sort_values("cycle")
        s_arr = g4._pad_sequence(sub[g4.ACTIVE_SENSORS].to_numpy(dtype=np.float32), window_size)
        o_arr = g4._pad_sequence(sub[g4.OP_COLS].to_numpy(dtype=np.float32), window_size)
        n_win = len(s_arr) - window_size + 1
        xs = np.stack([s_arr[i : i + window_size] for i in range(n_win)])
        ops = np.stack([o_arr[i : i + window_size] for i in range(n_win)])
        med_raw = np.clip(g4.predict_arrays(model, xs, ops, DEVICE)[:, 1], 0.0, None)
        for m in modes:
            mf = apply_causal_filter(med_raw, m)
            acc[m]["end_pred"].append(float(mf[-1]))
            if len(mf) > g4.DELTA_T:
                diff = mf[g4.DELTA_T:] - mf[:-g4.DELTA_T]
                acc[m]["rises"] += int(np.sum(diff > 1.0))
                acc[m]["drops"] += int(np.sum(-diff > g4.DELTA_T + 1.0))
                acc[m]["steps"] += int(len(diff))
    res = {}
    crit = rul_cap <= 30.0
    for m in modes:
        ep = np.asarray(acc[m]["end_pred"], dtype=np.float64)
        pt = g4.evaluate_point_metrics(rul_cap, ep)
        pt_crit = g4.evaluate_point_metrics(rul_cap[crit], ep[crit]) if crit.any() else {"RMSE": float("nan")}
        denom = max(1, acc[m]["steps"])
        res[m] = {
            "RMSE_cap": pt["RMSE"],
            "Score_cap": pt["NASA_Score"],
            "RMSE_crit30": pt_crit["RMSE"],
            "Rise_MVR": float(acc[m]["rises"] / denom),
            "Rate_Env_VR": float((acc[m]["rises"] + acc[m]["drops"]) / denom),
        }
    return res


def bootstrap_paired_ci(diff_arr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff_arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_arr[idx].mean(axis=1)
    return float(np.mean(diff_arr)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    t0 = time.perf_counter()
    cfg = g4.Config()
    uq_rows = []
    shift_ab_rows = []
    postproc_rows = []
    occ_rows = []
    boot_store = {
        "A5_NoFiLM_shift_plus_crc_late": [],
        "A5_NoFiLM_equal_width_late": [],
        "A5_NoFiLM_shift_plus_crc_depth": [],
        "A5_NoFiLM_equal_width_depth": [],
        "A5_NoFiLM_sqerr": [],
        "A0_sqerr": [],
    }

    for sub in ("FD001", "FD002", "FD003", "FD004"):
        train_raw, test_raw, rul_cap, rul_uncap = g4.load_cmapss_subset(DATA_DIR, sub, cfg.rul_cap)
        for seed in SEEDS:
            tr_u, val_u, cal_u = g4.split_engines(train_raw, seed, cfg.val_ratio, cfg.cal_ratio, cfg.min_calibration_engines)
            norm = g4.RegimeNormalizer(n_clusters=g4.SUBSET_CLUSTERS[sub], seed=seed)
            tr_df = norm.fit_transform(train_raw[train_raw["unit"].isin(tr_u)])
            val_df = norm.transform(train_raw[train_raw["unit"].isin(val_u)])
            cal_df = norm.transform(train_raw[train_raw["unit"].isin(cal_u)])
            te_df = norm.transform(test_raw)

            tr_win = g4.build_training_windows(tr_df, tr_u, cfg.window_size)
            val_ep = g4.build_engine_endpoint_windows(val_df, val_u, cfg.window_size, protocol="inductive", seed=seed + 11, rul_cap=cfg.rul_cap)
            cal_ind = g4.build_engine_endpoint_windows(cal_df, cal_u, cfg.window_size, protocol="inductive", seed=seed + 22, rul_cap=cfg.rul_cap)
            te_ep = g4.build_test_last_windows(te_df, rul_cap, rul_uncap, cfg.window_size)

            m_nofilm = load_frozen_model(sub, seed, "A5_NoFiLM", cfg)
            m_a0 = load_frozen_model(sub, seed, "A0_iTransformer", cfg)

            # 1. A5_NoFiLM Gate-5 UQ Decomposition + CRC Sensitivity + Shift Probe 5-Way Ablation
            probe, shift_scale = g4.fit_shift_probe_and_scale(m_nofilm, tr_win, val_ep, DEVICE)
            cal_p = g4.predict_arrays(m_nofilm, cal_ind["x"], cal_ind["op"], DEVICE)
            cal_prev = g4.predict_arrays(m_nofilm, cal_ind["x_prev"], cal_ind["op_prev"], DEVICE)[:, 1]
            te_p = g4.predict_arrays(m_nofilm, te_ep["x"], te_ep["op"], DEVICE)
            te_prev = g4.predict_arrays(m_nofilm, te_ep["x_prev"], te_ep["op_prev"], DEVICE)[:, 1]
            cal_s = probe.score(cal_ind["x"], cal_prev, cal_p[:, 1])
            te_s = probe.score(te_ep["x"], te_prev, te_p[:, 1])

            for meth in ("raw_qr", "shift_only", "upper_cqr_only", "shift_plus_crc", "equal_width_cal_matched_inductive", "equal_width_test_posthoc"):
                lo, med, hi, info = g4.calibrate_intervals_detailed(
                    cal_p, cal_ind["y"], te_p, method=meth, alpha=cfg.alpha,
                    alpha_lower_global=cfg.alpha_lower_global, cal_shift=cal_s, test_shift=te_s,
                    shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                    crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
                )
                ev = g4.evaluate_all_metrics(te_ep["y"], lo, med, hi, y_true_uncap=te_ep["y_uncap"], alpha=cfg.alpha)
                uq_rows.append({"Subset": sub, "Seed": seed, "Model": "A5_NoFiLM", "Method": meth, "CRC_Risk": cfg.crc_risk, "CRC_Lambda": info["CRC_Lambda"], "Upper_q_hi": info["Upper_q_hi"], "Feasible": info["Feasible"], **ev})
                if meth == "shift_plus_crc":
                    boot_store["A5_NoFiLM_shift_plus_crc_late"].append((te_ep["y"] < lo).astype(float))
                    boot_store["A5_NoFiLM_shift_plus_crc_depth"].append(np.maximum(0.0, lo - te_ep["y"]))
                elif meth == "equal_width_test_posthoc":
                    boot_store["A5_NoFiLM_equal_width_late"].append((te_ep["y"] < lo).astype(float))
                    boot_store["A5_NoFiLM_equal_width_depth"].append(np.maximum(0.0, lo - te_ep["y"]))

            for rt in (0.02, 0.05, 0.10):
                lo, med, hi, info = g4.calibrate_intervals_detailed(
                    cal_p, cal_ind["y"], te_p, method="shift_plus_crc", alpha=cfg.alpha,
                    alpha_lower_global=cfg.alpha_lower_global, cal_shift=cal_s, test_shift=te_s,
                    shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                    crc_risk=rt, crc_tau=cfg.crc_tau,
                )
                ev = g4.evaluate_all_metrics(te_ep["y"], lo, med, hi, y_true_uncap=te_ep["y_uncap"], alpha=cfg.alpha)
                uq_rows.append({"Subset": sub, "Seed": seed, "Model": "A5_NoFiLM", "Method": f"shift_plus_crc_risk{rt:.2f}", "CRC_Risk": rt, "CRC_Lambda": info["CRC_Lambda"], "Upper_q_hi": info["Upper_q_hi"], "Feasible": info["Feasible"], **ev})

            # 5-Way Shift Probe Ablation (testing shift_only component cleanly)
            rng_sh = np.random.default_rng(seed + 999)
            for smode in ("Maha_Only", "PhysDrift_Only", "Combined_Shift", "Shuffled_Shift", "Fixed_Padding"):
                cs_m = score_shift_ablation(probe, cal_ind["x"], cal_prev, cal_p[:, 1], smode, rng_sh)
                ts_m = score_shift_ablation(probe, te_ep["x"], te_prev, te_p[:, 1], smode, rng_sh)
                lo, med, hi, _ = g4.calibrate_intervals_detailed(
                    cal_p, cal_ind["y"], te_p, method="shift_only", alpha=cfg.alpha,
                    alpha_lower_global=cfg.alpha_lower_global, cal_shift=cs_m, test_shift=ts_m,
                    shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                )
                ev = g4.evaluate_all_metrics(te_ep["y"], lo, med, hi, y_true_uncap=te_ep["y_uncap"], alpha=cfg.alpha)
                shift_ab_rows.append({"Subset": sub, "Seed": seed, "Shift_Mode": smode, **ev})

            # 2. A0 Causal Post-Processing vs A5_NoFiLM
            a0_res = eval_trajectory_filtering(m_a0, te_df, rul_cap, cfg.window_size, ("Raw", "EMA_0.3", "EMA_0.5", "Causal_RateLimiter", "Causal_Kalman_1D"))
            nf_res = eval_trajectory_filtering(m_nofilm, te_df, rul_cap, cfg.window_size, ("Raw",))
            for k, v in a0_res.items():
                postproc_rows.append({"Subset": sub, "Seed": seed, "Method": f"A0_{k}", **v})
            postproc_rows.append({"Subset": sub, "Seed": seed, "Method": "A5_NoFiLM_Raw", **nf_res["Raw"]})

            # Save engine-level squared errors for Bootstrap CI
            a0_med = np.clip(g4.predict_arrays(m_a0, te_ep["x"], te_ep["op"], DEVICE)[:, 1], 0.0, None)
            nf_med = np.clip(te_p[:, 1], 0.0, None)
            boot_store["A0_sqerr"].append((a0_med - te_ep["y"]) ** 2)
            boot_store["A5_NoFiLM_sqerr"].append((nf_med - te_ep["y"]) ** 2)

            # 4. Occlusion Sensitivity on seed 42 (early RUL>60 vs late RUL<=30)
            if seed == 42:
                base_rmse = g4.evaluate_point_metrics(te_ep["y"], nf_med)["RMSE"]
                early_m = te_ep["y"] > 60.0
                late_m = te_ep["y"] <= 30.0
                for si, sname in enumerate(g4.ACTIVE_SENSORS):
                    x_occ = te_ep["x"].copy()
                    x_occ[:, :, si] = 0.0
                    occ_med = np.clip(g4.predict_arrays(m_nofilm, x_occ, te_ep["op"], DEVICE)[:, 1], 0.0, None)
                    occ_rmse = g4.evaluate_point_metrics(te_ep["y"], occ_med)["RMSE"]
                    occ_rows.append({
                        "Subset": sub, "Sensor": sname,
                        "Delta_RMSE_All": occ_rmse - base_rmse,
                        "Mean_Abs_Shift_All": float(np.mean(np.abs(occ_med - nf_med))),
                        "Mean_Abs_Shift_Early": float(np.mean(np.abs(occ_med[early_m] - nf_med[early_m]))) if early_m.any() else float("nan"),
                        "Mean_Abs_Shift_Late": float(np.mean(np.abs(occ_med[late_m] - nf_med[late_m]))) if late_m.any() else float("nan"),
                    })
        print(f"Finished {sub} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save all tables
    df_uq = pd.DataFrame(uq_rows)
    df_sh = pd.DataFrame(shift_ab_rows)
    df_pp = pd.DataFrame(postproc_rows)
    df_occ = pd.DataFrame(occ_rows)
    df_uq.to_csv(os.path.join(OUT_DIR, "a5_nofilm_uq_and_crc.csv"), index=False)
    df_sh.to_csv(os.path.join(OUT_DIR, "shift_probe_5way_ablation.csv"), index=False)
    df_pp.to_csv(os.path.join(OUT_DIR, "a0_causal_postproc_vs_a5_nofilm.csv"), index=False)
    df_occ.to_csv(os.path.join(OUT_DIR, "occlusion_sensitivity_a5_nofilm.csv"), index=False)

    # Engine-level paired Bootstrap 95% CIs (pooling all 4 subsets x 5 seeds engine-level diffs)
    d_late = np.concatenate(boot_store["A5_NoFiLM_shift_plus_crc_late"]) - np.concatenate(boot_store["A5_NoFiLM_equal_width_late"])
    d_depth = np.concatenate(boot_store["A5_NoFiLM_shift_plus_crc_depth"]) - np.concatenate(boot_store["A5_NoFiLM_equal_width_depth"])
    d_sq = np.concatenate(boot_store["A5_NoFiLM_sqerr"]) - np.concatenate(boot_store["A0_sqerr"])
    boot_rows = [
        {"Contrast": "A5_NoFiLM Shift+CRC vs EqualWidth (Late_Warn)", "N_Engine_Evals": len(d_late), **dict(zip(("Mean_Diff", "CI95_Lo", "CI95_Hi"), bootstrap_paired_ci(d_late)))},
        {"Contrast": "A5_NoFiLM Shift+CRC vs EqualWidth (Late_Depth)", "N_Engine_Evals": len(d_depth), **dict(zip(("Mean_Diff", "CI95_Lo", "CI95_Hi"), bootstrap_paired_ci(d_depth)))},
        {"Contrast": "A5_NoFiLM vs A0 (MSE diff)", "N_Engine_Evals": len(d_sq), **dict(zip(("Mean_Diff", "CI95_Lo", "CI95_Hi"), bootstrap_paired_ci(d_sq)))},
    ]
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(os.path.join(OUT_DIR, "engine_bootstrap_95ci.csv"), index=False)

    # Print crisp 4-subset macro summaries
    print("\n=== 1. A5_NoFiLM INDUCTIVE UQ MACRO (4 subsets) ===")
    uqm = df_uq.groupby(["Subset", "Method"])[["PICP_90", "MPIW_90", "Winkler_90", "Late_Warn_Rate", "Late_CVaR_5pct", "Upper_q_hi", "CRC_Lambda"]].mean().groupby("Method").mean().round(4)
    print(uqm.to_string())

    print("\n=== 2. SHIFT PROBE 5-WAY ABLATION MACRO ===")
    shm = df_sh.groupby(["Subset", "Shift_Mode"])[["PICP_90", "MPIW_90", "Winkler_90", "Late_Warn_Rate", "Late_CVaR_5pct"]].mean().groupby("Shift_Mode").mean().round(4)
    print(shm.to_string())

    print("\n=== 3. A0 CAUSAL POST-PROCESSING VS A5_NoFiLM MACRO ===")
    ppm = df_pp.groupby(["Subset", "Method"])[["RMSE_cap", "Score_cap", "RMSE_crit30", "Rise_MVR", "Rate_Env_VR"]].mean().groupby("Method").mean().round(4)
    print(ppm.to_string())

    print("\n=== 4. ENGINE-LEVEL BOOTSTRAP 95% CI ===")
    print(df_boot.to_string(index=False))

    print("\n=== 5. TOP 6 SENSORS BY OCCLUSION DELTA_RMSE (4-SUBSET MEAN, SEED 42) ===")
    occm = df_occ.groupby("Sensor")[["Delta_RMSE_All", "Mean_Abs_Shift_Early", "Mean_Abs_Shift_Late"]].mean().sort_values("Delta_RMSE_All", ascending=False).round(3)
    print(occm.head(6).to_string())
    print(f"\nALL STAGE-1 ZERO-RETRAINING AUDITS DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
