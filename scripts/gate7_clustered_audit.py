"""
PhysCQR-RUL Gate-7 Pre-Submission Scientific Audit (Zero-Retraining):
  1. Stratified Clustered Engine-Level Paired Bootstrap (707 independent engines,
     B=10,000, seed=20261206, equal-weight 4-subset macro, preserving 5-seed
     within-engine correlation) for BOTH inductive and post-hoc equal-width CIs.
  2. Leakage-Free Shift Probe 5-Way Ablation (Fixed_Padding_CalMean computed
     strictly from calibration-set mean shift score).
  3. Full 20-Checkpoint (4 subsets x 5 seeds) Sensor Occlusion Sensitivity on
     frozen A5_NoFiLM (Early: RUL > 60 vs. Near-Failure: RUL <= 30).
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\gate5b_v3_evidence_audit")
import gate5b_v3_evidence_audit as g5b

g4 = g5b.g4
DATA_DIR = g5b.DATA_DIR
SEEDS = g5b.SEEDS
DEVICE = g5b.DEVICE
OUT_DIR = r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\gate7_submission_audit"
os.makedirs(OUT_DIR, exist_ok=True)


def stratified_clustered_bootstrap_mean(sub_diffs: dict, n_boot: int = 10000, seed: int = 20261206):
    """
    sub_diffs: {subset_name: 1D array of length N_engines (already averaged over 5 seeds per engine)}
    Resamples engines with replacement within each subset, computes equal-weight 4-subset macro mean.
    """
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_diffs.keys())
    point = float(np.mean([np.mean(sub_diffs[s]) for s in subsets]))
    boot_macro = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        arr = np.asarray(sub_diffs[s], dtype=np.float64)
        n = len(arr)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_macro += arr[idx].mean(axis=1) / len(subsets)
    return point, float(np.quantile(boot_macro, 0.025)), float(np.quantile(boot_macro, 0.975))


def stratified_clustered_bootstrap_rmse_diff(sub_sq_a: dict, sub_sq_b: dict, n_boot: int = 10000, seed: int = 20261206):
    """
    sub_sq_a / sub_sq_b: {subset_name: 2D array (5_seeds, N_engines) of squared errors}.
    Resamples independent engines within each subset, preserves all 5 seeds per sampled engine,
    computes 5-seed mean RMSE per subset, then equal-weight 4-subset macro RMSE difference (A - B).
    """
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_sq_a.keys())
    pt_diffs = []
    for s in subsets:
        ra = np.sqrt(sub_sq_a[s].mean(axis=1)).mean()
        rb = np.sqrt(sub_sq_b[s].mean(axis=1)).mean()
        pt_diffs.append(ra - rb)
    point = float(np.mean(pt_diffs))

    boot_macro = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        a = sub_sq_a[s]  # (5, N)
        b = sub_sq_b[s]  # (5, N)
        n = a.shape[1]
        # Chunked for low RAM
        chunk = 1000
        for st in range(0, n_boot, chunk):
            ed = min(n_boot, st + chunk)
            idx = rng.integers(0, n, size=(ed - st, n))
            # a[:, idx] -> (5, chunk, n) -> mean over n -> sqrt -> mean over 5
            ra = np.sqrt(a[:, idx].mean(axis=2)).mean(axis=0)
            rb = np.sqrt(b[:, idx].mean(axis=2)).mean(axis=0)
            boot_macro[st:ed] += (ra - rb) / len(subsets)
    return point, float(np.quantile(boot_macro, 0.025)), float(np.quantile(boot_macro, 0.975))


def stratified_clustered_bootstrap_cvar5_diff(sub_dep_a: dict, sub_dep_b: dict, n_boot: int = 10000, seed: int = 20261206):
    """
    Exact stratified engine-clustered Bootstrap 95% CI for Late_CVaR_5pct difference (A - B).
    sub_dep_a / sub_dep_b: {subset_name: 2D array (5_seeds, N_engines) of late depths max(0, L - y)}.
    """
    import math
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_dep_a.keys())
    pt_diffs = []
    for s in subsets:
        a, b = sub_dep_a[s], sub_dep_b[s]
        k = max(1, int(math.ceil(0.05 * a.shape[1])))
        ca = np.sort(a, axis=1)[:, -k:].mean(axis=1).mean()
        cb = np.sort(b, axis=1)[:, -k:].mean(axis=1).mean()
        pt_diffs.append(ca - cb)
    point = float(np.mean(pt_diffs))

    boot_macro = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        a, b = sub_dep_a[s], sub_dep_b[s]
        n = a.shape[1]
        k = max(1, int(math.ceil(0.05 * n)))
        chunk = 1000
        for st in range(0, n_boot, chunk):
            ed = min(n_boot, st + chunk)
            idx = rng.integers(0, n, size=(ed - st, n))
            sa = np.sort(a[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            sb = np.sort(b[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            boot_macro[st:ed] += (sa - sb) / len(subsets)
    return point, float(np.quantile(boot_macro, 0.025)), float(np.quantile(boot_macro, 0.975))


def main() -> None:
    t0 = time.perf_counter()
    cfg = g4.Config()

    # Storage keyed by subset: (5, N_engines)
    store = {k: {} for k in (
        "nf_shift_late", "nf_eq_ind_late", "nf_eq_post_late",
        "nf_shift_depth", "nf_eq_ind_depth", "nf_eq_post_depth",
        "nf_sqerr", "a0_sqerr",
    )}
    shift_rows = []
    occ_rows = []

    for sub in ("FD001", "FD002", "FD003", "FD004"):
        train_raw, test_raw, rul_cap, rul_uncap = g4.load_cmapss_subset(DATA_DIR, sub, cfg.rul_cap)
        n_eng = len(rul_cap)
        for k in store:
            store[k][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)

        for si_seed, seed in enumerate(SEEDS):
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

            m_nf = g5b.load_frozen_model(sub, seed, "A5_NoFiLM", cfg)
            m_a0 = g5b.load_frozen_model(sub, seed, "A0_iTransformer", cfg)

            probe, shift_scale = g4.fit_shift_probe_and_scale(m_nf, tr_win, val_ep, DEVICE)
            cal_p = g4.predict_arrays(m_nf, cal_ind["x"], cal_ind["op"], DEVICE)
            cal_prev = g4.predict_arrays(m_nf, cal_ind["x_prev"], cal_ind["op_prev"], DEVICE)[:, 1]
            te_p = g4.predict_arrays(m_nf, te_ep["x"], te_ep["op"], DEVICE)
            te_prev = g4.predict_arrays(m_nf, te_ep["x_prev"], te_ep["op_prev"], DEVICE)[:, 1]
            cal_s = probe.score(cal_ind["x"], cal_prev, cal_p[:, 1])
            te_s = probe.score(te_ep["x"], te_prev, te_p[:, 1])

            # 1. Clustered Bootstrap arrays (Shift+CRC vs Inductive EqW & Post-hoc EqW)
            for meth, k_late, k_depth in (
                ("shift_plus_crc", "nf_shift_late", "nf_shift_depth"),
                ("equal_width_cal_matched_inductive", "nf_eq_ind_late", "nf_eq_ind_depth"),
                ("equal_width_test_posthoc", "nf_eq_post_late", "nf_eq_post_depth"),
            ):
                lo, med, hi, _ = g4.calibrate_intervals_detailed(
                    cal_p, cal_ind["y"], te_p, method=meth, alpha=cfg.alpha,
                    alpha_lower_global=cfg.alpha_lower_global, cal_shift=cal_s, test_shift=te_s,
                    shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                    crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
                )
                store[k_late][sub][si_seed] = (te_ep["y"] < lo).astype(np.float64)
                store[k_depth][sub][si_seed] = np.maximum(0.0, lo - te_ep["y"])

            a0_med = np.clip(g4.predict_arrays(m_a0, te_ep["x"], te_ep["op"], DEVICE)[:, 1], 0.0, None)
            nf_med = np.clip(te_p[:, 1], 0.0, None)
            store["a0_sqerr"][sub][si_seed] = (a0_med - te_ep["y"]) ** 2
            store["nf_sqerr"][sub][si_seed] = (nf_med - te_ep["y"]) ** 2

            # 2. Leakage-Free Shift Probe 5-Way Ablation (Fixed_Padding strictly from calibration mean)
            rng_sh = np.random.default_rng(seed + 999)
            cal_mean_shift = float(np.mean(cal_s))
            for smode in ("Maha_Only", "PhysDrift_Only", "Combined_Shift", "Shuffled_Shift", "Fixed_Padding_CalMean"):
                if smode == "Fixed_Padding_CalMean":
                    cs_m = np.full_like(cal_s, cal_mean_shift)
                    ts_m = np.full_like(te_s, cal_mean_shift)
                else:
                    cs_m = g5b.score_shift_ablation(probe, cal_ind["x"], cal_prev, cal_p[:, 1], smode, rng_sh)
                    ts_m = g5b.score_shift_ablation(probe, te_ep["x"], te_prev, te_p[:, 1], smode, rng_sh)
                lo, med, hi, _ = g4.calibrate_intervals_detailed(
                    cal_p, cal_ind["y"], te_p, method="shift_only", alpha=cfg.alpha,
                    alpha_lower_global=cfg.alpha_lower_global, cal_shift=cs_m, test_shift=ts_m,
                    shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                )
                ev = g4.evaluate_all_metrics(te_ep["y"], lo, med, hi, y_true_uncap=te_ep["y_uncap"], alpha=cfg.alpha)
                shift_rows.append({"Subset": sub, "Seed": seed, "Shift_Mode": smode, **ev})

            # 3. Full 20-Checkpoint Sensor Occlusion Sensitivity (Early: RUL > 60 vs. Near-Failure: RUL <= 30)
            base_rmse = g4.evaluate_point_metrics(te_ep["y"], nf_med)["RMSE"]
            early_m = te_ep["y"] > 60.0
            late_m = te_ep["y"] <= 30.0
            for si, sname in enumerate(g4.ACTIVE_SENSORS):
                x_occ = te_ep["x"].copy()
                x_occ[:, :, si] = 0.0
                occ_med = np.clip(g4.predict_arrays(m_nf, x_occ, te_ep["op"], DEVICE)[:, 1], 0.0, None)
                occ_rmse = g4.evaluate_point_metrics(te_ep["y"], occ_med)["RMSE"]
                occ_rows.append({
                    "Subset": sub, "Seed": seed, "Sensor": sname,
                    "Delta_RMSE_All": occ_rmse - base_rmse,
                    "Mean_Abs_Shift_All": float(np.mean(np.abs(occ_med - nf_med))),
                    "Mean_Abs_Shift_Early60": float(np.mean(np.abs(occ_med[early_m] - nf_med[early_m]))) if early_m.any() else float("nan"),
                    "Mean_Abs_Shift_Late30": float(np.mean(np.abs(occ_med[late_m] - nf_med[late_m]))) if late_m.any() else float("nan"),
                })
        print(f"Finished {sub} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Compute Stratified Clustered Engine-Level Paired Bootstrap (B=10,000, seed=20261206)
    total_engines = sum(store["nf_sqerr"][s].shape[1] for s in ("FD001", "FD002", "FD003", "FD004"))
    boot_rows = []
    contrasts = [
        ("A5_NoFiLM Shift+CRC vs Inductive Equal-Width (Late_Warn)", "nf_shift_late", "nf_eq_ind_late"),
        ("A5_NoFiLM Shift+CRC vs Inductive Equal-Width (Late_Depth)", "nf_shift_depth", "nf_eq_ind_depth"),
        ("A5_NoFiLM Shift+CRC vs Post-Hoc Equal-Width (Late_Warn)", "nf_shift_late", "nf_eq_post_late"),
        ("A5_NoFiLM Shift+CRC vs Post-Hoc Equal-Width (Late_Depth)", "nf_shift_depth", "nf_eq_post_depth"),
        ("A5_NoFiLM vs A0 (MSE diff)", "nf_sqerr", "a0_sqerr"),
    ]
    for cname, ka, kb in contrasts:
        sub_d = {s: (store[ka][s] - store[kb][s]).mean(axis=0) for s in ("FD001", "FD002", "FD003", "FD004")}
        pt, lo, hi = stratified_clustered_bootstrap_mean(sub_d, n_boot=10000, seed=20261206)
        boot_rows.append({"Contrast": cname, "N_Independent_Engines": total_engines, "N_Boot": 10000, "Seed": 20261206, "Macro_Diff": pt, "CI95_Lo": lo, "CI95_Hi": hi})

    pt_r, lo_r, hi_r = stratified_clustered_bootstrap_rmse_diff(store["nf_sqerr"], store["a0_sqerr"], n_boot=10000, seed=20261206)
    boot_rows.append({"Contrast": "A5_NoFiLM vs A0 (RMSE diff)", "N_Independent_Engines": total_engines, "N_Boot": 10000, "Seed": 20261206, "Macro_Diff": pt_r, "CI95_Lo": lo_r, "CI95_Hi": hi_r})

    for cname, kb in (
        ("A5_NoFiLM Shift+CRC vs Inductive Equal-Width (Late_CVaR_5pct)", "nf_eq_ind_depth"),
        ("A5_NoFiLM Shift+CRC vs Post-Hoc Equal-Width (Late_CVaR_5pct)", "nf_eq_post_depth"),
    ):
        pt_c, lo_c, hi_c = stratified_clustered_bootstrap_cvar5_diff(store["nf_shift_depth"], store[kb], n_boot=10000, seed=20261206)
        boot_rows.append({"Contrast": cname, "N_Independent_Engines": total_engines, "N_Boot": 10000, "Seed": 20261206, "Macro_Diff": pt_c, "CI95_Lo": lo_c, "CI95_Hi": hi_c})

    df_boot = pd.DataFrame(boot_rows)
    df_sh = pd.DataFrame(shift_rows)
    df_occ = pd.DataFrame(occ_rows)
    df_boot.to_csv(os.path.join(OUT_DIR, "gate7_clustered_bootstrap_10000_95ci.csv"), index=False)
    df_sh.to_csv(os.path.join(OUT_DIR, "gate7_shift_probe_5way_calmean.csv"), index=False)
    df_occ.to_csv(os.path.join(OUT_DIR, "gate7_occlusion_20ckpts_a5_nofilm.csv"), index=False)

    print("\n=== GATE-7 CLUSTERED ENGINE-LEVEL PAIRED BOOTSTRAP (707 ENGINES, B=10,000, 4-SUBSET MACRO) ===")
    print(df_boot.to_string(index=False))

    print("\n=== GATE-7 LEAKAGE-FREE SHIFT PROBE 5-WAY ABLATION (4-SUBSET MACRO) ===")
    shm = df_sh.groupby(["Subset", "Shift_Mode"])[["PICP_90", "MPIW_90", "Winkler_90", "Late_Warn_Rate", "Late_CVaR_5pct"]].mean().groupby("Shift_Mode").mean().round(4)
    print(shm.to_string())

    print("\n=== GATE-7 FULL 20-CHECKPOINT OCCLUSION SENSITIVITY (4-SUBSET x 5-SEED MACRO) ===")
    occm = df_occ.groupby(["Subset", "Sensor"])[["Delta_RMSE_All", "Mean_Abs_Shift_All", "Mean_Abs_Shift_Early60", "Mean_Abs_Shift_Late30"]].mean().groupby("Sensor").mean().sort_values("Delta_RMSE_All", ascending=False).round(4)
    print(occm.head(10).to_string())
    print(f"\n=== GATE-7 ALL DONE in {time.perf_counter()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
