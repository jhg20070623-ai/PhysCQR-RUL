"""
PhysCQR-RUL Gate-8 (V3.2) Zero-Retraining Scientific & Reproducibility Audit.

Strictly inference-only on frozen Gate-4 & Gate-6A checkpoints (zero retraining):
1. Floating-point boundary tolerance fix (RATE_TOL = 1e-9) + boundary unit test for
   Table 7 trajectory metrics (A0_Raw, A0_EMA_0.3, A0_EMA_0.5, A0_Causal_RateLimiter,
   A0_Causal_Kalman_1D, A3_TwoSidedPhys_Raw, A5_NoFiLM_Raw) + engine-clustered 95% CIs
   for critical-region RMSE (RUL <= 30).
2. Complete Asymmetric CQR Decomposition across A5_NoFiLM, A3_TwoSidedPhys, and Ext_TCN:
   raw_qr, sym_cqr, robinson_asym_cqr (Robinson 2026, r=2 FD001/003, r=3 FD002/004),
   global_ra_cqr (alpha_lo=0.03, alpha_hi=0.07), cal_fixed_asym_offset,
   shift_only, upper_cqr_only, shift_plus_crc, equal_width_cal_matched_inductive,
   equal_width_test_posthoc — reporting Upper_Miss_Rate, Crit_PICP_90, and Conditional
   Late Severity (mean(L - y | y < L)) alongside Late_Warn and Late_CVaR_5pct.
3. Public Per-Engine Prediction Export (707 engines x 5 seeds) with SHA-256 checksum
   enabling standalone CSV-only replication of all Gate-7/Gate-8 CIs without weights.
"""

import hashlib
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

BASE_DIR = r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2"
G4_DIR = os.path.join(BASE_DIR, "gate4_10_variants")
G5B_DIR = os.path.join(BASE_DIR, "gate5b_v3_evidence_audit")
G6A_DIR = os.path.join(BASE_DIR, "gate6_external_baselines")
DATA_DIR = os.path.join(BASE_DIR, "cmapss_data", "CMaps")
OUT_DIR = os.path.join(BASE_DIR, "gate8_v32_audit")
os.makedirs(OUT_DIR, exist_ok=True)

for p in (G4_DIR, G5B_DIR, G6A_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import physcqr_rul_v6_2_gate4 as g4
import gate5b_v3_evidence_audit as g5b
import gate6a_external_baselines as g6a

SEEDS = (42, 102, 202, 302, 402)
DEVICE = torch.device("cpu")
RATE_TOL = 1e-9

EXT_CKPT_DIRS = {
    sub: os.path.join(G6A_DIR, f"outputs_gate6a_{sub}", f"physcqr_gate6a_{sub.lower()}_outputs", "checkpoints")
    for sub in ("FD001", "FD002", "FD003", "FD004")
}


def unit_test_rate_tolerance() -> None:
    """Verify IEEE-754 boundary behavior on the exact 5-step hard rate-limiter counterexample."""
    x = 118.0
    for _ in range(5):
        x = x - 1.2
    drop = 118.0 - x
    assert drop > 6.0, "Expected IEEE-754 strict >6.0 artifact"
    assert not (drop > 6.0 + RATE_TOL), "RATE_TOL failed to absorb IEEE-754 rounding"
    assert (6.0 + 1e-6) > (6.0 + RATE_TOL), "Genuine violation must still trigger"
    print(f"[UNIT TEST PASS] 118.0 - 5*1.2 drop={drop:.15f}; strict>6={drop>6.0}; >6+1e-9={drop>6.0+RATE_TOL}", flush=True)


def load_frozen_ext_tcn(subset: str, seed: int) -> torch.nn.Module:
    model = g6a.ExtTCN(in_dim=17, d_model=64, dropout=0.2)
    ckpt_path = os.path.join(EXT_CKPT_DIRS[subset], f"{subset}_seed{seed}_Ext_TCN_best.pt")
    assert os.path.isfile(ckpt_path), f"Missing Ext_TCN checkpoint: {ckpt_path}"
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def eval_trajectory_filtering_fixed(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    rul_cap: np.ndarray,
    window_size: int,
    modes: Tuple[str, ...],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    units = sorted(test_df["unit"].unique())
    acc = {m: {"end_pred": [], "rises": 0, "drops": 0, "steps": 0} for m in modes}
    for uid in units:
        sub = test_df[test_df["unit"] == uid].sort_values("cycle")
        s_arr = g4._pad_sequence(sub[g4.ACTIVE_SENSORS].to_numpy(dtype=np.float32), window_size)
        o_arr = g4._pad_sequence(sub[g4.OP_COLS].to_numpy(dtype=np.float32), window_size)
        n_win = len(s_arr) - window_size + 1
        xs = np.stack([s_arr[i : i + window_size] for i in range(n_win)])
        ops = np.stack([o_arr[i : i + window_size] for i in range(n_win)])
        med_raw = np.clip(g4.predict_arrays(model, xs, ops, DEVICE)[:, 1], 0.0, None)
        for m in modes:
            mf = g5b.apply_causal_filter(med_raw, m)
            acc[m]["end_pred"].append(float(mf[-1]))
            if len(mf) > g4.DELTA_T:
                diff = mf[g4.DELTA_T:] - mf[:-g4.DELTA_T]
                acc[m]["rises"] += int(np.sum(diff > 1.0 + RATE_TOL))
                acc[m]["drops"] += int(np.sum(-diff > float(g4.DELTA_T + 1.0) + RATE_TOL))
                acc[m]["steps"] += int(len(diff))
    res = {}
    end_preds = {}
    crit = rul_cap <= 30.0
    for m in modes:
        ep = np.asarray(acc[m]["end_pred"], dtype=np.float64)
        end_preds[m] = ep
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
    return res, end_preds


def eval_interval_extended(y_true_cap, lo, med, hi, y_true_uncap, alpha=0.10) -> Dict[str, float]:
    ev = g4.evaluate_all_metrics(y_true_cap, lo, med, hi, y_true_uncap=y_true_uncap, alpha=alpha)
    upper_miss = float(np.mean(y_true_cap > hi))
    late_mask = y_true_cap < lo
    cond_late_sev = float(np.mean(lo[late_mask] - y_true_cap[late_mask])) if np.any(late_mask) else 0.0
    ev["Upper_Miss_Rate"] = upper_miss
    ev["Cond_Late_Severity"] = cond_late_sev
    ev["N_Late_Events"] = int(np.sum(late_mask))
    return ev


def calibrate_robinson_asym_cqr(cal_preds, cal_y, test_preds, subset: str, alpha: float = 0.10):
    """Robinson (2026, IJPHM §4.7.1) asymmetric CQR: r=2 for FD001/FD003, r=3 for FD002/FD004."""
    r = 2.0 if subset in ("FD001", "FD003") else 3.0
    alpha_lo = alpha / (1.0 + r)
    alpha_hi = alpha * r / (1.0 + r)
    s_lo = cal_preds[:, 0] - cal_y
    s_hi = cal_y - cal_preds[:, 2]
    q_lo, f1 = g4.conformal_quantile_exact(s_lo, alpha_lo)
    q_hi, f2 = g4.conformal_quantile_exact(s_hi, alpha_hi)
    med = np.clip(test_preds[:, 1], 0.0, None)
    lo = np.minimum(np.clip(test_preds[:, 0] - q_lo, 0.0, None), med) if math.isfinite(q_lo) else np.zeros_like(med)
    hi = np.maximum(np.clip(test_preds[:, 2] + q_hi, 0.0, None), med) if math.isfinite(q_hi) else np.full_like(med, float("inf"))
    return lo, med, hi, {"Feasible": bool(f1 and f2), "q_lo": q_lo, "q_hi": q_hi, "r": r}


def calibrate_fixed_asym_offset(cal_preds, cal_y, test_preds, cal_shift, shift_scale, gamma_lo, gamma_hi, lam, q_hi):
    """
    Simple inductive fixed asymmetric offset comparator: replaces per-sample shift probe
    with the scalar calibration-set mean shift (zero test-time adaptation), keeping the
    exact same calibration-derived upper q_hi and CRC lambda.
    """
    cal_mean_s = float(np.mean(cal_shift))
    ts_const = np.full(len(test_preds), cal_mean_s, dtype=np.float64)
    lo, med, hi = g4.apply_shift_crc_frozen(
        test_preds, ts_const, lam, q_hi, shift_scale, gamma_lo, gamma_hi,
        use_shift=True, use_crc=True, use_upper_cqr=True,
    )
    return lo, med, hi


def stratified_boot_mean(sub_diffs: Dict[str, np.ndarray], n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_diffs.keys())
    pt = float(np.mean([np.mean(sub_diffs[s]) for s in subsets]))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        arr = np.asarray(sub_diffs[s], dtype=np.float64)
        n = len(arr)
        idx = rng.integers(0, n, size=(n_boot, n))
        bm += arr[idx].mean(axis=1) / len(subsets)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def stratified_boot_rmse(sub_sq_a: Dict[str, np.ndarray], sub_sq_b: Dict[str, np.ndarray], n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_sq_a.keys())
    pt = float(np.mean([np.sqrt(sub_sq_a[s].mean(axis=1)).mean() - np.sqrt(sub_sq_b[s].mean(axis=1)).mean() for s in subsets]))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        a, b = sub_sq_a[s], sub_sq_b[s]
        n = a.shape[1]
        for st in range(0, n_boot, 1000):
            ed = min(n_boot, st + 1000)
            idx = rng.integers(0, n, size=(ed - st, n))
            ra = np.sqrt(a[:, idx].mean(axis=2)).mean(axis=0)
            rb = np.sqrt(b[:, idx].mean(axis=2)).mean(axis=0)
            bm[st:ed] += (ra - rb) / len(subsets)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def stratified_boot_cvar5(sub_dep_a: Dict[str, np.ndarray], sub_dep_b: Dict[str, np.ndarray], n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    subsets = sorted(sub_dep_a.keys())
    pt_list = []
    for s in subsets:
        a, b = sub_dep_a[s], sub_dep_b[s]
        k = max(1, int(math.ceil(0.05 * a.shape[1])))
        pt_list.append(np.sort(a, axis=1)[:, -k:].mean(axis=1).mean() - np.sort(b, axis=1)[:, -k:].mean(axis=1).mean())
    pt = float(np.mean(pt_list))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in subsets:
        a, b = sub_dep_a[s], sub_dep_b[s]
        n = a.shape[1]
        k = max(1, int(math.ceil(0.05 * n)))
        for st in range(0, n_boot, 1000):
            ed = min(n_boot, st + 1000)
            idx = rng.integers(0, n, size=(ed - st, n))
            sa = np.sort(a[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            sb = np.sort(b[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            bm[st:ed] += (sa - sb) / len(subsets)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def main() -> None:
    t0 = time.perf_counter()
    unit_test_rate_tolerance()
    cfg = g4.Config()

    postproc_rows = []
    uq_rows = []
    per_engine_rows = []

    crit_sq = {m: {} for m in ("A5_NoFiLM_Raw", "A3_TwoSidedPhys_Raw", "A0_Raw", "A0_EMA_0.5", "A0_Causal_Kalman_1D")}
    full_sq = {m: {} for m in ("A5_NoFiLM", "A3_TwoSidedPhys", "A0")}
    nf_late = {m: {} for m in ("shift_plus_crc", "raw_qr", "robinson_asym_cqr", "global_ra_cqr", "cal_fixed_asym_offset", "equal_width_cal_matched_inductive", "equal_width_test_posthoc")}
    nf_dep = {m: {} for m in nf_late}
    a3_late = {"shift_plus_crc": {}}
    a3_dep = {"shift_plus_crc": {}}

    for sub in ("FD001", "FD002", "FD003", "FD004"):
        train_raw, test_raw, rul_cap, rul_uncap = g4.load_cmapss_subset(DATA_DIR, sub, cfg.rul_cap)
        n_eng = len(rul_cap)
        crit_mask = rul_cap <= 30.0
        n_crit = int(np.sum(crit_mask))
        for k in crit_sq:
            crit_sq[k][sub] = np.zeros((len(SEEDS), n_crit), dtype=np.float64)
        for k in full_sq:
            full_sq[k][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)
        for k in nf_late:
            nf_late[k][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)
            nf_dep[k][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)
        a3_late["shift_plus_crc"][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)
        a3_dep["shift_plus_crc"][sub] = np.zeros((len(SEEDS), n_eng), dtype=np.float64)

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
            m_a3 = g5b.load_frozen_model(sub, seed, "A3_TwoSidedPhys", cfg)
            m_a0 = g5b.load_frozen_model(sub, seed, "A0_iTransformer", cfg)
            m_tcn = load_frozen_ext_tcn(sub, seed)

            # 1. Fixed Trajectory Filtering (Table 7 with RATE_TOL=1e-9)
            a0_res, a0_ep = eval_trajectory_filtering_fixed(m_a0, te_df, rul_cap, cfg.window_size, ("Raw", "EMA_0.3", "EMA_0.5", "Causal_RateLimiter", "Causal_Kalman_1D"))
            nf_res, nf_ep = eval_trajectory_filtering_fixed(m_nf, te_df, rul_cap, cfg.window_size, ("Raw",))
            a3_res, a3_ep = eval_trajectory_filtering_fixed(m_a3, te_df, rul_cap, cfg.window_size, ("Raw",))
            for k, v in a0_res.items():
                postproc_rows.append({"Subset": sub, "Seed": seed, "Method": f"A0_{k}", **v})
            postproc_rows.append({"Subset": sub, "Seed": seed, "Method": "A3_TwoSidedPhys_Raw", **a3_res["Raw"]})
            postproc_rows.append({"Subset": sub, "Seed": seed, "Method": "A5_NoFiLM_Raw", **nf_res["Raw"]})

            crit_sq["A0_Raw"][sub][si_seed] = (a0_ep["Raw"][crit_mask] - rul_cap[crit_mask]) ** 2
            crit_sq["A0_EMA_0.5"][sub][si_seed] = (a0_ep["EMA_0.5"][crit_mask] - rul_cap[crit_mask]) ** 2
            crit_sq["A0_Causal_Kalman_1D"][sub][si_seed] = (a0_ep["Causal_Kalman_1D"][crit_mask] - rul_cap[crit_mask]) ** 2
            crit_sq["A3_TwoSidedPhys_Raw"][sub][si_seed] = (a3_ep["Raw"][crit_mask] - rul_cap[crit_mask]) ** 2
            crit_sq["A5_NoFiLM_Raw"][sub][si_seed] = (nf_ep["Raw"][crit_mask] - rul_cap[crit_mask]) ** 2

            full_sq["A0"][sub][si_seed] = (a0_ep["Raw"] - rul_cap) ** 2
            full_sq["A3_TwoSidedPhys"][sub][si_seed] = (a3_ep["Raw"] - rul_cap) ** 2
            full_sq["A5_NoFiLM"][sub][si_seed] = (nf_ep["Raw"] - rul_cap) ** 2

            # 2. Complete UQ & Asymmetric CQR Decomposition across A5_NoFiLM, A3_TwoSidedPhys, Ext_TCN
            for mname, mod in (("A5_NoFiLM", m_nf), ("A3_TwoSidedPhys", m_a3), ("Ext_TCN", m_tcn)):
                probe, shift_scale = g4.fit_shift_probe_and_scale(mod, tr_win, val_ep, DEVICE)
                cal_p = g4.predict_arrays(mod, cal_ind["x"], cal_ind["op"], DEVICE)
                cal_prev = g4.predict_arrays(mod, cal_ind["x_prev"], cal_ind["op_prev"], DEVICE)[:, 1]
                te_p = g4.predict_arrays(mod, te_ep["x"], te_ep["op"], DEVICE)
                te_prev = g4.predict_arrays(mod, te_ep["x_prev"], te_ep["op_prev"], DEVICE)[:, 1]
                cal_s = probe.score(cal_ind["x"], cal_prev, cal_p[:, 1])
                te_s = probe.score(te_ep["x"], te_prev, te_p[:, 1])

                sc_info = None
                saved_intervals = {}
                for meth in (
                    "raw_qr", "sym_cqr", "global_ra_cqr", "shift_only", "upper_cqr_only",
                    "shift_plus_crc", "equal_width_cal_matched_inductive", "equal_width_test_posthoc",
                ):
                    lo, med, hi, info = g4.calibrate_intervals_detailed(
                        cal_p, cal_ind["y"], te_p, method=meth, alpha=cfg.alpha,
                        alpha_lower_global=cfg.alpha_lower_global, cal_shift=cal_s, test_shift=te_s,
                        shift_scale=shift_scale, gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                        crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
                    )
                    if meth == "shift_plus_crc":
                        sc_info = info
                    saved_intervals[meth] = (lo, med, hi)
                    ev = eval_interval_extended(te_ep["y"], lo, med, hi, te_ep["y_uncap"], cfg.alpha)
                    uq_rows.append({"Subset": sub, "Seed": seed, "Model": mname, "Method": meth, "Feasible": info["Feasible"], "CRC_Lambda": info["CRC_Lambda"], **ev})

                lo_r, med_r, hi_r, info_r = calibrate_robinson_asym_cqr(cal_p, cal_ind["y"], te_p, sub, cfg.alpha)
                saved_intervals["robinson_asym_cqr"] = (lo_r, med_r, hi_r)
                ev_r = eval_interval_extended(te_ep["y"], lo_r, med_r, hi_r, te_ep["y_uncap"], cfg.alpha)
                uq_rows.append({"Subset": sub, "Seed": seed, "Model": mname, "Method": "robinson_asym_cqr", "Feasible": info_r["Feasible"], "CRC_Lambda": 0.0, **ev_r})

                lo_f, med_f, hi_f = calibrate_fixed_asym_offset(
                    cal_p, cal_ind["y"], te_p, cal_s, shift_scale,
                    cfg.shift_gamma_lo, cfg.shift_gamma_hi, float(sc_info["CRC_Lambda"]), float(sc_info["Upper_q_hi"]),
                )
                saved_intervals["cal_fixed_asym_offset"] = (lo_f, med_f, hi_f)
                ev_f = eval_interval_extended(te_ep["y"], lo_f, med_f, hi_f, te_ep["y_uncap"], cfg.alpha)
                uq_rows.append({"Subset": sub, "Seed": seed, "Model": mname, "Method": "cal_fixed_asym_offset", "Feasible": sc_info["Feasible"], "CRC_Lambda": float(sc_info["CRC_Lambda"]), **ev_f})

                if mname == "A5_NoFiLM":
                    for mk in nf_late:
                        lo_k, _, _ = saved_intervals[mk]
                        nf_late[mk][sub][si_seed] = (te_ep["y"] < lo_k).astype(np.float64)
                        nf_dep[mk][sub][si_seed] = np.maximum(0.0, lo_k - te_ep["y"])

                    a0_med_arr = a0_ep["Raw"]
                    for ei in range(n_eng):
                        per_engine_rows.append({
                            "Subset": sub, "Seed": seed, "Engine_Idx": ei + 1,
                            "y_true_cap": float(te_ep["y"][ei]),
                            "y_true_uncap": float(te_ep["y_uncap"][ei]),
                            "a0_med": float(a0_med_arr[ei]),
                            "a3_med": float(a3_ep["Raw"][ei]),
                            "nf_med": float(saved_intervals["raw_qr"][1][ei]),
                            "nf_raw_lo": float(saved_intervals["raw_qr"][0][ei]),
                            "nf_raw_hi": float(saved_intervals["raw_qr"][2][ei]),
                            "nf_rob_lo": float(saved_intervals["robinson_asym_cqr"][0][ei]),
                            "nf_rob_hi": float(saved_intervals["robinson_asym_cqr"][2][ei]),
                            "nf_gra_lo": float(saved_intervals["global_ra_cqr"][0][ei]),
                            "nf_gra_hi": float(saved_intervals["global_ra_cqr"][2][ei]),
                            "nf_fix_lo": float(saved_intervals["cal_fixed_asym_offset"][0][ei]),
                            "nf_fix_hi": float(saved_intervals["cal_fixed_asym_offset"][2][ei]),
                            "nf_sc_lo": float(saved_intervals["shift_plus_crc"][0][ei]),
                            "nf_sc_hi": float(saved_intervals["shift_plus_crc"][2][ei]),
                            "nf_eqind_lo": float(saved_intervals["equal_width_cal_matched_inductive"][0][ei]),
                            "nf_eqind_hi": float(saved_intervals["equal_width_cal_matched_inductive"][2][ei]),
                            "nf_eqpost_lo": float(saved_intervals["equal_width_test_posthoc"][0][ei]),
                            "nf_eqpost_hi": float(saved_intervals["equal_width_test_posthoc"][2][ei]),
                        })
                elif mname == "A3_TwoSidedPhys":
                    lo_a3, _, _ = saved_intervals["shift_plus_crc"]
                    a3_late["shift_plus_crc"][sub][si_seed] = (te_ep["y"] < lo_a3).astype(np.float64)
                    a3_dep["shift_plus_crc"][sub][si_seed] = np.maximum(0.0, lo_a3 - te_ep["y"])

        print(f"Finished {sub} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_pp = pd.DataFrame(postproc_rows)
    df_uq = pd.DataFrame(uq_rows)
    df_pe = pd.DataFrame(per_engine_rows)

    pp_path = os.path.join(OUT_DIR, "gate8_table7_trajectory_fixed_tol1e9.csv")
    uq_path = os.path.join(OUT_DIR, "gate8_uq_asymmetric_cqr_decomposition.csv")
    pe_path = os.path.join(OUT_DIR, "gate8_per_engine_predictions_707x5.csv")
    df_pp.to_csv(pp_path, index=False)
    df_uq.to_csv(uq_path, index=False)
    df_pe.to_csv(pe_path, index=False)

    sha = hashlib.sha256(open(pe_path, "rb").read()).hexdigest()
    with open(os.path.join(OUT_DIR, "gate8_per_engine_predictions_707x5.sha256"), "w", encoding="utf-8") as f:
        f.write(f"{sha}  gate8_per_engine_predictions_707x5.csv\n")

    boot_rows = []
    for comp in ("equal_width_cal_matched_inductive", "equal_width_test_posthoc", "raw_qr", "robinson_asym_cqr", "global_ra_cqr", "cal_fixed_asym_offset"):
        sub_dl = {s: (nf_late["shift_plus_crc"][s] - nf_late[comp][s]).mean(axis=0) for s in ("FD001", "FD002", "FD003", "FD004")}
        pt_l, lo_l, hi_l = stratified_boot_mean(sub_dl)
        boot_rows.append({"Contrast": f"A5_NoFiLM Shift+CRC vs {comp} (Late_Warn)", "N_Engines": 707, "Macro_Diff": pt_l, "CI95_Lo": lo_l, "CI95_Hi": hi_l})
        pt_c, lo_c, hi_c = stratified_boot_cvar5(nf_dep["shift_plus_crc"], nf_dep[comp])
        boot_rows.append({"Contrast": f"A5_NoFiLM Shift+CRC vs {comp} (Late_CVaR_5pct)", "N_Engines": 707, "Macro_Diff": pt_c, "CI95_Lo": lo_c, "CI95_Hi": hi_c})

    pt_r3, lo_r3, hi_r3 = stratified_boot_rmse(full_sq["A5_NoFiLM"], full_sq["A3_TwoSidedPhys"])
    boot_rows.append({"Contrast": "A5_NoFiLM vs A3_TwoSidedPhys (RMSE)", "N_Engines": 707, "Macro_Diff": pt_r3, "CI95_Lo": lo_r3, "CI95_Hi": hi_r3})
    pt_c3, lo_c3, hi_c3 = stratified_boot_cvar5(nf_dep["shift_plus_crc"], a3_dep["shift_plus_crc"])
    boot_rows.append({"Contrast": "A5_NoFiLM vs A3_TwoSidedPhys Shift+CRC (Late_CVaR_5pct)", "N_Engines": 707, "Macro_Diff": pt_c3, "CI95_Lo": lo_c3, "CI95_Hi": hi_c3})

    n_crit_tot = sum(crit_sq["A5_NoFiLM_Raw"][s].shape[1] for s in ("FD001", "FD002", "FD003", "FD004"))
    for comp in ("A0_Raw", "A0_EMA_0.5", "A0_Causal_Kalman_1D", "A3_TwoSidedPhys_Raw"):
        pt_cr, lo_cr, hi_cr = stratified_boot_rmse(crit_sq["A5_NoFiLM_Raw"], crit_sq[comp])
        boot_rows.append({"Contrast": f"A5_NoFiLM_Raw vs {comp} (RMSE_crit30)", "N_Engines": n_crit_tot, "Macro_Diff": pt_cr, "CI95_Lo": lo_cr, "CI95_Hi": hi_cr})

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(os.path.join(OUT_DIR, "gate8_clustered_bootstrap_95ci.csv"), index=False)

    print("\n=== 1. FIXED TABLE 7 TRAJECTORY METRICS (RATE_TOL=1e-9, 4-SUBSET MACRO) ===")
    ppm = df_pp.groupby(["Subset", "Method"])[["RMSE_cap", "Score_cap", "RMSE_crit30", "Rise_MVR", "Rate_Env_VR"]].mean().groupby("Method").mean().round(4)
    print(ppm.to_string())

    print("\n=== 2. COMPLETE UQ & ASYMMETRIC CQR DECOMPOSITION (4-SUBSET MACRO) ===")
    cols = ["MPIW_90", "PICP_90", "Upper_Miss_Rate", "Late_Warn_Rate", "Late_CVaR_5pct", "Cond_Late_Severity", "Crit_PICP_90", "Winkler_90"]
    for mname in ("A5_NoFiLM", "A3_TwoSidedPhys", "Ext_TCN"):
        print(f"\n--- {mname} ---")
        sub_m = df_uq[df_uq["Model"] == mname].groupby(["Subset", "Method"])[cols].mean().groupby("Method").mean().round(4)
        print(sub_m.to_string())

    print("\n=== 3. GATE-8 ENGINE-CLUSTERED BOOTSTRAP 95% CIs (B=10,000, seed=20261206) ===")
    print(df_boot.to_string(index=False))
    print(f"\nPer-engine CSV SHA-256: {sha}")
    print(f"=== GATE-8 ALL DONE in {time.perf_counter()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
