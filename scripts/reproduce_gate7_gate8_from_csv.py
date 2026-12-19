"""
Standalone CSV-Only Replication Script for PhysCQR-RUL Gate-7 / Gate-8 (V3.3).

Zero local paths, zero GPU, zero model checkpoints required.
Verifies the SHA-256 checksum of results/gate8_v32_audit/gate8_per_engine_predictions_707x5.csv
(stored with LF line endings via .gitattributes) and reproduces the primary stratified
engine-clustered paired bootstrap 95% CIs (707 engines, B=10,000, seed=20261206) and
four-subset equal-weight macro UQ summaries on A5_NoFiLM — including the per-engine
exact-width symmetric control (`per_engine_eqw_sym`).

Usage:
    python scripts/reproduce_gate7_gate8_from_csv.py
"""

import hashlib
import math
import os
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(REPO_ROOT, "results", "gate8_v32_audit", "gate8_per_engine_predictions_707x5.csv")
SHA_PATH = os.path.join(REPO_ROOT, "results", "gate8_v32_audit", "gate8_per_engine_predictions_707x5.sha256")
SEEDS = (42, 102, 202, 302, 402)
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def verify_sha256() -> None:
    expected = open(SHA_PATH, "r", encoding="utf-8").read().strip().split()[0]
    actual = hashlib.sha256(open(CSV_PATH, "rb").read()).hexdigest()
    assert actual == expected, f"SHA-256 mismatch: expected {expected}, got {actual}"
    print(f"[SHA-256 OK] {actual}")


def boot_mean(sub_diffs, n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    pt = float(np.mean([np.mean(sub_diffs[s]) for s in SUBSETS]))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in SUBSETS:
        arr = np.asarray(sub_diffs[s], dtype=np.float64)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        bm += arr[idx].mean(axis=1) / len(SUBSETS)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def boot_rmse(sub_sq_a, sub_sq_b, n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    pt = float(np.mean([np.sqrt(sub_sq_a[s].mean(axis=1)).mean() - np.sqrt(sub_sq_b[s].mean(axis=1)).mean() for s in SUBSETS]))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in SUBSETS:
        a, b = sub_sq_a[s], sub_sq_b[s]
        n = a.shape[1]
        for st in range(0, n_boot, 1000):
            ed = min(n_boot, st + 1000)
            idx = rng.integers(0, n, size=(ed - st, n))
            bm[st:ed] += (np.sqrt(a[:, idx].mean(axis=2)).mean(axis=0) - np.sqrt(b[:, idx].mean(axis=2)).mean(axis=0)) / len(SUBSETS)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def boot_cvar5(sub_dep_a, sub_dep_b, n_boot=10000, seed=20261206):
    rng = np.random.default_rng(seed)
    pt_l = []
    for s in SUBSETS:
        a, b = sub_dep_a[s], sub_dep_b[s]
        k = max(1, int(math.ceil(0.05 * a.shape[1])))
        pt_l.append(np.sort(a, axis=1)[:, -k:].mean(axis=1).mean() - np.sort(b, axis=1)[:, -k:].mean(axis=1).mean())
    pt = float(np.mean(pt_l))
    bm = np.zeros(n_boot, dtype=np.float64)
    for s in SUBSETS:
        a, b = sub_dep_a[s], sub_dep_b[s]
        n = a.shape[1]
        k = max(1, int(math.ceil(0.05 * n)))
        for st in range(0, n_boot, 1000):
            ed = min(n_boot, st + 1000)
            idx = rng.integers(0, n, size=(ed - st, n))
            sa = np.sort(a[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            sb = np.sort(b[:, idx], axis=2)[:, :, -k:].mean(axis=2).mean(axis=0)
            bm[st:ed] += (sa - sb) / len(SUBSETS)
    return pt, float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def add_per_engine_eqw_sym(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-engine exact-width symmetric control (`per_engine_eqw_sym`):
    Preserves each engine's shift_plus_crc width W_i = U_i - L_i, re-centers
    symmetrically around its predicted median m_i, and truncates at >= 0
    while shifting the upper bound rightward so W_i is strictly preserved.
    """
    df = df.copy()
    m = df["nf_med"].to_numpy(dtype=np.float64)
    w = df["nf_sc_hi"].to_numpy(dtype=np.float64) - df["nf_sc_lo"].to_numpy(dtype=np.float64)
    lo_sym = np.maximum(0.0, m - 0.5 * w)
    hi_sym = lo_sym + w
    assert np.allclose(hi_sym - lo_sym, w, atol=1e-12), "Per-engine width preservation failed"
    df["nf_eqpe_lo"] = lo_sym
    df["nf_eqpe_hi"] = hi_sym
    return df


def summarize_macro_uq(df: pd.DataFrame, methods: dict) -> pd.DataFrame:
    rows = []
    for m_name, (c_lo, c_hi) in methods.items():
        for sub in SUBSETS:
            for seed in SEEDS:
                ds = df[(df["Subset"] == sub) & (df["Seed"] == seed)]
                y = ds["y_true_cap"].to_numpy(dtype=np.float64)
                lo = ds[c_lo].to_numpy(dtype=np.float64)
                hi = ds[c_hi].to_numpy(dtype=np.float64)
                w = hi - lo
                cov = (y >= lo) & (y <= hi)
                late = y < lo
                dep = np.maximum(0.0, lo - y)
                k = max(1, int(math.ceil(0.05 * len(dep))))
                cvar5 = float(np.mean(np.sort(dep)[-k:]))
                cond_sev = float(np.mean(lo[late] - y[late])) if np.any(late) else 0.0
                crit = y <= 30.0
                crit30 = float(np.mean(cov[crit])) if np.any(crit) else float("nan")
                wink = w + 20.0 * np.maximum(lo - y, 0.0) + 20.0 * np.maximum(y - hi, 0.0)
                rows.append({
                    "Method": m_name, "Subset": sub, "Seed": seed,
                    "MPIW": float(np.mean(w)),
                    "PICP": float(np.mean(cov)),
                    "UpperMiss": float(np.mean(y > hi)),
                    "Late_Warn": float(np.mean(late)),
                    "Late_CVaR": cvar5,
                    "CondSev": cond_sev,
                    "Crit30": crit30,
                    "Winkler": float(np.mean(wink)),
                })
    raw_df = pd.DataFrame(rows)
    sub_df = raw_df.groupby(["Method", "Subset"], sort=False)[
        ["MPIW", "PICP", "UpperMiss", "Late_Warn", "Late_CVaR", "CondSev", "Crit30", "Winkler"]
    ].mean()
    mac_df = sub_df.groupby("Method", sort=False).mean()
    return mac_df, sub_df


def main() -> None:
    verify_sha256()
    df = pd.read_csv(CSV_PATH)
    assert len(df) == 707 * 5, f"Expected 3535 rows, got {len(df)}"
    df = add_per_engine_eqw_sym(df)

    methods = {
        "raw_qr": ("nf_raw_lo", "nf_raw_hi"),
        "robinson_asym_cqr": ("nf_rob_lo", "nf_rob_hi"),
        "cal_fixed_asym_offset": ("nf_fix_lo", "nf_fix_hi"),
        "shift_plus_crc": ("nf_sc_lo", "nf_sc_hi"),
        "per_engine_eqw_sym": ("nf_eqpe_lo", "nf_eqpe_hi"),
        "equal_width_cal_inductive": ("nf_eqind_lo", "nf_eqind_hi"),
        "equal_width_test_posthoc": ("nf_eqpost_lo", "nf_eqpost_hi"),
    }

    mac_df, sub_df = summarize_macro_uq(df, methods)
    print("\n=== FOUR-SUBSET EQUAL-WEIGHT MACRO UQ SUMMARY (A5_NoFiLM, CSV-ONLY) ===")
    disp = mac_df.copy()
    for c in ("PICP", "UpperMiss", "Late_Warn", "Crit30"):
        disp[c] = (disp[c] * 100.0).map(lambda x: f"{x:.2f}%")
    disp["MPIW"] = disp["MPIW"].map(lambda x: f"{x:.2f}")
    disp["Late_CVaR"] = disp["Late_CVaR"].map(lambda x: f"{x:.3f}")
    disp["CondSev"] = disp["CondSev"].map(lambda x: f"{x:.2f}")
    disp["Winkler"] = disp["Winkler"].map(lambda x: f"{x:.2f}")
    print(disp.to_string())

    print("\n=== PER-SUBSET BREAKDOWN: per_engine_eqw_sym ===")
    pe_sub = sub_df.loc["per_engine_eqw_sym"].copy()
    for c in ("PICP", "UpperMiss", "Late_Warn", "Crit30"):
        pe_sub[c] = (pe_sub[c] * 100.0).map(lambda x: f"{x:.2f}%")
    pe_sub["MPIW"] = pe_sub["MPIW"].map(lambda x: f"{x:.3f}")
    pe_sub["Late_CVaR"] = pe_sub["Late_CVaR"].map(lambda x: f"{x:.3f}")
    pe_sub["CondSev"] = pe_sub["CondSev"].map(lambda x: f"{x:.2f}")
    pe_sub["Winkler"] = pe_sub["Winkler"].map(lambda x: f"{x:.2f}")
    print(pe_sub.to_string())

    late_arr = {m: {} for m in methods}
    dep_arr = {m: {} for m in methods}
    up_arr = {m: {} for m in methods}
    cov_arr = {m: {} for m in methods}
    sq_a0, sq_a3, sq_nf = {}, {}, {}

    for sub in SUBSETS:
        dsub = df[df["Subset"] == sub]
        n_eng = dsub["Engine_Idx"].nunique()
        sq_a0[sub] = np.zeros((5, n_eng))
        sq_a3[sub] = np.zeros((5, n_eng))
        sq_nf[sub] = np.zeros((5, n_eng))
        for m in methods:
            late_arr[m][sub] = np.zeros((5, n_eng))
            dep_arr[m][sub] = np.zeros((5, n_eng))
            up_arr[m][sub] = np.zeros((5, n_eng))
            cov_arr[m][sub] = np.zeros((5, n_eng))
        for si, seed in enumerate(SEEDS):
            ds = dsub[dsub["Seed"] == seed].sort_values("Engine_Idx")
            y = ds["y_true_cap"].to_numpy()
            sq_a0[sub][si] = (ds["a0_med"].to_numpy() - y) ** 2
            sq_a3[sub][si] = (ds["a3_med"].to_numpy() - y) ** 2
            sq_nf[sub][si] = (ds["nf_med"].to_numpy() - y) ** 2
            for m, (c_lo, c_hi) in methods.items():
                lo = ds[c_lo].to_numpy()
                hi = ds[c_hi].to_numpy()
                late_arr[m][sub][si] = (y < lo).astype(np.float64)
                dep_arr[m][sub][si] = np.maximum(0.0, lo - y)
                up_arr[m][sub][si] = (y > hi).astype(np.float64)
                cov_arr[m][sub][si] = ((y >= lo) & (y <= hi)).astype(np.float64)

    print("\n=== REPRODUCED PRIMARY ENGINE-CLUSTERED PAIRED BOOTSTRAP 95% CIs (707 ENGINES, B=10,000, SEED=20261206) ===")
    for comp in ("per_engine_eqw_sym", "equal_width_cal_inductive", "equal_width_test_posthoc", "raw_qr", "robinson_asym_cqr", "cal_fixed_asym_offset"):
        dl = {s: (late_arr["shift_plus_crc"][s] - late_arr[comp][s]).mean(axis=0) for s in SUBSETS}
        pt_l, lo_l, hi_l = boot_mean(dl)
        pt_c, lo_c, hi_c = boot_cvar5(dep_arr["shift_plus_crc"], dep_arr[comp])
        print(f"Shift+CRC vs {comp:26s} | Late_Warn: {pt_l:+.4f} [{lo_l:+.4f}, {hi_l:+.4f}] | Late_CVaR: {pt_c:+.4f} [{lo_c:+.4f}, {hi_c:+.4f}]")

    # Additional trade-off contrasts for the core per-engine equal-width symmetric control
    d_dep = {s: (dep_arr["shift_plus_crc"][s] - dep_arr["per_engine_eqw_sym"][s]).mean(axis=0) for s in SUBSETS}
    d_up = {s: (up_arr["shift_plus_crc"][s] - up_arr["per_engine_eqw_sym"][s]).mean(axis=0) for s in SUBSETS}
    d_cov = {s: (cov_arr["shift_plus_crc"][s] - cov_arr["per_engine_eqw_sym"][s]).mean(axis=0) for s in SUBSETS}
    pt_d, lo_d, hi_d = boot_mean(d_dep)
    pt_u, lo_u, hi_u = boot_mean(d_up)
    pt_p, lo_p, hi_p = boot_mean(d_cov)
    rel_drop = (mac_df.loc["shift_plus_crc", "Late_CVaR"] - mac_df.loc["per_engine_eqw_sym", "Late_CVaR"]) / mac_df.loc["per_engine_eqw_sym", "Late_CVaR"] * 100.0
    print(f"\nPer-engine eqw sym details (Shift+CRC - per_engine_eqw_sym):")
    print(f"  Late_CVaR rel change: {rel_drop:+.2f}% ({mac_df.loc['per_engine_eqw_sym', 'Late_CVaR']:.3f} -> {mac_df.loc['shift_plus_crc', 'Late_CVaR']:.3f})")
    print(f"  Late_Depth: {pt_d:+.4f} [{lo_d:+.4f}, {hi_d:+.4f}] | UpperMiss: {pt_u:+.4f} [{lo_u:+.4f}, {hi_u:+.4f}] | PICP: {pt_p:+.4f} [{lo_p:+.4f}, {hi_p:+.4f}]")

    pt_r0, lo_r0, hi_r0 = boot_rmse(sq_nf, sq_a0)
    pt_r3, lo_r3, hi_r3 = boot_rmse(sq_nf, sq_a3)
    print(f"A5_NoFiLM vs A0 (RMSE)                  | {pt_r0:+.4f} [{lo_r0:+.4f}, {hi_r0:+.4f}]")
    print(f"A5_NoFiLM vs A3_TwoSidedPhys (RMSE)     | {pt_r3:+.4f} [{lo_r3:+.4f}, {hi_r3:+.4f}]")
    print("\n[SUCCESS] Standalone CSV-only replication completed.")


if __name__ == "__main__":
    main()
