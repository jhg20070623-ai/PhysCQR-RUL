"""
Standalone CSV-Only Replication Script for PhysCQR-RUL Gate-7 / Gate-8 (V3.2).

Zero local paths, zero GPU, zero model checkpoints required.
Verifies the SHA-256 checksum of results/gate8_v32_audit/gate8_per_engine_predictions_707x5.csv
and reproduces all stratified engine-clustered paired bootstrap 95% CIs (707 engines,
B=10,000, seed=20261206) and four-subset equal-weight macro UQ summaries from scratch.

Usage:
    python scripts/reproduce_gate7_gate8_from_csv.py
"""

import hashlib
import math
import os
import sys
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


def main() -> None:
    verify_sha256()
    df = pd.read_csv(CSV_PATH)
    assert len(df) == 707 * 5, f"Expected 3535 rows, got {len(df)}"

    methods = {
        "raw_qr": ("nf_raw_lo", "nf_raw_hi"),
        "robinson_asym_cqr": ("nf_rob_lo", "nf_rob_hi"),
        "cal_fixed_asym_offset": ("nf_fix_lo", "nf_fix_hi"),
        "shift_plus_crc": ("nf_sc_lo", "nf_sc_hi"),
        "equal_width_cal_inductive": ("nf_eqind_lo", "nf_eqind_hi"),
        "equal_width_test_posthoc": ("nf_eqpost_lo", "nf_eqpost_hi"),
    }

    late_arr = {m: {} for m in methods}
    dep_arr = {m: {} for m in methods}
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
        for si, seed in enumerate(SEEDS):
            ds = dsub[dsub["Seed"] == seed].sort_values("Engine_Idx")
            y = ds["y_true_cap"].to_numpy()
            sq_a0[sub][si] = (ds["a0_med"].to_numpy() - y) ** 2
            sq_a3[sub][si] = (ds["a3_med"].to_numpy() - y) ** 2
            sq_nf[sub][si] = (ds["nf_med"].to_numpy() - y) ** 2
            for m, (c_lo, _) in methods.items():
                lo = ds[c_lo].to_numpy()
                late_arr[m][sub][si] = (y < lo).astype(np.float64)
                dep_arr[m][sub][si] = np.maximum(0.0, lo - y)

    print("\n=== REPRODUCED ENGINE-CLUSTERED PAIRED BOOTSTRAP 95% CIs (707 ENGINES, B=10,000, SEED=20261206) ===")
    for comp in ("equal_width_cal_inductive", "equal_width_test_posthoc", "raw_qr", "robinson_asym_cqr", "cal_fixed_asym_offset"):
        dl = {s: (late_arr["shift_plus_crc"][s] - late_arr[comp][s]).mean(axis=0) for s in SUBSETS}
        pt_l, lo_l, hi_l = boot_mean(dl)
        pt_c, lo_c, hi_c = boot_cvar5(dep_arr["shift_plus_crc"], dep_arr[comp])
        print(f"Shift+CRC vs {comp:26s} | Late_Warn: {pt_l:+.4f} [{lo_l:+.4f}, {hi_l:+.4f}] | Late_CVaR: {pt_c:+.4f} [{lo_c:+.4f}, {hi_c:+.4f}]")

    pt_r0, lo_r0, hi_r0 = boot_rmse(sq_nf, sq_a0)
    pt_r3, lo_r3, hi_r3 = boot_rmse(sq_nf, sq_a3)
    print(f"A5_NoFiLM vs A0 (RMSE)                  | {pt_r0:+.4f} [{lo_r0:+.4f}, {hi_r0:+.4f}]")
    print(f"A5_NoFiLM vs A3_TwoSidedPhys (RMSE)     | {pt_r3:+.4f} [{lo_r3:+.4f}, {hi_r3:+.4f}]")
    print("\n[SUCCESS] Standalone CSV-only replication completed.")


if __name__ == "__main__":
    main()
