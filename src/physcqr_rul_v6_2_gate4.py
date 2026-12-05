"""
PhysCQR-RUL v6.2 (Gate-4): Frozen P3 Physics-Guided GasPath-iTransformer
with Regime-FiLM, Stage-Controlled Negative Ablation, Pure-Inductive Equal-Width
Calibration Audit, and Multi-Condition FD001-FD004 10-Variant Ablation Suite.

Research prototype, not a validated safety-critical maintenance system.
Key frozen v6.2 decisions (post-Gate-2 independent audit):
1. Frozen P3 physics weights: lambda_mono = 0.40, lambda_rate = 0.20.
2. Primary model = A5_GasBias_FiLM_Phys (25 epochs, deterministic inference default;
   no asymmetric fine-tuning as default component).
3. A6_Full_AsymFT retained strictly as negative ablation control, with stage-matched
   checkpoint comparison against A5 over epochs 1-20, epochs 21-25, all 1-25, and ep 25.
4. Fixed hidden protocol flaw in equal_width_cal_matched: target MPIW is now computed
   purely from calibration-set predictions under the frozen interval parameters (zero
   test-set prediction access). Post-hoc test-matched equal-width is kept separately
   and explicitly flagged as PostHoc_Diagnostic_Only=True.
5. UQ decomposition, CRC risk sensitivity (0.02, 0.05, 0.10), and sequence-level
   Sensor Guard audit (Guard OFF/ON; OFF by default) are executed on the A5 main model.
6. Gate-4 retains the eight original variants and adds two targeted controls:
   A1_RandTopo changes only topology relative to A1_SoftGasBias; A5_NoFiLM removes
   only FiLM relative to A5. A7_RandomTopology remains the matched topology control
   for A5. Random graphs preserve exact node degrees and edge count via edge swaps.
7. Exact finite-sample order-statistic conformal quantile k = ceil((n+1)(1-alpha))
   with lawful conservative fallback (inf, feasible=False) when k > n.
8. Incremental saving after each variant (checkpoints, per-engine predictions, epoch
   logs, ablation tables, adjacency matrices, run_manifest with SHA-256 source hash)
   with --resume support.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

    class StandardScaler:  # Lightweight fallback for minimal test sandboxes
        def fit(self, X: np.ndarray):
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.std(X, axis=0)
            self.scale_ = np.where(self.scale_ < 1e-8, 1.0, self.scale_)
            return self

        def transform(self, X: np.ndarray) -> np.ndarray:
            return (X - self.mean_) / self.scale_

        def fit_transform(self, X: np.ndarray) -> np.ndarray:
            return self.fit(X).transform(X)

    class KMeans:  # Deterministic Lloyd's algorithm fallback
        def __init__(self, n_clusters: int = 6, random_state: int = 42, n_init: int = 10, max_iter: int = 100):
            self.n_clusters = n_clusters
            self.random_state = random_state
            self.n_init = n_init
            self.max_iter = max_iter
            self.cluster_centers_ = None

        def fit_predict(self, X: np.ndarray) -> np.ndarray:
            rng = np.random.default_rng(self.random_state)
            best_inertia = float("inf")
            best_centers = None
            best_labels = None
            n = len(X)
            for _ in range(max(1, self.n_init)):
                idx = rng.choice(n, size=min(self.n_clusters, n), replace=False)
                centers = X[idx].copy()
                for _ in range(self.max_iter):
                    d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                    labels = np.argmin(d2, axis=1)
                    new_centers = centers.copy()
                    for k in range(self.n_clusters):
                        m = labels == k
                        if m.any():
                            new_centers[k] = X[m].mean(axis=0)
                    if np.allclose(new_centers, centers, atol=1e-5):
                        centers = new_centers
                        break
                    centers = new_centers
                d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                labels = np.argmin(d2, axis=1)
                inertia = float(np.sum(d2[np.arange(n), labels]))
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_centers = centers
                    best_labels = labels
            self.cluster_centers_ = best_centers
            return best_labels.astype(int)

        def predict(self, X: np.ndarray) -> np.ndarray:
            d2 = np.sum((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
            return np.argmin(d2, axis=1).astype(int)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ==============================================================================
# 1. Constants, Frozen Config & Dual-Spool Gas-Path Topology (14 -> 17 tokens)
# ==============================================================================

INDEX_COLS = ["unit", "cycle"]
OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + OP_COLS + SENSOR_COLS

DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
ACTIVE_SENSORS = [s for s in SENSOR_COLS if s not in DROP_SENSORS]  # 14 sensors
TOKEN_NAMES = ACTIVE_SENSORS + OP_COLS  # 17 tokens: [0..13] sensors, [14..16] ops

SUBSET_CLUSTERS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
STAGE_EDGES = (35.0, 80.0)
CRC_TAU = 20.0
DELTA_T = 5
VAL_COMPOSITE_BETA = 15.0  # val_Composite = val_RMSE + 15.0 * val_Rise_MVR


def build_gas_path_adjacency_14x14() -> np.ndarray:
    """
    Sparse dual-spool aero-engine gas-path functional adjacency prior over the 14
    active C-MAPSS sensors (non-clique, so degree-preserving random rewiring produces
    a genuinely distinct graph with identical degree distribution and edge count).
    """
    idx = {s: i for i, s in enumerate(ACTIVE_SENSORS)}
    n = len(ACTIVE_SENSORS)
    adj = np.eye(n, dtype=np.float32)

    def add_clique(nodes: List[str]) -> None:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = idx[nodes[i]], idx[nodes[j]]
                adj[u, v] = 1.0
                adj[v, u] = 1.0

    def add_edges(pairs: List[Tuple[str, str]]) -> None:
        for a, b in pairs:
            u, v = idx[a], idx[b]
            adj[u, v] = 1.0
            adj[v, u] = 1.0

    # Station-local couplings
    add_clique(["s3", "s7", "s11", "s12"])   # HPC: T30, P30, Ps30, phi
    add_clique(["s8", "s9", "s13", "s14"])   # Spools: Nf, Nc, NRf, NRc
    add_clique(["s4", "s17", "s20", "s21"])  # Turbine/Bleed: T50, htBleed, W31, W32

    # Inter-station dual-spool gas-path couplings (upstream -> downstream & shaft)
    add_edges([
        # LPC (T24: s2) -> HPC & Bypass & Fan spool
        ("s2", "s3"), ("s2", "s7"), ("s2", "s11"), ("s2", "s12"),
        ("s2", "s15"), ("s2", "s8"), ("s2", "s13"),
        # HPC -> Core spool (Nc: s9, NRc: s14)
        ("s3", "s9"), ("s7", "s9"), ("s11", "s9"), ("s12", "s9"),
        ("s3", "s14"), ("s7", "s14"), ("s11", "s14"), ("s12", "s14"),
        # HPC -> Combustor/HPT/LPT thermal-pressure & bleed coupling
        ("s3", "s4"), ("s7", "s4"), ("s11", "s17"), ("s12", "s20"),
        ("s12", "s21"), ("s7", "s20"), ("s11", "s21"),
        # Core/Fan spool -> Turbine & Bypass
        ("s9", "s4"), ("s14", "s4"), ("s9", "s17"), ("s14", "s17"),
        ("s8", "s15"), ("s13", "s15"), ("s15", "s20"), ("s15", "s21"),
    ])
    return adj


def expand_adjacency_14_to_17(adj14: np.ndarray) -> np.ndarray:
    """
    Embed 14x14 sensor adjacency into 17x17 token space (14 sensors + 3 op variables).
    Operating-condition rows/columns [14:17] are left as 0.0 so their cross-attention
    with sensors remains unconstrained (zero bias).
    """
    adj17 = np.zeros((17, 17), dtype=np.float32)
    adj17[:14, :14] = adj14
    return adj17


def build_degree_preserving_random_adj_14x14(adj14: np.ndarray, seed: int = 42, n_swaps: int = 4000) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Generate a symmetric simple graph with the EXACT same node degree sequence and
    edge count as adj14 via Maslov-Sneppen double-edge swaps (self-loops fixed at 1).
    """
    rng = np.random.default_rng(seed + 7919)
    n = adj14.shape[0]
    mat = (adj14 > 0.5).astype(np.int32).copy()
    np.fill_diagonal(mat, 0)
    orig_deg = mat.sum(axis=1).copy()
    orig_edges = int(mat.sum() // 2)

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if mat[i, j] == 1]
    accepted = 0
    for _ in range(n_swaps):
        if len(edges) < 2:
            break
        e1_idx, e2_idx = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[e1_idx]
        c, d = edges[e2_idx]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        if mat[a, d] == 0 and mat[c, b] == 0:
            mat[a, b] = mat[b, a] = 0
            mat[c, d] = mat[d, c] = 0
            mat[a, d] = mat[d, a] = 1
            mat[c, b] = mat[b, c] = 1
            edges[e1_idx] = (min(a, d), max(a, d))
            edges[e2_idx] = (min(c, b), max(c, b))
            accepted += 1

    rand_deg = mat.sum(axis=1)
    assert np.array_equal(orig_deg, rand_deg), "Degree sequence mismatch after rewiring!"
    assert int(mat.sum() // 2) == orig_edges, "Edge count mismatch after rewiring!"

    orig_off = (adj14 > 0.5).astype(np.int32).copy()
    np.fill_diagonal(orig_off, 0)
    diff_entries = int(np.sum(orig_off != mat))

    np.fill_diagonal(mat, 1)
    diag = {
        "n_undirected_edges": orig_edges,
        "accepted_swaps": accepted,
        "offdiag_hamming_diff": diff_entries,
        "degree_exact_match": int(np.array_equal(orig_deg, rand_deg)),
    }
    return mat.astype(np.float32), diag


GAS_PATH_ADJ_14 = build_gas_path_adjacency_14x14()
GAS_PATH_ADJ_17 = expand_adjacency_14_to_17(GAS_PATH_ADJ_14)


@dataclass
class Config:
    data_dir: str = ""
    output_dir: str = "/kaggle/working/physcqr_v6_2_gate4_outputs"
    subsets: Tuple[str, ...] = ("FD001",)
    seeds: Tuple[int, ...] = (42, 102, 202, 302, 402)
    variants: Tuple[str, ...] = (
        "A0_iTransformer",
        "A1_SoftGasBias",
        "A2_RegimeFiLM",
        "A3_TwoSidedPhys",
        "A4_GasBias_FiLM",
        "A5_GasBias_FiLM_Phys",
        "A6_Full_AsymFT",
        "A7_RandomTopology",
        "A1_RandTopo",
        "A5_NoFiLM",
    )
    window_size: int = 30
    rul_cap: int = 125
    batch_size: int = 128
    epochs_stage1: int = 20
    epochs_stage2: int = 5
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dropout: float = 0.2
    val_ratio: float = 0.15
    cal_ratio: float = 0.20
    min_calibration_engines: int = 20
    alpha: float = 0.10
    alpha_lower_global: float = 0.03
    crc_risk: float = 0.10
    crc_risk_grid: Tuple[float, ...] = (0.02, 0.05, 0.10)
    crc_tau: float = 20.0
    # Frozen P3 physics weights from Gate-2
    lambda_mono: float = 0.40
    lambda_rate: float = 0.20
    lambda_asym: float = 0.05
    shift_gamma_lo: float = 0.50
    shift_gamma_hi: float = 0.15
    mc_passes: int = 25
    run_uq_and_guard: bool = True
    run_mc25_supplement: bool = True
    resume: bool = True
    force_cpu: bool = False


VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "A0_iTransformer":      {"gas_bias": False, "film": False, "phys": False, "asym_ft": False, "rand_topo": False},
    "A1_SoftGasBias":       {"gas_bias": True,  "film": False, "phys": False, "asym_ft": False, "rand_topo": False},
    "A2_RegimeFiLM":        {"gas_bias": False, "film": True,  "phys": False, "asym_ft": False, "rand_topo": False},
    "A3_TwoSidedPhys":      {"gas_bias": False, "film": False, "phys": True,  "asym_ft": False, "rand_topo": False},
    "A4_GasBias_FiLM":      {"gas_bias": True,  "film": True,  "phys": False, "asym_ft": False, "rand_topo": False},
    "A5_GasBias_FiLM_Phys": {"gas_bias": True,  "film": True,  "phys": True,  "asym_ft": False, "rand_topo": False},
    "A6_Full_AsymFT":       {"gas_bias": True,  "film": True,  "phys": True,  "asym_ft": True,  "rand_topo": False},
    "A7_RandomTopology":    {"gas_bias": True,  "film": True,  "phys": True,  "asym_ft": False, "rand_topo": True},
    # Targeted control 1: same as A1 except the gas-path topology is degree-preserving random.
    "A1_RandTopo":          {"gas_bias": True,  "film": False, "phys": False, "asym_ft": False, "rand_topo": True},
    # Targeted control 2: same as A5 except FiLM is removed.
    "A5_NoFiLM":            {"gas_bias": True,  "film": False, "phys": True,  "asym_ft": False, "rand_topo": False},
}

STAGE_AUDIT_VARIANTS = (
    "A5_GasBias_FiLM_Phys",
    "A6_Full_AsymFT",
    "A5_NoFiLM",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: str) -> str:
    if not path or not os.path.isfile(path):
        return "unknown"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_cmapss_dir(user_dir: str = "") -> str:
    if user_dir and os.path.isdir(user_dir):
        if os.path.exists(os.path.join(user_dir, "train_FD001.txt")) or os.path.exists(os.path.join(user_dir, "train_FD002.txt")):
            return user_dir
        nested = glob.glob(os.path.join(user_dir, "**", "train_FD002.txt"), recursive=True)
        if nested:
            return os.path.dirname(nested[0])
    for root in ("/kaggle/input", "./data", "."):
        if os.path.isdir(root):
            matches = glob.glob(os.path.join(root, "**", "train_FD002.txt"), recursive=True)
            if matches:
                return os.path.dirname(matches[0])
    raise FileNotFoundError(
        "C-MAPSS data files not found. Attach Kaggle dataset 'behrad3d/nasa-cmaps' or pass --data_dir."
    )


# ==============================================================================
# 2. Data Loading, Engine-Level Splits, Regime Normalization & Windowing
# ==============================================================================

def load_cmapss_subset(data_dir: str, subset: str, rul_cap: int = 125):
    train_df = pd.read_csv(os.path.join(data_dir, f"train_{subset}.txt"), sep=r"\s+", header=None, names=ALL_COLS)
    test_df = pd.read_csv(os.path.join(data_dir, f"test_{subset}.txt"), sep=r"\s+", header=None, names=ALL_COLS)
    rul_uncap = pd.read_csv(os.path.join(data_dir, f"RUL_{subset}.txt"), sep=r"\s+", header=None, names=["RUL"])["RUL"].values.astype(np.float32)
    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL_uncap"] = (max_cycles - train_df["cycle"]).astype(np.float32)
    train_df["RUL"] = train_df["RUL_uncap"].clip(upper=rul_cap).astype(np.float32)
    rul_cap_arr = np.clip(rul_uncap, 0.0, float(rul_cap)).astype(np.float32)
    return train_df, test_df, rul_cap_arr, rul_uncap


def split_engines(train_df: pd.DataFrame, seed: int, val_ratio: float, cal_ratio: float, min_cal: int = 20):
    units = np.array(sorted(train_df["unit"].unique()), dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units)
    n = len(perm)
    n_cal = max(min_cal, int(round(n * cal_ratio)))
    n_val = max(10, int(round(n * val_ratio)))
    if n_cal + n_val >= n - 10:
        n_cal = max(5, int(n * 0.2))
        n_val = max(5, int(n * 0.15))
    cal_units = np.sort(perm[:n_cal])
    val_units = np.sort(perm[n_cal : n_cal + n_val])
    tr_units = np.sort(perm[n_cal + n_val :])
    return tr_units, val_units, cal_units


class RegimeNormalizer:
    def __init__(self, n_clusters: int = 1, seed: int = 42):
        self.n_clusters = n_clusters
        self.seed = seed
        self.op_scaler = StandardScaler()
        self.km: Optional[KMeans] = None
        self.sensor_scalers: Dict[int, StandardScaler] = {}
        self.global_scaler = StandardScaler()

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        df = train_df.copy()
        ops = self.op_scaler.fit_transform(df[OP_COLS].values.astype(np.float32))
        df[OP_COLS] = ops
        if self.n_clusters > 1:
            self.km = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10)
            regs = self.km.fit_predict(ops)
        else:
            regs = np.zeros(len(df), dtype=int)
        df["regime"] = regs
        s_arr = df[ACTIVE_SENSORS].values.astype(np.float32)
        self.global_scaler.fit(s_arr)
        for c in range(self.n_clusters):
            m = regs == c
            if m.sum() > 0:
                sc = StandardScaler()
                s_arr[m] = sc.fit_transform(s_arr[m])
                self.sensor_scalers[c] = sc
        df[ACTIVE_SENSORS] = np.clip(s_arr, -6.0, 6.0)
        return df

    def transform(self, target_df: pd.DataFrame) -> pd.DataFrame:
        df = target_df.copy()
        ops = self.op_scaler.transform(df[OP_COLS].values.astype(np.float32))
        df[OP_COLS] = ops
        regs = self.km.predict(ops) if self.km is not None else np.zeros(len(df), dtype=int)
        df["regime"] = regs
        s_arr = df[ACTIVE_SENSORS].values.astype(np.float32)
        for c in np.unique(regs):
            m = regs == c
            sc = self.sensor_scalers.get(int(c), self.global_scaler)
            s_arr[m] = sc.transform(s_arr[m])
        df[ACTIVE_SENSORS] = np.clip(s_arr, -6.0, 6.0)
        return df


def _pad_sequence(arr: np.ndarray, window_size: int) -> np.ndarray:
    if len(arr) >= window_size:
        return arr
    pad = window_size - len(arr)
    if arr.ndim == 2:
        return np.vstack([np.repeat(arr[:1], pad, axis=0), arr])
    return np.concatenate([np.repeat(arr[:1], pad), arr])


def build_training_windows(df: pd.DataFrame, unit_ids: np.ndarray, window_size: int) -> Dict[str, np.ndarray]:
    xs, ops, ys, xs_n, ops_n, has_n, dts = [], [], [], [], [], [], []
    for uid in unit_ids:
        sub = df[df["unit"] == uid].sort_values("cycle")
        s_arr = _pad_sequence(sub[ACTIVE_SENSORS].values.astype(np.float32), window_size)
        o_arr = _pad_sequence(sub[OP_COLS].values.astype(np.float32), window_size)
        r_arr = _pad_sequence(sub["RUL"].values.astype(np.float32), window_size)
        num_win = len(s_arr) - window_size + 1
        for i in range(num_win):
            xs.append(s_arr[i : i + window_size])
            ops.append(o_arr[i : i + window_size])
            ys.append(r_arr[i + window_size - 1])
            j = min(i + DELTA_T, num_win - 1)
            xs_n.append(s_arr[j : j + window_size])
            ops_n.append(o_arr[j : j + window_size])
            has_n.append(1.0 if j > i else 0.0)
            dts.append(float(j - i))
    return {
        "x": np.asarray(xs, dtype=np.float32),
        "op": np.asarray(ops, dtype=np.float32),
        "y": np.asarray(ys, dtype=np.float32),
        "x_next": np.asarray(xs_n, dtype=np.float32),
        "op_next": np.asarray(ops_n, dtype=np.float32),
        "has_next": np.asarray(has_n, dtype=np.float32),
        "dt": np.asarray(dts, dtype=np.float32),
    }


def build_engine_endpoint_windows(
    df: pd.DataFrame,
    unit_ids: np.ndarray,
    window_size: int,
    protocol: str = "inductive",
    target_cycles: Optional[np.ndarray] = None,
    seed: int = 42,
    rul_cap: int = 125,
) -> Dict[str, np.ndarray]:
    """
    Build exactly one pseudo-censored endpoint per engine.
    - protocol='inductive': uniformly sample cutoff cycle in [window_size, max_cycle - 1]
      using ONLY training/validation/calibration engine history (zero target test info).
    - protocol='transductive': sample cutoff cycle from observed unlabeled test sequence
      lengths (covariates only, no test labels).
    """
    rng = np.random.default_rng(seed)
    xs, ops, ys, ys_uncap, regs, xs_prev, ops_prev = [], [], [], [], [], [], []
    used_units, cutoff_cycles, max_cycles = [], [], []

    if protocol == "transductive":
        assert target_cycles is not None and len(target_cycles) > 0
        sampled_targets = rng.choice(np.asarray(target_cycles, dtype=int), size=len(unit_ids), replace=True)
    else:
        sampled_targets = [None] * len(unit_ids)

    for uid, target in zip(unit_ids, sampled_targets):
        sub = df[df["unit"] == uid].sort_values("cycle").reset_index(drop=True)
        s_raw = _pad_sequence(sub[ACTIVE_SENSORS].to_numpy(dtype=np.float32), window_size)
        o_raw = _pad_sequence(sub[OP_COLS].to_numpy(dtype=np.float32), window_size)
        r_raw = _pad_sequence(sub["regime"].to_numpy(dtype=np.int64), window_size)
        c_raw = _pad_sequence(sub["cycle"].to_numpy(dtype=np.int64), window_size)
        n = len(s_raw)
        max_cycle = int(sub["cycle"].max())

        if protocol == "transductive":
            cutoff_cycle = min(max(int(target), window_size), max(window_size, max_cycle - 1))
            end_idx = int(np.searchsorted(c_raw, cutoff_cycle, side="right"))
            end_idx = min(max(end_idx, window_size), n)
        else:
            hi_idx = max(window_size, n - 1)
            end_idx = int(rng.integers(window_size, hi_idx + 1)) if hi_idx > window_size else window_size

        cur_start = end_idx - window_size
        prev_end = max(window_size, end_idx - DELTA_T)
        prev_start = prev_end - window_size

        xs.append(s_raw[cur_start:end_idx])
        ops.append(o_raw[cur_start:end_idx])
        xs_prev.append(s_raw[prev_start:prev_end])
        ops_prev.append(o_raw[prev_start:prev_end])
        endpoint_cycle = int(c_raw[end_idx - 1])
        true_uncap = float(max(0, max_cycle - endpoint_cycle))
        ys_uncap.append(true_uncap)
        ys.append(float(min(true_uncap, float(rul_cap))))
        regs.append(int(r_raw[end_idx - 1]))
        used_units.append(int(uid))
        cutoff_cycles.append(endpoint_cycle)
        max_cycles.append(max_cycle)

    return {
        "x": np.asarray(xs, dtype=np.float32),
        "op": np.asarray(ops, dtype=np.float32),
        "x_prev": np.asarray(xs_prev, dtype=np.float32),
        "op_prev": np.asarray(ops_prev, dtype=np.float32),
        "y": np.asarray(ys, dtype=np.float32),
        "y_uncap": np.asarray(ys_uncap, dtype=np.float32),
        "regime": np.asarray(regs, dtype=np.int64),
        "unit": np.asarray(used_units, dtype=np.int64),
        "cutoff_cycle": np.asarray(cutoff_cycles, dtype=np.int64),
        "engine_max_cycle": np.asarray(max_cycles, dtype=np.int64),
    }


def build_test_last_windows(
    test_df: pd.DataFrame,
    rul_cap: np.ndarray,
    rul_uncap: np.ndarray,
    window_size: int,
) -> Dict[str, np.ndarray]:
    xs, ops, regs, xs_prev, ops_prev, units = [], [], [], [], [], []
    for uid in sorted(test_df["unit"].unique()):
        sub = test_df[test_df["unit"] == uid].sort_values("cycle")
        s_arr = _pad_sequence(sub[ACTIVE_SENSORS].values.astype(np.float32), window_size)
        o_arr = _pad_sequence(sub[OP_COLS].values.astype(np.float32), window_size)
        reg_arr = _pad_sequence(sub["regime"].values.astype(np.int64), window_size)
        prev_end = max(window_size, len(s_arr) - DELTA_T)
        xs.append(s_arr[-window_size:])
        ops.append(o_arr[-window_size:])
        xs_prev.append(s_arr[prev_end - window_size : prev_end])
        ops_prev.append(o_arr[prev_end - window_size : prev_end])
        regs.append(int(reg_arr[-1]))
        units.append(int(uid))
    return {
        "x": np.asarray(xs, dtype=np.float32),
        "op": np.asarray(ops, dtype=np.float32),
        "x_prev": np.asarray(xs_prev, dtype=np.float32),
        "op_prev": np.asarray(ops_prev, dtype=np.float32),
        "y": rul_cap.astype(np.float32),
        "y_uncap": rul_uncap.astype(np.float32),
        "regime": np.asarray(regs, dtype=np.int64),
        "unit": np.asarray(units, dtype=np.int64),
    }


def inject_sequence_level_faults(
    test_df: pd.DataFrame,
    fault_type: str,
    seed: int = 42,
    use_guard: bool = False,
) -> pd.DataFrame:
    """
    Inject continuous raw-sequence silent sensor faults BEFORE window slicing,
    with optional causal trailing-30-cycle median/MAD Sensor Guard.
    """
    df = test_df.copy()
    if fault_type == "clean":
        return df

    rng = np.random.default_rng(seed + 1337)
    n_sensors = len(ACTIVE_SENSORS)
    for uid in sorted(df["unit"].unique()):
        mask = df["unit"] == uid
        arr = df.loc[mask, ACTIVE_SENSORS].to_numpy(dtype=np.float32).copy()
        T = arr.shape[0]
        if T < 5:
            continue

        if fault_type == "spike_15":
            # 15% of trailing steps receive +/- 5.5 sigma spikes on 2 random channels
            k_steps = max(1, int(round(0.15 * T)))
            step_idx = rng.choice(T, size=k_steps, replace=False)
            ch_idx = rng.choice(n_sensors, size=2, replace=False)
            signs = rng.choice([-1.0, 1.0], size=(k_steps, 2)).astype(np.float32)
            arr[np.ix_(step_idx, ch_idx)] += signs * 5.5
        elif fault_type == "drift_20":
            # Progressive linear drift over final 20% of cycles on 2 random channels
            k_steps = max(2, int(round(0.20 * T)))
            ch_idx = rng.choice(n_sensors, size=2, replace=False)
            ramp = np.linspace(0.0, 3.5, k_steps, dtype=np.float32)[:, None]
            signs = rng.choice([-1.0, 1.0], size=(1, 2)).astype(np.float32)
            arr[-k_steps:, ch_idx] += ramp * signs
        elif fault_type == "dropout_20":
            # Flatline/zero dropout over final 20% of cycles on 2 random channels
            k_steps = max(2, int(round(0.20 * T)))
            ch_idx = rng.choice(n_sensors, size=2, replace=False)
            arr[-k_steps:, ch_idx] = 0.0
        else:
            raise ValueError(f"Unknown fault_type: {fault_type}")

        if use_guard:
            # Causal trailing-30-cycle robust Hampel/median filter
            guarded = arr.copy()
            for t in range(T):
                lo_t = max(0, t - 29)
                win = arr[lo_t : t + 1]
                med = np.median(win, axis=0)
                mad = np.median(np.abs(win - med), axis=0)
                scale = np.maximum(1.4826 * mad, 0.35)
                outlier = np.abs(arr[t] - med) > (3.0 * scale)
                guarded[t] = np.where(outlier, med, arr[t])
            arr = guarded

        df.loc[mask, ACTIVE_SENSORS] = np.clip(arr, -6.0, 6.0)
    return df


class CMAPSSDataset(Dataset):
    def __init__(self, d: Dict[str, np.ndarray]):
        self.x = torch.from_numpy(d["x"])
        self.op = torch.from_numpy(d["op"])
        self.y = torch.from_numpy(d["y"])
        self.x_next = torch.from_numpy(d["x_next"])
        self.op_next = torch.from_numpy(d["op_next"])
        self.has_next = torch.from_numpy(d["has_next"])
        self.dt = torch.from_numpy(d["dt"])

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            self.x[i], self.op[i], self.y[i],
            self.x_next[i], self.op_next[i], self.has_next[i], self.dt[i],
        )


# ==============================================================================
# 3. GasPath-iTransformer (17 tokens) + Zero-Init Soft Bias + VariateRegimeFiLM
# ==============================================================================

class VariateRegimeFiLM(nn.Module):
    """
    Modulates the 14 sensor variate tokens conditioned on the 3 operating-condition
    variate tokens. Output projection is zero-initialized so initial behavior is
    exact identity (gamma=1, beta=0), ensuring fair shared initialization across all original and Gate-4 control variants.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sensor_tokens: torch.Tensor, op_tokens: torch.Tensor) -> torch.Tensor:
        # sensor_tokens: (B, 14, D), op_tokens: (B, 3, D)
        op_ctx = op_tokens.mean(dim=1, keepdim=True)  # (B, 1, D)
        gb = self.net(op_ctx)
        d_gamma, d_beta = gb.chunk(2, dim=-1)
        return sensor_tokens * (1.0 + d_gamma) + d_beta


class SoftGasPathEncoderLayer(nn.Module):
    """
    Standard TransformerEncoderLayer with an optional learnable per-head Soft Gas-Path
    Attention Bias added to the 14x14 sensor subblock of the 17x17 attention logits.
    Bias scale is zero-initialized so epoch-0 forward pass matches plain iTransformer.
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        use_gas_bias: bool,
        adj17: np.ndarray,
    ):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.use_gas_bias = use_gas_bias

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop1 = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.register_buffer("adj17", torch.from_numpy(adj17.astype(np.float32)))
        if use_gas_bias:
            self.bias_scale = nn.Parameter(torch.zeros(nhead))
        else:
            self.register_parameter("bias_scale", None)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # x: (B, 17, D)
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, Hd)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.use_gas_bias and self.bias_scale is not None:
            logits = logits + self.bias_scale.view(1, self.nhead, 1, 1) * self.adj17.view(1, 1, T, T)
        attn = F.softmax(logits, dim=-1)
        attn_dropped = self.attn_drop(attn)
        out = torch.matmul(attn_dropped, v).transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)
        x = self.norm1(x + self.resid_drop1(out))
        x = self.norm2(x + self.resid_drop2(self.ffn(x)))
        if return_attn:
            return x, attn
        return x


class GasPathiTransformer(nn.Module):
    """
    17-token inverted Transformer (14 sensor tokens + 3 operating-condition tokens).
    No cross-sensor LayerNorm(14); preserves standard hidden LayerNorm(d_model).
    """
    def __init__(
        self,
        window_size: int = 30,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_gas_bias: bool = True,
        use_film: bool = True,
        adj17: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.use_gas_bias = use_gas_bias
        self.use_film = use_film
        if adj17 is None:
            adj17 = GAS_PATH_ADJ_17
        self.var_embed = nn.Sequential(
            nn.Linear(window_size, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.film = VariateRegimeFiLM(d_model) if use_film else None
        self.layers = nn.ModuleList([
            SoftGasPathEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                use_gas_bias=use_gas_bias,
                adj17=adj17,
            )
            for _ in range(num_layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        # x: (B, W, 14), op: (B, W, 3) -> tokens: (B, 17, W)
        z = torch.cat([x, op], dim=-1).transpose(1, 2)
        h = self.var_embed(z)  # (B, 17, D)
        if self.film is not None:
            s_tok = self.film(h[:, :14, :], h[:, 14:, :])
            h = torch.cat([s_tok, h[:, 14:, :]], dim=1)
        for layer in self.layers:
            h = layer(h)
        pooled = h.mean(dim=1)
        raw = self.head(pooled)
        q_med = raw[:, 0]
        q_lo = q_med - F.softplus(raw[:, 1]) - 1e-3
        q_hi = q_med + F.softplus(raw[:, 2]) + 1e-3
        return torch.stack([q_lo, q_med, q_hi], dim=-1)

    @torch.no_grad()
    def extract_gas_bias_diagnostics(self, x_np: np.ndarray, op_np: np.ndarray, device: torch.device, max_samples: int = 256) -> List[Dict[str, object]]:
        self.eval()
        xb = torch.from_numpy(x_np[:max_samples]).to(device)
        ob = torch.from_numpy(op_np[:max_samples]).to(device)
        z = torch.cat([xb, ob], dim=-1).transpose(1, 2)
        h = self.var_embed(z)
        if self.film is not None:
            h = torch.cat([self.film(h[:, :14, :], h[:, 14:, :]), h[:, 14:, :]], dim=1)
        rows = []
        for li, layer in enumerate(self.layers):
            h, attn = layer(h, return_attn=True)  # attn: (B, H, 17, 17)
            adj = layer.adj17[:14, :14].cpu().numpy()
            attn_s = attn[:, :, :14, :14].mean(dim=0).cpu().numpy()  # (H, 14, 14)
            edge_mask = (adj > 0.5) & (~np.eye(14, dtype=bool))
            non_edge_mask = (adj <= 0.5) & (~np.eye(14, dtype=bool))
            scales = layer.bias_scale.detach().cpu().numpy().tolist() if layer.bias_scale is not None else [0.0] * layer.nhead
            for hi in range(layer.nhead):
                rows.append({
                    "layer": li,
                    "head": hi,
                    "bias_scale": float(scales[hi]),
                    "mean_attn_on_edges": float(attn_s[hi][edge_mask].mean()) if edge_mask.any() else float("nan"),
                    "mean_attn_on_non_edges": float(attn_s[hi][non_edge_mask].mean()) if non_edge_mask.any() else float("nan"),
                    "attn_edge_to_nonedge_ratio": float(
                        attn_s[hi][edge_mask].mean() / max(1e-8, attn_s[hi][non_edge_mask].mean())
                    ) if (edge_mask.any() and non_edge_mask.any()) else float("nan"),
                })
        return rows


def build_shared_init_template(cfg: Config, seed: int) -> Dict[str, torch.Tensor]:
    """Build a canonical shared parameter state dict for exact init alignment across all variants."""
    seed_everything(seed)
    base = GasPathiTransformer(
        window_size=cfg.window_size,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        use_gas_bias=False,
        use_film=False,
        adj17=GAS_PATH_ADJ_17,
    )
    return {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}


def build_variant_model(
    variant_name: str,
    cfg: Config,
    shared_state: Dict[str, torch.Tensor],
    rand_adj17: np.ndarray,
    seed: int,
) -> Tuple[GasPathiTransformer, float]:
    spec = VARIANT_SPECS[variant_name]
    seed_everything(seed + 101)  # Only affects optional FiLM non-zero layers (output is zero-init)
    adj17 = rand_adj17 if spec["rand_topo"] else GAS_PATH_ADJ_17
    model = GasPathiTransformer(
        window_size=cfg.window_size,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        use_gas_bias=bool(spec["gas_bias"]),
        use_film=bool(spec["film"]),
        adj17=adj17,
    )
    # Copy exact shared backbone parameters (excluding adj17 buffers and extra bias/film params)
    cur = model.state_dict()
    max_diff = 0.0
    for k, v in shared_state.items():
        if k in cur and "adj17" not in k:
            cur[k].copy_(v)
    model.load_state_dict(cur)
    # Verify bit-for-bit equality on all shared trainable params
    for k, v in shared_state.items():
        if k in cur and "adj17" not in k:
            d = float((model.state_dict()[k].cpu() - v).abs().max().item())
            if d > max_diff:
                max_diff = d
    return model, max_diff


# ==============================================================================
# 4. Losses, Shared-RNG Dropout Physics Pair & Exact Conformal / CRC Calibration
# ==============================================================================

def pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles: Tuple[float, float, float]) -> torch.Tensor:
    return sum(
        torch.maximum(q * (target - preds[:, i]), (q - 1.0) * (target - preds[:, i])).mean()
        for i, q in enumerate(quantiles)
    ) / 3.0


def smooth_nasa_surrogate(pred_med: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    d = pred_med - target
    base = F.smooth_l1_loss(pred_med, target, beta=5.0, reduction="none")
    return (torch.where(d > 0, 2.5, 1.0) * base).mean()


def compute_total_loss(
    preds: torch.Tensor,
    target: torch.Tensor,
    quantiles: Tuple[float, float, float],
    preds_next: Optional[torch.Tensor] = None,
    has_next: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
    use_phys_loss: bool = True,
    lambda_mono: float = 0.40,
    lambda_rate: float = 0.20,
    use_asym: bool = False,
    lambda_asym: float = 0.05,
) -> torch.Tensor:
    loss = pinball_loss(preds, target, quantiles) + 0.15 * F.smooth_l1_loss(preds[:, 1], target)
    if use_phys_loss and preds_next is not None and has_next is not None and dt is not None:
        rise_viol = F.relu(preds_next[:, 1] - preds[:, 1]) * has_next
        drop_viol = F.relu((preds[:, 1] - preds_next[:, 1]) - dt) * has_next
        loss = loss + lambda_mono * rise_viol.mean() + lambda_rate * drop_viol.mean()
    if use_asym:
        loss = loss + lambda_asym * smooth_nasa_surrogate(preds[:, 1], target)
    return loss


class LabelFreeShiftProbe:
    def __init__(self):
        self.mu: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None
        self.maha_q90: float = 1.0
        self.phys_q90: float = 1.0

    @staticmethod
    def _summarize(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1)

    @staticmethod
    def _phys_drift(pred_prev_med: np.ndarray, pred_curr_med: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, pred_curr_med - pred_prev_med) + np.maximum(0.0, (pred_prev_med - pred_curr_med) - float(DELTA_T))

    def fit(self, tr_x: np.ndarray, tr_prev_med: np.ndarray, tr_curr_med: np.ndarray) -> None:
        feat = self._summarize(tr_x)
        self.mu = feat.mean(axis=0)
        cov = np.cov(feat, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        self.inv_cov = np.linalg.pinv(cov + 0.10 * np.eye(feat.shape[1]))
        self.maha_q90 = max(1e-3, float(np.quantile(self._maha(feat), 0.90)))
        self.phys_q90 = max(1.0, float(np.quantile(self._phys_drift(tr_prev_med, tr_curr_med), 0.90)))

    def _maha(self, feat: np.ndarray) -> np.ndarray:
        diff = feat - self.mu
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, self.inv_cov, diff)))

    def score(self, te_x: np.ndarray, te_prev_med: np.ndarray, te_curr_med: np.ndarray) -> np.ndarray:
        em = np.maximum(0.0, self._maha(self._summarize(te_x)) / self.maha_q90 - 1.0)
        ep = np.maximum(0.0, self._phys_drift(te_prev_med, te_curr_med) / self.phys_q90 - 1.0)
        return np.clip(0.6 * em + 0.4 * ep, 0.0, 3.0)


def conformal_quantile_exact(scores: np.ndarray, alpha_side: float) -> Tuple[float, bool]:
    """
    Exact finite-sample order statistic k = ceil((n + 1) * (1 - alpha_side)).
    When k > n, returns (inf, False) as a lawful conservative fallback rather than
    returning the sample maximum and falsely claiming finite-sample feasibility.
    """
    n = int(len(scores))
    if n == 0:
        return float("inf"), False
    k = int(math.ceil((n + 1) * (1.0 - float(alpha_side))))
    if k <= 0:
        return float(np.min(scores)), True
    if k > n:
        return float("inf"), False
    s_sorted = np.sort(np.asarray(scores, dtype=float))
    return float(s_sorted[k - 1]), True


def solve_crc_lambda(
    cal_q_low: np.ndarray,
    cal_y: np.ndarray,
    cal_shift: np.ndarray,
    shift_scale: float,
    gamma_lo: float,
    alpha_risk: float,
    tau: float = CRC_TAU,
    max_lambda: float = 500.0,
) -> Tuple[float, float, bool]:
    """
    Conformal Risk Control (CRC) on bounded late-warning severity loss in [0, 1].
    Controls expected normalized late-warning severity under exchangeability, NOT
    90% two-sided coverage and NOT arbitrary distribution shift.
    """
    n = int(len(cal_y))
    if n == 0:
        return float("inf"), float("nan"), False

    shift_pad = float(gamma_lo) * np.asarray(cal_shift, dtype=float) * float(shift_scale)
    base_lower = np.asarray(cal_q_low, dtype=float) - shift_pad
    y = np.asarray(cal_y, dtype=float)

    def bound(lam: float) -> float:
        lower = np.clip(base_lower - lam, 0.0, None)
        losses = np.clip(np.maximum(0.0, lower - y) / float(tau), 0.0, 1.0)
        return (n / (n + 1.0)) * float(np.mean(losses)) + (1.0 / (n + 1.0))

    min_bound = 1.0 / (n + 1.0)
    if min_bound > alpha_risk:
        return float("inf"), min_bound, False

    b0 = bound(0.0)
    if b0 <= alpha_risk:
        return 0.0, b0, True

    lo, hi = 0.0, float(max_lambda)
    bhi = bound(hi)
    if bhi > alpha_risk:
        return float("inf"), min_bound, False

    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if bound(mid) <= alpha_risk:
            hi = mid
        else:
            lo = mid
    return hi, bound(hi), True


def solve_equal_width_half(medians: np.ndarray, target_mpiw: float, max_h: float = 400.0) -> float:
    """
    Binary search half-width h >= 0 such that post-clipping symmetric interval
    [max(0, med - h), med + h] has mean width == target_mpiw within <0.01%.
    """
    med = np.clip(np.asarray(medians, dtype=float), 0.0, None)
    if target_mpiw <= 0.0:
        return 0.0
    lo, hi = 0.0, max(float(max_h), float(target_mpiw) * 2.0)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        w = float(np.mean((med + mid) - np.clip(med - mid, 0.0, None)))
        if w < target_mpiw:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def assign_degradation_stage(pred_med: np.ndarray) -> np.ndarray:
    st = np.full(len(pred_med), 2, dtype=np.int64)
    st[pred_med <= STAGE_EDGES[1]] = 1
    st[pred_med <= STAGE_EDGES[0]] = 0
    return st


def apply_shift_crc_frozen(
    preds: np.ndarray,
    shift_scores: np.ndarray,
    lam: float,
    q_hi: float,
    shift_scale: float,
    gamma_lo: float,
    gamma_hi: float,
    use_shift: bool = True,
    use_crc: bool = True,
    use_upper_cqr: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.clip(preds[:, 1], 0.0, None)
    s = np.asarray(shift_scores, dtype=float) if use_shift else np.zeros(len(preds), dtype=float)
    pad_lo = float(gamma_lo) * s * float(shift_scale)
    pad_hi = float(gamma_hi) * s * float(shift_scale)
    lo = preds[:, 0] - pad_lo - (float(lam) if use_crc else 0.0)
    if use_upper_cqr and math.isfinite(q_hi):
        hi = preds[:, 2] + pad_hi + float(q_hi)
    elif use_upper_cqr and not math.isfinite(q_hi):
        hi = np.full_like(med, float("inf"))
    else:
        hi = preds[:, 2] + pad_hi
    lo = np.minimum(np.clip(lo, 0.0, None), med)
    hi = np.maximum(np.clip(hi, 0.0, None), med)
    return lo, med, hi


def calibrate_intervals_detailed(
    cal_preds: np.ndarray,
    cal_y: np.ndarray,
    test_preds: np.ndarray,
    method: str = "shift_plus_crc",
    alpha: float = 0.10,
    alpha_lower_global: float = 0.03,
    cal_regimes: Optional[np.ndarray] = None,
    test_regimes: Optional[np.ndarray] = None,
    cal_shift: Optional[np.ndarray] = None,
    test_shift: Optional[np.ndarray] = None,
    shift_scale: float = 5.0,
    gamma_lo: float = 0.50,
    gamma_hi: float = 0.15,
    crc_risk: float = 0.10,
    crc_tau: float = CRC_TAU,
    min_group: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    med = np.clip(test_preds[:, 1], 0.0, None)
    cs = np.zeros(len(cal_y), dtype=float) if cal_shift is None else np.asarray(cal_shift, dtype=float)
    ts = np.zeros(len(test_preds), dtype=float) if test_shift is None else np.asarray(test_shift, dtype=float)
    s_lo_all = cal_preds[:, 0] - cal_y
    s_hi_all = cal_y - cal_preds[:, 2]
    alpha_hi = max(1e-4, alpha - alpha_lower_global)

    info: Dict[str, object] = {
        "CRC_Lambda": 0.0,
        "CRC_Bound": float("nan"),
        "Upper_q_hi": 0.0,
        "Feasible": True,
        "Cal_Target_MPIW": float("nan"),
        "PostHoc_Diagnostic_Only": False,
    }

    if method == "raw_qr":
        lo = np.minimum(np.clip(test_preds[:, 0], 0.0, None), med)
        hi = np.maximum(np.clip(test_preds[:, 2], 0.0, None), med)
        return lo, med, hi, info

    if method == "sym_cqr":
        q, feas = conformal_quantile_exact(np.maximum(s_lo_all, s_hi_all), alpha)
        info["Feasible"] = feas
        info["Upper_q_hi"] = q
        lo = np.minimum(np.clip(test_preds[:, 0] - q, 0.0, None), med) if math.isfinite(q) else np.zeros_like(med)
        hi = np.maximum(np.clip(test_preds[:, 2] + q, 0.0, None), med) if math.isfinite(q) else np.full_like(med, float("inf"))
        return lo, med, hi, info

    if method == "global_ra_cqr":
        q_lo, f1 = conformal_quantile_exact(s_lo_all, alpha_lower_global)
        q_hi, f2 = conformal_quantile_exact(s_hi_all, alpha_hi)
        info["Feasible"] = bool(f1 and f2)
        info["Upper_q_hi"] = q_hi
        lo = np.minimum(np.clip(test_preds[:, 0] - q_lo, 0.0, None), med) if math.isfinite(q_lo) else np.zeros_like(med)
        hi = np.maximum(np.clip(test_preds[:, 2] + q_hi, 0.0, None), med) if math.isfinite(q_hi) else np.full_like(med, float("inf"))
        return lo, med, hi, info

    if method == "rs_mondrian_ra_cqr":
        cal_st = assign_degradation_stage(cal_preds[:, 1])
        te_st = assign_degradation_stage(test_preds[:, 1])
        cal_rg = np.zeros(len(cal_y), dtype=int) if cal_regimes is None else np.asarray(cal_regimes, dtype=int)
        te_rg = np.zeros(len(test_preds), dtype=int) if test_regimes is None else np.asarray(test_regimes, dtype=int)
        g_qlo, gf1 = conformal_quantile_exact(s_lo_all, alpha_lower_global)
        g_qhi, gf2 = conformal_quantile_exact(s_hi_all, alpha_hi)
        lower = np.zeros(len(test_preds), dtype=np.float32)
        upper = np.zeros(len(test_preds), dtype=np.float32)
        all_feas = bool(gf1 and gf2)
        fallback_groups = 0
        groups = sorted(set(zip(te_rg.tolist(), te_st.tolist())))
        for reg, stg in groups:
            cm = (cal_rg == reg) & (cal_st == stg)
            tm = (te_rg == reg) & (te_st == stg)
            if int(cm.sum()) >= min_group:
                qlo, f1 = conformal_quantile_exact(s_lo_all[cm], alpha_lower_global)
                qhi, f2 = conformal_quantile_exact(s_hi_all[cm], alpha_hi)
                if not (f1 and f2):
                    qlo, qhi = g_qlo, g_qhi
                    fallback_groups += 1
            else:
                qlo, qhi = g_qlo, g_qhi
                fallback_groups += 1
            lower[tm] = (test_preds[tm, 0] - qlo) if math.isfinite(qlo) else 0.0
            upper[tm] = (test_preds[tm, 2] + qhi) if math.isfinite(qhi) else float("inf")
        info["Feasible"] = all_feas
        info["Mondrian_Fallback_Groups"] = fallback_groups
        return np.minimum(np.clip(lower, 0.0, None), med), med, np.maximum(np.clip(upper, 0.0, None), med), info

    if method == "shift_only":
        lo, med, hi = apply_shift_crc_frozen(test_preds, ts, 0.0, 0.0, shift_scale, gamma_lo, gamma_hi, use_shift=True, use_crc=False, use_upper_cqr=False)
        return lo, med, hi, info

    if method == "upper_cqr_only":
        q_hi, feas = conformal_quantile_exact(s_hi_all, alpha_hi)
        info["Upper_q_hi"] = q_hi
        info["Feasible"] = feas
        lo, med, hi = apply_shift_crc_frozen(test_preds, ts, 0.0, q_hi, shift_scale, gamma_lo, gamma_hi, use_shift=False, use_crc=False, use_upper_cqr=True)
        return lo, med, hi, info

    if method == "lower_crc_only":
        lam, bnd, feas = solve_crc_lambda(cal_preds[:, 0], cal_y, np.zeros_like(cs), shift_scale, 0.0, crc_risk, crc_tau)
        info["CRC_Lambda"] = lam
        info["CRC_Bound"] = bnd
        info["Feasible"] = feas
        lo, med, hi = apply_shift_crc_frozen(test_preds, ts, lam, 0.0, shift_scale, 0.0, 0.0, use_shift=False, use_crc=True, use_upper_cqr=False)
        return lo, med, hi, info

    if method == "crc_only":
        lam, bnd, f1 = solve_crc_lambda(cal_preds[:, 0], cal_y, np.zeros_like(cs), shift_scale, 0.0, crc_risk, crc_tau)
        q_hi, f2 = conformal_quantile_exact(s_hi_all, alpha_hi)
        info["CRC_Lambda"] = lam
        info["CRC_Bound"] = bnd
        info["Upper_q_hi"] = q_hi
        info["Feasible"] = bool(f1 and f2)
        lo, med, hi = apply_shift_crc_frozen(test_preds, ts, lam, q_hi, shift_scale, 0.0, 0.0, use_shift=False, use_crc=True, use_upper_cqr=True)
        return lo, med, hi, info

    if method in ("shift_plus_crc", "equal_width_cal_matched_inductive", "equal_width_test_posthoc"):
        lam, bnd, f1 = solve_crc_lambda(cal_preds[:, 0], cal_y, cs, shift_scale, gamma_lo, crc_risk, crc_tau)
        q_hi, f2 = conformal_quantile_exact(s_hi_all, alpha_hi)
        info["CRC_Lambda"] = lam
        info["CRC_Bound"] = bnd
        info["Upper_q_hi"] = q_hi
        info["Feasible"] = bool(f1 and f2)

        if method == "shift_plus_crc":
            lo, med, hi = apply_shift_crc_frozen(test_preds, ts, lam, q_hi, shift_scale, gamma_lo, gamma_hi, use_shift=True, use_crc=True, use_upper_cqr=True)
            return lo, med, hi, info

        if method == "equal_width_cal_matched_inductive":
            # STRICTLY INDUCTIVE: Target MPIW computed ONLY on calibration predictions under frozen params
            cal_lo_ref, _, cal_hi_ref = apply_shift_crc_frozen(
                cal_preds, cs, lam, q_hi, shift_scale, gamma_lo, gamma_hi,
                use_shift=True, use_crc=True, use_upper_cqr=True,
            )
            finite_mask = np.isfinite(cal_hi_ref)
            if not finite_mask.all():
                info["Feasible"] = False
                return np.zeros_like(med), med, np.full_like(med, float("inf")), info
            target_mpiw_cal = float(np.mean(cal_hi_ref - cal_lo_ref))
            h_cal = solve_equal_width_half(cal_preds[:, 1], target_mpiw_cal)
            info["Cal_Target_MPIW"] = target_mpiw_cal
            info["Matched_HalfWidth"] = h_cal
            info["PostHoc_Diagnostic_Only"] = False
            lo = np.clip(med - h_cal, 0.0, None)
            hi = med + h_cal
            return lo, med, hi, info

        if method == "equal_width_test_posthoc":
            # Explicitly labeled post-hoc diagnostic matching test MPIW
            te_lo_ref, _, te_hi_ref = apply_shift_crc_frozen(
                test_preds, ts, lam, q_hi, shift_scale, gamma_lo, gamma_hi,
                use_shift=True, use_crc=True, use_upper_cqr=True,
            )
            if not np.isfinite(te_hi_ref).all():
                info["Feasible"] = False
                return np.zeros_like(med), med, np.full_like(med, float("inf")), info
            target_mpiw_test = float(np.mean(te_hi_ref - te_lo_ref))
            h_test = solve_equal_width_half(med, target_mpiw_test)
            info["Cal_Target_MPIW"] = target_mpiw_test
            info["Matched_HalfWidth"] = h_test
            info["PostHoc_Diagnostic_Only"] = True
            lo = np.clip(med - h_test, 0.0, None)
            hi = med + h_test
            return lo, med, hi, info

    raise ValueError(f"Unknown calibration method: {method}")


# ==============================================================================
# 5. Metrics, Whole-Trajectory Diagnostics (3 Coverages) & Cost Simulation
# ==============================================================================

def evaluate_point_metrics(y_true: np.ndarray, median: np.ndarray) -> Dict[str, float]:
    diff = median - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    score = float(np.sum(np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)))
    return {"RMSE": rmse, "MAE": mae, "NASA_Score": score}


def evaluate_all_metrics(
    y_true_cap: np.ndarray,
    lower: np.ndarray,
    median: np.ndarray,
    upper: np.ndarray,
    y_true_uncap: Optional[np.ndarray] = None,
    alpha: float = 0.10,
) -> Dict[str, float]:
    pt_cap = evaluate_point_metrics(y_true_cap, median)
    pt_uncap = evaluate_point_metrics(y_true_uncap, median) if y_true_uncap is not None else pt_cap

    covered = (y_true_cap >= lower) & (y_true_cap <= upper)
    widths = upper - lower
    finite = np.isfinite(widths)
    if finite.all():
        winkler = widths + (2.0 / alpha) * np.maximum(lower - y_true_cap, 0.0) + (2.0 / alpha) * np.maximum(y_true_cap - upper, 0.0)
        mpiw = float(np.mean(widths))
        wink = float(np.mean(winkler))
        rho, _ = stats.spearmanr(np.abs(median - y_true_cap), widths)
        rho_val = 0.0 if np.isnan(rho) else float(rho)
    else:
        mpiw = float("inf")
        wink = float("inf")
        rho_val = float("nan")

    late_depth = np.maximum(0.0, lower - y_true_cap)
    late_severity = np.clip(late_depth / float(CRC_TAU), 0.0, 1.0)
    k_tail = max(1, int(math.ceil(0.05 * len(late_depth))))
    late_cvar5 = float(np.mean(np.sort(late_depth)[-k_tail:]))
    crit = y_true_cap <= 30.0
    cost = simulate_pdm_cost(y_true_cap, lower, threshold=20.0)

    return {
        "RMSE_cap": pt_cap["RMSE"],
        "MAE_cap": pt_cap["MAE"],
        "Score_cap": pt_cap["NASA_Score"],
        "RMSE_uncap": pt_uncap["RMSE"],
        "Score_uncap": pt_uncap["NASA_Score"],
        "PICP_90": float(np.mean(covered)),
        "MPIW_90": mpiw,
        "Winkler_90": wink,
        "Late_Warn_Rate": float(np.mean(y_true_cap < lower)),
        "Late_CVaR_5pct": late_cvar5,
        "Late_Severity_Mean": float(np.mean(late_severity)),
        "Crit_PICP_90": float(np.mean(covered[crit])) if crit.any() else float("nan"),
        "Crit_Late_Warn": float(np.mean(y_true_cap[crit] < lower[crit])) if crit.any() else float("nan"),
        "Err_Width_Rho": rho_val,
        "Unplanned_Rate_Sim": cost["Unplanned_Rate"],
        "Sim_PdM_Cost_Hypothetical": cost["Avg_Cost_Per_Engine"],
    }


def simulate_pdm_cost(y_true: np.ndarray, trigger_sig: np.ndarray, threshold: float = 20.0) -> Dict[str, float]:
    """Hypothetical cost model simulation only; not real airline maintenance cost."""
    unplanned = (y_true <= threshold) & (trigger_sig > threshold)
    preventive = trigger_sig <= threshold
    wasted = np.where(preventive, np.maximum(y_true - threshold, 0.0), 0.0)
    total = float(unplanned.sum() * 100.0 + preventive.sum() * 10.0 + wasted.sum() * 0.20)
    return {"Unplanned_Rate": float(unplanned.mean()), "Avg_Cost_Per_Engine": total / max(1, len(y_true))}


@torch.no_grad()
def predict_arrays(model: nn.Module, x_np: np.ndarray, op_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
        ob = torch.from_numpy(op_np[i : i + batch_size]).to(device)
        outs.append(model(xb, ob).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def predict_mc_dropout_mean(
    model: nn.Module,
    x_np: np.ndarray,
    op_np: np.ndarray,
    device: torch.device,
    n_passes: int = 25,
    batch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """
    Keep only nn.Dropout layers in train mode; average all 3 quantile outputs across
    n_passes stochastic forward passes for fair MC-Mean + Independent CRC comparison.
    """
    original_modes = {m: m.training for m in model.modules()}
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(True)

    cpu_state = torch.get_rng_state()
    torch.manual_seed(seed + 555)
    acc = None
    try:
        for _ in range(n_passes):
            outs = []
            for i in range(0, len(x_np), batch_size):
                xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
                ob = torch.from_numpy(op_np[i : i + batch_size]).to(device)
                outs.append(model(xb, ob).cpu().numpy())
            p = np.concatenate(outs, axis=0)
            acc = p if acc is None else (acc + p)
    finally:
        torch.set_rng_state(cpu_state)
        for m, was_tr in original_modes.items():
            m.training = was_tr
    return acc / float(n_passes)


@torch.no_grad()
def evaluate_validation_trajectory_physics(
    model: nn.Module,
    val_df: pd.DataFrame,
    val_units: np.ndarray,
    window_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute validation trajectory Rise_MVR and Rate_Env_VR (zero test/cal access)."""
    model.eval()
    rises, drops, total_steps = 0, 0, 0
    for uid in val_units:
        sub = val_df[val_df["unit"] == uid].sort_values("cycle")
        if len(sub) < window_size + DELTA_T:
            continue
        s_arr = sub[ACTIVE_SENSORS].to_numpy(dtype=np.float32)
        o_arr = sub[OP_COLS].to_numpy(dtype=np.float32)
        n_win = len(sub) - window_size + 1
        xs = np.stack([s_arr[i : i + window_size] for i in range(n_win)])
        ops = np.stack([o_arr[i : i + window_size] for i in range(n_win)])
        med = predict_arrays(model, xs, ops, device)[:, 1]
        step_diff = med[DELTA_T:] - med[:-DELTA_T]
        rises += int(np.sum(step_diff > 1.0))
        drops += int(np.sum(-step_diff > DELTA_T + 1.0))
        total_steps += len(step_diff)
    denom = max(1, total_steps)
    return float(rises / denom), float((rises + drops) / denom)


@torch.no_grad()
def compute_trajectory_diagnostics(
    model: nn.Module,
    test_df: pd.DataFrame,
    rul_test_cap: np.ndarray,
    window_size: int,
    device: torch.device,
    cal_preds: np.ndarray,
    cal_y: np.ndarray,
    cal_shift: np.ndarray,
    probe: LabelFreeShiftProbe,
    cfg: Config,
    shift_scale: float,
    use_mc25: bool = False,
    mc_seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate every test engine trajectory and report all 3 trajectory coverage definitions:
    1) Traj_Win_PICP: pooled window-level coverage
    2) Traj_Eng_Mean_PICP: mean across engines of per-engine window coverage
    3) Traj_Simult_PICP: fraction of engines where ALL windows are simultaneously covered
    """
    model.eval()
    rises, drops, total_steps = 0, 0, 0
    win_cov_sum, win_total = 0, 0
    eng_covs, simult_covs, max_lates = [], [], []
    units = sorted(test_df["unit"].unique())

    for idx_u, uid in enumerate(units):
        sub = test_df[test_df["unit"] == uid].sort_values("cycle")
        if len(sub) < window_size + DELTA_T:
            continue
        s_arr = sub[ACTIVE_SENSORS].to_numpy(dtype=np.float32)
        o_arr = sub[OP_COLS].to_numpy(dtype=np.float32)
        n_win = len(sub) - window_size + 1
        xs = np.stack([s_arr[i : i + window_size] for i in range(n_win)])
        ops = np.stack([o_arr[i : i + window_size] for i in range(n_win)])
        if use_mc25:
            preds = predict_mc_dropout_mean(model, xs, ops, device, n_passes=cfg.mc_passes, seed=mc_seed + idx_u)
        else:
            preds = predict_arrays(model, xs, ops, device)
        med = preds[:, 1]
        step_diff = med[DELTA_T:] - med[:-DELTA_T]
        rises += int(np.sum(step_diff > 1.0))
        drops += int(np.sum(-step_diff > DELTA_T + 1.0))
        total_steps += len(step_diff)

        true_end = float(rul_test_cap[idx_u])
        true_traj = np.clip(true_end + np.arange(n_win - 1, -1, -1, dtype=np.float32), 0.0, float(cfg.rul_cap))
        prev_med = np.concatenate([np.repeat(med[:1], DELTA_T), med[:-DELTA_T]])
        ts = probe.score(xs, prev_med, med)
        lo, _, hi, _ = calibrate_intervals_detailed(
            cal_preds, cal_y, preds, method="shift_plus_crc",
            alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
            cal_shift=cal_shift, test_shift=ts, shift_scale=shift_scale,
            gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
            crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
        )
        cov = (true_traj >= lo) & (true_traj <= hi)
        win_cov_sum += int(cov.sum())
        win_total += int(len(cov))
        eng_covs.append(float(np.mean(cov)))
        simult_covs.append(1.0 if bool(np.all(cov)) else 0.0)
        max_lates.append(float(np.max(np.maximum(0.0, lo - true_traj))))

    denom = max(1, total_steps)
    return {
        "Rise_MVR": float(rises / denom),
        "Rate_Env_VR": float((rises + drops) / denom),
        "Traj_Win_PICP": float(win_cov_sum / max(1, win_total)),
        "Traj_Eng_Mean_PICP": float(np.mean(eng_covs)) if eng_covs else float("nan"),
        "Traj_Simult_PICP": float(np.mean(simult_covs)) if simult_covs else float("nan"),
        "Traj_Max_Late": float(np.mean(max_lates)) if max_lates else float("nan"),
        "Traj_Engines_Evaluated": int(len(eng_covs)),
    }


# ==============================================================================
# 6. Training Loop with Decoupled RNG & Stage-Matched Checkpointing
# ==============================================================================

def train_variant(
    variant_name: str,
    model: GasPathiTransformer,
    tr_win: Dict[str, np.ndarray],
    val_ep: Dict[str, np.ndarray],
    val_df: pd.DataFrame,
    val_units: np.ndarray,
    cfg: Config,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    """
    Train for epochs_stage1 + epochs_stage2 (20 + 5 = 25 epochs) with:
    - Decoupled DataLoader shuffle RNG (identical batch order across variants)
    - Shared-RNG dropout for (x, x_next) physics pair (eliminates dropout-induced pseudo-violations)
    - Strict validation-only checkpointing tracking:
        best_all    (ep 1..25)
        best_stage1 (ep 1..20)
        best_stage2 (ep 21..25)
        last_ep     (ep 25)
    """
    spec = VARIANT_SPECS[variant_name]
    use_phys = bool(spec["phys"])
    use_asym_ft = bool(spec["asym_ft"])
    total_epochs = cfg.epochs_stage1 + cfg.epochs_stage2
    quantiles = (cfg.alpha_lower_global, 0.50, 1.0 - max(1e-4, cfg.alpha - cfg.alpha_lower_global))

    ds = CMAPSSDataset(tr_win)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed + 2026)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=dl_gen)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    best_all = {"comp": float("inf"), "ep": 0, "state": None, "val_rmse": float("nan"), "val_rise": float("nan")}
    best_s1 = {"comp": float("inf"), "ep": 0, "state": None, "val_rmse": float("nan"), "val_rise": float("nan")}
    best_s2 = {"comp": float("inf"), "ep": 0, "state": None, "val_rmse": float("nan"), "val_rise": float("nan")}

    epoch_logs = []
    t0 = time.perf_counter()
    extra_fwd_passes = 0

    for ep in range(1, total_epochs + 1):
        in_stage2 = ep > cfg.epochs_stage1
        use_asym_now = bool(use_asym_ft and in_stage2)
        model.train()
        tr_loss_sum, n_batches = 0.0, 0
        # Deterministic per-epoch dropout seed
        torch.manual_seed(seed * 1000 + ep)

        for xb, ob, yb, xnb, onb, hnb, dtb in loader:
            xb, ob, yb = xb.to(device), ob.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)

            if use_phys:
                xnb, onb, hnb, dtb = xnb.to(device), onb.to(device), hnb.to(device), dtb.to(device)
                # Identical RNG state for x and x_next so dropout mask matches
                rng_cpu = torch.get_rng_state()
                rng_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                preds = model(xb, ob)
                torch.set_rng_state(rng_cpu)
                if rng_cuda is not None:
                    torch.cuda.set_rng_state(rng_cuda, device)
                preds_next = model(xnb, onb)
                extra_fwd_passes += 1
            else:
                preds = model(xb, ob)
                preds_next = None

            loss = compute_total_loss(
                preds, yb, quantiles,
                preds_next=preds_next,
                has_next=hnb.to(device) if use_phys else None,
                dt=dtb.to(device) if use_phys else None,
                use_phys_loss=use_phys,
                lambda_mono=cfg.lambda_mono,
                lambda_rate=cfg.lambda_rate,
                use_asym=use_asym_now,
                lambda_asym=cfg.lambda_asym,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        sched.step()

        # Validation-only evaluation (endpoint RMSE + trajectory physics)
        val_preds = predict_arrays(model, val_ep["x"], val_ep["op"], device)
        val_pt = evaluate_point_metrics(val_ep["y"], np.clip(val_preds[:, 1], 0.0, None))
        val_rise, val_revr = evaluate_validation_trajectory_physics(model, val_df, val_units, cfg.window_size, device)
        val_comp = val_pt["RMSE"] + VAL_COMPOSITE_BETA * val_rise

        epoch_logs.append({
            "epoch": ep,
            "stage": 2 if in_stage2 else 1,
            "asym_active": int(use_asym_now),
            "train_loss": tr_loss_sum / max(1, n_batches),
            "val_RMSE": val_pt["RMSE"],
            "val_Score": val_pt["NASA_Score"],
            "val_Rise_MVR": val_rise,
            "val_Rate_Env_VR": val_revr,
            "val_Composite": val_comp,
            "lr": float(opt.param_groups[0]["lr"]),
        })

        state_copy = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if val_comp < best_all["comp"]:
            best_all = {"comp": val_comp, "ep": ep, "state": state_copy, "val_rmse": val_pt["RMSE"], "val_rise": val_rise}
        if (not in_stage2) and (val_comp < best_s1["comp"]):
            best_s1 = {"comp": val_comp, "ep": ep, "state": state_copy, "val_rmse": val_pt["RMSE"], "val_rise": val_rise}
        if in_stage2 and (val_comp < best_s2["comp"]):
            best_s2 = {"comp": val_comp, "ep": ep, "state": state_copy, "val_rmse": val_pt["RMSE"], "val_rise": val_rise}

    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = float(time.perf_counter() - t0)
    return {
        "best_all": best_all,
        "best_stage1": best_s1,
        "best_stage2": best_s2,
        "last_ep": {"ep": total_epochs, "state": last_state, "val_rmse": epoch_logs[-1]["val_RMSE"], "val_rise": epoch_logs[-1]["val_Rise_MVR"], "comp": epoch_logs[-1]["val_Composite"]},
        "epoch_logs": epoch_logs,
        "train_sec": train_sec,
        "extra_fwd_passes": extra_fwd_passes,
    }


def load_saved_training_result(
    variant_name: str,
    subset: str,
    seed: int,
    ckpt_dir: str,
    log_dir: str,
) -> Optional[Dict[str, object]]:
    """Load a fully completed variant, including stage-audit checkpoints when required.

    This is variant-level resume: a variant is reused only when its final checkpoint,
    metadata, epoch log, and (for stage-audit variants) all stage checkpoints exist.
    An interrupted in-progress variant is retrained rather than treated as complete.
    """
    stem = f"{subset}_seed{seed}_{variant_name}"
    best_path = os.path.join(ckpt_dir, f"{stem}_best.pt")
    meta_path = os.path.join(ckpt_dir, f"{stem}_meta.json")
    log_path = os.path.join(log_dir, f"{stem}_epoch_log.csv")
    if not (os.path.isfile(best_path) and os.path.isfile(meta_path)):
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    result: Dict[str, object] = {
        "best_all": {
            "state": best_state,
            "ep": int(meta["best_ep"]),
            "val_rmse": float(meta["val_rmse"]),
            "val_rise": float(meta["val_rise"]),
            "comp": float(meta["val_comp"]),
        },
        "train_sec": float(meta["train_sec"]),
        "extra_fwd_passes": int(meta["extra_fwd_passes"]),
    }

    if variant_name in STAGE_AUDIT_VARIANTS:
        stage_paths = {
            "best_stage1": os.path.join(ckpt_dir, f"{stem}_stage1.pt"),
            "best_stage2": os.path.join(ckpt_dir, f"{stem}_stage2.pt"),
            "last_ep": os.path.join(ckpt_dir, f"{stem}_last.pt"),
        }
        if not os.path.isfile(log_path) or not all(os.path.isfile(p) for p in stage_paths.values()):
            return None
        logs = pd.read_csv(log_path)
        if logs.empty or not {"epoch", "stage", "val_RMSE", "val_Rise_MVR", "val_Composite"}.issubset(logs.columns):
            return None

        def row_to_checkpoint(row: pd.Series, state_path: str) -> Dict[str, object]:
            return {
                "state": torch.load(state_path, map_location="cpu", weights_only=True),
                "ep": int(row["epoch"]),
                "val_rmse": float(row["val_RMSE"]),
                "val_rise": float(row["val_Rise_MVR"]),
                "comp": float(row["val_Composite"]),
            }

        s1 = logs[logs["stage"] == 1]
        s2 = logs[logs["stage"] == 2]
        if s1.empty or s2.empty:
            return None
        result["best_stage1"] = row_to_checkpoint(
            s1.loc[s1["val_Composite"].astype(float).idxmin()], stage_paths["best_stage1"]
        )
        result["best_stage2"] = row_to_checkpoint(
            s2.loc[s2["val_Composite"].astype(float).idxmin()], stage_paths["best_stage2"]
        )
        last_row = logs.iloc[-1]
        result["last_ep"] = row_to_checkpoint(last_row, stage_paths["last_ep"])
        result["epoch_logs"] = logs.to_dict("records")

    return result


# ==============================================================================
# 7. Evaluation Helpers (Single Checkpoint, Regimes, UQ Audit, Guard, MC25)
# ==============================================================================

def fit_shift_probe_and_scale(
    model: GasPathiTransformer,
    tr_win: Dict[str, np.ndarray],
    val_ep: Dict[str, np.ndarray],
    device: torch.device,
    use_mc25: bool = False,
    mc_seed: int = 42,
    mc_passes: int = 25,
) -> Tuple[LabelFreeShiftProbe, float]:
    # Fit shift probe ONLY on training windows (subsampled deterministically if huge for speed)
    valid = np.flatnonzero(tr_win["dt"] == DELTA_T)
    if len(valid) == 0:
        raise ValueError("No full-gap training pairs for shift probe")
    idx = valid[np.linspace(0, len(valid) - 1, min(len(valid), 2000), dtype=int)]
    if use_mc25:
        tr_curr = predict_mc_dropout_mean(model, tr_win["x"][idx], tr_win["op"][idx], device, n_passes=mc_passes, seed=mc_seed)[:, 1]
        tr_prev = predict_mc_dropout_mean(model, tr_win["x_next"][idx], tr_win["op_next"][idx], device, n_passes=mc_passes, seed=mc_seed + 1)[:, 1]
        val_pred = predict_mc_dropout_mean(model, val_ep["x"], val_ep["op"], device, n_passes=mc_passes, seed=mc_seed + 2)
    else:
        tr_curr = predict_arrays(model, tr_win["x"][idx], tr_win["op"][idx], device)[:, 1]
        tr_prev = predict_arrays(model, tr_win["x_next"][idx], tr_win["op_next"][idx], device)[:, 1]
        val_pred = predict_arrays(model, val_ep["x"], val_ep["op"], device)
    probe = LabelFreeShiftProbe()
    probe.fit(tr_win["x_next"][idx], tr_curr, tr_prev)
    val_abs_res = np.abs(val_ep["y"] - np.clip(val_pred[:, 1], 0.0, None))
    shift_scale = max(5.0, float(np.median(val_abs_res) * 1.4826))
    return probe, shift_scale


def evaluate_checkpoint_full(
    model: GasPathiTransformer,
    state_dict: Dict[str, torch.Tensor],
    tr_win: Dict[str, np.ndarray],
    val_ep: Dict[str, np.ndarray],
    cal_ind: Dict[str, np.ndarray],
    cal_trans: Dict[str, np.ndarray],
    test_ep: Dict[str, np.ndarray],
    test_df: pd.DataFrame,
    rul_test_cap: np.ndarray,
    cfg: Config,
    device: torch.device,
    use_mc25: bool = False,
    mc_seed: int = 42,
) -> Dict[str, object]:
    model.load_state_dict(state_dict)
    model.to(device)
    probe, shift_scale = fit_shift_probe_and_scale(model, tr_win, val_ep, device, use_mc25=use_mc25, mc_seed=mc_seed, mc_passes=cfg.mc_passes)

    t0 = time.perf_counter()
    if use_mc25:
        te_preds = predict_mc_dropout_mean(model, test_ep["x"], test_ep["op"], device, n_passes=cfg.mc_passes, seed=mc_seed + 10)
        te_prev = predict_mc_dropout_mean(model, test_ep["x_prev"], test_ep["op_prev"], device, n_passes=cfg.mc_passes, seed=mc_seed + 11)[:, 1]
    else:
        te_preds = predict_arrays(model, test_ep["x"], test_ep["op"], device)
        te_prev = predict_arrays(model, test_ep["x_prev"], test_ep["op_prev"], device)[:, 1]
    inf_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_ep["y"]))

    if use_mc25:
        cal_ind_preds = predict_mc_dropout_mean(model, cal_ind["x"], cal_ind["op"], device, n_passes=cfg.mc_passes, seed=mc_seed + 20)
        cal_ind_prev = predict_mc_dropout_mean(model, cal_ind["x_prev"], cal_ind["op_prev"], device, n_passes=cfg.mc_passes, seed=mc_seed + 21)[:, 1]
        cal_tr_preds = predict_mc_dropout_mean(model, cal_trans["x"], cal_trans["op"], device, n_passes=cfg.mc_passes, seed=mc_seed + 30)
        cal_tr_prev = predict_mc_dropout_mean(model, cal_trans["x_prev"], cal_trans["op_prev"], device, n_passes=cfg.mc_passes, seed=mc_seed + 31)[:, 1]
    else:
        cal_ind_preds = predict_arrays(model, cal_ind["x"], cal_ind["op"], device)
        cal_ind_prev = predict_arrays(model, cal_ind["x_prev"], cal_ind["op_prev"], device)[:, 1]
        cal_tr_preds = predict_arrays(model, cal_trans["x"], cal_trans["op"], device)
        cal_tr_prev = predict_arrays(model, cal_trans["x_prev"], cal_trans["op_prev"], device)[:, 1]

    cal_ind_shift = probe.score(cal_ind["x"], cal_ind_prev, cal_ind_preds[:, 1])
    cal_tr_shift = probe.score(cal_trans["x"], cal_tr_prev, cal_tr_preds[:, 1])
    te_shift = probe.score(test_ep["x"], te_prev, te_preds[:, 1])

    lo_ind, med, hi_ind, info_ind = calibrate_intervals_detailed(
        cal_ind_preds, cal_ind["y"], te_preds, method="shift_plus_crc",
        alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
        cal_regimes=cal_ind["regime"], test_regimes=test_ep["regime"],
        cal_shift=cal_ind_shift, test_shift=te_shift, shift_scale=shift_scale,
        gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
        crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
    )
    lo_tr, _, hi_tr, info_tr = calibrate_intervals_detailed(
        cal_tr_preds, cal_trans["y"], te_preds, method="shift_plus_crc",
        alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
        cal_regimes=cal_trans["regime"], test_regimes=test_ep["regime"],
        cal_shift=cal_tr_shift, test_shift=te_shift, shift_scale=shift_scale,
        gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
        crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
    )

    m_ind = evaluate_all_metrics(test_ep["y"], lo_ind, med, hi_ind, y_true_uncap=test_ep["y_uncap"], alpha=cfg.alpha)
    m_tr = evaluate_all_metrics(test_ep["y"], lo_tr, med, hi_tr, y_true_uncap=test_ep["y_uncap"], alpha=cfg.alpha)
    traj = compute_trajectory_diagnostics(
        model, test_df, rul_test_cap, cfg.window_size, device,
        cal_ind_preds, cal_ind["y"], cal_ind_shift, probe, cfg, shift_scale,
        use_mc25=use_mc25, mc_seed=mc_seed + 100,
    )

    return {
        "metrics_ind": m_ind,
        "metrics_trans": m_tr,
        "info_ind": info_ind,
        "info_trans": info_tr,
        "traj": traj,
        "inf_ms": inf_ms,
        "probe": probe,
        "shift_scale": shift_scale,
        "cal_ind_preds": cal_ind_preds,
        "cal_ind_shift": cal_ind_shift,
        "cal_tr_preds": cal_tr_preds,
        "cal_tr_shift": cal_tr_shift,
        "te_preds": te_preds,
        "te_shift": te_shift,
        "lo_ind": lo_ind,
        "med": med,
        "hi_ind": hi_ind,
        "lo_tr": lo_tr,
        "hi_tr": hi_tr,
    }


def compute_regime_subgroup_rows(
    subset: str,
    seed: int,
    variant: str,
    test_ep: Dict[str, np.ndarray],
    lo_ind: np.ndarray,
    med: np.ndarray,
    hi_ind: np.ndarray,
    alpha: float = 0.10,
) -> List[Dict[str, object]]:
    rows = []
    for reg in sorted(np.unique(test_ep["regime"]).tolist()):
        m = test_ep["regime"] == reg
        if int(m.sum()) == 0:
            continue
        ev = evaluate_all_metrics(test_ep["y"][m], lo_ind[m], med[m], hi_ind[m], y_true_uncap=test_ep["y_uncap"][m], alpha=alpha)
        rows.append({
            "Subset": subset,
            "Seed": seed,
            "Variant": variant,
            "Regime": int(reg),
            "N_Test": int(m.sum()),
            "RMSE_cap": ev["RMSE_cap"],
            "MAE_cap": ev["MAE_cap"],
            "Score_cap": ev["Score_cap"],
            "PICP_90": ev["PICP_90"],
            "MPIW_90": ev["MPIW_90"],
            "Winkler_90": ev["Winkler_90"],
            "Late_Warn_Rate": ev["Late_Warn_Rate"],
            "Late_CVaR_5pct": ev["Late_CVaR_5pct"],
        })
    return rows


def run_a5_uq_decomposition_and_sensitivity(
    subset: str,
    seed: int,
    eval_pkg: Dict[str, object],
    cal_ind: Dict[str, np.ndarray],
    cal_trans: Dict[str, np.ndarray],
    test_ep: Dict[str, np.ndarray],
    cfg: Config,
) -> List[Dict[str, object]]:
    """
    Executed strictly on the A5 main model. Covers:
    - Both Inductive and Transductive calibration protocols
    - Full UQ decomposition (raw_qr, shift_only, lower_crc_only, upper_cqr_only,
      crc_only, shift_plus_crc, sym_cqr, global_ra_cqr, rs_mondrian_ra_cqr)
    - Pure-inductive equal_width_cal_matched_inductive (zero test-set info)
    - Post-hoc diagnostic equal_width_test_posthoc (flagged PostHoc_Diagnostic_Only=True)
    - CRC risk sensitivity across alpha_risk in {0.02, 0.05, 0.10}
    """
    rows = []
    methods = [
        "raw_qr", "shift_only", "lower_crc_only", "upper_cqr_only",
        "crc_only", "shift_plus_crc", "sym_cqr", "global_ra_cqr",
        "rs_mondrian_ra_cqr", "equal_width_cal_matched_inductive",
        "equal_width_test_posthoc",
    ]
    protocols = [
        ("Inductive", cal_ind, eval_pkg["cal_ind_preds"], eval_pkg["cal_ind_shift"]),
        ("Transductive", cal_trans, eval_pkg["cal_tr_preds"], eval_pkg["cal_tr_shift"]),
    ]

    for pname, cal_d, cal_p, cal_s in protocols:
        for meth in methods:
            lo, med, hi, info = calibrate_intervals_detailed(
                cal_p, cal_d["y"], eval_pkg["te_preds"], method=meth,
                alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
                cal_regimes=cal_d["regime"], test_regimes=test_ep["regime"],
                cal_shift=cal_s, test_shift=eval_pkg["te_shift"],
                shift_scale=eval_pkg["shift_scale"],
                gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
            )
            ev = evaluate_all_metrics(test_ep["y"], lo, med, hi, y_true_uncap=test_ep["y_uncap"], alpha=cfg.alpha)
            rows.append({
                "Subset": subset,
                "Seed": seed,
                "Model": "A5_GasBias_FiLM_Phys",
                "Protocol": pname,
                "Method": meth,
                "CRC_Risk_Target": cfg.crc_risk,
                "N_Cal": int(len(cal_d["y"])),
                "CRC_Lambda": info["CRC_Lambda"],
                "CRC_Bound": info["CRC_Bound"],
                "Upper_q_hi": info["Upper_q_hi"],
                "Feasible": info["Feasible"],
                "Cal_Target_MPIW": info["Cal_Target_MPIW"],
                "PostHoc_Diagnostic_Only": info["PostHoc_Diagnostic_Only"],
                **ev,
            })

        # CRC risk sensitivity grid (0.02, 0.05, 0.10)
        for r_target in cfg.crc_risk_grid:
            lo, med, hi, info = calibrate_intervals_detailed(
                cal_p, cal_d["y"], eval_pkg["te_preds"], method="shift_plus_crc",
                alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
                cal_regimes=cal_d["regime"], test_regimes=test_ep["regime"],
                cal_shift=cal_s, test_shift=eval_pkg["te_shift"],
                shift_scale=eval_pkg["shift_scale"],
                gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                crc_risk=float(r_target), crc_tau=cfg.crc_tau,
            )
            ev = evaluate_all_metrics(test_ep["y"], lo, med, hi, y_true_uncap=test_ep["y_uncap"], alpha=cfg.alpha)
            rows.append({
                "Subset": subset,
                "Seed": seed,
                "Model": "A5_GasBias_FiLM_Phys",
                "Protocol": pname,
                "Method": f"shift_plus_crc_risk{r_target:.2f}",
                "CRC_Risk_Target": float(r_target),
                "N_Cal": int(len(cal_d["y"])),
                "CRC_Lambda": info["CRC_Lambda"],
                "CRC_Bound": info["CRC_Bound"],
                "Upper_q_hi": info["Upper_q_hi"],
                "Feasible": info["Feasible"],
                "Cal_Target_MPIW": float("nan"),
                "PostHoc_Diagnostic_Only": False,
                **ev,
            })
    return rows


def run_a5_sequence_fault_audit(
    subset: str,
    seed: int,
    model: GasPathiTransformer,
    state_dict: Dict[str, torch.Tensor],
    test_df_norm: pd.DataFrame,
    rul_test_cap: np.ndarray,
    rul_test_uncap: np.ndarray,
    cal_ind: Dict[str, np.ndarray],
    eval_pkg: Dict[str, object],
    cfg: Config,
    device: torch.device,
) -> List[Dict[str, object]]:
    """
    Sequence-level silent sensor fault audit on A5 main model (Guard OFF vs ON).
    Reports all positive and negative safety trade-offs transparently.
    """
    model.load_state_dict(state_dict)
    model.to(device)
    rows = []
    for ftype in ("clean", "spike_15", "drift_20", "dropout_20"):
        guard_opts = (False,) if ftype == "clean" else (False, True)
        for use_guard in guard_opts:
            f_df = inject_sequence_level_faults(test_df_norm, ftype, seed=seed, use_guard=use_guard)
            f_ep = build_test_last_windows(f_df, rul_test_cap, rul_test_uncap, cfg.window_size)
            te_p = predict_arrays(model, f_ep["x"], f_ep["op"], device)
            te_prev = predict_arrays(model, f_ep["x_prev"], f_ep["op_prev"], device)[:, 1]
            te_s = eval_pkg["probe"].score(f_ep["x"], te_prev, te_p[:, 1])
            lo, med, hi, info = calibrate_intervals_detailed(
                eval_pkg["cal_ind_preds"], cal_ind["y"], te_p, method="shift_plus_crc",
                alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
                cal_regimes=cal_ind["regime"], test_regimes=f_ep["regime"],
                cal_shift=eval_pkg["cal_ind_shift"], test_shift=te_s,
                shift_scale=eval_pkg["shift_scale"],
                gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
            )
            ev = evaluate_all_metrics(f_ep["y"], lo, med, hi, y_true_uncap=f_ep["y_uncap"], alpha=cfg.alpha)
            rows.append({
                "Subset": subset,
                "Seed": seed,
                "Model": "A5_GasBias_FiLM_Phys",
                "Fault_Type": ftype,
                "Guard_ON": bool(use_guard),
                "Feasible": info["Feasible"],
                **ev,
            })
    return rows


# ==============================================================================
# 8. Main Gate-4 Runner with Incremental Persistence & Provenance Manifest
# ==============================================================================

def _upsert_csv_row(csv_path: str, row: Dict[str, object], key_cols: List[str]) -> None:
    new_df = pd.DataFrame([row])
    if os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        mask = np.ones(len(old_df), dtype=bool)
        for k in key_cols:
            mask &= (old_df[k].astype(str) == str(row[k]))
        old_df = old_df[~mask]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(csv_path, index=False)


def run_subset_seed(data_dir: str, subset: str, seed: int, cfg: Config, device: torch.device) -> Dict[str, object]:
    out_dir = cfg.output_dir
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    pred_dir = os.path.join(out_dir, "predictions")
    log_dir = os.path.join(out_dir, "logs")
    for d in (out_dir, ckpt_dir, pred_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    train_df_raw, test_df_raw, rul_test_cap, rul_test_uncap = load_cmapss_subset(data_dir, subset, cfg.rul_cap)
    tr_units, val_units, cal_units = split_engines(train_df_raw, seed, cfg.val_ratio, cfg.cal_ratio, cfg.min_calibration_engines)

    # Fit RegimeNormalizer STRICTLY on training engines only
    n_clusters = SUBSET_CLUSTERS.get(subset, 1)
    norm = RegimeNormalizer(n_clusters=n_clusters, seed=seed)
    tr_df_norm = norm.fit_transform(train_df_raw[train_df_raw["unit"].isin(tr_units)])
    val_df_norm = norm.transform(train_df_raw[train_df_raw["unit"].isin(val_units)])
    cal_df_norm = norm.transform(train_df_raw[train_df_raw["unit"].isin(cal_units)])
    test_df_norm = norm.transform(test_df_raw)

    tr_win = build_training_windows(tr_df_norm, tr_units, cfg.window_size)
    val_ep = build_engine_endpoint_windows(val_df_norm, val_units, cfg.window_size, protocol="inductive", seed=seed + 11, rul_cap=cfg.rul_cap)
    cal_ind = build_engine_endpoint_windows(cal_df_norm, cal_units, cfg.window_size, protocol="inductive", seed=seed + 22, rul_cap=cfg.rul_cap)
    test_lens = test_df_raw.groupby("unit")["cycle"].max().to_numpy(dtype=int)
    cal_trans = build_engine_endpoint_windows(cal_df_norm, cal_units, cfg.window_size, protocol="transductive", target_cycles=test_lens, seed=seed + 33, rul_cap=cfg.rul_cap)
    test_ep = build_test_last_windows(test_df_norm, rul_test_cap, rul_test_uncap, cfg.window_size)

    pd.DataFrame([{"unit": int(u), "split": name} for name, ids in (("train", tr_units), ("val", val_units), ("cal", cal_units)) for u in ids]).to_csv(os.path.join(out_dir, f"split_manifest_{subset}_seed{seed}.csv"), index=False)
    # Build & save topology matrices
    rand_adj14, rand_diag = build_degree_preserving_random_adj_14x14(GAS_PATH_ADJ_14, seed=seed)
    rand_adj17 = expand_adjacency_14_to_17(rand_adj14)
    pd.DataFrame(GAS_PATH_ADJ_17, index=TOKEN_NAMES, columns=TOKEN_NAMES).to_csv(os.path.join(out_dir, f"gas_path_adj_17x17_{subset}_seed{seed}.csv"))
    pd.DataFrame(rand_adj17, index=TOKEN_NAMES, columns=TOKEN_NAMES).to_csv(os.path.join(out_dir, f"random_topology_adj_17x17_{subset}_seed{seed}.csv"))

    shared_state = build_shared_init_template(cfg, seed=seed)

    table1_path = os.path.join(out_dir, "table1_ablation_main.csv")
    table1b_path = os.path.join(out_dir, "table1b_a5_vs_a6_stage_matched.csv")
    table1c_path = os.path.join(out_dir, "table1c_a5_vs_a5_no_film_stage_matched.csv")
    table4_path = os.path.join(out_dir, "table4_regime_subgroups.csv")
    table5_path = os.path.join(out_dir, "table5_gas_bias_weights.csv")
    table6_path = os.path.join(out_dir, "table6_mc25_supplement.csv")

    trained_pkgs: Dict[str, Dict[str, object]] = {}
    eval_pkgs: Dict[str, Dict[str, object]] = {}
    models_cache: Dict[str, GasPathiTransformer] = {}
    init_diffs: Dict[str, float] = {}

    for vname in cfg.variants:
        print(f"\n[{subset} | seed={seed}] Running variant: {vname} ...", flush=True)
        model, init_diff = build_variant_model(vname, cfg, shared_state, rand_adj17, seed=seed)
        model.to(device)
        init_diffs[vname] = init_diff
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        # Define checkpoint paths before either resume lookup or fresh training.
        best_ckpt_path = os.path.join(ckpt_dir, f"{subset}_seed{seed}_{vname}_best.pt")
        meta_ckpt_path = os.path.join(ckpt_dir, f"{subset}_seed{seed}_{vname}_meta.json")
        tr_res = load_saved_training_result(vname, subset, seed, ckpt_dir, log_dir) if cfg.resume else None
        if tr_res is not None:
            print(f"  -> Resuming completed variant from saved checkpoints: {vname}", flush=True)
        else:
            tr_res = train_variant(vname, model, tr_win, val_ep, val_df_norm, val_units, cfg, seed, device)
            torch.save(tr_res["best_all"]["state"], best_ckpt_path)
            if vname in STAGE_AUDIT_VARIANTS:
                torch.save(tr_res["best_stage1"]["state"], os.path.join(ckpt_dir, f"{subset}_seed{seed}_{vname}_stage1.pt"))
                torch.save(tr_res["best_stage2"]["state"], os.path.join(ckpt_dir, f"{subset}_seed{seed}_{vname}_stage2.pt"))
                torch.save(tr_res["last_ep"]["state"], os.path.join(ckpt_dir, f"{subset}_seed{seed}_{vname}_last.pt"))
            pd.DataFrame(tr_res["epoch_logs"]).to_csv(os.path.join(log_dir, f"{subset}_seed{seed}_{vname}_epoch_log.csv"), index=False)
            with open(meta_ckpt_path, "w") as f:
                json.dump({
                    "best_ep": tr_res["best_all"]["ep"],
                    "val_rmse": tr_res["best_all"]["val_rmse"],
                    "val_rise": tr_res["best_all"]["val_rise"],
                    "val_comp": tr_res["best_all"]["comp"],
                    "train_sec": tr_res["train_sec"],
                    "extra_fwd_passes": tr_res["extra_fwd_passes"],
                    "n_params": n_params,
                    "shared_init_max_diff": init_diff,
                }, f, indent=2)

        ev_pkg = evaluate_checkpoint_full(
            model, tr_res["best_all"]["state"], tr_win, val_ep, cal_ind, cal_trans,
            test_ep, test_df_norm, rul_test_cap, cfg, device, use_mc25=False,
        )
        trained_pkgs[vname] = tr_res
        eval_pkgs[vname] = ev_pkg
        models_cache[vname] = model

        # Save per-engine predictions CSV incrementally
        pred_df = pd.DataFrame({
            "unit": test_ep["unit"],
            "regime": test_ep["regime"],
            "y_true_cap": test_ep["y"],
            "y_true_uncap": test_ep["y_uncap"],
            "q_lo_raw": ev_pkg["te_preds"][:, 0],
            "q_med": ev_pkg["med"],
            "q_hi_raw": ev_pkg["te_preds"][:, 2],
            "lo_inductive": ev_pkg["lo_ind"],
            "hi_inductive": ev_pkg["hi_ind"],
            "lo_transductive": ev_pkg["lo_tr"],
            "hi_transductive": ev_pkg["hi_tr"],
            "shift_score": ev_pkg["te_shift"],
        })
        pred_df.to_csv(os.path.join(pred_dir, f"{subset}_seed{seed}_{vname}_test_predictions.csv"), index=False)

        # Upsert Table 1 (Eight original variants + two targeted Gate-4 controls)
        row1 = {
            "Subset": subset,
            "Seed": seed,
            "Variant": vname,
            "N_Params": n_params,
            "Train_Sec": round(tr_res["train_sec"], 2),
            "Extra_Fwd_Passes": tr_res["extra_fwd_passes"],
            "Inf_ms_per_eng": round(ev_pkg["inf_ms"], 4),
            "Best_Epoch": tr_res["best_all"]["ep"],
            "Val_RMSE": tr_res["best_all"]["val_rmse"],
            "Val_Rise_MVR": tr_res["best_all"]["val_rise"],
            "Val_Composite": tr_res["best_all"]["comp"],
            "Ind_CRC_Lambda": ev_pkg["info_ind"]["CRC_Lambda"],
            "Ind_Feasible": ev_pkg["info_ind"]["Feasible"],
            **ev_pkg["metrics_ind"],
            "Trans_PICP_90": ev_pkg["metrics_trans"]["PICP_90"],
            "Trans_MPIW_90": ev_pkg["metrics_trans"]["MPIW_90"],
            "Trans_Winkler_90": ev_pkg["metrics_trans"]["Winkler_90"],
            "Trans_Late_Warn": ev_pkg["metrics_trans"]["Late_Warn_Rate"],
            **ev_pkg["traj"],
        }
        _upsert_csv_row(table1_path, row1, ["Subset", "Seed", "Variant"])

        # Upsert Table 4 (Per-Regime Subgroups)
        for rrow in compute_regime_subgroup_rows(subset, seed, vname, test_ep, ev_pkg["lo_ind"], ev_pkg["med"], ev_pkg["hi_ind"], cfg.alpha):
            _upsert_csv_row(table4_path, rrow, ["Subset", "Seed", "Variant", "Regime"])

        # Upsert Table 5 (Learned Gas-Path Bias Weights)
        bias_rows = model.extract_gas_bias_diagnostics(test_ep["x"], test_ep["op"], device)
        for brow in bias_rows:
            _upsert_csv_row(table5_path, {"Subset": subset, "Seed": seed, "Variant": vname, **brow}, ["Subset", "Seed", "Variant", "layer", "head"])

        print(
            f"  Done {vname}: Ep={tr_res['best_all']['ep']} | RMSE_cap={ev_pkg['metrics_ind']['RMSE_cap']:.3f} | "
            f"Score={ev_pkg['metrics_ind']['Score_cap']:.1f} | Rise_MVR={ev_pkg['traj']['Rise_MVR']:.3f} | "
            f"REVR={ev_pkg['traj']['Rate_Env_VR']:.3f} | PICP={ev_pkg['metrics_ind']['PICP_90']:.3f} | "
            f"MPIW={ev_pkg['metrics_ind']['MPIW_90']:.2f} | {tr_res['train_sec']:.1f}s",
            flush=True,
        )

    # Table 1b: Stage-Matched A5 vs A6 Checkpoint Comparison (Ep 1-20, Ep 21-25, All 1-25, Ep 25)
    for vname in ("A5_GasBias_FiLM_Phys", "A6_Full_AsymFT"):
        if vname not in trained_pkgs or "best_stage1" not in trained_pkgs[vname]:
            continue
        tr_res = trained_pkgs[vname]
        model = models_cache[vname]
        for ckpt_tag in ("best_stage1", "best_stage2", "best_all", "last_ep"):
            ck = tr_res[ckpt_tag]
            if ck["state"] is None:
                continue
            ev_ck = evaluate_checkpoint_full(
                model, ck["state"], tr_win, val_ep, cal_ind, cal_trans,
                test_ep, test_df_norm, rul_test_cap, cfg, device, use_mc25=False,
            )
            _upsert_csv_row(
                table1b_path,
                {
                    "Subset": subset,
                    "Seed": seed,
                    "Variant": vname,
                    "Selection_Rule": ckpt_tag,
                    "Selected_Epoch": ck["ep"],
                    "Val_RMSE": ck["val_rmse"],
                    "Val_Rise_MVR": ck["val_rise"],
                    "Val_Composite": ck["comp"],
                    **ev_ck["metrics_ind"],
                    **ev_ck["traj"],
                },
                ["Subset", "Seed", "Variant", "Selection_Rule"],
            )

    # Table 1c: Stage-matched A5 vs A5_NoFiLM checkpoint comparison.
    for vname in ("A5_GasBias_FiLM_Phys", "A5_NoFiLM"):
        if vname not in trained_pkgs or "best_stage1" not in trained_pkgs[vname]:
            continue
        tr_res = trained_pkgs[vname]
        model = models_cache[vname]
        for ckpt_tag in ("best_stage1", "best_stage2", "best_all", "last_ep"):
            ck = tr_res[ckpt_tag]
            if ck["state"] is None:
                continue
            ev_ck = evaluate_checkpoint_full(
                model, ck["state"], tr_win, val_ep, cal_ind, cal_trans,
                test_ep, test_df_norm, rul_test_cap, cfg, device, use_mc25=False,
            )
            _upsert_csv_row(
                table1c_path,
                {
                    "Subset": subset,
                    "Seed": seed,
                    "Variant": vname,
                    "Selection_Rule": ckpt_tag,
                    "Selected_Epoch": ck["ep"],
                    "Val_RMSE": ck["val_rmse"],
                    "Val_Rise_MVR": ck["val_rise"],
                    "Val_Composite": ck["comp"],
                    **ev_ck["metrics_ind"],
                    **ev_ck["traj"],
                },
                ["Subset", "Seed", "Variant", "Selection_Rule"],
            )

    # Table 2 & Table 3: Strictly on A5_GasBias_FiLM_Phys
    if cfg.run_uq_and_guard and "A5_GasBias_FiLM_Phys" in eval_pkgs:
        print(f"\n[{subset} | seed={seed}] Running Table 2 (A5 UQ Decomposition & Sensitivity) & Table 3 (A5 Fault Guard Audit)...", flush=True)
        t2_rows = run_a5_uq_decomposition_and_sensitivity(
            subset, seed, eval_pkgs["A5_GasBias_FiLM_Phys"], cal_ind, cal_trans, test_ep, cfg
        )
        t2_path = os.path.join(out_dir, "table2_a5_uq_decomp_and_sensitivity.csv")
        for r in t2_rows:
            _upsert_csv_row(t2_path, r, ["Subset", "Seed", "Protocol", "Method", "CRC_Risk_Target"])

        t3_rows = run_a5_sequence_fault_audit(
            subset, seed, models_cache["A5_GasBias_FiLM_Phys"],
            trained_pkgs["A5_GasBias_FiLM_Phys"]["best_all"]["state"],
            test_df_norm, rul_test_cap, rul_test_uncap, cal_ind,
            eval_pkgs["A5_GasBias_FiLM_Phys"], cfg, device,
        )
        t3_path = os.path.join(out_dir, "table3_a5_sequence_fault_guard_audit.csv")
        for r in t3_rows:
            _upsert_csv_row(t3_path, r, ["Subset", "Seed", "Fault_Type", "Guard_ON"])

    # Table 6: Fair MC25_Mean + Independent Inductive CRC Supplement
    if cfg.run_mc25_supplement:
        for vname in ("A0_iTransformer", "A5_GasBias_FiLM_Phys", "A7_RandomTopology"):
            if vname not in trained_pkgs:
                continue
            print(f"[{subset} | seed={seed}] Running MC25 supplement for {vname}...", flush=True)
            ev_mc = evaluate_checkpoint_full(
                models_cache[vname], trained_pkgs[vname]["best_all"]["state"],
                tr_win, val_ep, cal_ind, cal_trans, test_ep, test_df_norm,
                rul_test_cap, cfg, device, use_mc25=True, mc_seed=seed + 777,
            )
            _upsert_csv_row(
                table6_path,
                {
                    "Subset": subset,
                    "Seed": seed,
                    "Variant": vname,
                    "Inference_Mode": f"MC{cfg.mc_passes}_Mean_Inductive_CRC",
                    "Inf_ms_per_eng": round(ev_mc["inf_ms"], 4),
                    "Ind_CRC_Lambda": ev_mc["info_ind"]["CRC_Lambda"],
                    "Ind_Feasible": ev_mc["info_ind"]["Feasible"],
                    **ev_mc["metrics_ind"],
                    **ev_mc["traj"],
                },
                ["Subset", "Seed", "Variant", "Inference_Mode"],
            )

    return {
        "subset": subset,
        "seed": seed,
        "n_train_engines": int(len(tr_units)),
        "n_val_engines": int(len(val_units)),
        "n_cal_engines": int(len(cal_units)),
        "n_test_engines": int(len(test_ep["unit"])),
        "n_clusters": int(n_clusters),
        "random_topology_diag": rand_diag,
        "shared_init_max_diff": init_diffs,
    }


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="PhysCQR-RUL v6.2 Gate-4 10-Variant Runner")
    p.add_argument("--data_dir", type=str, default="")
    p.add_argument("--output_dir", type=str, default="/kaggle/working/physcqr_v6_2_gate4_outputs")
    p.add_argument("--subsets", type=str, default="FD001")
    p.add_argument("--seeds", type=str, default="42,102,202,302,402")
    p.add_argument("--variants", type=str, default=",".join(VARIANT_SPECS.keys()))
    p.add_argument("--epochs_stage1", type=int, default=20)
    p.add_argument("--epochs_stage2", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--mc_passes", type=int, default=25)
    p.add_argument("--no_uq_guard", action="store_true")
    p.add_argument("--no_mc25", action="store_true")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--force_cpu", action="store_true", help="Force CPU even if CUDA is available.")
    args = p.parse_args()
    return Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        subsets=tuple(s.strip() for s in args.subsets.split(",") if s.strip()),
        seeds=tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()),
        variants=tuple(v.strip() for v in args.variants.split(",") if v.strip()),
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        mc_passes=args.mc_passes,
        run_uq_and_guard=not args.no_uq_guard,
        run_mc25_supplement=not args.no_mc25,
        resume=not args.no_resume,
        force_cpu=args.force_cpu,
    )


def main() -> None:
    cfg = parse_args()
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device("cpu" if cfg.force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = discover_cmapss_dir(cfg.data_dir)

    print(f"=== PhysCQR-RUL v6.2 Gate-4 (10 variants) | device={device} | data_dir={data_dir} | sklearn={HAS_SKLEARN} ===", flush=True)
    t_global = time.perf_counter()
    run_summaries = []
    for subset in cfg.subsets:
        for seed in cfg.seeds:
            run_summaries.append(run_subset_seed(data_dir, subset, seed, cfg, device))

    manifest = {
        "version": "v6.2_gate4_10variants_audit1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_file": os.path.basename(__file__),
        "source_sha256": sha256_file(__file__),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "has_sklearn": HAS_SKLEARN,
        "device": str(device),
        "cpu_count": os.cpu_count(),
        "total_wall_sec": round(time.perf_counter() - t_global, 2),
        "config": asdict(cfg),
        "runs": run_summaries,
        "protocol_notes": [
            "Frozen P3 weights: lambda_mono=0.40, lambda_rate=0.20; all Gate-3 hyperparameters are unchanged.",
            "A1_RandTopo changes only the topology relative to A1_SoftGasBias (GasBias on; FiLM and physics off).",
            "A5_NoFiLM removes only FiLM relative to A5_GasBias_FiLM_Phys (GasBias and physics retained).",
            "A6_Full_AsymFT remains a negative ablation control; A5 vs A6 stage-matched comparison is retained.",
            "A5 vs A5_NoFiLM stage-matched checkpoints are written to table1c_a5_vs_a5_no_film_stage_matched.csv.",
            "Gate-4 main runs should use --no_mc25 --no_uq_guard; MC25 and UQ/Guard remain separate supplements.",
            "equal_width_cal_matched_inductive computes target MPIW strictly on calibration predictions under frozen parameters.",
            "equal_width_test_posthoc is flagged PostHoc_Diagnostic_Only=True.",
            "CRC controls expected normalized late-warning severity under exchangeability, not 90% coverage or arbitrary shift.",
            "Sensor Guard is OFF by default; Table 3 reports full positive and negative trade-offs.",
            "Sim_PdM_Cost_Hypothetical is a hypothetical cost model simulation, not real airline maintenance cost.",
        ],
    }
    with open(os.path.join(cfg.output_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n=== ALL DONE in {manifest['total_wall_sec']}s | manifest saved to {cfg.output_dir}/run_manifest.json ===", flush=True)


if __name__ == "__main__":
    main()
