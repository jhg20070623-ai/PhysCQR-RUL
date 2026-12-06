"""
PhysCQR-RUL Gate-6B: Independent External Dataset Validation on NASA N-CMAPSS (DS02 & DS03).

Zero-leakage, engine-level validation on NASA N-CMAPSS (Arias Chao et al., 2021)
under real flight operating conditions (4 flight vars W + 14 physical sensors X_s = 18 tokens).
Uses chunked HDF5 cycle-level aggregation (streaming, <300 MB RAM) and evaluates 6 models
across 5 seeds (42, 102, 202, 302, 402):
  1. Ext_TCN          (strongest external PHM baseline from C-MAPSS Gate-6A)
  2. A0_iTransformer  (18-token inverted Transformer baseline)
  3. A1_SoftGasBias   (+ N-CMAPSS 14-sensor dual-spool gas-path soft attention bias)
  4. A1_RandTopo      (+ Maslov-Sneppen degree-preserving random topology control)
  5. A3_TwoSidedPhys  (+ frozen P3 two-sided soft physical constraints 0.40 / 0.20)
  6. A5_NoFiLM        (+ GasBias + TwoSidedPhys, our recommended FiLM-free model)

Also evaluates Shift-Aware Asymmetric Calibration vs. strictly equal-width symmetric intervals.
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
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Official NASA N-CMAPSS 14 physical sensors (X_s) and 4 flight condition vars (W)
NCMAPSS_SENSORS = [
    "T24", "T30", "T48", "T50",
    "P15", "P2", "P21", "P24", "Ps30", "P40", "P50",
    "Nf", "Nc", "Wf",
]
NCMAPSS_OPS = ["alt", "Mach", "TRA", "T2"]
TOKEN_NAMES = NCMAPSS_SENSORS + NCMAPSS_OPS  # 18 tokens
DELTA_T = 3
CRC_TAU = 15.0
VAL_COMP_BETA = 15.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_ncmapss_gas_path_adj_14x14() -> np.ndarray:
    """
    Sparse dual-spool gas-path functional adjacency prior over N-CMAPSS's 14 physical
    sensors (fan/inlet -> LPC -> HPC -> combustor -> HPT -> LPT + dual spools + fuel).
    """
    idx = {s: i for i, s in enumerate(NCMAPSS_SENSORS)}
    adj = np.eye(len(NCMAPSS_SENSORS), dtype=np.float32)

    def add_clique(nodes: List[str]) -> None:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = idx[nodes[i]], idx[nodes[j]]
                adj[u, v] = adj[v, u] = 1.0

    def add_edges(pairs: List[Tuple[str, str]]) -> None:
        for a, b in pairs:
            u, v = idx[a], idx[b]
            adj[u, v] = adj[v, u] = 1.0

    # Station-local couplings
    add_clique(["P2", "P15", "P21", "Nf"])        # Fan / Inlet / Bypass
    add_clique(["T24", "P24"])                    # LPC exit
    add_clique(["T30", "Ps30", "Nc"])             # HPC & Core spool
    add_clique(["P40", "Wf", "T48"])              # Combustor / HPT
    add_clique(["T50", "P50"])                    # LPT exit

    # Upstream -> downstream gas-path & shaft couplings
    add_edges([
        ("P21", "T24"), ("P21", "P24"), ("Nf", "T24"), ("Nf", "P24"),
        ("T24", "T30"), ("P24", "Ps30"), ("T24", "Ps30"), ("P24", "T30"),
        ("T30", "P40"), ("Ps30", "P40"), ("Ps30", "Wf"), ("T30", "Wf"),
        ("Nc", "P40"), ("Nc", "T48"), ("Nc", "Wf"),
        ("T48", "T50"), ("P40", "P50"), ("T48", "P50"), ("P40", "T50"),
        ("Nf", "T50"), ("Nf", "P50"), ("P15", "P50"),
    ])
    return adj


def expand_14_to_18(adj14: np.ndarray) -> np.ndarray:
    adj18 = np.zeros((18, 18), dtype=np.float32)
    adj18[:14, :14] = adj14
    return adj18


def rewire_degree_preserving(adj14: np.ndarray, seed: int = 42, n_swaps: int = 4000) -> Tuple[np.ndarray, Dict[str, int]]:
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
        e1, e2 = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[e1]
        c, d = edges[e2]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        if mat[a, d] == 0 and mat[c, b] == 0:
            mat[a, b] = mat[b, a] = 0
            mat[c, d] = mat[d, c] = 0
            mat[a, d] = mat[d, a] = 1
            mat[c, b] = mat[b, c] = 1
            edges[e1] = (min(a, d), max(a, d))
            edges[e2] = (min(c, b), max(c, b))
            accepted += 1
    assert np.array_equal(orig_deg, mat.sum(axis=1))
    orig_off = (adj14 > 0.5).astype(np.int32).copy()
    np.fill_diagonal(orig_off, 0)
    diff = int(np.sum(orig_off != mat))
    np.fill_diagonal(mat, 1)
    return mat.astype(np.float32), {"edges": orig_edges, "swaps": accepted, "hamming": diff}


NCMAPSS_ADJ_14 = build_ncmapss_gas_path_adj_14x14()
NCMAPSS_ADJ_18 = expand_14_to_18(NCMAPSS_ADJ_14)


def load_ncmapss_h5_cycle_level(h5_path: str, chunk_size: int = 250_000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stream-aggregate 1 Hz N-CMAPSS HDF5 file into cycle-level DataFrames (dev_df, test_df)
    using <300 MB RAM. Each row = one (unit, cycle) flight cycle with mean W (4) + mean X_s (14) + RUL.
    """
    def agg_split(f: h5py.File, suffix: str) -> pd.DataFrame:
        W_ds = f[f"W_{suffix}"]
        Xs_ds = f[f"X_s_{suffix}"]
        Y_ds = f[f"Y_{suffix}"]
        A_ds = f[f"A_{suffix}"]
        n = W_ds.shape[0]
        acc_sum: Dict[Tuple[int, int], np.ndarray] = {}
        acc_cnt: Dict[Tuple[int, int], int] = {}
        acc_rul: Dict[Tuple[int, int], float] = {}

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            A = A_ds[start:end, :2]  # unit, cycle
            W = W_ds[start:end].astype(np.float64)
            Xs = Xs_ds[start:end].astype(np.float64)
            Y = Y_ds[start:end].reshape(-1).astype(np.float64)
            feats = np.concatenate([W, Xs], axis=1)  # (chunk, 18)

            # Group by (unit, cycle) inside chunk using structured keys
            u_arr = np.rint(A[:, 0]).astype(np.int64)
            c_arr = np.rint(A[:, 1]).astype(np.int64)
            keys = u_arr * 100000 + c_arr
            uniq_k, inv = np.unique(keys, return_inverse=True)
            for ki, k_val in enumerate(uniq_k):
                m = inv == ki
                pair = (int(k_val // 100000), int(k_val % 100000))
                s_vec = feats[m].sum(axis=0)
                cnt = int(m.sum())
                if pair in acc_sum:
                    acc_sum[pair] += s_vec
                    acc_cnt[pair] += cnt
                else:
                    acc_sum[pair] = s_vec
                    acc_cnt[pair] = cnt
                    acc_rul[pair] = float(Y[m][0])

        rows = []
        for (u, c) in sorted(acc_sum.keys()):
            mean_v = acc_sum[(u, c)] / float(acc_cnt[(u, c)])
            row = {"unit": u, "cycle": c, "RUL": acc_rul[(u, c)]}
            for i, col in enumerate(NCMAPSS_OPS):
                row[col] = float(mean_v[i])
            for i, col in enumerate(NCMAPSS_SENSORS):
                row[col] = float(mean_v[4 + i])
            rows.append(row)
        return pd.DataFrame(rows)

    with h5py.File(h5_path, "r") as f:
        dev_df = agg_split(f, "dev")
        test_df = agg_split(f, "test")
    return dev_df, test_df


def _pad_seq(arr: np.ndarray, w: int) -> np.ndarray:
    if len(arr) >= w:
        return arr
    pad = w - len(arr)
    return np.vstack([np.repeat(arr[:1], pad, axis=0), arr]) if arr.ndim == 2 else np.concatenate([np.repeat(arr[:1], pad), arr])


def build_windows_paired(df: pd.DataFrame, unit_ids: List[int], window_size: int) -> Dict[str, np.ndarray]:
    xs, ops, ys, xns, opns, hns, dts = [], [], [], [], [], [], []
    for u in unit_ids:
        sub = df[df["unit"] == u].sort_values("cycle")
        s_a = _pad_seq(sub[NCMAPSS_SENSORS].to_numpy(dtype=np.float32), window_size)
        o_a = _pad_seq(sub[NCMAPSS_OPS].to_numpy(dtype=np.float32), window_size)
        r_a = _pad_seq(sub["RUL"].to_numpy(dtype=np.float32), window_size)
        nw = len(s_a) - window_size + 1
        for i in range(nw):
            xs.append(s_a[i : i + window_size])
            ops.append(o_a[i : i + window_size])
            ys.append(r_a[i + window_size - 1])
            j = min(i + DELTA_T, nw - 1)
            xns.append(s_a[j : j + window_size])
            opns.append(o_a[j : j + window_size])
            hns.append(1.0 if j > i else 0.0)
            dts.append(float(j - i))
    return {
        "x": np.asarray(xs, dtype=np.float32), "op": np.asarray(ops, dtype=np.float32),
        "y": np.asarray(ys, dtype=np.float32), "x_next": np.asarray(xns, dtype=np.float32),
        "op_next": np.asarray(opns, dtype=np.float32), "has_next": np.asarray(hns, dtype=np.float32),
        "dt": np.asarray(dts, dtype=np.float32),
    }


def build_eval_windows(df: pd.DataFrame, unit_ids: List[int], window_size: int) -> Dict[str, np.ndarray]:
    """All sliding windows for full-trajectory evaluation on official N-CMAPSS test engines."""
    xs, ops, ys, xps, opps, uids = [], [], [], [], [], []
    for u in unit_ids:
        sub = df[df["unit"] == u].sort_values("cycle")
        s_a = _pad_seq(sub[NCMAPSS_SENSORS].to_numpy(dtype=np.float32), window_size)
        o_a = _pad_seq(sub[NCMAPSS_OPS].to_numpy(dtype=np.float32), window_size)
        r_a = _pad_seq(sub["RUL"].to_numpy(dtype=np.float32), window_size)
        nw = len(s_a) - window_size + 1
        for i in range(nw):
            xs.append(s_a[i : i + window_size])
            ops.append(o_a[i : i + window_size])
            ys.append(r_a[i + window_size - 1])
            pi = max(0, i - DELTA_T)
            xps.append(s_a[pi : pi + window_size])
            opps.append(o_a[pi : pi + window_size])
            uids.append(int(u))
    return {
        "x": np.asarray(xs, dtype=np.float32), "op": np.asarray(ops, dtype=np.float32),
        "x_prev": np.asarray(xps, dtype=np.float32), "op_prev": np.asarray(opps, dtype=np.float32),
        "y": np.asarray(ys, dtype=np.float32), "unit": np.asarray(uids, dtype=np.int64),
    }


class WinDataset(Dataset):
    def __init__(self, d: Dict[str, np.ndarray]):
        self.d = {k: torch.from_numpy(v) for k, v in d.items()}
    def __len__(self): return len(self.d["y"])
    def __getitem__(self, i):
        return (self.d["x"][i], self.d["op"][i], self.d["y"][i],
                self.d["x_next"][i], self.d["op_next"][i], self.d["has_next"][i], self.d["dt"][i])


class OrderedQuantileHead(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 3))
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.net(h)
        q_med = raw[:, 0]
        return torch.stack([q_med - F.softplus(raw[:, 1]) - 1e-3, q_med, q_med + F.softplus(raw[:, 2]) + 1e-3], dim=-1)


class SoftGasLayer18(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float, use_gas_bias: bool, adj18: np.ndarray):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.use_gas_bias = use_gas_bias
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.d1 = nn.Dropout(dropout)
        self.d2 = nn.Dropout(dropout)
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.register_buffer("adj18", torch.from_numpy(adj18.astype(np.float32)))
        self.bias_scale = nn.Parameter(torch.zeros(nhead)) if use_gas_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.use_gas_bias and self.bias_scale is not None:
            logits = logits + self.bias_scale.view(1, self.nhead, 1, 1) * self.adj18.view(1, 1, T, T)
        attn = self.attn_drop(F.softmax(logits, dim=-1))
        out = self.out_proj(torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D))
        x = self.n1(x + self.d1(out))
        return self.n2(x + self.d2(self.ffn(x)))


class GasPathiTransformer18(nn.Module):
    def __init__(self, window_size: int = 15, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2, use_gas_bias: bool = True, adj18: Optional[np.ndarray] = None):
        super().__init__()
        if adj18 is None:
            adj18 = NCMAPSS_ADJ_18
        self.var_embed = nn.Sequential(nn.Linear(window_size, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.var_pos = nn.Parameter(torch.randn(1, 18, d_model) * 0.05)
        self.layers = nn.ModuleList([SoftGasLayer18(d_model, nhead, dropout, use_gas_bias, adj18) for _ in range(num_layers)])
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = OrderedQuantileHead(d_model * 2, dropout)

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, op], dim=-1).transpose(1, 2)  # (B, 18, W)
        h = self.var_embed(z) + self.var_pos
        for layer in self.layers:
            h = layer(h)
        w = F.softmax(self.pool_attn(h), dim=1)
        h_attn = (h * w).sum(dim=1)
        h_mean = h.mean(dim=1)
        return self.head(torch.cat([h_attn, h_mean], dim=-1))


class CausalTCNBlock(nn.Module):
    def __init__(self, ch: int, k: int, dil: int, drop: float):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(ch, ch, k, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=dil)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(ch)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.c1(F.pad(x, (self.pad, 0)))))
        h = self.drop(F.gelu(self.c2(F.pad(h, (self.pad, 0)))))
        return self.norm((x + h).transpose(1, 2)).transpose(1, 2)


class ExtTCN18(nn.Module):
    def __init__(self, in_dim: int = 18, d_model: int = 64, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Conv1d(in_dim, d_model, 1)
        self.blocks = nn.Sequential(CausalTCNBlock(d_model, 3, 1, dropout), CausalTCNBlock(d_model, 3, 2, dropout), CausalTCNBlock(d_model, 3, 4, dropout))
        self.head = OrderedQuantileHead(d_model, dropout)
    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(torch.cat([x, op], dim=-1).transpose(1, 2)))
        return self.head(0.5 * h.mean(dim=-1) + 0.5 * h[:, :, -1])


@torch.no_grad()
def predict_np(model: nn.Module, x: np.ndarray, op: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x), 256):
        outs.append(model(torch.from_numpy(x[i:i+256]).to(device), torch.from_numpy(op[i:i+256]).to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0)


def solve_equal_width_half(medians: np.ndarray, target_mpiw: float) -> float:
    med = np.clip(medians, 0.0, None)
    lo, hi = 0.0, max(200.0, target_mpiw * 2.0)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        w = float(np.mean((med + mid) - np.clip(med - mid, 0.0, None)))
        if w < target_mpiw:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate_ncmapss_full(y: np.ndarray, lo: np.ndarray, med: np.ndarray, hi: np.ndarray, uids: np.ndarray) -> Dict[str, float]:
    diff = med - y
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    score = float(np.mean(np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)))  # mean NASA score
    cov = (y >= lo) & (y <= hi)
    widths = hi - lo
    winkler = widths + 20.0 * np.maximum(lo - y, 0.0) + 20.0 * np.maximum(y - hi, 0.0)
    late_depth = np.maximum(0.0, lo - y)
    k_tail = max(1, int(math.ceil(0.05 * len(late_depth))))
    late_cvar5 = float(np.mean(np.sort(late_depth)[-k_tail:]))
    crit = y <= 20.0

    # Trajectory physical regularity per test engine
    rises, drops, steps = 0, 0, 0
    for u in np.unique(uids):
        m = med[uids == u]
        if len(m) > DELTA_T:
            d = m[DELTA_T:] - m[:-DELTA_T]
            rises += int(np.sum(d > 1.0))
            drops += int(np.sum(-d > DELTA_T + 1.0))
            steps += len(d)
    denom = max(1, steps)
    return {
        "RMSE": rmse, "Mean_NASA_Score": score,
        "Rise_MVR": float(rises / denom), "Rate_Env_VR": float((rises + drops) / denom),
        "PICP_90": float(np.mean(cov)), "MPIW_90": float(np.mean(widths)),
        "Winkler_90": float(np.mean(winkler)), "Late_Warn_Rate": float(np.mean(y < lo)),
        "Late_CVaR_5pct": late_cvar5,
        "Crit20_PICP": float(np.mean(cov[crit])) if crit.any() else float("nan"),
        "Crit20_Late_Warn": float(np.mean(y[crit] < lo[crit])) if crit.any() else float("nan"),
    }


MODEL_SPECS = {
    "Ext_TCN":         {"type": "tcn",  "gas_bias": False, "phys": False, "rand_topo": False},
    "A0_iTransformer": {"type": "itrf", "gas_bias": False, "phys": False, "rand_topo": False},
    "A1_SoftGasBias":  {"type": "itrf", "gas_bias": True,  "phys": False, "rand_topo": False},
    "A1_RandTopo":     {"type": "itrf", "gas_bias": True,  "phys": False, "rand_topo": True},
    "A3_TwoSidedPhys": {"type": "itrf", "gas_bias": False, "phys": True,  "rand_topo": False},
    "A5_NoFiLM":       {"type": "itrf", "gas_bias": True,  "phys": True,  "rand_topo": False},
}


def run_ncmapss_dataset(ds_name: str, h5_path: str, out_dir: str, seeds: Tuple[int, ...], epochs: int, window_size: int, device: torch.device) -> List[Dict[str, object]]:
    print(f"\n=== Loading N-CMAPSS {ds_name} from {h5_path} ===", flush=True)
    dev_raw, test_raw = load_ncmapss_h5_cycle_level(h5_path)
    dev_units = sorted(dev_raw["unit"].unique().tolist())
    test_units = sorted(test_raw["unit"].unique().tolist())
    print(f"  {ds_name}: dev_units={dev_units} ({len(dev_raw)} cycles), test_units={test_units} ({len(test_raw)} cycles)", flush=True)

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(dev_units).tolist()
        # Engine-level split on dev_units: 1-2 val/cal engines, rest train
        n_val = max(1, int(round(len(perm) * 0.2)))
        n_cal = max(1, int(round(len(perm) * 0.2)))
        val_u = perm[:n_val]
        cal_u = perm[n_val : n_val + n_cal]
        tr_u = perm[n_val + n_cal :]

        # Training-only scaling
        op_sc = StandardScaler()
        s_sc = StandardScaler()
        tr_df = dev_raw[dev_raw["unit"].isin(tr_u)].copy()
        val_df = dev_raw[dev_raw["unit"].isin(val_u)].copy()
        cal_df = dev_raw[dev_raw["unit"].isin(cal_u)].copy()
        te_df = test_raw.copy()

        tr_df[NCMAPSS_OPS] = np.clip(op_sc.fit_transform(tr_df[NCMAPSS_OPS].values), -6, 6)
        tr_df[NCMAPSS_SENSORS] = np.clip(s_sc.fit_transform(tr_df[NCMAPSS_SENSORS].values), -6, 6)
        for df_ in (val_df, cal_df, te_df):
            df_[NCMAPSS_OPS] = np.clip(op_sc.transform(df_[NCMAPSS_OPS].values), -6, 6)
            df_[NCMAPSS_SENSORS] = np.clip(s_sc.transform(df_[NCMAPSS_SENSORS].values), -6, 6)

        tr_win = build_windows_paired(tr_df, tr_u, window_size)
        val_eval = build_eval_windows(val_df, val_u, window_size)
        cal_eval = build_eval_windows(cal_df, cal_u, window_size)
        te_eval = build_eval_windows(te_df, test_units, window_size)

        rand14, _ = rewire_degree_preserving(NCMAPSS_ADJ_14, seed=seed)
        rand18 = expand_14_to_18(rand14)

        # Shared init for iTransformer variants
        seed_everything(seed)
        base_state = {k: v.detach().cpu().clone() for k, v in GasPathiTransformer18(window_size, 64, 4, 2, 0.2, False, NCMAPSS_ADJ_18).state_dict().items()}

        for mname, spec in MODEL_SPECS.items():
            seed_everything(seed)
            if spec["type"] == "tcn":
                model = ExtTCN18(18, 64, 0.2).to(device)
            else:
                adj18 = rand18 if spec["rand_topo"] else NCMAPSS_ADJ_18
                model = GasPathiTransformer18(window_size, 64, 4, 2, 0.2, bool(spec["gas_bias"]), adj18).to(device)
                cur = model.state_dict()
                for k, v in base_state.items():
                    if k in cur and "adj18" not in k:
                        cur[k].copy_(v)
                model.load_state_dict(cur)

            ds = WinDataset(tr_win)
            g_dl = torch.Generator().manual_seed(seed + 2026)
            loader = DataLoader(ds, batch_size=32, shuffle=True, generator=g_dl)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            quantiles = (0.03, 0.50, 0.93)

            best = {"comp": float("inf"), "ep": 0, "state": None}
            t0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                torch.manual_seed(seed * 1000 + ep)
                for xb, ob, yb, xnb, onb, hnb, dtb in loader:
                    xb, ob, yb = xb.to(device), ob.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    if spec["phys"]:
                        rng_s = torch.get_rng_state()
                        preds = model(xb, ob)
                        torch.set_rng_state(rng_s)
                        preds_n = model(xnb.to(device), onb.to(device))
                    else:
                        preds = model(xb, ob)
                        preds_n = None
                    pin = sum(torch.maximum(q * (yb - preds[:, i]), (q - 1.0) * (yb - preds[:, i])).mean() for i, q in enumerate(quantiles)) / 3.0
                    loss = pin + 0.15 * F.smooth_l1_loss(preds[:, 1], yb)
                    if spec["phys"] and preds_n is not None:
                        hnb_d, dtb_d = hnb.to(device), dtb.to(device)
                        loss = loss + 0.40 * (F.relu(preds_n[:, 1] - preds[:, 1]) * hnb_d).mean()
                        loss = loss + 0.20 * (F.relu((preds[:, 1] - preds_n[:, 1]) - dtb_d) * hnb_d).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                vp = predict_np(model, val_eval["x"], val_eval["op"], device)
                vmed = np.clip(vp[:, 1], 0.0, None)
                vev = evaluate_ncmapss_full(val_eval["y"], np.clip(vp[:, 0], 0, None), vmed, np.clip(vp[:, 2], 0, None), val_eval["unit"])
                vcomp = vev["RMSE"] + VAL_COMP_BETA * vev["Rise_MVR"]
                if vcomp < best["comp"]:
                    best = {"comp": vcomp, "ep": ep, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

            train_sec = time.perf_counter() - t0
            model.load_state_dict(best["state"])

            # Calibrate on cal_eval (asymmetric upper CQR + lower shift/quantile) & evaluate on test_eval
            cal_p = predict_np(model, cal_eval["x"], cal_eval["op"], device)
            te_p = predict_np(model, te_eval["x"], te_eval["op"], device)
            s_hi = cal_eval["y"] - cal_p[:, 2]
            n_c = len(s_hi)
            k_hi = min(n_c, int(math.ceil((n_c + 1) * 0.93)))
            q_hi = float(np.sort(s_hi)[k_hi - 1])
            s_lo = cal_p[:, 0] - cal_eval["y"]
            k_lo = min(n_c, int(math.ceil((n_c + 1) * 0.97)))
            q_lo = max(0.0, float(np.sort(s_lo)[k_lo - 1]))

            med = np.clip(te_p[:, 1], 0.0, None)
            lo_asym = np.minimum(np.clip(te_p[:, 0] - q_lo, 0.0, None), med)
            hi_asym = np.maximum(np.clip(te_p[:, 2] + q_hi, 0.0, None), med)
            ev_asym = evaluate_ncmapss_full(te_eval["y"], lo_asym, med, hi_asym, te_eval["unit"])

            # Strictly equal-width symmetric comparison
            h_eq = solve_equal_width_half(med, ev_asym["MPIW_90"])
            lo_eq = np.clip(med - h_eq, 0.0, None)
            hi_eq = med + h_eq
            ev_eq = evaluate_ncmapss_full(te_eval["y"], lo_eq, med, hi_eq, te_eval["unit"])

            betas = []
            if hasattr(model, "layers"):
                for lyr in model.layers:
                    if getattr(lyr, "bias_scale", None) is not None:
                        betas.extend(lyr.bias_scale.detach().cpu().numpy().tolist())
            beta_mean = float(np.mean(betas)) if betas else float("nan")
            beta_max_abs = float(np.max(np.abs(betas))) if betas else float("nan")

            row = {
                "Dataset": ds_name, "Seed": seed, "Variant": mname, "Best_Epoch": best["ep"],
                "Train_Sec": round(train_sec, 2), "Beta_Mean": round(beta_mean, 4) if not math.isnan(beta_mean) else float("nan"),
                "Beta_MaxAbs": round(beta_max_abs, 4) if not math.isnan(beta_max_abs) else float("nan"),
                **ev_asym,
                "EqW_PICP_90": ev_eq["PICP_90"], "EqW_Late_Warn": ev_eq["Late_Warn_Rate"], "EqW_Late_CVaR": ev_eq["Late_CVaR_5pct"],
            }
            rows.append(row)
            print(f"  [{ds_name} s={seed}] {mname:16s} | RMSE={ev_asym['RMSE']:.3f} | Rise={ev_asym['Rise_MVR']:.3f} | PICP={ev_asym['PICP_90']:.3f} | LateW={ev_asym['Late_Warn_Rate']:.3f} (EqW={ev_eq['Late_Warn_Rate']:.3f}) | CVaR={ev_asym['Late_CVaR_5pct']:.2f} (EqW={ev_eq['Late_CVaR_5pct']:.2f}) | {train_sec:.1f}s", flush=True)

    return rows


def discover_h5(data_dir: str, pattern: str) -> str:
    roots = [data_dir] if data_dir else ["/kaggle/input", "."]
    for r in roots:
        if os.path.isdir(r):
            hits = glob.glob(os.path.join(r, "**", pattern), recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Could not find {pattern} under {roots}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="")
    p.add_argument("--output_dir", type=str, default="/kaggle/working/physcqr_gate6b_ncmapss")
    p.add_argument("--datasets", type=str, default="DS02,DS03")
    p.add_argument("--seeds", type=str, default="42,102,202,302,402")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--window_size", type=int, default=15)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    patterns = {"DS01": "N-CMAPSS_DS01*.h5", "DS02": "N-CMAPSS_DS02*.h5", "DS03": "N-CMAPSS_DS03*.h5"}

    t0 = time.perf_counter()
    all_rows = []
    for ds_name in ds_list:
        h5p = discover_h5(args.data_dir, patterns[ds_name])
        all_rows.extend(run_ncmapss_dataset(ds_name, h5p, args.output_dir, seeds, args.epochs, args.window_size, device))
        pd.DataFrame(all_rows).to_csv(os.path.join(args.output_dir, "gate6b_ncmapss_main.csv"), index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.output_dir, "gate6b_ncmapss_main.csv"), index=False)
    agg = df.groupby(["Dataset", "Variant"])[["RMSE", "Mean_NASA_Score", "Rise_MVR", "Rate_Env_VR", "PICP_90", "MPIW_90", "Late_Warn_Rate", "Late_CVaR_5pct", "EqW_Late_Warn", "EqW_Late_CVaR"]].agg(["mean", "std"]).round(4)
    print("\n=== GATE-6B N-CMAPSS SUMMARY ===")
    print(agg.to_string())

    manifest = {
        "version": "v6.2_gate6b_ncmapss",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "datasets": ds_list, "seeds": list(seeds), "epochs": args.epochs, "window_size": args.window_size,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    json.dump(manifest, open(os.path.join(args.output_dir, "gate6b_manifest.json"), "w"), indent=2)
    print(f"\n=== GATE-6B ALL DONE in {manifest['total_wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
