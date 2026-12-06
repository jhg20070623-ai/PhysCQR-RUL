"""
PhysCQR-RUL Gate-6A: Protocol-Matched External Strong Baselines on NASA C-MAPSS.

Strictly imports and reuses the frozen Gate-4 pipeline (physcqr_rul_v6_2_gate4.py,
SHA-256 c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7) so that
engine splits, training-only RegimeNormalizer, 25-epoch AdamW + CosineAnnealingLR
budget, DataLoader shuffle RNG, validation composite checkpoint selection (best_all),
Shift-Aware CRC calibration, and trajectory physics metrics are 100% identical to Gate-4.

External Baselines (4 representative PHM families, all with ordered 3-quantile heads):
1. Ext_BiLSTM     : 2-layer Bidirectional LSTM + temporal mean pooling
2. Ext_CNN1D_Attn : Multi-scale 1D-CNN (k=3,5) + 4-head temporal self-attention
3. Ext_TCN        : 3-block Dilated Causal TCN (dilation=1,2,4) with residual connections
4. Ext_PatchTST   : Patch-based Time-Series Transformer (patch=6, stride=3)
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure frozen Gate-4 module is importable from current dir or sibling gate4_10_variants
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (_HERE, os.path.join(os.path.dirname(_HERE), "gate4_10_variants")):
    if os.path.isfile(os.path.join(_cand, "physcqr_rul_v6_2_gate4.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import physcqr_rul_v6_2_gate4 as g4


class OrderedQuantileHead(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.net(h)
        q_med = raw[:, 0]
        q_lo = q_med - F.softplus(raw[:, 1]) - 1e-3
        q_hi = q_med + F.softplus(raw[:, 2]) + 1e-3
        return torch.stack([q_lo, q_med, q_hi], dim=-1)


class ExtBiLSTM(nn.Module):
    def __init__(self, in_dim: int = 17, d_model: int = 64, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.lstm = nn.LSTM(
            input_size=d_model, hidden_size=d_model // 2, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = OrderedQuantileHead(d_model, dropout)

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, op], dim=-1)  # (B, W, 17)
        h, _ = self.lstm(self.in_proj(z))
        h = self.norm(h).mean(dim=1)
        return self.head(h)


class ExtCNN1DAttn(nn.Module):
    def __init__(self, in_dim: int = 17, d_model: int = 64, nhead: int = 4, dropout: float = 0.2):
        super().__init__()
        half = d_model // 2
        self.conv3 = nn.Conv1d(in_dim, half, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_dim, d_model - half, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.head = OrderedQuantileHead(d_model, dropout)

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, op], dim=-1).transpose(1, 2)  # (B, 17, W)
        c = torch.cat([F.gelu(self.conv3(z)), F.gelu(self.conv5(z))], dim=1).transpose(1, 2)  # (B, W, D)
        h = self.norm1(self.drop(c))
        a_out, _ = self.attn(h, h, h)
        h = self.norm2(h + self.drop(a_out))
        h = self.norm3(h + self.drop(self.ffn(h)))
        return self.head(h.mean(dim=1))


class CausalTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, W)
        h = F.gelu(self.conv1(F.pad(x, (self.pad, 0))))
        h = self.drop(h)
        h = F.gelu(self.conv2(F.pad(h, (self.pad, 0))))
        h = self.drop(h)
        out = (x + h).transpose(1, 2)
        return self.norm(out).transpose(1, 2)


class ExtTCN(nn.Module):
    def __init__(self, in_dim: int = 17, d_model: int = 64, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Conv1d(in_dim, d_model, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalTCNBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            CausalTCNBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            CausalTCNBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.head = OrderedQuantileHead(d_model, dropout)

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, op], dim=-1).transpose(1, 2)  # (B, 17, W)
        h = self.blocks(self.stem(z))  # (B, D, W)
        pooled = 0.5 * h.mean(dim=-1) + 0.5 * h[:, :, -1]
        return self.head(pooled)


class ExtPatchTST(nn.Module):
    def __init__(
        self,
        in_dim: int = 17,
        window_size: int = 30,
        patch_len: int = 6,
        stride: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (window_size - patch_len) // stride + 1
        self.patch_embed = nn.Sequential(
            nn.Linear(patch_len * in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = OrderedQuantileHead(d_model, dropout)

    def forward(self, x: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, op], dim=-1)  # (B, W, 17)
        patches = z.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, 17, L)
        B, P, C, L = patches.shape
        tok = self.patch_embed(patches.reshape(B, P, C * L)) + self.pos_emb
        h = self.encoder(tok).mean(dim=1)
        return self.head(h)


EXT_MODELS = ("Ext_BiLSTM", "Ext_CNN1D_Attn", "Ext_TCN", "Ext_PatchTST")


def build_external_model(name: str, cfg: g4.Config, seed: int) -> nn.Module:
    g4.seed_everything(seed)
    if name == "Ext_BiLSTM":
        return ExtBiLSTM(17, cfg.d_model, cfg.dropout)
    if name == "Ext_CNN1D_Attn":
        return ExtCNN1DAttn(17, cfg.d_model, cfg.nhead, cfg.dropout)
    if name == "Ext_TCN":
        return ExtTCN(17, cfg.d_model, cfg.dropout)
    if name == "Ext_PatchTST":
        return ExtPatchTST(17, cfg.window_size, 6, 3, cfg.d_model, cfg.nhead, cfg.num_layers, cfg.dropout)
    raise ValueError(f"Unknown external model: {name}")


def train_external_baseline(
    model: nn.Module,
    tr_win: Dict[str, np.ndarray],
    val_ep: Dict[str, np.ndarray],
    val_df: pd.DataFrame,
    val_units: np.ndarray,
    cfg: g4.Config,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    total_epochs = cfg.epochs_stage1 + cfg.epochs_stage2
    quantiles = (cfg.alpha_lower_global, 0.50, 1.0 - max(1e-4, cfg.alpha - cfg.alpha_lower_global))

    ds = g4.CMAPSSDataset(tr_win)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed + 2026)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=dl_gen)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-5)

    best_all = {"comp": float("inf"), "ep": 0, "state": None, "val_rmse": float("nan"), "val_rise": float("nan")}
    epoch_logs = []
    t0 = time.perf_counter()

    for ep in range(1, total_epochs + 1):
        model.train()
        tr_loss_sum, n_batches = 0.0, 0
        torch.manual_seed(seed * 1000 + ep)

        for xb, ob, yb, _xnb, _onb, _hnb, _dtb in loader:
            xb, ob, yb = xb.to(device), ob.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            preds = model(xb, ob)
            loss = g4.compute_total_loss(
                preds, yb, quantiles,
                use_phys_loss=False,
                use_asym=False,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        sched.step()
        val_preds = g4.predict_arrays(model, val_ep["x"], val_ep["op"], device)
        val_pt = g4.evaluate_point_metrics(val_ep["y"], np.clip(val_preds[:, 1], 0.0, None))
        val_rise, val_revr = g4.evaluate_validation_trajectory_physics(model, val_df, val_units, cfg.window_size, device)
        val_comp = val_pt["RMSE"] + g4.VAL_COMPOSITE_BETA * val_rise

        epoch_logs.append({
            "epoch": ep,
            "train_loss": tr_loss_sum / max(1, n_batches),
            "val_RMSE": val_pt["RMSE"],
            "val_Score": val_pt["NASA_Score"],
            "val_Rise_MVR": val_rise,
            "val_Rate_Env_VR": val_revr,
            "val_Composite": val_comp,
            "lr": float(opt.param_groups[0]["lr"]),
        })
        if val_comp < best_all["comp"]:
            best_all = {
                "comp": val_comp,
                "ep": ep,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "val_rmse": val_pt["RMSE"],
                "val_rise": val_rise,
            }

    return {
        "best_all": best_all,
        "epoch_logs": epoch_logs,
        "train_sec": float(time.perf_counter() - t0),
    }


def run_subset_seed_external(
    data_dir: str,
    subset: str,
    seed: int,
    models_to_run: Tuple[str, ...],
    cfg: g4.Config,
    device: torch.device,
) -> Dict[str, object]:
    out_dir = cfg.output_dir
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    pred_dir = os.path.join(out_dir, "predictions")
    log_dir = os.path.join(out_dir, "logs")
    for d in (out_dir, ckpt_dir, pred_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    train_df_raw, test_df_raw, rul_test_cap, rul_test_uncap = g4.load_cmapss_subset(data_dir, subset, cfg.rul_cap)
    # Identical engine-level split to Gate-4
    tr_units, val_units, cal_units = g4.split_engines(train_df_raw, seed, cfg.val_ratio, cfg.cal_ratio, cfg.min_calibration_engines)

    split_rows = (
        [{"unit": int(u), "split": "train"} for u in tr_units]
        + [{"unit": int(u), "split": "val"} for u in val_units]
        + [{"unit": int(u), "split": "cal"} for u in cal_units]
    )
    pd.DataFrame(split_rows).to_csv(os.path.join(out_dir, f"split_manifest_{subset}_seed{seed}.csv"), index=False)

    n_clusters = g4.SUBSET_CLUSTERS.get(subset, 1)
    norm = g4.RegimeNormalizer(n_clusters=n_clusters, seed=seed)
    tr_df_norm = norm.fit_transform(train_df_raw[train_df_raw["unit"].isin(tr_units)])
    val_df_norm = norm.transform(train_df_raw[train_df_raw["unit"].isin(val_units)])
    cal_df_norm = norm.transform(train_df_raw[train_df_raw["unit"].isin(cal_units)])
    test_df_norm = norm.transform(test_df_raw)

    tr_win = g4.build_training_windows(tr_df_norm, tr_units, cfg.window_size)
    val_ep = g4.build_engine_endpoint_windows(val_df_norm, val_units, cfg.window_size, protocol="inductive", seed=seed + 11, rul_cap=cfg.rul_cap)
    cal_ind = g4.build_engine_endpoint_windows(cal_df_norm, cal_units, cfg.window_size, protocol="inductive", seed=seed + 22, rul_cap=cfg.rul_cap)
    test_lens = test_df_raw.groupby("unit")["cycle"].max().to_numpy(dtype=int)
    cal_trans = g4.build_engine_endpoint_windows(cal_df_norm, cal_units, cfg.window_size, protocol="transductive", target_cycles=test_lens, seed=seed + 33, rul_cap=cfg.rul_cap)
    test_ep = g4.build_test_last_windows(test_df_norm, rul_test_cap, rul_test_uncap, cfg.window_size)

    table1_path = os.path.join(out_dir, "table1_external_baselines_main.csv")
    table_uq_path = os.path.join(out_dir, "table2_external_uq_methods.csv")

    for mname in models_to_run:
        print(f"\n[{subset} | seed={seed}] Running external baseline: {mname} ...", flush=True)
        model = build_external_model(mname, cfg, seed).to(device)
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        best_ckpt = os.path.join(ckpt_dir, f"{subset}_seed{seed}_{mname}_best.pt")
        meta_ckpt = os.path.join(ckpt_dir, f"{subset}_seed{seed}_{mname}_meta.json")
        if cfg.resume and os.path.exists(best_ckpt) and os.path.exists(meta_ckpt):
            print(f"  -> Resuming from {best_ckpt}", flush=True)
            m_info = json.load(open(meta_ckpt))
            tr_res = {
                "best_all": {
                    "state": torch.load(best_ckpt, map_location="cpu", weights_only=True),
                    "ep": m_info["best_ep"],
                    "val_rmse": m_info["val_rmse"],
                    "val_rise": m_info["val_rise"],
                    "comp": m_info["val_comp"],
                },
                "train_sec": m_info["train_sec"],
            }
        else:
            tr_res = train_external_baseline(model, tr_win, val_ep, val_df_norm, val_units, cfg, seed, device)
            torch.save(tr_res["best_all"]["state"], best_ckpt)
            pd.DataFrame(tr_res["epoch_logs"]).to_csv(os.path.join(log_dir, f"{subset}_seed{seed}_{mname}_epoch_log.csv"), index=False)
            with open(meta_ckpt, "w") as f:
                json.dump({
                    "best_ep": tr_res["best_all"]["ep"],
                    "val_rmse": tr_res["best_all"]["val_rmse"],
                    "val_rise": tr_res["best_all"]["val_rise"],
                    "val_comp": tr_res["best_all"]["comp"],
                    "train_sec": tr_res["train_sec"],
                    "n_params": n_params,
                }, f, indent=2)

        ev_pkg = g4.evaluate_checkpoint_full(
            model, tr_res["best_all"]["state"], tr_win, val_ep, cal_ind, cal_trans,
            test_ep, test_df_norm, rul_test_cap, cfg, device, use_mc25=False,
        )

        # Save per-engine predictions
        pd.DataFrame({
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
        }).to_csv(os.path.join(pred_dir, f"{subset}_seed{seed}_{mname}_test_predictions.csv"), index=False)

        row1 = {
            "Subset": subset,
            "Seed": seed,
            "Variant": mname,
            "N_Params": n_params,
            "Train_Sec": round(tr_res["train_sec"], 2),
            "Extra_Fwd_Passes": 0,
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
        g4._upsert_csv_row(table1_path, row1, ["Subset", "Seed", "Variant"])

        # Also log raw_qr, sym_cqr, and shift_plus_crc under Inductive calibration
        for uq_meth in ("raw_qr", "sym_cqr", "shift_plus_crc"):
            lo_u, med_u, hi_u, info_u = g4.calibrate_intervals_detailed(
                ev_pkg["cal_ind_preds"], cal_ind["y"], ev_pkg["te_preds"], method=uq_meth,
                alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
                cal_regimes=cal_ind["regime"], test_regimes=test_ep["regime"],
                cal_shift=ev_pkg["cal_ind_shift"], test_shift=ev_pkg["te_shift"],
                shift_scale=ev_pkg["shift_scale"],
                gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
                crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
            )
            ev_u = g4.evaluate_all_metrics(test_ep["y"], lo_u, med_u, hi_u, y_true_uncap=test_ep["y_uncap"], alpha=cfg.alpha)
            g4._upsert_csv_row(
                table_uq_path,
                {
                    "Subset": subset, "Seed": seed, "Variant": mname,
                    "Protocol": "Inductive", "Method": uq_meth,
                    "CRC_Lambda": info_u["CRC_Lambda"], "Feasible": info_u["Feasible"],
                    **ev_u,
                },
                ["Subset", "Seed", "Variant", "Protocol", "Method"],
            )

        print(
            f"  Done {mname}: Ep={tr_res['best_all']['ep']} | RMSE_cap={ev_pkg['metrics_ind']['RMSE_cap']:.3f} | "
            f"Score={ev_pkg['metrics_ind']['Score_cap']:.1f} | Rise_MVR={ev_pkg['traj']['Rise_MVR']:.3f} | "
            f"REVR={ev_pkg['traj']['Rate_Env_VR']:.3f} | PICP={ev_pkg['metrics_ind']['PICP_90']:.3f} | "
            f"MPIW={ev_pkg['metrics_ind']['MPIW_90']:.2f} | {tr_res['train_sec']:.1f}s",
            flush=True,
        )

    return {
        "subset": subset,
        "seed": seed,
        "n_train_engines": int(len(tr_units)),
        "n_val_engines": int(len(val_units)),
        "n_cal_engines": int(len(cal_units)),
        "n_test_engines": int(len(test_ep["unit"])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PhysCQR-RUL Gate-6A External Baselines Runner")
    p.add_argument("--data_dir", type=str, default="")
    p.add_argument("--output_dir", type=str, default="/kaggle/working/physcqr_gate6a_outputs")
    p.add_argument("--subsets", type=str, default="FD001")
    p.add_argument("--seeds", type=str, default="42,102,202,302,402")
    p.add_argument("--models", type=str, default=",".join(EXT_MODELS))
    p.add_argument("--epochs_stage1", type=int, default=20)
    p.add_argument("--epochs_stage2", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--no_resume", action="store_true")
    args = p.parse_args()

    cfg = g4.Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        subsets=tuple(s.strip() for s in args.subsets.split(",") if s.strip()),
        seeds=tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()),
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        run_uq_and_guard=False,
        run_mc25_supplement=False,
        resume=not args.no_resume,
    )
    models_to_run = tuple(m.strip() for m in args.models.split(",") if m.strip())

    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = g4.discover_cmapss_dir(cfg.data_dir)
    print(f"=== PhysCQR-RUL Gate-6A External Baselines | device={device} | data_dir={data_dir} ===", flush=True)

    t0 = time.perf_counter()
    summaries = []
    for sub in cfg.subsets:
        for seed in cfg.seeds:
            summaries.append(run_subset_seed_external(data_dir, sub, seed, models_to_run, cfg, device))

    manifest = {
        "version": "v6.2_gate6a_external_baselines",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate4_module_sha256": g4.sha256_file(g4.__file__),
        "gate6a_source_sha256": g4.sha256_file(__file__),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "models": list(models_to_run),
        "subsets": list(cfg.subsets),
        "seeds": list(cfg.seeds),
        "runs": summaries,
    }
    with open(os.path.join(cfg.output_dir, "gate6a_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n=== GATE-6A ALL DONE in {manifest['total_wall_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
