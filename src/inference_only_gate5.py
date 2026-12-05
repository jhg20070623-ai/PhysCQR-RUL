# -*- coding: utf-8 -*-
"""Gate-5: strictly inference-only audit for frozen PhysCQR-RUL Gate-4.
No optimizer, training loop, checkpoint write, or Gate-4 artifact mutation is permitted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2")
CODE_DIR = ROOT / "gate4_10_variants"
SOURCE = CODE_DIR / "physcqr_rul_v6_2_gate4.py"
DATA_DIR = ROOT / "cmapss_data" / "CMaps"
OUT_DIR = ROOT / "gate5_inference_only_20261204"
EXPECTED_SOURCE_SHA = "c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7"
SEEDS = (42, 102, 202, 302, 402)
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
PAIRS = (("FD001", "FD002"), ("FD001", "FD003"), ("FD003", "FD004"))
VARIANTS = ("A0_iTransformer", "A5_GasBias_FiLM_Phys")
ARCHIVES = {
    "FD001": CODE_DIR / "kaggle_output_FD001_final" / "physcqr_v6_2_gate4_FD001.zip",
    "FD002": CODE_DIR / "kaggle_output_FD002_live" / "physcqr_v6_2_gate4_FD002.zip",
    "FD003": CODE_DIR / "kaggle_output_FD003_v2" / "physcqr_v6_2_gate4_FD003.zip",
    "FD004": CODE_DIR / "kaggle_output_FD004_v2" / "physcqr_v6_2_gate4_FD004.zip",
}

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def find_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [n for n in zf.namelist() if n.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one archive member ending {suffix!r}; found {len(matches)}")
    return matches[0]

def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, mode="a", header=not path.exists(), encoding="utf-8-sig")

def load_module():
    spec = importlib.util.spec_from_file_location("physcqr_gate4_frozen", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import frozen Gate-4 source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        raise RuntimeError("Gate-5 hard stop: training / Gate-4 runner invocation is forbidden")
    module.train_variant = forbidden
    module.run_subset_seed = forbidden
    module.main = forbidden
    return module

def preflight_bundles() -> dict:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    actual_sha = sha256_file(SOURCE)
    if actual_sha != EXPECTED_SOURCE_SHA:
        raise RuntimeError(f"Frozen Gate-4 source hash mismatch: {actual_sha}")
    bundles = {}
    for subset in SUBSETS:
        archive = ARCHIVES[subset]
        if not archive.is_file():
            raise FileNotFoundError(archive)
        zf = zipfile.ZipFile(archive, "r")
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure in {archive.name}: {bad}")
        manifest_name = find_member(zf, "run_manifest.json")
        manifest = json.loads(zf.read(manifest_name).decode("utf-8"))
        if manifest.get("source_sha256") != EXPECTED_SOURCE_SHA:
            raise RuntimeError(f"{subset}: archived source hash differs from frozen source")
        if tuple(manifest.get("config", {}).get("seeds", [])) != SEEDS:
            raise RuntimeError(f"{subset}: seed protocol mismatch in run manifest")
        for seed in SEEDS:
            split_name = find_member(zf, f"split_manifest_{subset}_seed{seed}.csv")
            for variant in VARIANTS:
                find_member(zf, f"checkpoints/{subset}_seed{seed}_{variant}_best.pt")
                find_member(zf, f"checkpoints/{subset}_seed{seed}_{variant}_meta.json")
            for suffix in (
                f"checkpoints/{subset}_seed{seed}_A5_GasBias_FiLM_Phys_stage1.pt",
                f"checkpoints/{subset}_seed{seed}_A5_GasBias_FiLM_Phys_stage2.pt",
                f"checkpoints/{subset}_seed{seed}_A5_GasBias_FiLM_Phys_last.pt",
            ):
                find_member(zf, suffix)
            split = pd.read_csv(io.BytesIO(zf.read(split_name)))
            if list(split.columns) != ["unit", "split"] or split["unit"].duplicated().any():
                raise RuntimeError(f"{subset}/seed{seed}: malformed split manifest")
            if set(split["split"].astype(str)) != {"train", "val", "cal"}:
                raise RuntimeError(f"{subset}/seed{seed}: split labels incomplete")
        bundles[subset] = {
            "zip": zf,
            "manifest": manifest,
            "archive_path": str(archive),
            "archive_sha256": sha256_file(archive),
        }
        print(f"[PREFLIGHT PASS] {subset}: CRC OK; 5 split manifests; A0/A5 best + A5 stage checkpoints OK", flush=True)
    for name in ("train_FD001.txt", "train_FD002.txt", "train_FD003.txt", "train_FD004.txt",
                 "test_FD001.txt", "test_FD002.txt", "test_FD003.txt", "test_FD004.txt",
                 "RUL_FD001.txt", "RUL_FD002.txt", "RUL_FD003.txt", "RUL_FD004.txt"):
        if not (DATA_DIR / name).is_file():
            raise FileNotFoundError(DATA_DIR / name)
    return bundles

def read_target_test_only(mod, subset: str):
    # Target-domain train files are deliberately never opened in cross-domain evaluation.
    test_df = pd.read_csv(DATA_DIR / f"test_{subset}.txt", sep=r"\s+", header=None, names=mod.ALL_COLS)
    rul_uncap = pd.read_csv(DATA_DIR / f"RUL_{subset}.txt", sep=r"\s+", header=None,
                            names=["RUL"])["RUL"].to_numpy(dtype=np.float32)
    rul_cap = np.clip(rul_uncap, 0.0, 125.0).astype(np.float32)
    if len(test_df["unit"].unique()) != len(rul_uncap):
        raise RuntimeError(f"{subset}: test unit / RUL label length mismatch")
    return test_df, rul_cap, rul_uncap

def read_split_units(bundle: dict, subset: str, seed: int, train_df_raw: pd.DataFrame):
    member = find_member(bundle["zip"], f"split_manifest_{subset}_seed{seed}.csv")
    frame = pd.read_csv(io.BytesIO(bundle["zip"].read(member)))
    units = {}
    for label in ("train", "val", "cal"):
        units[label] = np.sort(frame.loc[frame["split"] == label, "unit"].to_numpy(dtype=np.int64))
    all_units = set(train_df_raw["unit"].unique().astype(int).tolist())
    union = set(np.concatenate([units["train"], units["val"], units["cal"]]).astype(int).tolist())
    if union != all_units:
        raise RuntimeError(f"{subset}/seed{seed}: split manifest does not partition source train engines")
    if sum(len(v) for v in units.values()) != len(union):
        raise RuntimeError(f"{subset}/seed{seed}: overlapping split units")
    return units, sha256_bytes(bundle["zip"].read(member))

def build_source_context(mod, cfg, bundle: dict, subset: str, seed: int, device):
    train_df_raw, source_test_raw, rul_cap, rul_uncap = mod.load_cmapss_subset(
        str(DATA_DIR), subset, cfg.rul_cap
    )
    units, split_sha = read_split_units(bundle, subset, seed, train_df_raw)
    norm = mod.RegimeNormalizer(n_clusters=mod.SUBSET_CLUSTERS[subset], seed=seed)
    tr_df = norm.fit_transform(train_df_raw[train_df_raw["unit"].isin(units["train"])])
    val_df = norm.transform(train_df_raw[train_df_raw["unit"].isin(units["val"])])
    cal_df = norm.transform(train_df_raw[train_df_raw["unit"].isin(units["cal"])])
    source_test_norm = norm.transform(source_test_raw)
    tr_win = mod.build_training_windows(tr_df, units["train"], cfg.window_size)
    val_ep = mod.build_engine_endpoint_windows(
        val_df, units["val"], cfg.window_size, protocol="inductive",
        seed=seed + 11, rul_cap=cfg.rul_cap
    )
    cal_ind = mod.build_engine_endpoint_windows(
        cal_df, units["cal"], cfg.window_size, protocol="inductive",
        seed=seed + 22, rul_cap=cfg.rul_cap
    )
    source_test_lens = source_test_raw.groupby("unit")["cycle"].max().to_numpy(dtype=int)
    cal_trans = mod.build_engine_endpoint_windows(
        cal_df, units["cal"], cfg.window_size, protocol="transductive",
        target_cycles=source_test_lens, seed=seed + 33, rul_cap=cfg.rul_cap
    )
    test_ep = mod.build_test_last_windows(
        source_test_norm, rul_cap, rul_uncap, cfg.window_size
    )
    return {
        "train_df_raw": train_df_raw, "source_test_raw": source_test_raw, "norm": norm,
        "units": units, "split_sha256": split_sha, "tr_win": tr_win, "val_ep": val_ep,
        "cal_ind": cal_ind, "cal_trans": cal_trans, "test_ep": test_ep,
        "source_test_norm": source_test_norm, "rul_cap": rul_cap, "rul_uncap": rul_uncap,
    }

def load_frozen_model(mod, cfg, bundle: dict, subset: str, seed: int,
                      variant: str, shared_state, device):
    suffix = f"checkpoints/{subset}_seed{seed}_{variant}_best.pt"
    raw = bundle["zip"].read(find_member(bundle["zip"], suffix))
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    model, init_diff = mod.build_variant_model(
        variant, cfg, shared_state, mod.GAS_PATH_ADJ_17, seed=seed
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, state, sha256_bytes(raw), init_diff

def transform_target_with_clip_audit(norm, target_df_raw, mod):
    # Exact RegimeNormalizer.transform semantics, with pre-clip values retained for audit.
    df = target_df_raw.copy()
    op_scaled = norm.op_scaler.transform(df[mod.OP_COLS].to_numpy(dtype=np.float32))
    df[mod.OP_COLS] = op_scaled
    regimes = norm.km.predict(op_scaled) if norm.km is not None else np.zeros(len(df), dtype=int)
    df["regime"] = regimes
    raw_sensors = df[mod.ACTIVE_SENSORS].to_numpy(dtype=np.float32)
    standardized = raw_sensors.copy()
    for regime in np.unique(regimes):
        mask = regimes == regime
        scaler = norm.sensor_scalers.get(int(regime), norm.global_scaler)
        standardized[mask] = scaler.transform(raw_sensors[mask])
    clipped_mask = (standardized < -6.0) | (standardized > 6.0)
    per_sensor = []
    for j, sensor in enumerate(mod.ACTIVE_SENSORS):
        per_sensor.append({
            "Sensor": sensor, "Clipped_Count": int(clipped_mask[:, j].sum()),
            "Total_Values": int(len(clipped_mask)),
            "Clipped_Fraction": float(clipped_mask[:, j].mean()),
        })
    unit_any = pd.DataFrame({
        "unit": df["unit"].to_numpy(),
        "any_clipped": clipped_mask.any(axis=1),
    }).groupby("unit")["any_clipped"].any()
    df[mod.ACTIVE_SENSORS] = np.clip(standardized, -6.0, 6.0)
    audit = {
        "Clipped_Value_Count": int(clipped_mask.sum()),
        "Total_Sensor_Values": int(clipped_mask.size),
        "Clipped_Value_Fraction": float(clipped_mask.mean()),
        "Units_With_Any_Clip": int(unit_any.sum()),
        "Total_Target_Units": int(len(unit_any)),
        "Unit_Any_Clip_Fraction": float(unit_any.mean()),
        "Per_Sensor": per_sensor,
        "Target_Regime_Counts": {str(int(k)): int(v) for k, v in
                                 pd.Series(regimes).value_counts().sort_index().items()},
    }
    return df, audit

def distribution_stats(values: np.ndarray, prefix: str) -> dict:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        f"{prefix}_Mean": float(np.mean(x)),
        f"{prefix}_Median": float(np.median(x)),
        f"{prefix}_SD": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        f"{prefix}_P90": float(np.quantile(x, 0.90)),
        f"{prefix}_P95": float(np.quantile(x, 0.95)),
        f"{prefix}_P99": float(np.quantile(x, 0.99)),
        f"{prefix}_Max": float(np.max(x)),
        f"{prefix}_Nonzero_Fraction": float(np.mean(x > 0)),
        f"{prefix}_Saturated_At_3_Fraction": float(np.mean(x >= (3.0 - 1e-8))),
    }

def run_cross_domain_model(mod, cfg, source: str, target: str, seed: int,
                           variant: str, model, source_ctx: dict,
                           target_ep: dict, clip_audit: dict, out_dir: Path):
    model.eval()
    probe, shift_scale = mod.fit_shift_probe_and_scale(
        model, source_ctx["tr_win"], source_ctx["val_ep"], torch.device("cpu"), use_mc25=False
    )
    cal = source_ctx["cal_ind"]
    cal_preds = mod.predict_arrays(model, cal["x"], cal["op"], torch.device("cpu"))
    cal_prev = mod.predict_arrays(model, cal["x_prev"], cal["op_prev"], torch.device("cpu"))[:, 1]
    cal_shift = probe.score(cal["x"], cal_prev, cal_preds[:, 1])
    te = target_ep
    target_preds = mod.predict_arrays(model, te["x"], te["op"], torch.device("cpu"))
    target_prev = mod.predict_arrays(model, te["x_prev"], te["op_prev"], torch.device("cpu"))[:, 1]
    target_shift = probe.score(te["x"], target_prev, target_preds[:, 1])
    shift_stats = distribution_stats(target_shift, "Target_Shift")
    cal_shift_stats = distribution_stats(cal_shift, "Source_Cal_Shift")
    methods = ("raw_qr", "shift_only", "crc_only", "shift_plus_crc")
    metric_rows = []
    prediction_frames = []
    for method in methods:
        lo, med, hi, info = mod.calibrate_intervals_detailed(
            cal_preds, cal["y"], target_preds, method=method,
            alpha=cfg.alpha, alpha_lower_global=cfg.alpha_lower_global,
            cal_regimes=cal["regime"], test_regimes=te["regime"],
            cal_shift=cal_shift, test_shift=target_shift, shift_scale=shift_scale,
            gamma_lo=cfg.shift_gamma_lo, gamma_hi=cfg.shift_gamma_hi,
            crc_risk=cfg.crc_risk, crc_tau=cfg.crc_tau,
        )
        metrics = mod.evaluate_all_metrics(
            te["y"], lo, med, hi, y_true_uncap=te["y_uncap"], alpha=cfg.alpha
        )
        metric_rows.append({
            "Source": source, "Target": target, "Seed": seed, "Model": variant,
            "Method": method, "N_Source_Cal": int(len(cal["y"])),
            "N_Target_Engines": int(len(te["y"])),
            "CRC_Risk_Target": cfg.crc_risk,
            "CRC_Lambda": info["CRC_Lambda"], "CRC_Bound": info["CRC_Bound"],
            "Upper_q_hi": info["Upper_q_hi"], "Feasible": info["Feasible"],
            "PostHoc_Diagnostic_Only": info["PostHoc_Diagnostic_Only"],
            "Cal_Target_MPIW": info["Cal_Target_MPIW"],
            "Shift_Scale": float(shift_scale),
            **shift_stats, **cal_shift_stats, **metrics,
        })
        prediction_frames.append(pd.DataFrame({
            "Source": source, "Target": target, "Seed": seed, "Model": variant,
            "Method": method, "unit": te["unit"], "regime": te["regime"],
            "y_true_cap": te["y"], "y_true_uncap": te["y_uncap"],
            "q_lo_raw": target_preds[:, 0], "q_med": med, "q_hi_raw": target_preds[:, 2],
            "interval_lo": lo, "interval_hi": hi, "shift_score": target_shift,
        }))
    diagnostics = {
        "Source": source, "Target": target, "Seed": seed, "Model": variant,
        "N_Target_Engines": int(len(te["y"])),
        "Shift_Scale": float(shift_scale),
        **shift_stats, **cal_shift_stats,
        "Clipped_Value_Count": clip_audit["Clipped_Value_Count"],
        "Total_Sensor_Values": clip_audit["Total_Sensor_Values"],
        "Clipped_Value_Fraction": clip_audit["Clipped_Value_Fraction"],
        "Units_With_Any_Clip": clip_audit["Units_With_Any_Clip"],
        "Total_Target_Units": clip_audit["Total_Target_Units"],
        "Unit_Any_Clip_Fraction": clip_audit["Unit_Any_Clip_Fraction"],
        "Target_Regime_Counts": json.dumps(clip_audit["Target_Regime_Counts"], sort_keys=True),
        "Per_Sensor_Clip_Fractions": json.dumps(
            {r["Sensor"]: r["Clipped_Fraction"] for r in clip_audit["Per_Sensor"]},
            sort_keys=True
        ),
    }
    append_rows(out_dir / "gate5_cross_domain_metrics.csv", metric_rows)
    append_rows(out_dir / "gate5_shift_and_clip_diagnostics.csv", [diagnostics])
    if prediction_frames:
        append_rows(out_dir / "cross_domain_predictions.csv",
                    pd.concat(prediction_frames, ignore_index=True).to_dict("records"))
    return metric_rows, diagnostics

def main():
    start = time.perf_counter()
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing Gate-5 output directory: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod = load_module()
    cfg = mod.Config(
        data_dir=str(DATA_DIR), output_dir=str(OUT_DIR),
        subsets=SUBSETS, seeds=SEEDS,
        run_uq_and_guard=True, run_mc25_supplement=False,
        resume=False, force_cpu=True,
    )
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cpu")
    bundles = preflight_bundles()
    all_split_records = []
    checkpoint_hashes = {}
    uq_total = guard_total = cross_total = 0
    print("[GATE-5] inference-only protocol; device=cpu; training calls hard-blocked", flush=True)
    print("[GATE-5] source data:", DATA_DIR, flush=True)
    for subset in SUBSETS:
        bundle = bundles[subset]
        for seed in SEEDS:
            print(f"\n[IN-DOMAIN] {subset} seed={seed}: restoring exact Gate-4 split", flush=True)
            ctx = build_source_context(mod, cfg, bundle, subset, seed, device)
            all_split_records.append({
                "Subset": subset, "Seed": seed,
                "N_Train_Engines": int(len(ctx["units"]["train"])),
                "N_Val_Engines": int(len(ctx["units"]["val"])),
                "N_Cal_Engines": int(len(ctx["units"]["cal"])),
                "Split_Manifest_SHA256": ctx["split_sha256"],
            })
            shared = mod.build_shared_init_template(cfg, seed=seed)
            models = {}
            states = {}
            for variant in VARIANTS:
                model, state, ck_sha, init_diff = load_frozen_model(
                    mod, cfg, bundle, subset, seed, variant, shared, device
                )
                models[variant] = model
                states[variant] = state
                checkpoint_hashes[f"{subset}|{seed}|{variant}"] = ck_sha
                if init_diff != 0.0:
                    raise RuntimeError(f"{subset}/{seed}/{variant}: shared-init audit mismatch")
            # Full UQ decomposition and sequence-level Guard audit: A5 only.
            a5 = models["A5_GasBias_FiLM_Phys"]
            eval_pkg = mod.evaluate_checkpoint_full(
                a5, states["A5_GasBias_FiLM_Phys"],
                ctx["tr_win"], ctx["val_ep"], ctx["cal_ind"], ctx["cal_trans"],
                ctx["test_ep"], ctx["source_test_norm"], ctx["rul_cap"],
                cfg, device, use_mc25=False,
            )
            uq_rows = mod.run_a5_uq_decomposition_and_sensitivity(
                subset, seed, eval_pkg, ctx["cal_ind"], ctx["cal_trans"], ctx["test_ep"], cfg
            )
            guard_rows = mod.run_a5_sequence_fault_audit(
                subset, seed, a5, states["A5_GasBias_FiLM_Phys"],
                ctx["source_test_norm"], ctx["rul_cap"], ctx["rul_uncap"],
                ctx["cal_ind"], eval_pkg, cfg, device,
            )
            append_rows(OUT_DIR / "gate5_a5_uq_decomposition.csv", uq_rows)
            append_rows(OUT_DIR / "gate5_a5_sensor_guard.csv", guard_rows)
            uq_total += len(uq_rows)
            guard_total += len(guard_rows)
            print(f"[IN-DOMAIN PASS] {subset} seed={seed}: UQ={len(uq_rows)} rows; Guard={len(guard_rows)} rows", flush=True)

            # Cross-domain: target train files are not read; only target test covariates + final RUL labels.
            for src, target in PAIRS:
                if src != subset:
                    continue
                target_raw, target_cap, target_uncap = read_target_test_only(mod, target)
                target_norm, clip_audit = transform_target_with_clip_audit(ctx["norm"], target_raw, mod)
                target_ep = mod.build_test_last_windows(
                    target_norm, target_cap, target_uncap, cfg.window_size
                )
                print(f"[CROSS-DOMAIN] {src}->{target} seed={seed}: "
                      f"clip={clip_audit['Clipped_Value_Fraction']:.6f}", flush=True)
                for variant in VARIANTS:
                    metric_rows, diag = run_cross_domain_model(
                        mod, cfg, src, target, seed, variant, models[variant],
                        ctx, target_ep, clip_audit, OUT_DIR
                    )
                    cross_total += len(metric_rows)
                    print(f"  {variant}: {len(metric_rows)} methods; "
                          f"shift P90={diag['Target_Shift_P90']:.4f}; "
                          f"clip={diag['Clipped_Value_Fraction']:.6f}", flush=True)
                clip_rows = []
                for item in clip_audit["Per_Sensor"]:
                    clip_rows.append({
                        "Source": src, "Target": target, "Seed": seed,
                        **item,
                    })
                append_rows(OUT_DIR / "gate5_clip_by_sensor.csv", clip_rows)
    # Integrity and expected-row checks.
    uq_df = pd.read_csv(OUT_DIR / "gate5_a5_uq_decomposition.csv")
    guard_df = pd.read_csv(OUT_DIR / "gate5_a5_sensor_guard.csv")
    cross_df = pd.read_csv(OUT_DIR / "gate5_cross_domain_metrics.csv")
    diag_df = pd.read_csv(OUT_DIR / "gate5_shift_and_clip_diagnostics.csv")
    clip_df = pd.read_csv(OUT_DIR / "gate5_clip_by_sensor.csv")
    expected = {
        "uq_rows": 4 * 5 * 28,
        "guard_rows": 4 * 5 * 7,
        "cross_metric_rows": 3 * 5 * 2 * 4,
        "cross_diagnostic_rows": 3 * 5 * 2,
        "clip_sensor_rows": 3 * 5 * 14,
    }
    actual = {
        "uq_rows": len(uq_df), "guard_rows": len(guard_df),
        "cross_metric_rows": len(cross_df), "cross_diagnostic_rows": len(diag_df),
        "clip_sensor_rows": len(clip_df),
    }
    if actual != expected:
        raise RuntimeError(f"Gate-5 row-count audit failed: expected={expected}; actual={actual}")
    if cross_df.duplicated(["Source", "Target", "Seed", "Model", "Method"]).any():
        raise RuntimeError("Duplicate cross-domain metric keys")
    if diag_df.duplicated(["Source", "Target", "Seed", "Model"]).any():
        raise RuntimeError("Duplicate cross-domain diagnostic keys")
    if uq_df["PostHoc_Diagnostic_Only"].astype(str).str.lower().eq("true").sum() == 0:
        raise RuntimeError("Expected post-hoc diagnostic rows were not explicitly flagged")
    manifest = {
        "gate": "Gate-5 inference-only final supplement",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "source_file": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "source_data_dir": str(DATA_DIR),
        "source_data_license": "Kaggle dataset behrad3d/nasa-cmaps (CC0-1.0)",
        "training_calls_blocked": True,
        "training_executed": False,
        "optimizer_created": False,
        "gate4_archives_modified": False,
        "gate4_archives": {
            s: {"path": b["archive_path"], "sha256": b["archive_sha256"],
                "source_sha256": b["manifest"]["source_sha256"]}
            for s, b in bundles.items()
        },
        "checkpoint_sha256": checkpoint_hashes,
        "seeds": list(SEEDS),
        "subsets": list(SUBSETS),
        "cross_domain_pairs": [list(p) for p in PAIRS],
        "split_restoration": all_split_records,
        "expected_row_counts": expected,
        "actual_row_counts": actual,
        "protocol": {
            "normalizer_fit": "source-domain train units from exact Gate-4 split_manifest only",
            "shift_probe_fit": "source-domain train windows and source-domain validation endpoints only",
            "calibration": "source-domain calibration units from exact Gate-4 split_manifest only",
            "target_train_used_for_cross_domain_fitting": False,
            "target_train_access_note": "A subset's train file is opened only when that subset is separately processed as an in-domain source for its own UQ/Guard audit; it is never used for another source's cross-domain fitting, calibration, or prediction.",
            "target_labels_used_for": "final evaluation metrics only",
            "target_transform": "source-fitted op scaler, source-fitted KMeans and source sensor scalers; [-6,6] clipping audited before clipping",
            "cross_domain_methods": ["raw_qr", "shift_only", "crc_only", "shift_plus_crc"],
            "uq_guard_model": "A5_GasBias_FiLM_Phys",
            "uq_protocols": ["Inductive", "Transductive"],
            "sensor_faults": ["clean", "spike_15", "drift_20", "dropout_20"],
            "mc25": False,
            "checkpoint_selection": "Gate-4 best_all checkpoints loaded unchanged; no test-based selection",
        },
        "elapsed_sec": round(time.perf_counter() - start, 2),
    }
    (OUT_DIR / "gate5_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[GATE-5 COMPLETE] all row-count and duplicate-key checks passed", flush=True)
    print(json.dumps({"output_dir": str(OUT_DIR), "counts": actual,
                      "elapsed_sec": manifest["elapsed_sec"]}, indent=2), flush=True)

if __name__ == "__main__":
    main()
