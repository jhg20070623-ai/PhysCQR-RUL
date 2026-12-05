from pathlib import Path
import zipfile, json, io, hashlib, sys
import pandas as pd
import numpy as np

BASE=Path(r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\gate4_10_variants")
OUT=Path(r"C:\Users\jiang\Desktop\PhysCQR_RUL_v6_2\paper_analysis_gate4_20261204")
OUT.mkdir(parents=True,exist_ok=True)
EXPECTED_SHA="c8e62e042a9e277de19f6d85f3a3339ae0b706f7177516af9671331e22fe6cc7"
SEEDS=[42,102,202,302,402]
VARIANTS=["A0_iTransformer","A1_SoftGasBias","A1_RandTopo","A2_RegimeFiLM","A3_TwoSidedPhys","A4_GasBias_FiLM","A5_GasBias_FiLM_Phys","A5_NoFiLM","A6_Full_AsymFT","A7_RandomTopology"]
ARCHIVES={
"FD001":BASE/"kaggle_output_FD001_final"/"physcqr_v6_2_gate4_FD001.zip",
"FD002":BASE/"kaggle_output_FD002_live"/"physcqr_v6_2_gate4_FD002.zip",
"FD003":BASE/"kaggle_output_FD003_v2"/"physcqr_v6_2_gate4_FD003.zip",
"FD004":BASE/"kaggle_output_FD004_v2"/"physcqr_v6_2_gate4_FD004.zip"}
CORE=["RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90","Late_Warn_Rate","Late_CVaR_5pct","Crit_PICP_90","Crit_Late_Warn","Train_Sec","Inf_ms_per_eng","Best_Epoch"]
ERRORS=[]; AUDIT={}; TABLES={}; MANIFESTS={}; STAGES=[]
for subset,zpath in ARCHIVES.items():
    if not zpath.exists():
        ERRORS.append(f"{subset}: missing archive {zpath}"); continue
    with zipfile.ZipFile(zpath) as z:
        bad=z.testzip(); names=z.namelist()
        if bad: ERRORS.append(f"{subset}: ZIP CRC error {bad}")
        mf=json.loads(z.read("run_manifest.json"))
        df=pd.read_csv(io.BytesIO(z.read("table1_ablation_main.csv")))
        t1b=pd.read_csv(io.BytesIO(z.read("table1b_a5_vs_a6_stage_matched.csv")))
        t1c=pd.read_csv(io.BytesIO(z.read("table1c_a5_vs_a5_no_film_stage_matched.csv")))
        t4=pd.read_csv(io.BytesIO(z.read("table4_regime_subgroups.csv"))) if "table4_regime_subgroups.csv" in names else None
        t5=pd.read_csv(io.BytesIO(z.read("table5_gas_bias_weights.csv"))) if "table5_gas_bias_weights.csv" in names else None
        count=lambda p,s:sum(n.startswith(p) and n.endswith(s) for n in names)
        counts={"zip_entries":len(names),"predictions":count("predictions/","_test_predictions.csv"),"epoch_logs":count("logs/","_epoch_log.csv"),"best_checkpoints":count("checkpoints/","_best.pt"),"checkpoint_meta":count("checkpoints/","_meta.json"),"table4_rows":len(t4) if t4 is not None else None,"table5_rows":len(t5) if t5 is not None else None,"zip_bytes":zpath.stat().st_size,"zip_sha256":hashlib.sha256(zpath.read_bytes()).hexdigest()}
        cfg=mf.get("config",{})
        seeds=sorted(df.Seed.astype(int).unique().tolist()); variants=sorted(df.Variant.astype(str).unique().tolist())
        if len(df)!=50: ERRORS.append(f"{subset}: main rows {len(df)} != 50")
        if seeds!=SEEDS: ERRORS.append(f"{subset}: seed set mismatch {seeds}")
        if variants!=sorted(VARIANTS): ERRORS.append(f"{subset}: variant set mismatch")
        if set(df.Subset.astype(str))!={subset}: ERRORS.append(f"{subset}: subset label mismatch")
        if df.duplicated(["Subset","Seed","Variant"]).any(): ERRORS.append(f"{subset}: duplicate main keys")
        if mf.get("source_sha256","").lower()!=EXPECTED_SHA: ERRORS.append(f"{subset}: source hash mismatch")
        if cfg.get("seeds")!=SEEDS or cfg.get("variants")!=["A0_iTransformer","A1_SoftGasBias","A2_RegimeFiLM","A3_TwoSidedPhys","A4_GasBias_FiLM","A5_GasBias_FiLM_Phys","A6_Full_AsymFT","A7_RandomTopology","A1_RandTopo","A5_NoFiLM"]: ERRORS.append(f"{subset}: manifest seeds/variants mismatch")
        if cfg.get("subsets")!=[subset]: ERRORS.append(f"{subset}: manifest subset mismatch")
        if cfg.get("force_cpu") is not True or cfg.get("epochs_stage1")!=20 or cfg.get("epochs_stage2")!=5: ERRORS.append(f"{subset}: CPU/epoch budget mismatch")
        if cfg.get("lambda_mono")!=0.4 or cfg.get("lambda_rate")!=0.2: ERRORS.append(f"{subset}: P3 weights mismatch")
        if cfg.get("run_uq_and_guard") is not False or cfg.get("run_mc25_supplement") is not False: ERRORS.append(f"{subset}: supplement flags mismatch")
        if len(t1b)!=40 or len(t1c)!=40: ERRORS.append(f"{subset}: stage table row count mismatch")
        expected_t4_rows=50*max(int(x.get("n_clusters",0)) for x in mf.get("runs",[]))
        if t4 is None or len(t4)!=expected_t4_rows: ERRORS.append(f"{subset}: Table4 rows {None if t4 is None else len(t4)} != expected {expected_t4_rows} from cluster count")
        if t5 is None or len(t5)!=400: ERRORS.append(f"{subset}: Table5 missing/wrong rows")
        for k in ["predictions","epoch_logs","best_checkpoints","checkpoint_meta"]:
            if counts[k]!=50: ERRORS.append(f"{subset}: {k} count {counts[k]} != 50")
        if df[CORE].isna().any().any(): ERRORS.append(f"{subset}: missing core metrics")
        if not df.PICP_90.between(0,1).all() or not df.Rise_MVR.between(0,1).all() or not df.Rate_Env_VR.between(0,1).all(): ERRORS.append(f"{subset}: metric out of [0,1]")
        if not df.Best_Epoch.between(1,25).all(): ERRORS.append(f"{subset}: Best_Epoch outside 1-25")
        if set(t1b.Subset.astype(str))!={subset} or set(t1c.Subset.astype(str))!={subset}: ERRORS.append(f"{subset}: stage table subset mismatch")
        for t,label in [(t1b,"A5_vs_A6"),(t1c,"A5_vs_A5_NoFiLM")]:
            t=t.copy(); t["Stage_Comparison"]=label; STAGES.append(t)
        stage_rules=sorted(set(t1b.Selection_Rule.astype(str))|set(t1c.Selection_Rule.astype(str)))
        AUDIT[subset]={"manifest_timestamp_utc":mf.get("timestamp_utc"),"runtime_sec":mf.get("total_wall_sec"),"source_sha256":mf.get("source_sha256"),"python_version":mf.get("python_version"),"torch_version":mf.get("torch_version"),"device":mf.get("device"),"cpu_count":mf.get("cpu_count"),"test_engines_per_seed":sorted(set(int(x.get("n_test_engines",0)) for x in mf.get("runs",[]))),"clusters_per_seed":sorted(set(int(x.get("n_clusters",0)) for x in mf.get("runs",[]))),"stage2_best_epoch_rows":int(df.Best_Epoch.gt(20).sum()),"stage_rules":stage_rules,"table1b_rows":len(t1b),"table1c_rows":len(t1c),**counts}
        df["Source_Archive"]=str(zpath); TABLES[subset]=df; MANIFESTS[subset]=mf

# Compare common configuration across all four subsets.
if len(MANIFESTS)==4:
    fields=["seeds","variants","window_size","rul_cap","batch_size","epochs_stage1","epochs_stage2","lr","weight_decay","d_model","nhead","num_layers","dropout","val_ratio","cal_ratio","min_calibration_engines","alpha","alpha_lower_global","crc_risk","crc_risk_grid","crc_tau","lambda_mono","lambda_rate","lambda_asym","shift_gamma_lo","shift_gamma_hi","mc_passes","run_uq_and_guard","run_mc25_supplement","force_cpu"]
    ref=MANIFESTS["FD001"]["config"]
    for s,m in MANIFESTS.items():
        diff=[f for f in fields if m["config"].get(f)!=ref.get(f)]
        if diff: ERRORS.append(f"{s}: common config differs: {diff}")

all_df=pd.concat([TABLES[s] for s in ["FD001","FD002","FD003","FD004"] if s in TABLES],ignore_index=True)
if len(all_df)!=200: ERRORS.append(f"combined rows {len(all_df)} != 200")
all_df.to_csv(OUT/"combined_gate4_main_200rows.csv",index=False,encoding="utf-8-sig")
metrics=["RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90","Late_Warn_Rate","Late_CVaR_5pct","Crit_PICP_90","Crit_Late_Warn","Train_Sec","Inf_ms_per_eng"]
summary=all_df.groupby(["Subset","Variant"])[metrics].agg(["mean","std","count"]).reset_index()
summary.columns=["_".join(str(x) for x in c if str(x)!="").strip("_") if isinstance(c,tuple) else c for c in summary.columns]
summary.to_csv(OUT/"subset_variant_mean_sd.csv",index=False,encoding="utf-8-sig")
submeans=all_df.groupby(["Subset","Variant"])[metrics].mean().reset_index()
macro=submeans.groupby("Variant")[metrics].agg(["mean","std","min","max"]).reset_index()
macro.columns=["_".join(str(x) for x in c if str(x)!="").strip("_") if isinstance(c,tuple) else c for c in macro.columns]
macro.to_csv(OUT/"macro_four_subset_summary.csv",index=False,encoding="utf-8-sig")

pairs=[("A5_GasBias_FiLM_Phys","A0_iTransformer","A5 vs A0 primary architecture contrast"),
("A1_SoftGasBias","A1_RandTopo","A1 pure topology control"),
("A5_NoFiLM","A5_GasBias_FiLM_Phys","FiLM removal within A5 family"),
("A3_TwoSidedPhys","A0_iTransformer","Two-sided physics vs baseline"),
("A5_GasBias_FiLM_Phys","A7_RandomTopology","Full architecture vs random-topology variant; not isolated topology"),
("A6_Full_AsymFT","A5_GasBias_FiLM_Phys","Asymmetric FT variant vs A5; not clean Stage-2 causal effect")]
paired=[]
for a,b,label in pairs:
    for metric in ["RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90"]:
        for s in ["FD001","FD002","FD003","FD004"]:
            p=all_df[all_df.Subset==s].pivot(index="Seed",columns="Variant",values=metric)
            delta=p[a]-p[b]; better=(delta>0) if metric=="PICP_90" else (delta<0)
            paired.append({"Comparison":label,"A":a,"B":b,"Subset":s,"Metric":metric,"Delta_A_minus_B_mean":delta.mean(),"Delta_A_minus_B_median":delta.median(),"Delta_A_minus_B_SD":delta.std(ddof=1),"A_wins_of_5":int(better.sum()),"Seed_deltas":json.dumps({str(k):round(float(v),6) for k,v in delta.items()})})
        # equal-weight macro across four subsets, with total seed wins out of 20
        ds=[]; wins=0
        for s in ["FD001","FD002","FD003","FD004"]:
            p=all_df[all_df.Subset==s].pivot(index="Seed",columns="Variant",values=metric); delta=p[a]-p[b]
            ds.append(delta.mean()); wins+=int(((delta>0) if metric=="PICP_90" else (delta<0)).sum())
        paired.append({"Comparison":label,"A":a,"B":b,"Subset":"MACRO_4_SUBSETS","Metric":metric,"Delta_A_minus_B_mean":float(np.mean(ds)),"Delta_A_minus_B_median":float(np.median(ds)),"Delta_A_minus_B_SD":float(np.std(ds,ddof=1)),"A_wins_of_5":wins,"Seed_deltas":"Equal-weight mean of four subset paired means; wins total across 20 subset-seed pairs"})
paired_df=pd.DataFrame(paired)
paired_df.to_csv(OUT/"paired_seed_contrasts.csv",index=False,encoding="utf-8-sig")

stage=pd.concat(STAGES,ignore_index=True)
stage.to_csv(OUT/"stage_matched_diagnostics_320rows.csv",index=False,encoding="utf-8-sig")
stage_summary=stage.groupby(["Subset","Stage_Comparison","Variant","Selection_Rule"])[["Selected_Epoch","RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90"]].agg(["mean","std","count"]).reset_index()
stage_summary.columns=["_".join(str(x) for x in c if str(x)!="").strip("_") if isinstance(c,tuple) else c for c in stage_summary.columns]
stage_summary.to_csv(OUT/"stage_diagnostic_summary.csv",index=False,encoding="utf-8-sig")
perf=all_df.groupby(["Subset","Variant"])[["Train_Sec","Inf_ms_per_eng","N_Params","Extra_Fwd_Passes"]].agg(["mean","std"]).reset_index()
perf.columns=["_".join(str(x) for x in c if str(x)!="").strip("_") if isinstance(c,tuple) else c for c in perf.columns]
perf.to_csv(OUT/"compute_cost_summary.csv",index=False,encoding="utf-8-sig")

source=BASE/"physcqr_rul_v6_2_gate4.py"
local_sha=hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None
if local_sha and local_sha!=EXPECTED_SHA: ERRORS.append(f"local source SHA mismatch {local_sha}")
audit={"audit_date":"2026-12-04","expected_source_sha256":EXPECTED_SHA,"local_source_path":str(source),"local_source_sha256":local_sha,"all_subsets_same_training_config":len(MANIFESTS)==4 and not any("common config differs" in e for e in ERRORS),"subsets":AUDIT,"combined_rows":len(all_df),"combined_unique_keys":int(all_df[["Subset","Seed","Variant"]].drop_duplicates().shape[0]),"errors":ERRORS}
(OUT/"integrity_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")

def mean_sd(s,v,m,pct=False):
    x=all_df[(all_df.Subset==s)&(all_df.Variant==v)][m]; mu=x.mean(); sd=x.std(ddof=1)
    return f"{mu*100:.2f}% ± {sd*100:.2f}%" if pct else f"{mu:.3f} ± {sd:.3f}"
def avg(s,v,m): return float(all_df[(all_df.Subset==s)&(all_df.Variant==v)][m].mean())
lines=["# PhysCQR-RUL v6.2 Gate-4: four-subset, five-seed synthesis","",
"Analysis date: 2026-12-04. Scope: FD001-FD004; five seeds and ten variants per subset.","",
"## Executive summary","",
"- The four Gate-4 main tables contain 200 rows (4 subsets × 5 seeds × 10 variants), with unique subset/seed/variant keys.",
"- All four manifests use the same frozen source SHA-256 and the same main training configuration, including P3 physical weights and CPU execution.",
"- A5 remains the designated primary architecture under the approved protocol; its test performance is not uniformly superior across the four subsets.",
"- A5 improves both physical-violation metrics relative to A0 in all four subsets, while point accuracy and interval quality vary by subset.",
"- A3 reduces Rise_MVR and Rate_Env_VR in every subset, with an RMSE trade-off in FD003 and FD004.",
"- The clean A1 topology comparison is heterogeneous: A1_SoftGasBias is better on FD001, FD002 and FD004, but worse on FD003.",
"- A5_NoFiLM vs A5 is also subset-dependent; the results do not justify replacing the pre-designated A5 primary architecture based only on test results.","",
"## 1. Integrity and protocol","",
f"- Combined main rows: {len(all_df)}; unique keys: {all_df[['Subset','Seed','Variant']].drop_duplicates().shape[0]}.",
f"- Frozen source hash: {EXPECTED_SHA}; local source hash: {local_sha}.",
"- Seeds: 42, 102, 202, 302, 402. Ten variants. CPU-only.",
"- Training: Stage-1 20 epochs + Stage-2 5 epochs. Main checkpoint is best_all: minimum validation val_Composite over epochs 1-25.",
"- Protocol disclosure: the 2026-12-03 amendment was approved after FD001/FD002 test summaries had been reviewed and before FD003/FD004 runs. It is retrospective for FD001/FD002 and must not be described as original preregistration.",
"- Gate-4 main runs disabled the MC25 and UQ/Guard supplements; do not imply these are included in the Gate-4 main table.","",
"### Per-subset run and archive checks","",
"| Subset | Runtime (h) | Test engines/seed | Clusters | ZIP entries | Pred CSV | Epoch logs | Best ckpt | Meta JSON | Table 1B/1C |",
"|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for s,a in AUDIT.items():
    lines.append(f"| {s} | {a['runtime_sec']/3600:.2f} | {','.join(map(str,a['test_engines_per_seed']))} | {','.join(map(str,a['clusters_per_seed']))} | {a['zip_entries']} | {a['predictions']} | {a['epoch_logs']} | {a['best_checkpoints']} | {a['checkpoint_meta']} | {a['table1b_rows']}/{a['table1c_rows']} |")
lines += ["","## 2. Main results: mean ± sample SD by subset","",
"RMSE, NASA Score, MPIW and Winkler are lower-is-better; PICP is higher-is-better; Rise_MVR and Rate_Env_VR are lower-is-better. Values are five-seed mean ± sample SD.",""]
for s in ["FD001","FD002","FD003","FD004"]:
    lines += [f"### {s}","","| Variant | RMSE ↓ | NASA Score ↓ | Rise_MVR ↓ | Rate_Env_VR ↓ | PICP_90 ↑ | MPIW_90 ↓ | Winkler_90 ↓ |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VARIANTS:
        lines.append("| "+" | ".join([v,mean_sd(s,v,"RMSE_cap"),mean_sd(s,v,"Score_cap"),mean_sd(s,v,"Rise_MVR",True),mean_sd(s,v,"Rate_Env_VR",True),mean_sd(s,v,"PICP_90",True),mean_sd(s,v,"MPIW_90"),mean_sd(s,v,"Winkler_90")])+" |")
    lines.append("")
lines += ["## 3. Paired seed contrasts","",
"Delta is A minus B. For lower-is-better metrics, negative favors A; for PICP, positive favors A. Win counts are paired seed wins (n=5) for RMSE.","",
"| Comparison | Subset | ΔRMSE | RMSE wins | ΔScore | ΔRise (pp) | ΔRate (pp) | ΔPICP (pp) | ΔMPIW | ΔWinkler |",
"|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for a,b,label in pairs:
    for s in ["FD001","FD002","FD003","FD004"]:
        p=all_df[all_df.Subset==s].pivot(index="Seed",columns="Variant")
        dr=p["RMSE_cap"][a]-p["RMSE_cap"][b]; ds=p["Score_cap"][a]-p["Score_cap"][b]
        d1=p["Rise_MVR"][a]-p["Rise_MVR"][b]; d2=p["Rate_Env_VR"][a]-p["Rate_Env_VR"][b]
        dp=p["PICP_90"][a]-p["PICP_90"][b]; dw=p["MPIW_90"][a]-p["MPIW_90"][b]; dwi=p["Winkler_90"][a]-p["Winkler_90"][b]
        lines.append(f"| {label} | {s} | {dr.mean():+.3f} | {dr.median():+.3f} | {int((dr<0).sum())}/5 | {ds.mean():+.1f} | {d1.mean()*100:+.2f} | {d2.mean()*100:+.2f} | {dp.mean()*100:+.2f} | {dw.mean():+.2f} | {dwi.mean():+.2f} |")
lines += ["","## 4. Interpretation across subsets","","### A5 primary architecture vs A0 baseline",""]
for s in ["FD001","FD002","FD003","FD004"]:
    lines.append(f"- {s}: ΔRMSE {avg(s,'A5_GasBias_FiLM_Phys','RMSE_cap')-avg(s,'A0_iTransformer','RMSE_cap'):+.3f}; ΔNASA Score {avg(s,'A5_GasBias_FiLM_Phys','Score_cap')-avg(s,'A0_iTransformer','Score_cap'):+.1f}; ΔRise_MVR {(avg(s,'A5_GasBias_FiLM_Phys','Rise_MVR')-avg(s,'A0_iTransformer','Rise_MVR'))*100:+.2f} pp; ΔRate_Env_VR {(avg(s,'A5_GasBias_FiLM_Phys','Rate_Env_VR')-avg(s,'A0_iTransformer','Rate_Env_VR'))*100:+.2f} pp.")
lines += ["","Interpretation: A5 reduces both physical-violation rates in all four subsets, but improves capped RMSE only in FD001/FD002 and worsens it in FD003/FD004. NASA Score, interval width and Winkler also vary by subset. The defensible claim is a multi-objective trade-off with a consistent physical-regularity signal, not universal predictive superiority.",
"","### Pure topology control","","Use A1_SoftGasBias vs A1_RandTopo as the clean topology contrast. Its paired RMSE advantage is positive in FD001, FD002 and FD004, but reverses in FD003. Report subset heterogeneity and avoid a universal topology claim. A5 vs A7 is not an isolated topology test because the full variants differ in more than topology.",
"","### FiLM removal","","A5_NoFiLM vs A5 changes direction by subset and metric. FD002/FD003 favor removal on several measures, whereas FD001/FD004 show mixed or adverse effects. Do not replace the designated A5 primary model based solely on these test results.",
"","### Two-sided physics","","A3 vs A0 reduces Rise_MVR and Rate_Env_VR in all four subsets; RMSE improves slightly in FD001/FD002 but worsens in FD003/FD004. This is a cross-subset physical-smoothness signal with an explicit accuracy trade-off.",
"","## 5. Checkpoint selection and stage diagnostics","","- Main tables use best_all over epochs 1-25, selected only by validation val_Composite; test metrics are not used for within-run checkpoint selection.",
"- The amendment is retrospective for FD001/FD002 and prospective only relative to FD003/FD004 runs. Disclose this distinction in Methods / limitations.",
"- Stage-matched tables are restricted to the saved A5/A6 and A5/A5_NoFiLM comparisons; do not generalize stage sensitivity to other variants.",
"- Main-table rows selected at epochs 21-25: "+", ".join(f"{s}: {AUDIT[s]['stage2_best_epoch_rows']}/50" for s in ["FD001","FD002","FD003","FD004"])+".",
"","## 6. Limitations and manuscript safeguards","",
"1. Five seeds per subset provide robustness evidence but still leave uncertainty; show per-subset mean ± sample SD and paired seed deltas.",
"2. Test fleet sizes differ across subsets. Do not pool raw cycles or treat the equal-weight macro mean as a population-weighted estimate.",
"3. Interpret PICP, interval width and Winkler jointly; none alone establishes calibration quality.",
"4. Sim_PdM_Cost_Hypothetical is a hypothetical cost model, not observed maintenance savings.",
"5. Gate-4 main runs omit MC25 and UQ/Guard supplements. Report Gate-2/Gate-3 supplement results separately with their own protocol and split definitions.",
"6. Do not select a new architecture post hoc from test metrics. A5 remains the designated primary architecture; alternatives need independent confirmation.",
"","## 7. Integrity exceptions",""]
lines += ([f"- {e}" for e in ERRORS] if ERRORS else ["- None detected in the specified checks."])
lines += ["","## Reproducibility files","",
"- combined_gate4_main_200rows.csv",
"- subset_variant_mean_sd.csv",
"- macro_four_subset_summary.csv",
"- paired_seed_contrasts.csv",
"- stage_matched_diagnostics_320rows.csv and stage_diagnostic_summary.csv",
"- compute_cost_summary.csv",
"- integrity_audit.json"]
(OUT/"SCI_results_analysis_20261204.md").write_text("\n".join(lines),encoding="utf-8")

# Excel workbook
with pd.ExcelWriter(OUT/"Gate4_cross_subset_tables.xlsx",engine="openpyxl") as writer:
    all_df.to_excel(writer,sheet_name="Main_200",index=False)
    summary.to_excel(writer,sheet_name="Subset_Mean_SD",index=False)
    macro.to_excel(writer,sheet_name="Macro_4_Subsets",index=False)
    paired_df.to_excel(writer,sheet_name="Paired_Contrasts",index=False)
    stage.to_excel(writer,sheet_name="Stage_Diagnostics",index=False)
    stage_summary.to_excel(writer,sheet_name="Stage_Summary",index=False)
    perf.to_excel(writer,sheet_name="Compute_Cost",index=False)
    pd.DataFrame([{"Subset":s,**a} for s,a in AUDIT.items()]).to_excel(writer,sheet_name="Integrity_Audit",index=False)
from openpyxl import load_workbook
wb=load_workbook(OUT/"Gate4_cross_subset_tables.xlsx")
for ws in wb.worksheets:
    ws.freeze_panes="A2"; ws.auto_filter.ref=ws.dimensions
    for col in ws.columns:
        letter=col[0].column_letter
        mx=max((len(str(c.value)) if c.value is not None else 0) for c in col[:min(len(col),100)])
        ws.column_dimensions[letter].width=min(max(mx+2,12),34)
wb.save(OUT/"Gate4_cross_subset_tables.xlsx")

# Charts
try:
    import matplotlib.pyplot as plt
    order=["FD001","FD002","FD003","FD004"]; x=np.arange(4); w=.34
    for metric,title,ylabel,file in [
      ("RMSE_cap","A5 vs A0: capped RMSE by subset","Capped RMSE","fig1_A5_vs_A0_RMSE.png"),
      ("Rise_MVR","A5 vs A0: physical monotonicity violation by subset","Rise_MVR (%)","fig2_A5_vs_A0_RiseMVR.png"),
      ("Rate_Env_VR","A5 vs A0: rate-envelope violation by subset","Rate_Env_VR (%)","fig3_A5_vs_A0_RateEnvVR.png")]:
        fig,ax=plt.subplots(figsize=(9,5))
        a=[avg(s,"A0_iTransformer",metric)*(100 if metric!="RMSE_cap" else 1) for s in order]
        b=[avg(s,"A5_GasBias_FiLM_Phys",metric)*(100 if metric!="RMSE_cap" else 1) for s in order]
        ax.bar(x-w/2,a,w,label="A0 iTransformer"); ax.bar(x+w/2,b,w,label="A5 GasBias + FiLM + Physics")
        ax.set_xticks(x,order); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout()
        fig.savefig(OUT/file,dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); deltas=[]
    for s in order:
        p=all_df[all_df.Subset==s].pivot(index="Seed",columns="Variant",values="RMSE_cap")
        deltas.append(float((p["A1_SoftGasBias"]-p["A1_RandTopo"]).mean()))
    ax.axhline(0,linewidth=1); ax.bar(order,deltas)
    ax.set_ylabel("Paired ΔRMSE (A1 SoftGasBias − A1 RandTopo)")
    ax.set_title("Pure topology control: subset-dependent paired RMSE contrast"); ax.grid(axis="y",alpha=.25); fig.tight_layout()
    fig.savefig(OUT/"fig4_topology_paired_delta.png",dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for v,label in [("A0_iTransformer","A0"),("A5_GasBias_FiLM_Phys","A5"),("A5_NoFiLM","A5_NoFiLM"),("A3_TwoSidedPhys","A3")]:
        xx=[avg(s,v,"MPIW_90") for s in order]; yy=[avg(s,v,"PICP_90")*100 for s in order]
        ax.plot(xx,yy,marker="o",label=label)
        for i,s in enumerate(order): ax.annotate(s,(xx[i],yy[i]),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.set_xlabel("MPIW_90"); ax.set_ylabel("PICP_90 (%)"); ax.set_title("Coverage-width trade-off across subsets"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(OUT/"fig5_coverage_width_tradeoff.png",dpi=220); plt.close(fig)
except Exception as e:
    (OUT/"CHART_GENERATION_WARNING.txt").write_text(repr(e),encoding="utf-8")

print("OUTPUT_DIR",OUT)
print("AUDIT_ERRORS",json.dumps(ERRORS,ensure_ascii=False))
print("AUDIT",json.dumps(AUDIT,ensure_ascii=False))
print("MAIN_ROWS",len(all_df),"UNIQUE_KEYS",all_df[["Subset","Seed","Variant"]].drop_duplicates().shape[0])
print("A5_VS_A0")
for s in ["FD001","FD002","FD003","FD004"]:
    print(s,{m:round(avg(s,"A5_GasBias_FiLM_Phys",m)-avg(s,"A0_iTransformer",m),6) for m in ["RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90"]})
print("PURE_TOPOLOGY")
for s in ["FD001","FD002","FD003","FD004"]:
    p=all_df[all_df.Subset==s].pivot(index="Seed",columns="Variant",values="RMSE_cap")
    delta=p["A1_SoftGasBias"]-p["A1_RandTopo"]
    print(s,"mean_delta",round(delta.mean(),4),"wins",int((delta<0).sum()),"seed_deltas",delta.round(3).to_dict())
print("NO_FILM_VS_A5")
for s in ["FD001","FD002","FD003","FD004"]:
    print(s,{m:round(avg(s,"A5_NoFiLM",m)-avg(s,"A5_GasBias_FiLM_Phys",m),6) for m in ["RMSE_cap","Score_cap","Rise_MVR","Rate_Env_VR","PICP_90","MPIW_90","Winkler_90"]})
print("STAGE_RULES",stage.Selection_Rule.value_counts(dropna=False).to_dict())
print("REPORT",OUT/"SCI_results_analysis_20261204.md")
print("WORKBOOK",OUT/"Gate4_cross_subset_tables.xlsx")
