from pathlib import Path
import sys
import tempfile
import inspect

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import physcqr_rul_v6_2_gate4 as m

run_source = inspect.getsource(m.run_subset_seed)
assert run_source.index("best_ckpt_path =") < run_source.index('torch.save(tr_res["best_all"]["state"], best_ckpt_path)')
assert run_source.index("meta_ckpt_path =") < run_source.index('with open(meta_ckpt_path, "w")')
print("CHECKPOINT_PATH_SCOPE_PASS")

EXPECTED = [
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
]
assert list(m.VARIANT_SPECS.keys()) == EXPECTED
assert list(m.Config().variants) == EXPECTED

# Degree-preserving topology control must be different while preserving degree and edges.
rand14, diag = m.build_degree_preserving_random_adj_14x14(m.GAS_PATH_ADJ_14, seed=42)
assert diag["degree_exact_match"] == 1
assert diag["offdiag_hamming_diff"] > 0
assert np.array_equal(
    (m.GAS_PATH_ADJ_14 > 0.5).sum(axis=1),
    (rand14 > 0.5).sum(axis=1),
)
assert int(np.triu(m.GAS_PATH_ADJ_14, 1).sum()) == int(np.triu(rand14, 1).sum())
rand17 = m.expand_adjacency_14_to_17(rand14)

# Small CPU-only forward smoke test across all ten variants.
cfg = m.Config(d_model=16, nhead=4, num_layers=1, dropout=0.0)
shared = m.build_shared_init_template(cfg, seed=42)
models = {}
for name in EXPECTED:
    model, init_diff = m.build_variant_model(name, cfg, shared, rand17, seed=42)
    assert init_diff == 0.0, (name, init_diff)
    spec = m.VARIANT_SPECS[name]
    assert model.use_gas_bias == spec["gas_bias"]
    assert model.use_film == spec["film"]
    assert (model.film is not None) == spec["film"]
    expected_adj = rand17 if spec["rand_topo"] else m.GAS_PATH_ADJ_17
    assert np.array_equal(model.layers[0].adj17.detach().cpu().numpy(), expected_adj)
    model.eval()
    x = torch.randn(2, cfg.window_size, 14)
    op = torch.randn(2, cfg.window_size, 3)
    with torch.no_grad():
        y = model(x, op)
    assert tuple(y.shape) == (2, 3), (name, tuple(y.shape))
    assert torch.isfinite(y).all(), name
    models[name] = model

# A1 vs A1_RandTopo: same parameter initialization, only adjacency differs.
a1 = models["A1_SoftGasBias"].state_dict()
a1r = models["A1_RandTopo"].state_dict()
for key in a1:
    if "adj17" not in key:
        assert torch.equal(a1[key], a1r[key]), f"A1 topology control changed parameter {key}"
assert not torch.equal(
    models["A1_SoftGasBias"].layers[0].adj17,
    models["A1_RandTopo"].layers[0].adj17,
)

# A5_NoFiLM must retain GasBias + physics while removing only FiLM.
assert m.VARIANT_SPECS["A5_NoFiLM"] == {
    "gas_bias": True, "film": False, "phys": True, "asym_ft": False, "rand_topo": False
}
assert m.VARIANT_SPECS["A5_GasBias_FiLM_Phys"]["gas_bias"] is True
assert m.VARIANT_SPECS["A5_GasBias_FiLM_Phys"]["phys"] is True
assert m.VARIANT_SPECS["A5_GasBias_FiLM_Phys"]["film"] is True
a5 = models["A5_GasBias_FiLM_Phys"].state_dict()
a5n = models["A5_NoFiLM"].state_dict()
for key in a5n:
    if "adj17" not in key:
        assert torch.equal(a5[key], a5n[key]), f"A5_NoFiLM changed shared parameter {key}"

# Completed-variant resume reconstructs all stage records from saved files + epoch log.
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    ckpt = root / "checkpoints"
    logs = root / "logs"
    ckpt.mkdir()
    logs.mkdir()
    stem = "FD001_seed42_A5_NoFiLM"
    state = {"weight": torch.tensor([1.0])}
    torch.save(state, ckpt / f"{stem}_best.pt")
    torch.save(state, ckpt / f"{stem}_stage1.pt")
    torch.save(state, ckpt / f"{stem}_stage2.pt")
    torch.save(state, ckpt / f"{stem}_last.pt")
    (ckpt / f"{stem}_meta.json").write_text(
        '{"best_ep": 2, "val_rmse": 10.0, "val_rise": 0.1, "val_comp": 11.5, "train_sec": 12.0, "extra_fwd_passes": 4}',
        encoding="utf-8",
    )
    pd.DataFrame([
        {"epoch": 1, "stage": 1, "val_RMSE": 11.0, "val_Rise_MVR": 0.2, "val_Composite": 14.0},
        {"epoch": 2, "stage": 1, "val_RMSE": 10.0, "val_Rise_MVR": 0.1, "val_Composite": 11.5},
        {"epoch": 3, "stage": 2, "val_RMSE": 10.5, "val_Rise_MVR": 0.05, "val_Composite": 11.25},
        {"epoch": 4, "stage": 2, "val_RMSE": 10.7, "val_Rise_MVR": 0.06, "val_Composite": 11.6},
    ]).to_csv(logs / f"{stem}_epoch_log.csv", index=False)
    resumed = m.load_saved_training_result("A5_NoFiLM", "FD001", 42, str(ckpt), str(logs))
    assert resumed is not None
    assert resumed["best_stage1"]["ep"] == 2
    assert resumed["best_stage2"]["ep"] == 3
    assert resumed["last_ep"]["ep"] == 4
    assert resumed["best_all"]["ep"] == 2

print("SMOKE_TEST_PASS")
print(f"torch={torch.__version__}; variants={len(EXPECTED)}; topology={diag}")
