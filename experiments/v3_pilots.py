"""v3 ablation pilots: 2,500 steps each, evaluated on held-out seed 123.
Usage: PYTHONPATH=src .venv/bin/python experiments/v3_pilots.py [variant...]"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "src")
from pinn_api.config import Config
from pinn_api.train import train
from pinn_api.evaluate import evaluate

BASE = dict(epochs=2500)
VARIANTS = {
    "A_control_v2": {},
    "B_wide128": dict(hidden=128),
    "C_fourier32": dict(fourier_features=32, fourier_sigma=2.0),
    "D_wide_fourier": dict(hidden=128, fourier_features=32, fourier_sigma=2.0),
    "E_D_stratified": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                           stratified_sampling=True),
    "F_E_dropout02": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                          stratified_sampling=True, dropout=0.02),
    "G_E_physical": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                         stratified_sampling=True, physical_residual=True),
    "H_E_lbfgs100": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                         stratified_sampling=True, lbfgs_steps=100),
    "I_D_physical": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                         physical_residual=True),
    "J_G_dropout02": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                          stratified_sampling=True, physical_residual=True,
                          dropout=0.02),
    "K_G_pw003": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                      stratified_sampling=True, physical_residual=True,
                      physics_weight=0.003),
    "L_G_pw03": dict(hidden=128, fourier_features=32, fourier_sigma=2.0,
                     stratified_sampling=True, physical_residual=True,
                     physics_weight=0.03),
}
names = sys.argv[1:] or list(VARIANTS)
results = {}
for name in names:
    cfg = Config(**{**BASE, **VARIANTS[name]})
    out = Path(f"/tmp/pilot_{name}.pt")
    t0 = time.time()
    train(cfg, out, run_name=f"v3-pilot-{name}")
    r = evaluate(str(out), out_path=None)
    results[name] = {k: r[k] for k in
                     ("relative_l2_u", "relative_l2_v", "relative_l2_p",
                      "physics_residual_mse", "physics_residual_mse_physical")}
    results[name]["u_high_stenosis"] = r["stenosis_strata"]["stenosis_0.5-0.7"]["relative_l2_u"]
    results[name]["wall_seconds"] = round(time.time() - t0, 1)
    print(f"PILOT {name}: {json.dumps(results[name])}", flush=True)
Path("/tmp/v3_pilot_results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
