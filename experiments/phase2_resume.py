"""Resume Phase 2 after restart: train MF seeds 43/44 if missing,
evaluate all variants from checkpoints, ensemble + calibration."""
import sys, json
sys.path.insert(0, "src")
import numpy as np
import torch
from pathlib import Path
from pinn_api.mf import (MFNet, analytic_torch, load_snapshots, train_mf,
                         evaluate_field, TRAIN_STENOSIS, HELDOUT_STENOSIS)
from pinn_api.service import Predictor
from experiments.phase2_mf import COMMON, save_mf

train = load_snapshots("artifacts/cfd_snapshots.npz", TRAIN_STENOSIS)
held = load_snapshots("artifacts/cfd_heldout_snapshots.npz", HELDOUT_STENOSIS)
summ = json.load(open("artifacts/cfd_heldout_summary.json"))
peak = {float(k): v["peak_wss_rate_throat"] for k, v in summ["cases"].items()}

def load_mf(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mc = ck["mf_config"]
    net = MFNet(hidden=mc["hidden"], depth=mc["depth"], dropout=mc["dropout"],
                fourier_features=mc["fourier_features"],
                fourier_sigma=mc["fourier_sigma"],
                delta_scales=tuple(mc["delta_scales"]))
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net, ck.get("train_seconds")

results = {"heldout_stenosis": list(HELDOUT_STENOSIS),
           "train_stenosis": list(TRAIN_STENOSIS),
           "config": COMMON, "variants": {}}
results["variants"]["a_analytic"] = evaluate_field(
    lambda p: analytic_torch(p), held, peak)
v3 = Predictor("artifacts/model_v3_2026-12-27.pt"); v3.model.eval()
results["variants"]["v3_incumbent"] = evaluate_field(
    lambda p: v3.model(p), held, peak)

members = []
for name, variant, seed in [("b_data", "data", 42), ("c_physics", "physics", 42),
                            ("d_mf_seed42", "mf", 42), ("d_mf_seed43", "mf", 43),
                            ("d_mf_seed44", "mf", 44)]:
    path = Path(f"artifacts/model_mf_{name}.pt")
    if path.exists():
        model, secs = load_mf(path)
        print(name, "loaded checkpoint", flush=True)
    else:
        model, hist, secs = train_mf(variant, seed=seed, train_data=train,
                                     run_name=f"phase2-{name}", **COMMON)
        model.eval(); save_mf(model, path, variant, seed, secs)
    ev = evaluate_field(model, held, peak); ev["train_seconds"] = secs
    results["variants"][name] = ev
    print(name, ev["pooled"], "wss", ev["peak_wss_rel_err_mean"],
          "resid", ev["pde_residual_mse_physical"], flush=True)
    if variant == "mf":
        members.append(model)

def ens_mean(p):
    return torch.stack([m(p) for m in members]).mean(0)
results["variants"]["d_mf_ensemble3"] = evaluate_field(ens_mean, held, peak)
print("ensemble", results["variants"]["d_mf_ensemble3"]["pooled"], flush=True)

preds, trues = [], []
for s, (P, Y) in held.items():
    with torch.no_grad():
        ps = torch.stack([torch.cat([m(P[i:i+8192])
                                     for i in range(0, len(P), 8192)])
                          for m in members]).numpy()
    preds.append(ps); trues.append(Y.numpy())
ps = np.concatenate(preds, axis=1); true = np.concatenate(trues)
mean, sigma = ps.mean(0), ps.std(0)
mean[:, 2] -= mean[:, 2].mean() - true[:, 2].mean()
from scipy.stats import spearmanr
calib = {}
for j, c in enumerate("uvp"):
    err = np.abs(mean[:, j] - true[:, j])
    calib[c] = {"coverage_90pct": float(np.mean(err <= 1.645 * sigma[:, j])),
                "spearman_sigma_abserr": float(spearmanr(sigma[:, j], err).statistic),
                "mean_sigma_over_rmse": float(sigma[:, j].mean() /
                                              np.sqrt(np.mean(err ** 2)))}
results["ensemble_calibration"] = calib
results["calibrated"] = bool(all(
    0.8 <= calib[c]["coverage_90pct"] <= 0.97 and
    calib[c]["spearman_sigma_abserr"] > 0.3 for c in "uvp"))
print("calibration", calib, "calibrated", results["calibrated"], flush=True)
torch.save({"kind": "mf_ensemble",
            "members": [{"state_dict": m.state_dict(),
                         "mf_config": m.config_dict()} for m in members],
            "calibrated": results["calibrated"], "calibration": calib},
           "artifacts/model_mf_ensemble.pt")
json.dump(results, open("artifacts/phase2_mf_results.json", "w"), indent=2)
print("saved artifacts/phase2_mf_results.json")
