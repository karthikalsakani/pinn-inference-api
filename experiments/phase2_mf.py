"""Phase 2 MF ablation + seed ensemble (CFD-first plan).

Variants on held-out CFD (stenosis 0.375/0.625, unseen):
  (a) analytic only   (b) data-only correction
  (c) physics-only (PDE+BC)   (d) MF data+physics (3 seeds, ensemble)
Plus v3 PINN evaluated on the same held-out CFD for the serving
promotion decision. Writes artifacts/phase2_mf_results.json and
checkpoints artifacts/model_mf_{data,physics,mf_seed*}.pt;
ensemble checkpoint artifacts/model_mf_ensemble.pt.
Promotion to artifacts/model.pt is a separate, measured decision
(see README Phase 2) -- this script does not overwrite model.pt.
"""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
import torch
from pinn_api.mf import (MFNet, analytic_torch, load_snapshots, train_mf,
                         evaluate_field, TRAIN_STENOSIS, HELDOUT_STENOSIS)
from pinn_api.service import Predictor

STEPS = 4000
COMMON = dict(steps=STEPS, hidden=96, lr=3e-3, batch_data=512,
              batch_collocation=192, physics_weight=0.003,
              weight_decay=1e-4)

def save_mf(model, path, variant, seed, secs):
    torch.save({"kind": "mf", "variant": variant, "seed": seed,
                "state_dict": model.state_dict(),
                "mf_config": model.config_dict(),
                "train_seconds": secs}, path)

def main():
    train = load_snapshots("artifacts/cfd_snapshots.npz", TRAIN_STENOSIS)
    held = load_snapshots("artifacts/cfd_heldout_snapshots.npz",
                          HELDOUT_STENOSIS)
    summ = json.load(open("artifacts/cfd_heldout_summary.json"))
    peak = {float(k): v["peak_wss_rate_throat"]
            for k, v in summ["cases"].items()}
    results = {"heldout_stenosis": list(HELDOUT_STENOSIS),
               "train_stenosis": list(TRAIN_STENOSIS),
               "config": {k: v for k, v in COMMON.items()},
               "variants": {}}
    # (a) analytic only
    results["variants"]["a_analytic"] = evaluate_field(
        lambda p: analytic_torch(p), held, peak)
    print("a_analytic", results["variants"]["a_analytic"]["pooled"], flush=True)
    # v3 on held-out CFD (serving incumbent)
    v3 = Predictor("artifacts/model_v3_2026-12-27.pt")
    v3.model.eval()
    results["variants"]["v3_incumbent"] = evaluate_field(
        lambda p: v3.model(p), held, peak)
    print("v3", results["variants"]["v3_incumbent"]["pooled"], flush=True)

    members = []
    plan = [("b_data", "data", 42), ("c_physics", "physics", 42),
            ("d_mf_seed42", "mf", 42), ("d_mf_seed43", "mf", 43),
            ("d_mf_seed44", "mf", 44)]
    for name, variant, seed in plan:
        model, hist, secs = train_mf(variant, seed=seed, train_data=train,
                                     run_name=f"phase2-{name}", **COMMON)
        model.eval()
        ev = evaluate_field(model, held, peak)
        ev["train_seconds"] = secs
        results["variants"][name] = ev
        save_mf(model, f"artifacts/model_mf_{name}.pt", variant, seed, secs)
        print(name, ev["pooled"], "wss_err", ev["peak_wss_rel_err_mean"],
              "resid", ev["pde_residual_mse_physical"], flush=True)
        if variant == "mf":
            members.append(model)

    # ensemble mean field + calibration on held-out points
    def ens_mean(p):
        return torch.stack([m(p) for m in members]).mean(0)
    ev = evaluate_field(ens_mean, held, peak)
    results["variants"]["d_mf_ensemble3"] = ev
    print("ensemble", ev["pooled"], flush=True)

    # calibration: ensemble sigma vs error, pooled held-out fluid pts
    preds, trues = [], []
    for s, (P, Y) in held.items():
        with torch.no_grad():
            ps = torch.stack([torch.cat([m(P[i:i+8192])
                                         for i in range(0, len(P), 8192)])
                              for m in members]).numpy()
        preds.append(ps); trues.append(Y.numpy())
    ps = np.concatenate(preds, axis=1); true = np.concatenate(trues)
    mean, sigma = ps.mean(0), ps.std(0)
    # pressure gauge align
    mean[:, 2] -= mean[:, 2].mean() - true[:, 2].mean()
    from scipy.stats import spearmanr
    calib = {}
    for j, c in enumerate("uvp"):
        err = np.abs(mean[:, j] - true[:, j])
        calib[c] = {
            "coverage_90pct": float(np.mean(err <= 1.645 * sigma[:, j])),
            "spearman_sigma_abserr": float(spearmanr(sigma[:, j], err).statistic),
            "mean_sigma_over_rmse": float(sigma[:, j].mean() /
                                          np.sqrt(np.mean(err ** 2))),
        }
    results["ensemble_calibration"] = calib
    print("calibration", calib, flush=True)
    # calibrated only if coverage near 0.9 and sigma ranks error
    results["calibrated"] = bool(all(
        0.8 <= calib[c]["coverage_90pct"] <= 0.97 and
        calib[c]["spearman_sigma_abserr"] > 0.3 for c in "uvp"))

    torch.save({"kind": "mf_ensemble",
                "members": [{"state_dict": m.state_dict(),
                             "mf_config": m.config_dict()} for m in members],
                "calibrated": results["calibrated"],
                "calibration": calib},
               "artifacts/model_mf_ensemble.pt")
    with open("artifacts/phase2_mf_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved artifacts/phase2_mf_results.json")

if __name__ == "__main__":
    main()
