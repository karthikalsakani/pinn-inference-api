"""WSS sprint (bounded, 2026-12-27): fix ~3x peak-WSS underestimate
of the Phase 2 MF ensemble without breaking u/p/residual.

Prescribed intervention, both arms:
  - near-wall oversampling ~4x: 15% of each data batch from the
    near-wall throat stratum (natural ~4%); 20% of collocation
    dedicated near-wall throat points (baseline ~5%).
  - direct wall-gradient (WSS) supervision vs CFD gamma(x,phase)
    targets from TRAINING snapshots only (s=0.25/0.5/0.75);
    held-out s=0.375/0.625 never a target.
  - two-stage curriculum: WSS weight 0 for first 40% of steps
    (interior/BC warm-up), linear ramp to cap 2.0 by 70%, held.
    Bounded loss: smooth-L1(beta=0.5) on relative gamma error.
Arm A1: original quadratic BC factor (1-eta^2).
Arm A2: tanh boundary-layer BC factor tanh(d/0.03) -- the quadratic
  factor caps Delta wall gradient at 2*scale*raw/R (raw~33 needed
  at s=0.625); tanh_bl gives scale*raw/0.03 (raw~5).
Same budget/config as Phase 2 MF (4000 steps, hidden 96, lr 3e-3,
batch_data 512, batch_collocation 192, physics_weight 0.003,
weight_decay 1e-4) so arms are comparable to d_mf_seed42.

Gate (pre-registered): keep ONLY if mean CFD/model peak-WSS ratio
<=1.5 OR ratio improves >=30% vs Phase 2 ensemble (3.09), AND
pooled held-out u<=0.17 AND p<=0.15 AND PDE residual <=1.37.
Otherwise revert to preserved pre-WSS ensemble
(artifacts/model_mf_ensemble_pre_wss_2026-12-27.pt).

Usage:
  python experiments/wss_sprint.py pilots          # A1+A2 seed 42
  python experiments/wss_sprint.py ensemble <arm>  # seeds 43,44 + ensemble eval
Writes artifacts/wss_sprint_results.json (merged), candidate
checkpoints artifacts/model_wss_<arm>_seed<seed>.pt and
artifacts/model_wss_<arm>_ensemble.pt. Does NOT overwrite model.pt;
promotion is a separate measured decision.
"""
import sys, json, os
sys.path.insert(0, "src")
import numpy as np
import torch
# Small batches: 1 thread is ~2.5x faster than 4 here (measured
# 100 vs ~250 ms/step full loss; thread thrash, cf. service.py).
torch.set_num_threads(1)
from pinn_api.mf import (MFNet, load_snapshots, train_mf, evaluate_field,
                         wall_shear_targets, TRAIN_STENOSIS,
                         HELDOUT_STENOSIS)

COMMON = dict(steps=4000, hidden=96, lr=3e-3, batch_data=512,
              batch_collocation=192, physics_weight=0.003,
              weight_decay=1e-4, nearwall_data_frac=0.15,
              nearwall_collocation_frac=0.20, wss_weight_max=2.0,
              batch_wss=128)
ARMS = {"a1_quadratic": dict(bc_factor="quadratic"),
        "a2_tanh_bl": dict(bc_factor="tanh_bl", bl_thickness=0.03),
        # A3 (one bounded iteration after A1/A2 pilots): A2 passed
        # WSS/u/p but PDE residual 2.04 > 1.37 gate. Raise physics
        # weight 0.003->0.01 and trim WSS cap 2.0->1.5 (ratio margin
        # was large: 1.23 vs 1.5 gate) to trade surplus WSS for
        # residual/p.
        "a3_tanh_bl_phys": dict(bc_factor="tanh_bl", bl_thickness=0.03,
                                physics_weight=0.01, wss_weight_max=1.5),
        # A4 (second/last bounded iteration): A3 fixed residual
        # (1.43) but broke p (0.189); A2 had p=0.149, resid=2.04.
        # Interpolate physics weight (0.005), WSS cap 1.5, and halve
        # near-wall collocation (0.20->0.10, still ~2-3x baseline
        # stratum share) in case BL collocation distorts p via the
        # momentum residual. Ensemble averaging cut Phase 2 residual
        # ~28% vs single seeds, so single-seed resid <=~1.9 with
        # p<=0.15 should pass the ensemble gate.
        "a4_tanh_bl_bal": dict(bc_factor="tanh_bl", bl_thickness=0.03,
                               physics_weight=0.005, wss_weight_max=1.5,
                               nearwall_collocation_frac=0.10)}
# Phase 2 ensemble reference (artifacts/phase2_mf_results.json)
BASE = {"u": 0.1483774036169052, "v": 0.8090870380401611,
        "p": 0.12706208229064941, "resid": 0.9079828709363937,
        "wss_ratio_mean": float(np.mean([47.765162421270624 / 15.43834996503442,
                                         106.90417340347791 / 34.55891800838825])),
        "wss_rel_err_mean": 0.6767581739557982}
GATE = {"u_max": 0.17, "p_max": 0.15, "resid_max": 1.37,
        "ratio_max": 1.5, "ratio_improvement_min": 0.30}
RESULTS = "artifacts/wss_sprint_results.json"


def gate(ev):
    ratios = [v["cfd_peak_wss"] / v["peak_wss"]
              for v in ev["per_stenosis"].values()]
    ratio = float(np.mean(ratios))
    improvement = 1.0 - ratio / BASE["wss_ratio_mean"]
    err_improvement = 1.0 - ev["peak_wss_rel_err_mean"] / BASE["wss_rel_err_mean"]
    checks = {
        "wss_ratio_mean": ratio,
        "wss_ratios_per_stenosis": ratios,
        "ratio_improvement_vs_base": improvement,
        "wss_rel_err_improvement_vs_base": err_improvement,
        "wss_ok": bool(ratio <= GATE["ratio_max"] or
                       improvement >= GATE["ratio_improvement_min"]),
        "u_ok": bool(ev["pooled"]["rel_l2_u"] <= GATE["u_max"]),
        "p_ok": bool(ev["pooled"]["rel_l2_p"] <= GATE["p_max"]),
        "resid_ok": bool(ev["pde_residual_mse_physical"] <= GATE["resid_max"]),
    }
    checks["pass"] = bool(checks["wss_ok"] and checks["u_ok"] and
                          checks["p_ok"] and checks["resid_ok"])
    return checks


def load_results():
    if os.path.exists(RESULTS):
        return json.load(open(RESULTS))
    return {"base_phase2_ensemble": BASE, "gate": GATE, "config": COMMON,
            "arms": {}}


def save_results(r):
    with open(RESULTS, "w") as f:
        json.dump(r, f, indent=2)


def train_arm(arm, seed, train, held, peak, targets):
    cfg = {**COMMON, **ARMS[arm]}
    model, hist, secs = train_mf(
        "mf", seed=seed, train_data=train, wss_targets=targets,
        run_name=f"wss-{arm}-seed{seed}", **cfg)
    model.eval()
    ev = evaluate_field(model, held, peak)
    ev["train_seconds"] = secs
    ev["gate"] = gate(ev)
    path = f"artifacts/model_wss_{arm}_seed{seed}.pt"
    torch.save({"kind": "mf", "variant": f"wss_{arm}", "seed": seed,
                "state_dict": model.state_dict(),
                "mf_config": model.config_dict(),
                "train_seconds": secs}, path)
    print(arm, seed, ev["pooled"], "wss_err", ev["peak_wss_rel_err_mean"],
          "ratio", ev["gate"]["wss_ratio_mean"], "resid",
          ev["pde_residual_mse_physical"], "GATE", ev["gate"]["pass"],
          flush=True)
    return model, ev


def load_member(arm, seed):
    ckpt = torch.load(f"artifacts/model_wss_{arm}_seed{seed}.pt",
                      map_location="cpu", weights_only=False)
    mc = ckpt["mf_config"]
    net = MFNet(hidden=mc["hidden"], depth=mc["depth"],
                dropout=mc["dropout"],
                fourier_features=mc["fourier_features"],
                fourier_sigma=mc["fourier_sigma"],
                delta_scales=tuple(mc["delta_scales"]),
                bc_factor=mc.get("bc_factor", "quadratic"),
                bl_thickness=mc.get("bl_thickness", 0.03))
    net.load_state_dict(ckpt["state_dict"]); net.eval()
    return net


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilots"
    train = load_snapshots("artifacts/cfd_snapshots.npz", TRAIN_STENOSIS)
    held = load_snapshots("artifacts/cfd_heldout_snapshots.npz",
                          HELDOUT_STENOSIS)
    summ = json.load(open("artifacts/cfd_heldout_summary.json"))
    peak = {float(k): v["peak_wss_rate_throat"]
            for k, v in summ["cases"].items()}
    targets = wall_shear_targets("artifacts/cfd_snapshots.npz",
                                 TRAIN_STENOSIS)
    results = load_results()
    if mode == "pilots":
        for arm in ("a1_quadratic", "a2_tanh_bl"):
            _, ev = train_arm(arm, 42, train, held, peak, targets)
            results["arms"].setdefault(arm, {})["seed42"] = ev
            save_results(results)
    elif mode == "pilot":
        arm = sys.argv[2]
        _, ev = train_arm(arm, 42, train, held, peak, targets)
        results["arms"].setdefault(arm, {})["seed42"] = ev
        results["arms"][arm]["config_overrides"] = ARMS[arm]
        save_results(results)
    elif mode == "ensemble":
        arm = sys.argv[2]
        members = [load_member(arm, 42)]
        for seed in (43, 44):
            model, ev = train_arm(arm, seed, train, held, peak, targets)
            members.append(model)
            results["arms"].setdefault(arm, {})[f"seed{seed}"] = ev
            save_results(results)

        def ens_mean(p):
            return torch.stack([m(p) for m in members]).mean(0)
        ev = evaluate_field(ens_mean, held, peak)
        ev["gate"] = gate(ev)
        # ensemble calibration, same protocol as Phase 2
        preds, trues = [], []
        for s, (P, Y) in held.items():
            with torch.no_grad():
                ps = torch.stack([torch.cat(
                    [m(P[i:i + 8192]) for i in range(0, len(P), 8192)])
                    for m in members]).numpy()
            preds.append(ps); trues.append(Y.numpy())
        ps = np.concatenate(preds, axis=1); true = np.concatenate(trues)
        mean, sigma = ps.mean(0), ps.std(0)
        mean[:, 2] -= mean[:, 2].mean() - true[:, 2].mean()
        from scipy.stats import spearmanr
        calib = {}
        for j, c in enumerate("uvp"):
            err = np.abs(mean[:, j] - true[:, j])
            calib[c] = {
                "coverage_90pct": float(np.mean(err <= 1.645 * sigma[:, j])),
                "spearman_sigma_abserr": float(
                    spearmanr(sigma[:, j], err).statistic),
                "mean_sigma_over_rmse": float(
                    sigma[:, j].mean() / np.sqrt(np.mean(err ** 2)))}
        ev["ensemble_calibration"] = calib
        calibrated = bool(all(
            0.8 <= calib[c]["coverage_90pct"] <= 0.97 and
            calib[c]["spearman_sigma_abserr"] > 0.3 for c in "uvp"))
        ev["calibrated"] = calibrated
        results["arms"][arm]["ensemble3"] = ev
        save_results(results)
        torch.save({"kind": "mf_ensemble",
                    "members": [{"state_dict": m.state_dict(),
                                 "mf_config": m.config_dict()}
                                for m in members],
                    "calibrated": calibrated, "calibration": calib},
                   f"artifacts/model_wss_{arm}_ensemble.pt")
        print("ENSEMBLE", arm, ev["pooled"], "wss_err",
              ev["peak_wss_rel_err_mean"], "ratio",
              ev["gate"]["wss_ratio_mean"], "resid",
              ev["pde_residual_mse_physical"], "GATE", ev["gate"],
              flush=True)
    print("saved", RESULTS)


if __name__ == "__main__":
    main()
