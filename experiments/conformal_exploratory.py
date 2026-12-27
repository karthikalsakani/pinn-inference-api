"""EXPLORATORY geometry-stratified conformal check (2026-12-27).

Not a calibration claim: only 2 held-out geometries exist, so this
probes whether group-conditional (throat vs bulk) split-conformal
scaling of ensemble sigma would behave sensibly, in two protocols:
  (1) cross-geometry: calibrate on s=0.375, test on s=0.625 and
      vice versa (the honest generalisation direction);
  (2) phase split pooled: calibrate on even snapshot phases, test
      on odd phases (same geometries -- optimistic).
Groups: throat = |x-2|<0.9 and wall distance d<0.08 (the WSS
stratum); bulk = everything else. Score = |err| / (sigma + eps),
eps = 0.1 * median sigma per component (sigma can be ~0).
90% conformal quantile with finite-sample correction
ceil((n+1)*0.9)/n. Reports per component/group: quantile,
test coverage, mean interval width (2*q*(sigma+eps)) and RMSE.
Also unnormalised |err| conformal for width comparison.
Usage: python experiments/conformal_exploratory.py [checkpoint]
Writes artifacts/conformal_exploratory.json.
"""
import sys, json
sys.path.insert(0, "src")
import numpy as np
import torch
torch.set_num_threads(1)
from pinn_api.mf import MFNet, load_snapshots, HELDOUT_STENOSIS
from pinn_api.reference import radius

CKPT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/model.pt"
ALPHA = 0.10


def load_members(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw = ckpt["members"] if ckpt.get("kind") == "mf_ensemble" else [ckpt]
    members = []
    for m in raw:
        mc = m["mf_config"]
        net = MFNet(hidden=mc["hidden"], depth=mc["depth"],
                    dropout=mc["dropout"],
                    fourier_features=mc["fourier_features"],
                    fourier_sigma=mc["fourier_sigma"],
                    delta_scales=tuple(mc["delta_scales"]),
                    bc_factor=mc.get("bc_factor", "quadratic"),
                    bl_thickness=mc.get("bl_thickness", 0.03))
        net.load_state_dict(m["state_dict"]); net.eval()
        members.append(net)
    return members


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def main():
    members = load_members(CKPT)
    held = load_snapshots("artifacts/cfd_heldout_snapshots.npz",
                          HELDOUT_STENOSIS)
    data = {}   # s -> dict(mean, sigma, true, throat mask, phase idx)
    for s, (P, Y) in held.items():
        with torch.no_grad():
            ps = torch.stack([torch.cat(
                [m(P[i:i + 8192]) for i in range(0, len(P), 8192)])
                for m in members]).numpy()
        mean, sigma = ps.mean(0), ps.std(0)
        true = Y.numpy().copy()
        mean[:, 2] -= mean[:, 2].mean() - true[:, 2].mean()
        x = 4.0 * P[:, 0].numpy(); y = P[:, 1].numpy()
        d_wall = radius(x, s) - np.abs(y)
        throat = (np.abs(x - 2.0) < 0.9) & (d_wall < 0.08)
        phases = np.round(P[:, 2].numpy(), 3)
        uniq = sorted(set(phases))
        phase_idx = np.array([uniq.index(p) for p in phases])
        data[s] = dict(mean=mean, sigma=sigma, true=true,
                       throat=throat, phase_idx=phase_idx)

    def evaluate(cal, test):
        """cal/test: list of (s, mask) selections."""
        out = {}
        for j, c in enumerate("uvp"):
            eps = 0.1 * float(np.median(np.concatenate(
                [data[s]["sigma"][m, j] for s, m in cal + test])))
            out[c] = {}
            for group in ("throat", "bulk", "all"):
                def sel(selections):
                    errs, sigs = [], []
                    for s, m in selections:
                        g = {"throat": data[s]["throat"],
                             "bulk": ~data[s]["throat"],
                             "all": np.ones(len(m), bool)}[group]
                        mm = m & g
                        errs.append(np.abs(data[s]["mean"][mm, j] -
                                           data[s]["true"][mm, j]))
                        sigs.append(data[s]["sigma"][mm, j])
                    return np.concatenate(errs), np.concatenate(sigs)
                e_cal, s_cal = sel(cal)
                e_test, s_test = sel(test)
                q = conformal_q(e_cal / (s_cal + eps))
                q_abs = conformal_q(e_cal)
                out[c][group] = {
                    "n_cal": int(len(e_cal)), "n_test": int(len(e_test)),
                    "q_normalised": q,
                    "coverage_90": float(np.mean(
                        e_test <= q * (s_test + eps))),
                    "mean_width_normalised": float(
                        np.mean(2 * q * (s_test + eps))),
                    "coverage_90_unnormalised": float(
                        np.mean(e_test <= q_abs)),
                    "width_unnormalised": float(2 * q_abs),
                    "rmse_test": float(np.sqrt(np.mean(e_test ** 2))),
                    "mean_sigma_test": float(s_test.mean()),
                }
        return out

    full = {s: np.ones(len(data[s]["true"]), bool) for s in data}
    s_list = list(data.keys())
    results = {
        "label": "EXPLORATORY -- 2 held-out geometries only; not a "
                 "calibration claim, API calibrated flag unchanged",
        "checkpoint": CKPT, "alpha": ALPHA,
        "group_definition": "throat: |x-2|<0.9 and wall distance "
                            "d<0.08; bulk: rest",
        "cross_geometry": {},
        "phase_split_pooled": None,
    }
    for cal_s, test_s in [(s_list[0], s_list[1]), (s_list[1], s_list[0])]:
        results["cross_geometry"][f"cal_s{cal_s}_test_s{test_s}"] = \
            evaluate([(cal_s, full[cal_s])], [(test_s, full[test_s])])
    cal = [(s, data[s]["phase_idx"] % 2 == 0) for s in s_list]
    test = [(s, data[s]["phase_idx"] % 2 == 1) for s in s_list]
    results["phase_split_pooled"] = evaluate(cal, test)
    with open("artifacts/conformal_exploratory.json", "w") as f:
        json.dump(results, f, indent=2)
    for proto in ("cross_geometry", "phase_split_pooled"):
        print(proto)
        blocks = (results[proto].items() if proto == "cross_geometry"
                  else [("pooled", results[proto])])
        for name, blk in blocks:
            for c in "uvp":
                for g in ("throat", "bulk"):
                    r = blk[c][g]
                    print(f"  {name} {c} {g}: cov90={r['coverage_90']:.3f} "
                          f"width={r['mean_width_normalised']:.4f} "
                          f"(unnorm cov={r['coverage_90_unnormalised']:.3f} "
                          f"width={r['width_unnormalised']:.4f}) "
                          f"rmse={r['rmse_test']:.4f} n_test={r['n_test']}")
    print("saved artifacts/conformal_exploratory.json")


if __name__ == "__main__":
    main()
