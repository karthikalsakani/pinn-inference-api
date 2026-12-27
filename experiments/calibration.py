"""MC-dropout calibration: interval coverage + Spearman(sigma, |error|).
Held-out 2000 pts seed 123 (same as evaluate.py). Writes artifacts/calibration.json"""
import sys, json
sys.path.insert(0, "src")
import numpy as np, torch
from scipy.stats import spearmanr, norm
from pinn_api.reference import reference_field, sample_points
from pinn_api.service import Predictor

torch.set_num_threads(1)
rng = np.random.default_rng(123)
x, y, t, a, s = sample_points(rng, 2000)
u, v, p = reference_field(x, y, t, a, s)
true = np.stack([u, v, p], 1)
pred = Predictor("artifacts/model.pt")
X = torch.tensor(np.stack([x/4, y, t, a/6, s], 1).astype(np.float32))
pred.model.train()  # dropout on
with torch.no_grad():
    samples = torch.stack([pred.model(X) for _ in range(50)]).numpy()  # (50,N,3)
pred.model.eval()
mean, sigma = samples.mean(0), samples.std(0)
err = np.abs(mean - true)
out = {"held_out_points": 2000, "seed": 123, "mc_samples": 50, "components": {}}
for i, name in enumerate(["u", "v", "p"]):
    cov = {}
    for level in [0.5, 0.8, 0.9, 0.95]:
        z = norm.ppf(0.5 + level/2)
        cov[str(level)] = float(np.mean(err[:, i] <= z * sigma[:, i]))
    rho, pv = spearmanr(sigma[:, i], err[:, i])
    # sigma decile bins: mean sigma vs mean |err| (reliability)
    qs = np.quantile(sigma[:, i], np.linspace(0, 1, 11))
    bins = []
    for k in range(10):
        m = (sigma[:, i] >= qs[k]) & (sigma[:, i] <= qs[k+1] if k == 9 else sigma[:, i] < qs[k+1])
        bins.append({"mean_sigma": float(sigma[m, i].mean()), "mean_abs_err": float(err[m, i].mean()),
                     "rmse": float(np.sqrt(np.mean((mean[m, i]-true[m, i])**2)))})
    out["components"][name] = {
        "coverage": cov, "spearman_sigma_abserr": float(rho), "spearman_p": float(pv),
        "mean_sigma": float(sigma[:, i].mean()), "rmse": float(np.sqrt(np.mean((mean[:, i]-true[:, i])**2))),
        "mean_abs_err": float(err[:, i].mean()),
        "sigma_over_rmse": float(sigma[:, i].mean() / np.sqrt(np.mean((mean[:, i]-true[:, i])**2))),
        "sigma_decile_bins": bins,
    }
print(json.dumps(out, indent=2))
with open("artifacts/calibration.json", "w") as f:
    json.dump(out, f, indent=2)
