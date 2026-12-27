"""log L_data vs log L_PDE Pareto from existing physics-weight sweep checkpoints.
L_data = component-normalised MSE vs analytic reference on held-out 2000 (seed 123).
L_PDE = physical-coordinate NS residual MSE on same points.
Also includes the analytic reference itself (L_data=0 by construction)."""
import sys, json, glob
sys.path.insert(0, "src")
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pinn_api.reference import reference_field, sample_points
from pinn_api.service import Predictor
from pinn_api.model import residual_mse
from pinn_api.config import OUTPUT_SCALES

torch.set_num_threads(1)
rng = np.random.default_rng(123)
x, y, t, a, s = sample_points(rng, 2000)
u, v, p = reference_field(x, y, t, a, s)
Y = np.stack([u, v, p], 1)
X = torch.tensor(np.stack([x/4, y, t, a/6, s], 1).astype(np.float32))
scale = np.array(OUTPUT_SCALES)

def find(pat):
    g = glob.glob(pat)
    return g[0] if g else None

points = []
for label, pw, path in [
    ("pilot pw=0.003", 0.003, find("mlruns/1/*/artifacts/pilot_K_G_pw003.pt")),
    ("pilot pw=0.01 (J)", 0.01, find("mlruns/1/*/artifacts/pilot_J_G_dropout02.pt")),
    ("pilot pw=0.01 (I, no strat)", 0.01, find("mlruns/1/*/artifacts/pilot_I_D_physical.pt")),
    ("pilot pw=0.03", 0.03, find("mlruns/1/*/artifacts/pilot_L_G_pw03.pt")),
    ("v3 final pw=0.01 (8000 steps+LBFGS)", 0.01, "artifacts/model_v3_2026-12-27.pt"),
    ("v2 pw=0.01 (scaled resid train)", 0.01, "artifacts/model_v2_2026-12-27.pt"),
]:
    if not path:
        print("missing", label); continue
    pred = Predictor(path); pred.model.eval()
    with torch.no_grad():
        Yh = pred.model(X).numpy()
    l_data = float(np.mean(((Yh - Y) / scale) ** 2))
    with torch.enable_grad():
        l_pde = float(residual_mse(pred.model, X, pred.cfg.reynolds, physical=True).detach())
    points.append({"label": label, "physics_weight": pw, "L_data": l_data, "L_PDE": l_pde, "path": path})
    print(label, l_data, l_pde)

# Analytic reference residual via finite differences on the same points is not
# available (scattered); use previously measured value on held-out subset.
ref = {"label": "analytic reference itself", "physics_weight": None, "L_data": 0.0, "L_PDE": 6.95,
       "note": "L_PDE measured previously on held-out subset (physical coords); L_data=0 by construction"}
out = {"held_out_points": 2000, "seed": 123, "points": points, "reference": ref}
with open("artifacts/pareto.json", "w") as f:
    json.dump(out, f, indent=2)

fig, ax = plt.subplots(figsize=(7, 5))
for pt in points:
    ax.scatter(pt["L_data"], pt["L_PDE"], s=70)
    ax.annotate(pt["label"], (pt["L_data"], pt["L_PDE"]), fontsize=7,
                xytext=(4, 4), textcoords="offset points")
ax.axhline(6.95, ls="--", color="r", lw=1, label="analytic reference own L_PDE ≈ 6.95")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("L_data (component-normalised MSE vs analytic reference)")
ax.set_ylabel("L_PDE (physical-coordinate NS residual MSE)")
ax.set_title("Data vs physics Pareto — conflicting objectives\n(held-out 2000 pts, seed 123)")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("artifacts/pareto.png", dpi=150)
print("saved artifacts/pareto.json/.png")
