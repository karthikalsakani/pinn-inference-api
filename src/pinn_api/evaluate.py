"""Eval harness: held-out relative L2 vs reference, PDE residual, latency.
Writes artifacts/eval_results.json. Usage: python -m pinn_api.evaluate

Reports the legacy scaled-coordinate residual (comparable with
baseline/v2) and the physical-coordinate residual, plus rel-L2(u)
stratified by stenosis band (errors concentrate at high stenosis)."""
import json, time
from pathlib import Path
import numpy as np
import torch
from .reference import reference_field, sample_points
from .service import Predictor

def rel_l2(pred_col, true_col):
    return float(np.linalg.norm(pred_col - true_col) /
                 (np.linalg.norm(true_col) + 1e-12))

def evaluate(model_path="artifacts/model.pt", n=2000, seed=123,
             out_path="artifacts/eval_results.json"):
    rng = np.random.default_rng(seed)  # held out: different seed from training
    x, y, t, a, s = sample_points(rng, n)
    u, v, p = reference_field(x, y, t, a, s)
    pred = Predictor(model_path)
    X = torch.tensor(np.stack([x/4, y, t, a/6, s], 1).astype(np.float32))
    with torch.no_grad():
        Y = pred.model(X).numpy()
    lat = []
    for _ in range(30):
        t0 = time.perf_counter(); pred.predict(4.0, 0.5, 0.25); lat.append((time.perf_counter()-t0)*1000)
    lat_resid = []
    for _ in range(30):
        t0 = time.perf_counter()
        pred.predict(4.0, 0.5, 0.25, include_residual=True)
        lat_resid.append((time.perf_counter()-t0)*1000)
    from .model import residual_mse
    with torch.enable_grad():
        phys = float(residual_mse(pred.model, X[:512], pred.cfg.reynolds).detach())
        phys_physical = float(residual_mse(
            pred.model, X[:512], pred.cfg.reynolds, physical=True).detach())
    strata = {}
    for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.71)]:
        m = (s >= lo) & (s < hi)
        strata[f"stenosis_{lo}-{min(hi,0.7)}"] = {
            "points": int(m.sum()),
            "relative_l2_u": rel_l2(Y[m, 0], u[m]),
            "relative_l2_v": rel_l2(Y[m, 1], v[m]),
            "relative_l2_p": rel_l2(Y[m, 2], p[m]),
        }
    results = {
        "trained_model": pred.trained, "held_out_points": n, "seed": seed,
        "relative_l2_u": rel_l2(Y[:,0], u), "relative_l2_v": rel_l2(Y[:,1], v),
        "relative_l2_p": rel_l2(Y[:,2], p),
        "physics_residual_mse": phys,
        "physics_residual_mse_physical": phys_physical,
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "latency_with_residual_ms_p50": float(np.percentile(lat_resid, 50)),
        "latency_with_residual_ms_p95": float(np.percentile(lat_resid, 95)),
        "stenosis_strata": strata,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    evaluate()
