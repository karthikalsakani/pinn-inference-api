"""Profile predict() latency components (v3 serving model)."""
import sys, time, json
sys.path.insert(0, "src")
import numpy as np, torch
from pinn_api.service import Predictor
from pinn_api.model import residual_mse

pred = Predictor("artifacts/model.pt")
print("cfg", pred.cfg)
X, meta = pred._grid(4.0, 0.5, 0.25)
print("grid", X.shape, "threads", torch.get_num_threads())

def bench(name, fn, n=50):
    fn()  # warmup
    ts=[]
    for _ in range(n):
        t0=time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1000)
    print(f"{name}: p50={np.percentile(ts,50):.2f}ms p95={np.percentile(ts,95):.2f}ms mean={np.mean(ts):.2f}")
    return float(np.percentile(ts,50)), float(np.percentile(ts,95))

res={}
res['grid_build']=bench("grid_build", lambda: pred._grid(4.0,0.5,0.25))
pred.model.eval()
with torch.no_grad():
    res['forward_eval_375']=bench("forward eval 375pts", lambda: pred.model(X))
    # batched MC: repeat X 20x in one tensor, dropout on
    Xb = X.repeat(20,1)
    pred.model.train()
    res['mc20_sequential']=bench("MC20 sequential", lambda: torch.stack([pred.model(X) for _ in range(20)]))
    res['mc20_batched']=bench("MC20 batched (7500pts)", lambda: pred.model(Xb))
    pred.model.eval()
def resid():
    with torch.enable_grad():
        float(residual_mse(pred.model, X, pred.cfg.reynolds).detach())
        float(residual_mse(pred.model, X, pred.cfg.reynolds, physical=True).detach())
res['residual_both']=bench("residual both coords", resid, n=30)
def resid_phys():
    with torch.enable_grad():
        float(residual_mse(pred.model, X, pred.cfg.reynolds, physical=True).detach())
res['residual_physical_only']=bench("residual physical only", resid_phys, n=30)
# sampled residual: 64 pts
Xs = X[::6]
def resid_sampled():
    with torch.enable_grad():
        float(residual_mse(pred.model, Xs, pred.cfg.reynolds, physical=True).detach())
res['residual_sampled64']=bench("residual sampled ~63pts", resid_sampled, n=30)
res['predict_full']=bench("predict() full current", lambda: pred.predict(4.0,0.5,0.25), n=30)
print(json.dumps(res,indent=2))
