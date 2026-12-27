"""Train the PINN on CPU. Usage:
    python -m pinn_api.train --epochs 14000 --out artifacts/model.pt

Improvements over the 2026-12-27 baseline (rel-L2 u=0.319, v=7.64, p=0.170):
- Component-normalised data loss: outputs are scaled by reference RMS
  (u 0.90, v 0.0076, p 0.91) and MSE is computed in normalised units, so
  the tiny transverse velocity v is no longer ignored by the loss.
- Fresh data/collocation batches resampled every step (the reference is
  analytic, so training points are unlimited) instead of one fixed
  4,096-point set reused for every epoch.
- Physics weight 0.1 -> 0.01 (pilot sweep: higher weights fight the data
  term because the analytic reference is not an exact NS solution).
- MLflow tracking on sqlite:///mlflow.db (filesystem store is deprecated).

v3 options (see config.py): wider network, random Fourier features,
stenosis/throat-stratified sampling, physical-coordinate residual,
L-BFGS polish after Adam.
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch

from .config import Config
from .model import PINN, residual_mse
from .reference import radius, reference_field, sample_points

def sample_stratified(rng, n):
    """Oversample the hard regime: half the points get stenosis in
    [0.4, 0.7] (vs uniform [0, 0.7]) and 40% of x concentrated near the
    throat (x=2, sd 0.45, clipped to [0, 4])."""
    alpha = rng.uniform(2.0, 6.0, n)
    hi = rng.random(n) < 0.5
    stenosis = np.where(hi, rng.uniform(0.4, 0.7, n), rng.uniform(0.0, 0.7, n))
    near = rng.random(n) < 0.4
    x = np.where(near, np.clip(rng.normal(2.0, 0.45, n), 0.0, 4.0),
                 rng.uniform(0.0, 4.0, n))
    R = radius(x, stenosis)
    y = rng.uniform(-1.0, 1.0, n) * R
    t = rng.uniform(0.0, 1.0, n)
    return x, y, t, alpha, stenosis

def make_batch(cfg, rng, n, with_y=True):
    if cfg.stratified_sampling:
        x, y, t, a, s = sample_stratified(rng, n)
    else:
        x, y, t, a, s = sample_points(rng, n)
    X = torch.tensor(np.stack([x/4, y, t, a/6, s], 1).astype(np.float32))
    if not with_y:
        return X
    u, v, p = reference_field(x, y, t, a, s)
    Y = torch.tensor(np.stack([u, v, p], 1).astype(np.float32))
    return X, Y

def build_model(cfg):
    return PINN(cfg.hidden, cfg.depth, cfg.dropout, cfg.output_scales,
                fourier_features=cfg.fourier_features,
                fourier_sigma=cfg.fourier_sigma)

def loss_fn(cfg, model, X, Y, C, scale):
    comp = (((model(X) - Y) / scale) ** 2).mean(dim=0)
    data_loss = comp.mean()
    phys = residual_mse(model, C, cfg.reynolds, physical=cfg.physical_residual)
    return data_loss + cfg.physics_weight * phys, data_loss, comp, phys

def train(cfg: Config, out: Path, run_name=None):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build_model(cfg)
    scale = torch.tensor(cfg.output_scales, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    run = None
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("pinn-stenosis")
        run = mlflow.start_run(run_name=run_name)
        mlflow.log_params({k: str(v) for k, v in cfg.to_dict().items()})
    except Exception as e:
        print(f"mlflow unavailable ({e}); continuing without tracking")
    t0 = time.time(); history = []
    for epoch in range(cfg.epochs):
        model.train(); opt.zero_grad()
        X, Y = make_batch(cfg, rng, cfg.batch_data)
        C = make_batch(cfg, rng, cfg.batch_collocation, with_y=False)
        loss, data_loss, comp, phys = loss_fn(cfg, model, X, Y, C, scale)
        loss.backward(); opt.step(); sched.step()
        if epoch % 1000 == 0 or epoch == cfg.epochs - 1:
            rec = {"epoch": epoch, "loss": float(loss.detach()),
                   "data": float(data_loss.detach()),
                   "data_u": float(comp[0].detach()),
                   "data_v": float(comp[1].detach()),
                   "data_p": float(comp[2].detach()),
                   "physics": float(phys.detach())}
            history.append(rec); print(rec, flush=True)
            if run:
                import mlflow
                mlflow.log_metrics(rec, step=epoch)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(),
                "history": history, "train_seconds": time.time() - t0,
                "stage": "adam"}, out)
    if cfg.lbfgs_steps > 0:
        # L-BFGS polish on one large fixed batch (dropout off: deterministic
        # objective). Fresh-batch Adam is noisy; L-BFGS needs a fixed loss.
        print(f"L-BFGS polish: {cfg.lbfgs_steps} iterations", flush=True)
        model.eval()
        X, Y = make_batch(cfg, rng, 4096)
        C = make_batch(cfg, rng, 2048, with_y=False)
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5,
                                  max_iter=cfg.lbfgs_steps,
                                  history_size=20,
                                  line_search_fn="strong_wolfe")
        def closure():
            lbfgs.zero_grad()
            loss, *_ = loss_fn(cfg, model, X, Y, C, scale)
            loss.backward()
            return loss
        lbfgs.step(closure)
        final = float(loss_fn(cfg, model, X, Y, C, scale)[0].detach())
        print({"lbfgs_final_fixed_batch_loss": final}, flush=True)
        if run:
            import mlflow
            mlflow.log_metric("lbfgs_final_fixed_batch_loss", final)
    secs = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(),
                "history": history, "train_seconds": secs}, out)
    if run:
        import mlflow
        mlflow.log_metric("train_seconds", secs)
        mlflow.log_artifact(str(out)); mlflow.end_run()
        print(f"mlflow run {run.info.run_id} logged to sqlite:///mlflow.db")
    print(f"saved {out} in {secs:.1f}s")
    return model, history, secs

if __name__ == "__main__":
    d = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--physics-weight", type=float, default=d.physics_weight)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--hidden", type=int, default=d.hidden)
    ap.add_argument("--depth", type=int, default=d.depth)
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--fourier-features", type=int, default=d.fourier_features)
    ap.add_argument("--fourier-sigma", type=float, default=d.fourier_sigma)
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--physical-residual", action="store_true")
    ap.add_argument("--lbfgs-steps", type=int, default=d.lbfgs_steps)
    ap.add_argument("--batch-data", type=int, default=d.batch_data)
    ap.add_argument("--batch-collocation", type=int, default=d.batch_collocation)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default="artifacts/model.pt")
    a = ap.parse_args()
    train(Config(epochs=a.epochs, physics_weight=a.physics_weight, lr=a.lr,
                 hidden=a.hidden, depth=a.depth, dropout=a.dropout,
                 fourier_features=a.fourier_features,
                 fourier_sigma=a.fourier_sigma,
                 stratified_sampling=a.stratified,
                 physical_residual=a.physical_residual,
                 lbfgs_steps=a.lbfgs_steps,
                 batch_data=a.batch_data,
                 batch_collocation=a.batch_collocation),
          Path(a.out), run_name=a.run_name)
