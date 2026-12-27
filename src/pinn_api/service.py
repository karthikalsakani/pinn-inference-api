"""Inference logic shared by the API and eval harness.

Latency (profiled 2026-12-27, v3, 375-point grid, this VM):
single eval forward ~0.5-1.3 ms; the old ~200 ms p50 came from
(1) MC-dropout in train mode with torch defaulting to 4 threads on a
~1.5-CPU box (thread thrash: MC20 sequential 98 ms @4 threads vs
45 ms @1 thread) and (2) computing the autograd physics residual
twice (scaled + physical coords, ~27 ms @1 thread) on every request.
Fixes: pin torch to 1 thread for serving (env PINN_TORCH_THREADS),
physics residual is opt-in and sampled by default when requested.

Uncertainty honesty: MC-dropout spread is NOT calibrated
(experiments/calibration.py, held-out 2000 pts seed 123, 50 samples):
u 90% interval covers 75%, Spearman(sigma,|err|)=0.05 (uncorrelated);
v covers 99% (sigma 1.8x RMSE, rho=0.36); p covers 96.5% (rho=0.16).
Reported as uncalibrated spread only; do not present as intervals.

Phase 2: MF ensemble checkpoints (kind="mf_ensemble", see mf.py)
serve the ensemble mean with seed-ensemble spread; `calibrated`
comes from the measured held-out CFD reliability check stored in
the checkpoint, never asserted. MF wall shear is computed from the
model's throat velocity profile (quadratic fit, same estimator as
the CFD solver); legacy PINN checkpoints keep the analytic wall
shear (known ~5x underestimate vs CFD at s=0.5). MF model was
trained at alpha=4 (CFD phase parameter); alpha input is ignored
by MF checkpoints and flagged in the response.
"""
import os
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .model import PINN, residual_mse
from .reference import radius, wall_shear

# Serving is small-batch latency-bound; extra threads only thrash.
torch.set_num_threads(int(os.environ.get("PINN_TORCH_THREADS", "1")))

def build_from_config(cfg):
    return PINN(cfg.hidden, cfg.depth, cfg.dropout, cfg.output_scales,
                fourier_features=cfg.fourier_features,
                fourier_sigma=cfg.fourier_sigma)

class _EnsembleField:
    """Mean-field wrapper so residual_mse works on the ensemble."""
    def __init__(self, members):
        self.members = members
    def __call__(self, pts):
        return torch.stack([m(pts) for m in self.members]).mean(0)

class Predictor:
    def __init__(self, model_path=None):
        self.path = Path(model_path or os.environ.get("MODEL_PATH", "artifacts/model.pt"))
        self.cfg = Config(); self.trained = False
        self.kind = "pinn"; self.members = None
        self.calibrated = False; self.calibration = None
        if self.path.exists():
            ckpt = torch.load(self.path, map_location="cpu", weights_only=False)
            if ckpt.get("kind") in ("mf", "mf_ensemble"):
                from .mf import MFNet
                self.kind = ckpt["kind"]
                raw = ckpt["members"] if self.kind == "mf_ensemble" else [ckpt]
                self.members = []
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
                    self.members.append(net)
                self.model = _EnsembleField(self.members)
                self.calibrated = bool(ckpt.get("calibrated", False))
                self.calibration = ckpt.get("calibration")
                self.trained = True
            else:
                # Architecture comes from the checkpoint, not current
                # defaults, so baseline/v2/v3 all serve under same code.
                self.cfg = Config.from_dict(ckpt.get("config"))
                self.model = build_from_config(self.cfg)
                self.model.load_state_dict(ckpt["state_dict"]); self.trained = True
                self.model.eval()
        else:
            self.model = build_from_config(self.cfg)
            self.model.eval()

    def _grid(self, alpha, stenosis, t, nx=25, ny=15):
        xs = np.linspace(0, 4, nx); pts, meta = [], []
        for x in xs:
            R = radius(x, stenosis)
            for y in np.linspace(-R, R, ny):
                pts.append([x/4, y, t, alpha/6, stenosis]); meta.append((x, y))
        return torch.tensor(np.array(pts, dtype=np.float32)), meta

    def _throat_wss_model(self, alpha, stenosis, t):
        """Wall-shear rate at throat from model u profile: quadratic
        fit u=gamma*d+c*d^2 over d<0.08 (CFD estimator)."""
        R = float(radius(2.0, stenosis))
        d = np.linspace(0.004, 0.08, 20); y = R - d
        pts = torch.tensor(np.stack(
            [np.full(len(y), 0.5), y, np.full(len(y), t),
             np.full(len(y), alpha / 6), np.full(len(y), stenosis)],
            1).astype(np.float32))
        with torch.no_grad():
            u = self.model(pts)[:, 0].numpy()
        A = np.stack([d, d ** 2], 1)
        coef, *_ = np.linalg.lstsq(A, u, rcond=None)
        return abs(float(coef[0]))

    def predict(self, alpha, stenosis, t=0.25, mc_samples=10,
                include_residual=False, residual_points=64):
        """Synchronous predict. Physics residual is opt-in
        (include_residual=True) and computed on a strided sample of
        residual_points grid points (physical coordinates only);
        pass residual_points=None for the full grid."""
        X, meta = self._grid(alpha, stenosis, t)
        if self.members is not None:
            with torch.no_grad():
                samples = torch.stack([m(X) for m in self.members])
            method = f"seed ensemble, {len(self.members)} members"
            note = ("held-out CFD reliability in checkpoint"
                    if self.calibrated else
                    "uncalibrated spread; see checkpoint calibration")
        else:
            # MC dropout spread (uncalibrated, see module docstring)
            self.model.train()
            with torch.no_grad():
                samples = torch.stack([self.model(X) for _ in range(mc_samples)])
            self.model.eval()
            method = f"MC dropout, {mc_samples} samples"
            note = ("uncalibrated spread; u sigma uncorrelated "
                    "with error (Spearman 0.05, held-out)")
        mean, std = samples.mean(0).numpy(), samples.std(0).numpy()
        u, v, p = mean[:, 0], mean[:, 1], mean[:, 2]
        phys_physical = None
        n_resid = 0
        if include_residual:
            if residual_points and residual_points < len(X):
                stride = max(1, len(X) // residual_points)
                Xr = X[::stride]
            else:
                Xr = X
            n_resid = len(Xr)
            with torch.enable_grad():
                phys_physical = float(residual_mse(
                    self.model, Xr, self.cfg.reynolds, physical=True).detach())
        if self.members is not None:
            wss = self._throat_wss_model(alpha, stenosis, t)
            wss_method = "model throat profile quadratic fit"
        else:
            wss = wall_shear(alpha, stenosis, t)
            wss_method = "analytic reference (underestimates CFD ~5x at s=0.5)"
        return {
            "trained_model": self.trained,
            "model_kind": self.kind,
            "inputs": {"womersley_alpha": alpha, "stenosis_fraction": stenosis, "phase_t": t,
                       **({"alpha_note": "MF model trained at alpha=4; alpha ignored"}
                          if self.members is not None else {})},
            "velocity": {"u_max": float(u.max()), "u_mean": float(u.mean()),
                         "v_abs_max": float(np.abs(v).max())},
            "pressure": {"p_min": float(p.min()), "p_max": float(p.max()),
                         "pressure_drop": float(p.max() - p.min())},
            "wall_shear_throat": wss,
            "wall_shear_method": wss_method,
            "uncertainty": {"u_std_mean": float(std[:, 0].mean()),
                            "u_std_max": float(std[:, 0].max()),
                            "method": method,
                            "calibrated": self.calibrated,
                            "note": note},
            # Opt-in only; null on the fast path. Physical coordinates.
            "physics_residual_mse_physical": phys_physical,
            "physics_residual_points": n_resid,
            "grid_points": len(meta),
        }
