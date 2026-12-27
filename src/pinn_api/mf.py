"""Phase 2: multi-fidelity discrepancy net.

    u_HF(x,y,t,s) = u_analytic(x,y,t,s; alpha=4) + Delta_theta(x,y,t,s)

Low fidelity = analytic Womersley-style reference (reference.py),
high fidelity = in-repo CFD snapshots (cfd.py, Phase 1). The
discrepancy net is trained on CFD snapshot points plus the exact
incompressible NS residual (physical coordinates, non-dimensional
per config.NONDIM: Re=200, St implicitly 1) and boundary conditions
(inlet parabolic profile, no-slip wall). Alpha is fixed at 4, the
CFD phase parameter; the MF model therefore does not take alpha as
an input (the 5-column input format (x/4, y, t, alpha/6, s) is kept
for compatibility with model.physics_residual / service, and the
alpha column is ignored).

Discrepancy scales (RMS of CFD-minus-analytic over training
snapshots, fluid points, pressure mean-aligned per snapshot):
Delta-u 0.48, Delta-v 0.20, Delta-p 3.91. The net predicts in
normalised units scaled by these, same trick as v2/v3 output
scaling, so no component is invisible to the loss.
"""
import time
import numpy as np
import torch
import torch.nn as nn

from .model import residual_mse
from .reference import radius, reference_field

ALPHA = 4.0
DELTA_SCALES = (0.48, 0.20, 3.91)
TRAIN_STENOSIS = (0.25, 0.5, 0.75)
HELDOUT_STENOSIS = (0.375, 0.625)


def analytic_torch(pts):
    """Differentiable analytic reference. pts: (N,5) scaled inputs
    (x/4, y, t, alpha/6, s). Returns (N,3) u/v/p. Mirrors
    reference.reference_field with alpha=4 (eta unclamped so
    gradients flow; collocation/data points are inside the lumen)."""
    x = 4.0 * pts[:, 0]; y = pts[:, 1]; t = pts[:, 2]; s = pts[:, 4]
    R = 1.0 - s * torch.exp(-(((x - 2.0) / 0.45) ** 2))
    eta = y / R
    U = 1.0 + 0.6 * torch.sin(2 * np.pi * t - 0.15 * ALPHA)
    u = (U / R) * (1.0 - eta ** 2)
    dRdx = s * torch.exp(-(((x - 2.0) / 0.45) ** 2)) * (2 * (x - 2.0) / 0.45 ** 2)
    v = -0.05 * u * dRdx * eta
    dpdx = 0.8 * (1.0 + 3.0 * s ** 2) * (1.0 + 0.05 * ALPHA) * U
    p = -dpdx * (4.0 - x) / 4.0
    return torch.stack([u, v, p], dim=1)


class MFNet(nn.Module):
    """Discrepancy net Delta_theta(x,y,t,s) + analytic base.
    forward(pts5) -> u_HF. Fourier features on (x/4, y, t) as in v3."""

    def __init__(self, hidden=128, depth=4, dropout=0.0,
                 fourier_features=32, fourier_sigma=2.0,
                 delta_scales=DELTA_SCALES, bc_factor="quadratic",
                 bl_thickness=0.03):
        super().__init__()
        assert bc_factor in ("quadratic", "tanh_bl")
        self.hidden, self.depth, self.dropout = hidden, depth, dropout
        self.fourier_features, self.fourier_sigma = fourier_features, fourier_sigma
        self.bc_factor, self.bl_thickness = bc_factor, bl_thickness
        d = 6  # (x/4, y, t, s, eta=y/R(x,s), R(x,s)) geometry-aware
        if fourier_features > 0:
            g = torch.Generator().manual_seed(1234)
            B = torch.randn(3, fourier_features, generator=g) * fourier_sigma
            self.register_buffer("fourier_B", B)
            d = 6 + 2 * fourier_features
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 3)]
        self.net = nn.Sequential(*layers)
        # Zero-init output head: Delta=0 at init, so u_HF starts as the
        # analytic field (residual ~9) instead of analytic+random net
        # (residual ~64 in pilot, which swamps the data term).
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("delta_scale",
                             torch.tensor(delta_scales, dtype=torch.float32))

    def _raw(self, pts, sign):
        x = 4.0 * pts[:, 0]; s = pts[:, 4]
        R = 1.0 - s * torch.exp(-(((x - 2.0) / 0.45) ** 2))
        eta = sign * pts[:, 1] / R
        # eta/R give the net wall-relative coordinates: the CFD field
        # (plug-like throat profile, thin boundary layer, antisymmetric
        # v) is organised by eta, not absolute y, and this is what
        # generalises across unseen stenosis.
        z = torch.stack([pts[:, 0], sign * pts[:, 1], pts[:, 2], s, eta, R],
                        dim=1)
        if self.fourier_features > 0:
            f_in = torch.stack([pts[:, 0], eta, pts[:, 2]], dim=1)
            proj = 2 * np.pi * (f_in @ self.fourier_B)
            z = torch.cat([z, torch.sin(proj), torch.cos(proj)], dim=1)
        return self.net(z)

    def delta(self, pts):
        # Hard symmetry: geometry/inlet symmetric in y, so u/p even,
        # v odd. Symmetrising Delta enforces this exactly and halves
        # what the net must learn (v generalisation was the weak point
        # in pilots: held-out rel-L2 v ~0.87 without it).
        fp = self._raw(pts, +1.0); fm = self._raw(pts, -1.0)
        even = 0.5 * (fp + fm); odd = 0.5 * (fp - fm)
        raw = torch.stack([even[:, 0], odd[:, 1], even[:, 2]], dim=1)
        # Hard BC factor for Delta-u/v: zero at wall (eta=+/-1, where
        # analytic already satisfies no-slip) and at inlet x=0 (where
        # analytic profile is exact); ramps in over x~0.3.
        # "quadratic" (Phase 2): (1-eta^2). Its wall gradient is
        # 2*scale*raw/R, so reaching CFD throat shear at s=0.625
        # (gamma~107 vs analytic ~23) needs raw~33 -- structurally
        # suppressed, a cause of the ~3x peak-WSS underestimate.
        # "tanh_bl" (WSS sprint): tanh(d/bl_thickness), d = wall
        # distance; wall gradient scale*raw/bl_thickness
        # (~16*raw at bl=0.03), so raw~5 suffices, and Delta still
        # vanishes exactly at the wall.
        x = 4.0 * pts[:, 0]; s = pts[:, 4]
        R = 1.0 - s * torch.exp(-(((x - 2.0) / 0.45) ** 2))
        eta = pts[:, 1] / R
        if self.bc_factor == "tanh_bl":
            d_wall = torch.clamp(R - torch.abs(pts[:, 1]), min=0.0)
            bc = torch.tanh(d_wall / self.bl_thickness) * \
                (1.0 - torch.exp(-x / 0.3))
        else:
            bc = (1.0 - eta ** 2) * (1.0 - torch.exp(-x / 0.3))
        raw = raw * torch.stack([bc, bc, torch.ones_like(bc)], dim=1)
        return raw * self.delta_scale

    def forward(self, pts):
        return analytic_torch(pts) + self.delta(pts)

    def config_dict(self):
        return {"hidden": self.hidden, "depth": self.depth,
                "dropout": self.dropout,
                "fourier_features": self.fourier_features,
                "fourier_sigma": self.fourier_sigma,
                "delta_scales": list(self.delta_scale.numpy()),
                "bc_factor": self.bc_factor,
                "bl_thickness": self.bl_thickness}


def load_snapshots(path, stenosis_list):
    """Fluid-point arrays per stenosis: dict s -> (pts5, Y) float32
    tensors. Pressure mean-aligned per snapshot (gauge)."""
    d = np.load(path)
    xc, yc = d["xc"], d["yc"]
    X, Yg = np.meshgrid(xc, yc, indexing="ij")
    out = {}
    for s in stenosis_list:
        fluid = np.abs(Yg) < radius(X, s)
        pts_all, y_all = [], []
        for i in range(len(d[f"s{s}_t"])):
            t = float(d[f"s{s}_t"][i] % 1.0)
            uc, vc, pc = d[f"s{s}_u"][i], d[f"s{s}_v"][i], d[f"s{s}_p"][i]
            pc = pc - pc[fluid].mean()
            n = int(fluid.sum())
            pts = np.stack([X[fluid] / 4, Yg[fluid], np.full(n, t),
                            np.full(n, ALPHA / 6), np.full(n, s)], 1)
            pts_all.append(pts)
            y_all.append(np.stack([uc[fluid], vc[fluid], pc[fluid]], 1))
        out[s] = (torch.tensor(np.concatenate(pts_all).astype(np.float32)),
                  torch.tensor(np.concatenate(y_all).astype(np.float32)))
    return out


def sample_collocation(rng, n, s_range=(0.2, 0.8), nearwall_frac=0.0):
    """Random fluid points for the PDE residual; s continuous so the
    physics term covers unseen stenosis, 25% of x near the throat.
    nearwall_frac>0 (WSS sprint): that fraction is dedicated
    near-wall throat points, wall distance d log-uniform in
    [0.002, 0.08], x~N(2,0.45). Baseline P(near-wall throat) is
    ~5%, so nearwall_frac=0.20 gives ~4-5x oversampling of the
    boundary-layer stratum."""
    s = rng.uniform(*s_range, n)
    near = rng.random(n) < 0.25
    x = np.where(near, np.clip(rng.normal(2.0, 0.45, n), 0.0, 4.0),
                 rng.uniform(0.0, 4.0, n))
    R = radius(x, s)
    y = rng.uniform(-1.0, 1.0, n) * R
    if nearwall_frac > 0:
        m = rng.random(n) < nearwall_frac
        k = int(m.sum())
        if k:
            x[m] = np.clip(rng.normal(2.0, 0.45, k), 0.0, 4.0)
            R[m] = radius(x[m], s[m])
            d = np.exp(rng.uniform(np.log(0.002), np.log(0.08), k))
            d = np.minimum(d, 0.99 * R[m])
            y[m] = rng.choice([-1.0, 1.0], k) * (R[m] - d)
    t = rng.uniform(0.0, 1.0, n)
    return torch.tensor(np.stack(
        [x / 4, y, t, np.full(n, ALPHA / 6), s], 1).astype(np.float32))


def wall_shear_targets(path, stenosis_list):
    """CFD wall-shear-rate targets gamma(x, phase) at the top wall
    from cell-centred snapshots: quadratic fit u=gamma*d+c*d^2 over
    d<0.08 per x column (same estimator/window as
    cfd.MACSolver.wall_shear_rate_throat; cell-centred fit peaks
    agree with the solver's face-based peaks within ~5% on the
    training stenoses). Returns dict with xc, phases (t%1), and
    gamma array (n_stenosis, n_phase, nx). Training stenoses only
    in the WSS sprint -- held-out CFD is never a target."""
    d = np.load(path)
    xc, yc = d["xc"], d["yc"]
    gammas, phases = [], None
    for s in stenosis_list:
        phases = d[f"s{s}_t"] % 1.0
        g_all = []
        for i in range(len(phases)):
            u = d[f"s{s}_u"][i]                       # (nx, ny)
            dist = radius(xc, s)[:, None] - yc[None, :]
            mask = (dist > 0) & (dist < 0.08)
            dd = np.where(mask, dist, 0.0)
            uu = np.where(mask, u, 0.0)
            s2 = (dd ** 2).sum(1); s3 = (dd ** 3).sum(1)
            s4 = (dd ** 4).sum(1)
            b1 = (dd * uu).sum(1); b2 = (dd ** 2 * uu).sum(1)
            det = s2 * s4 - s3 ** 2
            gamma = np.where(det > 0, (s4 * b1 - s3 * b2) /
                             np.where(det > 0, det, 1.0), 0.0)
            g_all.append(np.abs(gamma))
        gammas.append(np.stack(g_all))
    return {"xc": xc, "phases": phases,
            "gamma": np.stack(gammas), "stenosis": list(stenosis_list)}


def sample_wss(rng, n, targets):
    """Wall points + CFD gamma targets. x: 70% throat-weighted
    N(2,0.45), 30% uniform; stenosis/phase from the training
    snapshots; gamma linearly interpolated in x. Returns pts5 at
    the top wall y=R(x,s) and target gamma (n,)."""
    sten = targets["stenosis"]; gamma = targets["gamma"]
    xc = targets["xc"]; phases = targets["phases"]
    si = rng.integers(0, len(sten), n)
    pi = rng.integers(0, len(phases), n)
    s = np.array(sten)[si]
    x = np.where(rng.random(n) < 0.7,
                 np.clip(rng.normal(2.0, 0.45, n), 0.1, 3.9),
                 rng.uniform(0.1, 3.9, n))
    # linear interpolation in x on the uniform xc grid
    pos = np.clip((x - xc[0]) / (xc[1] - xc[0]), 0, len(xc) - 1.001)
    i0 = pos.astype(int); frac = pos - i0
    g = gamma[si, pi, i0] * (1 - frac) + gamma[si, pi, i0 + 1] * frac
    y = radius(x, s)
    pts = torch.tensor(np.stack(
        [x / 4, y, phases[pi], np.full(n, ALPHA / 6), s], 1
    ).astype(np.float32))
    return pts, torch.tensor(g.astype(np.float32))


def sample_bc(rng, n, s_range=(0.2, 0.8)):
    """Boundary points + targets: half inlet (x=0, parabolic profile),
    half wall (y=+/-R(x), no-slip). Returns pts5, Y (u,v only used)."""
    half = n // 2
    s1 = rng.uniform(*s_range, half); t1 = rng.uniform(0, 1, half)
    y1 = rng.uniform(-1, 1, half)
    U = 1.0 + 0.6 * np.sin(2 * np.pi * t1 - 0.15 * ALPHA)
    inlet_pts = np.stack([np.zeros(half), y1, t1,
                          np.full(half, ALPHA / 6), s1], 1)
    inlet_y = np.stack([U * (1 - y1 ** 2), np.zeros(half)], 1)
    m = n - half
    s2 = rng.uniform(*s_range, m); t2 = rng.uniform(0, 1, m)
    x2 = rng.uniform(0, 4, m)
    y2 = rng.choice([-1.0, 1.0], m) * radius(x2, s2)
    wall_pts = np.stack([x2 / 4, y2, t2, np.full(m, ALPHA / 6), s2], 1)
    wall_y = np.zeros((m, 2))
    pts = torch.tensor(np.concatenate([inlet_pts, wall_pts]).astype(np.float32))
    Y = torch.tensor(np.concatenate([inlet_y, wall_y]).astype(np.float32))
    return pts, Y


def train_mf(variant, seed=42, steps=3000, hidden=128, lr=3e-3,
             batch_data=512, batch_collocation=512, batch_bc=256,
             physics_weight=0.1, bc_weight=1.0, data_weight=1.0, weight_decay=0.0, fourier_features=32,
             train_data=None, log_mlflow=True, run_name=None,
             bc_factor="quadratic", bl_thickness=0.03,
             nearwall_data_frac=0.0, nearwall_collocation_frac=0.0,
             wss_weight_max=0.0, batch_wss=128,
             wss_warmup_frac=0.4, wss_ramp_end_frac=0.7,
             wss_targets=None):
    """variant: 'data' (CFD only), 'physics' (PDE+BC only),
    'mf' (CFD + PDE + BC). Returns (model, history, seconds).

    WSS sprint options (defaults = Phase 2 behaviour):
    nearwall_data_frac: fraction of each stenosis's data batch drawn
    from the near-wall throat stratum (d<0.08, |x-2|<0.9; natural
    fraction ~4%, so 0.15 is ~3.6x oversampling).
    nearwall_collocation_frac: see sample_collocation.
    wss_weight_max>0: direct wall-gradient supervision against CFD
    gamma targets (training stenoses only), two-stage curriculum --
    weight 0 until wss_warmup_frac of steps (interior/BC warm-up),
    linear ramp to the cap wss_weight_max at wss_ramp_end_frac,
    then held. Loss is smooth-L1 (beta=0.5) on relative gamma
    error, so its gradient is bounded."""
    assert variant in ("data", "physics", "mf")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if train_data is None:
        train_data = load_snapshots("artifacts/cfd_snapshots.npz",
                                    TRAIN_STENOSIS)
    model = MFNet(hidden=hidden, fourier_features=fourier_features,
                  bc_factor=bc_factor, bl_thickness=bl_thickness)
    if wss_weight_max > 0 and wss_targets is None:
        wss_targets = wall_shear_targets("artifacts/cfd_snapshots.npz",
                                         TRAIN_STENOSIS)
    # near-wall throat indices per stenosis for oversampled data
    near_idx = {}
    if nearwall_data_frac > 0:
        for s, (P, Y) in train_data.items():
            x = 4.0 * P[:, 0].numpy(); y = P[:, 1].numpy()
            d_wall = radius(x, s) - np.abs(y)
            near_idx[s] = torch.tensor(np.where(
                (d_wall < 0.08) & (np.abs(x - 2.0) < 0.9))[0])
    scale = torch.tensor(DELTA_SCALES, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    run = None
    if log_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("pinn-stenosis")
            run = mlflow.start_run(run_name=run_name or f"mf-{variant}-seed{seed}")
            mlflow.log_params({"variant": variant, "seed": seed, "steps": steps,
                               "hidden": hidden, "lr": lr,
                               "physics_weight": physics_weight,
                               "bc_weight": bc_weight, "data_weight": data_weight,
                               "batch_data": batch_data,
                               "batch_collocation": batch_collocation,
                               "bc_factor": bc_factor,
                               "bl_thickness": bl_thickness,
                               "nearwall_data_frac": nearwall_data_frac,
                               "nearwall_collocation_frac":
                                   nearwall_collocation_frac,
                               "wss_weight_max": wss_weight_max,
                               "batch_wss": batch_wss})
        except Exception as e:
            print(f"mlflow unavailable ({e}); continuing without tracking")
    sten = list(train_data.keys())
    t0 = time.time(); history = []
    for step in range(steps):
        model.train(); opt.zero_grad()
        loss = 0.0; parts = {}
        if variant in ("data", "mf"):
            # equal weight per stenosis (fluid-point counts differ)
            xs, ys = [], []
            per = batch_data // len(sten)
            for s in sten:
                P, Y = train_data[s]
                if nearwall_data_frac > 0:
                    k = int(round(nearwall_data_frac * per))
                    pool = near_idx[s]
                    idx = torch.cat([
                        torch.randint(len(P), (per - k,)),
                        pool[torch.randint(len(pool), (k,))]])
                else:
                    idx = torch.randint(len(P), (per,))
                xs.append(P[idx]); ys.append(Y[idx])
            X = torch.cat(xs); Y = torch.cat(ys)
            comp = (((model(X) - Y) / scale) ** 2).mean(dim=0)
            data_loss = comp.mean()
            loss = loss + data_weight * data_loss
            parts.update(data=float(data_loss.detach()),
                         data_u=float(comp[0].detach()),
                         data_v=float(comp[1].detach()),
                         data_p=float(comp[2].detach()))
        if wss_weight_max > 0:
            frac_done = step / max(steps - 1, 1)
            ramp = np.clip((frac_done - wss_warmup_frac) /
                           max(wss_ramp_end_frac - wss_warmup_frac, 1e-9),
                           0.0, 1.0)
            w_wss = wss_weight_max * float(ramp)
            if w_wss > 0:
                W, g_target = sample_wss(rng, batch_wss, wss_targets)
                W = W.clone().detach().requires_grad_(True)
                u_wall = model(W)[:, 0]
                du_dy = torch.autograd.grad(
                    u_wall, W, torch.ones_like(u_wall),
                    create_graph=True)[0][:, 1]
                gamma_pred = -du_dy          # top wall: du/dy < 0
                rel = (gamma_pred - g_target) / \
                    torch.clamp(g_target, min=5.0)
                wss_loss = torch.nn.functional.smooth_l1_loss(
                    rel, torch.zeros_like(rel), beta=0.5)
                loss = loss + w_wss * wss_loss
                parts.update(wss=float(wss_loss.detach()),
                             wss_weight=w_wss,
                             gamma_pred_mean=float(
                                 gamma_pred.detach().mean()),
                             gamma_target_mean=float(g_target.mean()))
        if variant in ("physics", "mf"):
            C = sample_collocation(
                rng, batch_collocation,
                nearwall_frac=nearwall_collocation_frac)
            phys = residual_mse(model, C, 200.0, physical=True)
            B, Yb = sample_bc(rng, batch_bc)
            bc = (((model(B)[:, :2] - Yb) /
                   torch.tensor([0.48, 0.20])) ** 2).mean()
            loss = loss + physics_weight * phys + bc_weight * bc
            parts.update(physics=float(phys.detach()), bc=float(bc.detach()))
        loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == steps - 1:
            rec = {"step": step, "loss": float(loss.detach()), **parts}
            history.append(rec); print(rec, flush=True)
            if run:
                import mlflow
                mlflow.log_metrics(rec, step=step)
    secs = time.time() - t0
    if run:
        import mlflow
        mlflow.log_metric("train_seconds", secs); mlflow.end_run()
        print(f"mlflow run {run.info.run_id} ({run_name or variant})")
    print(f"trained {variant} seed={seed} in {secs:.1f}s")
    return model, history, secs


def throat_wss(field_fn, stenosis, phases):
    """Peak throat wall-shear rate over phases: quadratic fit
    u = gamma*d + c*d^2 over d<0.08 from wall at x=2 (same estimator
    as cfd.MACSolver.wall_shear_rate_throat). field_fn(pts5)->(N,3)."""
    R = float(radius(2.0, stenosis))
    d = np.linspace(0.004, 0.08, 20)
    y = R - d
    A = np.stack([d, d ** 2], 1)
    peak = 0.0
    for t in phases:
        pts = torch.tensor(np.stack(
            [np.full(len(y), 0.5), y, np.full(len(y), t),
             np.full(len(y), ALPHA / 6), np.full(len(y), stenosis)],
            1).astype(np.float32))
        with torch.no_grad():
            u = field_fn(pts)[:, 0].numpy()
        coef, *_ = np.linalg.lstsq(A, u, rcond=None)
        peak = max(peak, abs(float(coef[0])))
    return peak


def evaluate_field(field_fn, heldout, cfd_peak_wss, resid_seed=7,
                   resid_points=2048):
    """Held-out CFD metrics: rel-L2 u/v/p (CFD denominator, pressure
    mean-aligned per snapshot via load_snapshots gauge; prediction
    pressure aligned per stenosis pool), peak throat WSS error,
    PDE residual MSE (physical) at held-out stenosis."""
    rng = np.random.default_rng(resid_seed)
    per_s, pooled_pred, pooled_true = {}, [], []
    for s, (P, Y) in heldout.items():
        with torch.no_grad():
            pred = torch.cat([field_fn(P[i:i + 8192])
                              for i in range(0, len(P), 8192)]).numpy()
        true = Y.numpy()
        pred = pred.copy()
        pred[:, 2] -= pred[:, 2].mean() - true[:, 2].mean()
        rel = {c: float(np.linalg.norm(pred[:, j] - true[:, j]) /
                        np.linalg.norm(true[:, j]))
               for j, c in enumerate("uvp")}
        phases = sorted(set(np.round(P[:, 2].numpy(), 4)))
        wss = throat_wss(field_fn, s, phases)
        per_s[str(s)] = {**{f"rel_l2_{k}": v for k, v in rel.items()},
                         "peak_wss": wss, "cfd_peak_wss": cfd_peak_wss[s],
                         "peak_wss_rel_err": abs(wss - cfd_peak_wss[s]) / cfd_peak_wss[s]}
        pooled_pred.append(pred); pooled_true.append(true)
    pred = np.concatenate(pooled_pred); true = np.concatenate(pooled_true)
    pooled = {f"rel_l2_{c}": float(np.linalg.norm(pred[:, j] - true[:, j]) /
                                   np.linalg.norm(true[:, j]))
              for j, c in enumerate("uvp")}
    # PDE residual at held-out stenosis values
    res = []
    for s in heldout:
        n = resid_points // len(heldout)
        x = rng.uniform(0, 4, n); R = radius(x, s)
        y = rng.uniform(-1, 1, n) * R; t = rng.uniform(0, 1, n)
        C = torch.tensor(np.stack([x / 4, y, t, np.full(n, ALPHA / 6),
                                   np.full(n, s)], 1).astype(np.float32))
        with torch.enable_grad():
            res.append(float(residual_mse(field_fn, C, 200.0,
                                          physical=True).detach()))
    return {"pooled": pooled, "per_stenosis": per_s,
            "peak_wss_rel_err_mean": float(np.mean(
                [v["peak_wss_rel_err"] for v in per_s.values()])),
            "pde_residual_mse_physical": float(np.mean(res))}
