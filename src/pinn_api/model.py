import torch
import torch.nn as nn

class PINN(nn.Module):
    """Inputs (x/4, y, t, alpha/6, stenosis) -> (u, v, p). Dropout enables
    MC-dropout uncertainty at inference.

    The network predicts in normalised units; outputs are multiplied by
    per-component scales (reference RMS of u/v/p). Without this, v
    (RMS ~0.008 vs ~0.9 for u/p) is invisible to an MSE loss. Scaling the
    output head keeps gradients to the shared trunk comparable across
    components, unlike raw inverse-variance loss weighting.

    v3: optional random Fourier features on the spatial/temporal inputs
    (x/4, y, t) to counter tanh spectral bias at the stenosis throat,
    where the field varies fastest. The projection matrix is a fixed
    buffer (seeded), so checkpoints are self-contained."""
    def __init__(self, hidden=64, depth=4, dropout=0.05,
                 output_scales=(0.8955, 0.007565, 0.9110),
                 fourier_features=0, fourier_sigma=2.0):
        super().__init__()
        self.fourier_features = fourier_features
        d = 5
        if fourier_features > 0:
            g = torch.Generator().manual_seed(1234)
            B = torch.randn(3, fourier_features, generator=g) * fourier_sigma
            self.register_buffer("fourier_B", B)
            d = 5 + 2 * fourier_features
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 3)]
        self.net = nn.Sequential(*layers)
        self.register_buffer("output_scale",
                             torch.tensor(output_scales, dtype=torch.float32))

    def forward(self, x):
        if self.fourier_features > 0:
            proj = 2 * torch.pi * (x[:, :3] @ self.fourier_B)
            x = torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=1)
        return self.net(x) * self.output_scale

def physics_residual(model, pts, reynolds=200.0, physical=False):
    """Incompressible Navier-Stokes residual (continuity + x/y momentum)
    via autograd. pts: (N,5) scaled inputs (x/4, y, t, alpha/6, stenosis).

    physical=False (legacy, baseline/v2): x-derivatives are w.r.t. the
    scaled coordinate x/4, so u_x is 4x and u_xx 16x the physical value.
    physical=True: chain-rule corrected to physical coordinates
    (d/dx = 1/4 d/d(x/4), d2/dx2 = 1/16 d2/d(x/4)2); y and t inputs are
    already physical. Both are reported in evaluation for comparability."""
    pts = pts.clone().detach().requires_grad_(True)
    out = model(pts)
    u, v, p = out[:, 0], out[:, 1], out[:, 2]
    def grad(f):
        return torch.autograd.grad(f, pts, torch.ones_like(f), create_graph=True)[0]
    gu, gv, gp = grad(u), grad(v), grad(p)
    sx = 0.25 if physical else 1.0  # d/dx_phys = sx * d/d(x/4)
    u_t, u_x, u_y = gu[:, 2], sx * gu[:, 0], gu[:, 1]
    v_t, v_x, v_y = gv[:, 2], sx * gv[:, 0], gv[:, 1]
    p_x, p_y = sx * gp[:, 0], gp[:, 1]
    def second(f_scaled_deriv, col):
        # f_scaled_deriv is d/d(x/4) (col 0) or d/dy (col 1); differentiate
        # again w.r.t. the same scaled input column.
        g = torch.autograd.grad(f_scaled_deriv, pts,
                                torch.ones_like(f_scaled_deriv),
                                create_graph=True)[0]
        return g[:, col]
    u_xx = (sx ** 2) * second(gu[:, 0], 0); u_yy = second(u_y, 1)
    v_xx = (sx ** 2) * second(gv[:, 0], 0); v_yy = second(v_y, 1)
    nu = 1.0 / reynolds
    cont = u_x + v_y
    mom_x = u_t + u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    mom_y = v_t + u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)
    return cont, mom_x, mom_y

def residual_mse(model, pts, reynolds=200.0, physical=False):
    c, mx, my = physics_residual(model, pts, reynolds, physical=physical)
    return (c**2).mean() + (mx**2).mean() + (my**2).mean()
