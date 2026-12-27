"""Analytic reference solution used as synthetic ground truth.

Non-dimensional 2-D channel, x in [0,4], y in [-R(x), R(x)], t in [0,1]
(one cardiac cycle). Stenosis: R(x) = 1 - s*exp(-((x-2)/0.45)^2),
s = stenosis fraction. Pulsatile Poiseuille/Womersley-style profile:

    u(x,y,t) = U(t) / R(x) * (1 - (y/R(x))^2),  U(t)=1+0.6*sin(2*pi*t - phi)
    phi = 0.15*alpha  (phase lag grows with Womersley number alpha)
    v        = small continuity correction ~ -0.05*u*dR/dx*(y/R)
    p(x,t)   = -dpdx * (4-x), dpdx grows with stenosis and alpha

This is a *reference model*, not CFD: it gives the PINN a reproducible
target and the eval harness a held-out comparison. Swapping in CFD data
only changes this module.
"""
import numpy as np

def radius(x, stenosis):
    return 1.0 - stenosis * np.exp(-(((x - 2.0) / 0.45) ** 2))

def reference_field(x, y, t, alpha, stenosis):
    """Return u, v, p arrays for broadcastable inputs."""
    x, y, t = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in (x, y, t)])
    R = radius(x, stenosis)
    eta = np.clip(y / R, -1.0, 1.0)
    phase = 0.15 * alpha
    U = 1.0 + 0.6 * np.sin(2 * np.pi * t - phase)
    u = (U / R) * (1.0 - eta ** 2)
    dRdx = stenosis * np.exp(-(((x - 2.0) / 0.45) ** 2)) * (2 * (x - 2.0) / 0.45 ** 2)
    v = -0.05 * u * dRdx * eta
    dpdx = 0.8 * (1.0 + 3.0 * stenosis ** 2) * (1.0 + 0.05 * alpha) * U
    p = -dpdx * (4.0 - x) / 4.0
    return u, v, p

def wall_shear(alpha, stenosis, t=0.25):
    """Non-dimensional wall shear stress at the stenosis throat (x=2)."""
    R = radius(2.0, stenosis)
    U = 1.0 + 0.6 * np.sin(2 * np.pi * t - 0.15 * alpha)
    # du/dy at wall for parabolic profile: -2U/R^2 (mu=1 non-dim)
    return float(abs(2.0 * U / R ** 2))

def sample_points(rng, n, alpha_range=(2.0, 6.0), stenosis_range=(0.0, 0.7)):
    """Random (x, y, t, alpha, stenosis) inside the domain."""
    alpha = rng.uniform(*alpha_range, n)
    stenosis = rng.uniform(*stenosis_range, n)
    x = rng.uniform(0.0, 4.0, n)
    R = radius(x, stenosis)
    y = rng.uniform(-1.0, 1.0, n) * R
    t = rng.uniform(0.0, 1.0, n)
    return x, y, t, alpha, stenosis
