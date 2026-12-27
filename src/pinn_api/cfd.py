"""CFD ground truth: 2-D incompressible Navier-Stokes, MAC staggered
grid + Chorin projection + Brinkman volume penalisation for the
stenosed wall.

Why not FEniCSx/OpenFOAM: neither is installable in this VM
(no pip distribution for fenics-dolfinx/dolfinx; apt-get update did
not complete in 5 min, no conda/docker). This solver is the fallback
CFD; it is validated against analytic Poiseuille flow, mass
conservation and mesh refinement (experiments/run_cfd.py) rather
than trusted blindly. It solves exactly the PDE the PINN residual
uses:  u_t + (u.grad)u = -grad p + (1/Re) lap u,  div u = 0,
Re=200, non-dimensional (x*=x/R0 in [0,4], y*=y/R0, t*=t/T,
p*=p/(rho U0^2); see config.NONDIM).

Geometry: R(x) = 1 - s*exp(-((x-2)/0.45)^2), s = stenosis fraction
(radius/height reduction). Walls via penalisation mask
chi = 0.5*(1+tanh((|y|-R(x))/(1.5*dy))), implicit damping
u /= (1 + dt*chi/eps), eps=1e-4.
Inlet: pulsatile parabolic u(0,y,t) = U(t)(1-y^2),
U(t) = 1 + 0.6 sin(2 pi t - 0.15*alpha), alpha=4 (matches the
analytic reference's inlet/phase convention; note alpha here is
only a phase parameter -- see config.NONDIM).
Outlet: zero-gradient predictor + uniform flux correction so outlet
flux = inlet flux exactly (global mass conservation), then
projection with Neumann phi everywhere (DCT Poisson solve).
Top/bottom: no-slip via penalisation + v=0 at y=+/-1 faces.
"""
import numpy as np
from scipy.fft import dctn, idctn

def radius(x, s):
    return 1.0 - s * np.exp(-(((x - 2.0) / 0.45) ** 2))

def _upwind_deriv(f, vel, h, axis):
    """First derivative of f along axis, upwinded by sign of vel."""
    # edge-replicated neighbours (no periodic wrap)
    pad = [(0, 0)] * f.ndim; pad[axis] = (1, 1)
    g = np.pad(f, pad, mode="edge")
    sl = [slice(None)] * f.ndim
    sl[axis] = slice(2, None); fp = g[tuple(sl)]
    sl[axis] = slice(None, -2); fm = g[tuple(sl)]
    d_fwd = (fp - f) / h
    d_bwd = (f - fm) / h
    return np.where(vel > 0, d_bwd, d_fwd)

def _lap_u(f, dx, dy):
    """Laplacian for u faces: no-slip ghost (u_ghost=-u_edge) at
    y=+/-1 walls, zero-gradient in x."""
    lap = _lap(f, dx, dy)
    lap[:, 0] += (-2 * f[:, 0]) / dy**2   # replace Neumann with no-slip ghost
    lap[:, -1] += (-2 * f[:, -1]) / dy**2
    return lap

def _lap(f, dx, dy):
    lap = np.zeros_like(f)
    lap[1:-1, :] += (f[2:, :] - 2 * f[1:-1, :] + f[:-2, :]) / dx**2
    lap[:, 1:-1] += (f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]) / dy**2
    # Neumann-ish (zero gradient) at domain edges for the predictor;
    # physical BCs are enforced separately.
    lap[0, :] += (f[1, :] - f[0, :]) / dx**2
    lap[-1, :] += (f[-2, :] - f[-1, :]) / dx**2
    lap[:, 0] += (f[:, 1] - f[:, 0]) / dy**2
    lap[:, -1] += (f[:, -2] - f[:, -1]) / dy**2
    return lap

class MACSolver:
    def __init__(self, stenosis=0.5, nx=200, ny=100, dt=0.001,
                 reynolds=200.0, alpha=4.0, eps=1e-4, steady=False):
        self.s, self.nx, self.ny, self.dt = stenosis, nx, ny, dt
        self.nu = 1.0 / reynolds
        self.alpha, self.eps, self.steady = alpha, eps, steady
        self.dx, self.dy = 4.0 / nx, 2.0 / ny
        self.xc = (np.arange(nx) + 0.5) * self.dx
        self.yc = -1.0 + (np.arange(ny) + 0.5) * self.dy
        self.xf = np.arange(nx + 1) * self.dx
        self.yf = -1.0 + np.arange(ny + 1) * self.dy
        # penalisation masks on u faces (nx+1, ny) and v faces (nx, ny+1)
        # Sharp mask: a smooth tanh mask damped the near-wall fluid
        # layer itself (chi~0.34 at the wall-adjacent centres for a
        # straight channel, centreline velocity 0.90 instead of 1).
        # Sharp chi is stair-stepped at O(dy) but leaves the lumen
        # untouched; mesh refinement controls the wall error.
        Ru = radius(self.xf[:, None], stenosis)
        self.chi_u = (np.abs(self.yc[None, :]) >= Ru).astype(float)
        Rv = radius(self.xc[:, None], stenosis)
        self.chi_v = (np.abs(self.yf[None, :]) >= Rv).astype(float)
        self.u = np.zeros((nx + 1, ny)); self.v = np.zeros((nx, ny + 1))
        self.p = np.zeros((nx, ny)); self.t = 0.0
        # DCT Poisson eigenvalues, cell-centred Neumann both directions
        kx = -4 / self.dx**2 * np.sin(np.pi * np.arange(nx) / (2 * nx))**2
        ky = -4 / self.dy**2 * np.sin(np.pi * np.arange(ny) / (2 * ny))**2
        self.eig = kx[:, None] + ky[None, :]
        self.eig[0, 0] = 1.0  # null mode fixed by zero mean

    def inlet_U(self, t):
        if self.steady:
            return 1.0
        return 1.0 + 0.6 * np.sin(2 * np.pi * t - 0.15 * self.alpha)

    def _apply_bc(self, t):
        U = self.inlet_U(t)
        self.u[0, :] = U * (1 - self.yc**2)
        self.v[0, :] = 0.0
        self.v[:, 0] = 0.0; self.v[:, -1] = 0.0

    def step(self):
        dt, dx, dy, nu = self.dt, self.dx, self.dy, self.nu
        u, v = self.u, self.v
        self._apply_bc(self.t)
        # v interpolated to u faces, u interpolated to v faces
        v_at_u = np.zeros_like(u)
        v_at_u[1:-1, :] = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])
        v_at_u[0, :] = v_at_u[1, :]; v_at_u[-1, :] = v_at_u[-2, :]
        u_at_v = np.zeros_like(v)
        u_at_v[:, 1:-1] = 0.25 * (u[:-1, :-1] + u[1:, :-1] + u[:-1, 1:] + u[1:, 1:])
        u_at_v[:, 0] = u_at_v[:, 1]; u_at_v[:, -1] = u_at_v[:, -2]
        # predictor: explicit advection (upwind) + diffusion
        dudx = _upwind_deriv(u, u, dx, 0); dudy = _upwind_deriv(u, v_at_u, dy, 1)
        dvdx = _upwind_deriv(v, u_at_v, dx, 0); dvdy = _upwind_deriv(v, v, dy, 1)
        # pressure gradient of current p on faces (Chorin: phi is the
        # increment; without -grad p in the predictor, diffusion decay
        # of a developed profile is unopposed and centreline -> mean)
        gp_u = np.zeros_like(u); gp_u[1:-1, :] = (self.p[1:, :] - self.p[:-1, :]) / dx
        gp_u[0, :] = gp_u[1, :]; gp_u[-1, :] = gp_u[-2, :]
        gp_v = np.zeros_like(v); gp_v[:, 1:-1] = (self.p[:, 1:] - self.p[:, :-1]) / dy
        u_star = u + dt * (-(u * dudx + v_at_u * dudy) + nu * _lap_u(u, dx, dy) - gp_u)
        v_star = v + dt * (-(u_at_v * dvdx + v * dvdy) + nu * _lap(v, dx, dy) - gp_v)
        # penalisation (implicit damping in solid)
        u_star /= (1 + dt * self.chi_u / self.eps)
        v_star /= (1 + dt * self.chi_v / self.eps)
        # BCs on predictor
        self.u, self.v = u_star, v_star
        self._apply_bc(self.t + dt)
        u_star, v_star = self.u, self.v
        # outlet zero-gradient + exact global mass balance
        u_star[-1, :] = u_star[-2, :]
        q_in = np.sum(u_star[0, :]) * dy
        q_out = np.sum(u_star[-1, :]) * dy
        # distribute correction over outlet faces inside the lumen
        w = 1.0 - self.chi_u[-1, :]
        if w.sum() > 0:
            u_star[-1, :] += (q_in - q_out) / (dy * w.sum()) * w
        # projection
        div = (u_star[1:, :] - u_star[:-1, :]) / dx + (v_star[:, 1:] - v_star[:, :-1]) / dy
        rhs = div / dt
        rhs -= rhs.mean()  # compatibility for Neumann Poisson
        phi = idctn(dctn(rhs, type=2, norm="ortho") / self.eig, type=2, norm="ortho")
        self.u = u_star.copy(); self.v = v_star.copy()
        self.u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / dx
        # inlet/outlet faces unchanged: Neumann phi => zero normal
        # gradient at boundary faces (flux balance enforced above).
        self.v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / dy
        self.p = self.p + phi - phi.mean()
        self._apply_bc(self.t + dt)
        self.t += dt
        return div

    def fields_centred(self):
        """Cell-centred u, v, p and coordinates."""
        uc = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        vc = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
        return self.xc, self.yc, uc, vc, self.p

    def divergence_rms(self):
        div = (self.u[1:, :] - self.u[:-1, :]) / self.dx + \
              (self.v[:, 1:] - self.v[:, :-1]) / self.dy
        fluid = (np.abs(self.yc[None, :]) < radius(self.xc[:, None], self.s))
        return float(np.sqrt(np.mean(div[fluid]**2))), float(np.abs(div[fluid]).max())

    def fluxes(self):
        q_in = float(np.sum(self.u[0, :]) * self.dy)
        q_out = float(np.sum(self.u[-1, :]) * self.dy)
        i_throat = int(np.argmin(np.abs(self.xf - 2.0)))
        q_throat = float(np.sum(self.u[i_throat, :]) * self.dy)
        return q_in, q_throat, q_out

    def centreline_u(self, x_target=2.0):
        i = int(np.argmin(np.abs(self.xf - x_target)))
        j = int(np.argmin(np.abs(self.yc)))
        return float(self.u[i, j])

    def wall_shear_rate_throat(self):
        """du/dy magnitude at throat wall (x=2, y=+R): quadratic fit
        u = gamma*d + c*d^2 (d = distance from wall, no-slip at d=0)
        over a FIXED physical window d<0.08 so the estimate is
        comparable across meshes (a dy-scaled window gave 42.5->47.2
        medium->fine purely from sampling closer to the wall).
        Reference wall_shear() returns this same quantity (mu=1)."""
        i = int(np.argmin(np.abs(self.xf - 2.0)))
        R = radius(2.0, self.s)
        dist = R - self.yc
        m = (dist > 0) & (dist < 0.08)
        if m.sum() < 3:
            m = (dist > 0) & (dist < 4 * self.dy)
        A = np.stack([dist[m], dist[m]**2], 1)
        coef, *_ = np.linalg.lstsq(A, self.u[i, m], rcond=None)
        return abs(float(coef[0]))
