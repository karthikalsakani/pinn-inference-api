"""WSS grid convergence + wall-gradient estimator audit (2026-12-27).

Phase 1 mesh independence covered s=0.5 peak WSS only. This extends
it to the held-out geometries s=0.375/0.625, adds integrated throat
shear (time-mean and peak over cycle 3 of integral of gamma_top(x)
over x in [1.1, 2.9]), and audits the wall-gradient estimator at
the throat on each grid:
  - quad08: current estimator, quadratic fit u=gamma*d+c*d^2, d<0.08
  - quad04: same fit, d<0.04 (closer to wall, fewer points)
  - cubic08 / cubic12: higher-order extrapolated fit
    u=gamma*d+c2*d^2+c3*d^3, d<0.08 / d<0.12
  - fd_nearest: first-order one-sided FD, u_nearest/d_nearest
All from u-face values at the throat column, sampled every 0.01 in
cycle 3 (same protocol as run_cfd.py). Grids 100x50 / 200x100 /
320x160 with dt scaled as in Phase 1. Writes
artifacts/wss_grid_convergence.json.
"""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from pinn_api.cfd import MACSolver, radius

GRIDS = [(100, 50, 0.002), (200, 100, 0.001), (320, 160, 0.000625)]
STENOSIS = [0.375, 0.625]
ESTIMATORS = ["quad08", "quad04", "cubic08", "cubic12", "fd_nearest"]


def gamma_profile(solver):
    """gamma_top(x) for all u-face columns, quadratic fit d<0.08
    (vectorised 2x2 normal equations)."""
    R = radius(solver.xf, solver.s)[:, None]
    dist = R - solver.yc[None, :]
    mask = (dist > 0) & (dist < 0.08)
    dd = np.where(mask, dist, 0.0)
    uu = np.where(mask, solver.u, 0.0)
    s2 = (dd ** 2).sum(1); s3 = (dd ** 3).sum(1); s4 = (dd ** 4).sum(1)
    b1 = (dd * uu).sum(1); b2 = (dd ** 2 * uu).sum(1)
    det = s2 * s4 - s3 ** 2
    gamma = np.where(det > 0, (s4 * b1 - s3 * b2) /
                     np.where(det > 0, det, 1.0), 0.0)
    return np.abs(gamma)


def throat_estimators(solver):
    """All wall-gradient estimators at x=2, top wall, from u faces."""
    i = int(np.argmin(np.abs(solver.xf - 2.0)))
    R = float(radius(2.0, solver.s))
    d = R - solver.yc
    u = solver.u[i]
    out = {}
    for name, window, deg in [("quad08", 0.08, 2), ("quad04", 0.04, 2),
                              ("cubic08", 0.08, 3), ("cubic12", 0.12, 3)]:
        m = (d > 0) & (d < window)
        if m.sum() < deg:
            out[name] = float("nan"); continue
        A = np.stack([d[m] ** k for k in range(1, deg + 1)], 1)
        coef, *_ = np.linalg.lstsq(A, u[m], rcond=None)
        out[name] = abs(float(coef[0]))
        out[name + "_npts"] = int(m.sum())
    m = d > 0
    j = int(np.argmin(np.where(m, d, np.inf)))
    out["fd_nearest"] = abs(float(u[j] / d[j]))
    out["fd_nearest_d"] = float(d[j])
    return out


def run_case(stenosis, nx, ny, dt, cycles=3):
    s = MACSolver(stenosis=stenosis, nx=nx, ny=ny, dt=dt)
    s.u[:, :] = (s.inlet_U(0) * (1 - s.yc ** 2))[None, :] * (1 - s.chi_u)
    n = int(cycles / dt)
    every = max(1, int(0.01 / dt))
    throat = {k: [] for k in ESTIMATORS}
    integrated, centreline = [], []
    xmask = (s.xf >= 1.1) & (s.xf <= 2.9)
    for i in range(n):
        s.step()
        if s.t >= cycles - 1 and i % every == 0:
            est = throat_estimators(s)
            for k in ESTIMATORS:
                throat[k].append(est[k])
            g = gamma_profile(s)
            integrated.append(float(np.trapezoid(g[xmask], s.xf[xmask])))
            centreline.append(s.centreline_u(2.0))
    # estimator point counts / FD distance at final state
    est = throat_estimators(s)
    return {
        "nx": nx, "ny": ny, "dt": dt, "dy": s.dy,
        "peak_wss_throat_quad08": float(np.max(throat["quad08"])),
        "mean_wss_throat_quad08": float(np.mean(throat["quad08"])),
        "peak_integrated_throat_shear": float(np.max(integrated)),
        "mean_integrated_throat_shear": float(np.mean(integrated)),
        "peak_centreline_throat": float(np.max(centreline)),
        "divergence_rms": s.divergence_rms()[0],
        "estimators_peak": {k: float(np.nanmax(throat[k]))
                            for k in ESTIMATORS},
        "estimators_mean": {k: float(np.nanmean(throat[k]))
                            for k in ESTIMATORS},
        "estimator_npts": {k: est.get(k + "_npts") for k in ESTIMATORS[:4]},
        "fd_nearest_d": est["fd_nearest_d"],
    }


def main():
    out = {"protocol": "3 cycles, cycle-3 sampling every 0.01, "
                       "integrated shear = integral gamma_top dx, "
                       "x in [1.1,2.9], quad08 estimator",
           "cases": {}}
    for sten in STENOSIS:
        rows = []
        for nx, ny, dt in GRIDS:
            t0 = time.time()
            r = run_case(sten, nx, ny, dt)
            r["seconds"] = round(time.time() - t0, 1)
            rows.append(r)
            print(sten, nx, ny, "peakWSS", round(r["peak_wss_throat_quad08"], 2),
                  "intMean", round(r["mean_integrated_throat_shear"], 2),
                  "estPeak", {k: round(v, 1) for k, v in
                              r["estimators_peak"].items()},
                  r["seconds"], "s", flush=True)
        # convergence summary: coarse->medium, medium->fine % change,
        # observed order from the three grids (refinement ratios
        # 2.0 and 1.6 in dy), Richardson extrapolation medium/fine
        conv = {}
        for key in ["peak_wss_throat_quad08", "mean_wss_throat_quad08",
                    "peak_integrated_throat_shear",
                    "mean_integrated_throat_shear",
                    "peak_centreline_throat"]:
            c, m, f = (rows[i][key] for i in range(3))
            conv[key] = {
                "coarse": c, "medium": m, "fine": f,
                "change_coarse_to_medium_pct": 100 * abs(m - c) / abs(m),
                "change_medium_to_fine_pct": 100 * abs(f - m) / abs(f),
            }
            if (c - m) * (m - f) > 0 and abs(m - f) > 0:
                # solve |c-m|/|m-f| = (h_c^p-h_m^p)/(h_m^p-h_f^p)
                ratio = abs(c - m) / abs(m - f)
                hs = [rows[i]["dy"] for i in range(3)]
                ps = np.linspace(0.01, 4, 4000)
                vals = (hs[0] ** ps - hs[1] ** ps) / (hs[1] ** ps - hs[2] ** ps)
                p_obs = float(ps[np.argmin(np.abs(vals - ratio))])
                conv[key]["observed_order"] = p_obs
                conv[key]["richardson_extrapolated"] = float(
                    f + (f - m) / ((hs[1] / hs[2]) ** p_obs - 1))
        out["cases"][str(sten)] = {"grids": rows, "convergence": conv}
    with open("artifacts/wss_grid_convergence.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("saved artifacts/wss_grid_convergence.json")


if __name__ == "__main__":
    main()
