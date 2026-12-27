"""CFD ground-truth production + validation (CFD-first plan Phase 1).

- Validation: solver preserves exact Poiseuille flow (s=0, steady).
- Mesh independence at s=0.5: 100x50 / 200x100 / 320x160, peak
  centreline velocity + peak throat wall-shear rate, cycle 3.
- Production: s = 0.25/0.50/0.75 on 200x100, 3 cycles (2 spin-up),
  20 snapshots in cycle 3 -> artifacts/cfd_snapshots.npz
- Mass conservation: inlet vs outlet flux (enforced exactly by the
  outlet flux correction; throat flux reported as independent check).
- CFD vs analytic reference rel-L2 per stenosis (pressure mean-aligned).
Writes artifacts/cfd_summary.json. Runtime ~1-2 min CPU.
"""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from pinn_api.cfd import MACSolver, radius
from pinn_api.reference import reference_field

def run_case(stenosis, nx=200, ny=100, dt=0.001, cycles=3, snapshots=0):
    s = MACSolver(stenosis=stenosis, nx=nx, ny=ny, dt=dt)
    s.u[:, :] = (s.inlet_U(0) * (1 - s.yc**2))[None, :] * (1 - s.chi_u)
    n = int(cycles / dt)
    snap_every = int(1.0 / snapshots / dt) if snapshots else None
    snaps, series = [], []
    for i in range(n):
        s.step()
        if s.t >= cycles - 1:
            if i % max(1, int(0.01 / dt)) == 0:
                q = s.fluxes()
                series.append({"t": s.t, "centreline_throat": s.centreline_u(2.0),
                               "wss_rate_throat": s.wall_shear_rate_throat(),
                               "q_in": q[0], "q_throat": q[1], "q_out": q[2]})
            if snapshots and i % snap_every == 0 and len(snaps) < snapshots:
                xc, yc, uc, vc, p = s.fields_centred()
                snaps.append((s.t, uc.astype(np.float32), vc.astype(np.float32),
                              p.astype(np.float32)))
    return s, snaps, series

def summarise(series):
    qin = np.array([r["q_in"] for r in series]); qout = np.array([r["q_out"] for r in series])
    qth = np.array([r["q_throat"] for r in series])
    return {
        "peak_centreline_throat": max(r["centreline_throat"] for r in series),
        "peak_wss_rate_throat": max(r["wss_rate_throat"] for r in series),
        "mass_imbalance_outlet_pct_max": float(100 * np.max(np.abs(qout - qin) / np.abs(qin))),
        "mass_imbalance_throat_pct_max": float(100 * np.max(np.abs(qth - qin) / np.abs(qin))),
    }

out = {"solver": "MAC staggered grid + Chorin projection + Brinkman penalisation (src/pinn_api/cfd.py)",
       "fenics_openfoam": "not installable in VM: no pip fenics-dolfinx/dolfinx distribution; apt-get update did not complete in 5 min; no conda/docker",
       "params": {"Re": 200, "alpha_phase": 4.0, "domain": "x[0,4] y[-1,1]",
                  "inlet": "pulsatile parabolic U(t)(1-y^2), U=1+0.6 sin(2pi t-0.6)",
                  "stenosis_definition": "radius/height reduction s in R(x)=1-s exp(-((x-2)/0.45)^2)"}}

# --- validation: exact Poiseuille preservation ---
s = MACSolver(stenosis=0.0, nx=200, ny=100, dt=0.001, steady=True)
s.u[:, :] = (1 - s.yc**2)[None, :]
s.p[:, :] = (-0.01 * (s.xc - 2))[:, None]  # dp/dx = nu*u_yy = -0.01
for _ in range(2000):
    s.step()
xc, yc, uc, vc, p = s.fields_centred()
i = int(np.argmin(np.abs(xc - 3.0)))
out["validation_poiseuille"] = {
    "profile_rel_l2_x3_after_2000_steps": float(np.linalg.norm(uc[i] - (1 - yc**2)) / np.linalg.norm(1 - yc**2)),
    "centreline": float(s.u[100, 50]), "max_abs_v": float(np.abs(s.v).max()),
    "flux": s.fluxes()[0], "flux_analytic": 4 / 3,
    "divergence_rms": s.divergence_rms()[0],
}
print("validation", out["validation_poiseuille"])

# --- mesh independence, s=0.5 ---
mesh = []
for nx, ny, dt in [(100, 50, 0.002), (200, 100, 0.001), (320, 160, 0.000625)]:
    t0 = time.time()
    s, _, series = run_case(0.5, nx, ny, dt)
    m = {"nx": nx, "ny": ny, "dt": dt, "seconds": round(time.time() - t0, 1),
         **summarise(series), "divergence_rms": s.divergence_rms()[0]}
    mesh.append(m); print("mesh", m)
for k in ["peak_centreline_throat", "peak_wss_rate_throat"]:
    mesh[-1][k + "_change_med_to_fine_pct"] = float(
        100 * abs(mesh[2][k] - mesh[1][k]) / abs(mesh[2][k]))
out["mesh_independence_s0.5"] = mesh

# --- production cases + snapshots ---
store = {}
cases = {}
for sten in [0.25, 0.5, 0.75]:
    s, snaps, series = run_case(sten, snapshots=20)
    xc, yc, uc, vc, p = s.fields_centred()
    store[f"s{sten}_t"] = np.array([q[0] for q in snaps])
    store[f"s{sten}_u"] = np.stack([q[1] for q in snaps])
    store[f"s{sten}_v"] = np.stack([q[2] for q in snaps])
    store[f"s{sten}_p"] = np.stack([q[3] for q in snaps])
    # CFD vs analytic reference on fluid points, snapshot phases
    fluid = np.abs(yc[None, :]) < radius(xc[:, None], sten)
    rel = {"u": [], "v": [], "p": []}
    for (t, u_c, v_c, p_c) in snaps:
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        ur, vr, pr = reference_field(X, Y, t % 1.0, 4.0, sten)
        for name, a, b in [("u", u_c, ur), ("v", v_c, vr),
                           ("p", p_c - p_c[fluid].mean(), pr - pr[fluid].mean())]:
            rel[name].append(float(np.linalg.norm((a - b)[fluid]) / np.linalg.norm(b[fluid])))
    cases[str(sten)] = {**summarise(series), "divergence_rms": s.divergence_rms()[0],
                        "cfd_vs_analytic_rel_l2_mean_over_snapshots":
                            {k: float(np.mean(v)) for k, v in rel.items()}}
    print("case", sten, cases[str(sten)])
store["xc"], store["yc"] = xc, yc
np.savez_compressed("artifacts/cfd_snapshots.npz", **store)
out["cases_medium_200x100"] = cases
out["snapshots"] = "artifacts/cfd_snapshots.npz: 20 phases x s in {0.25,0.5,0.75}, cell-centred u/v/p 200x100, cycle 3"
with open("artifacts/cfd_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print("saved artifacts/cfd_summary.json, artifacts/cfd_snapshots.npz")
