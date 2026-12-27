"""Held-out CFD ground truth for Phase 2 MF ablation: stenosis
0.375 / 0.625 (unseen in MF training, which uses 0.25/0.5/0.75),
same solver/settings as Phase 1 production (200x100, dt=0.001,
3 cycles, 20 snapshots in cycle 3).
Writes artifacts/cfd_heldout_snapshots.npz + cfd_heldout_summary.json.
"""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from pinn_api.cfd import MACSolver, radius
from pinn_api.reference import reference_field

def run_case(stenosis, nx=200, ny=100, dt=0.001, cycles=3, snapshots=20):
    s = MACSolver(stenosis=stenosis, nx=nx, ny=ny, dt=dt)
    s.u[:, :] = (s.inlet_U(0) * (1 - s.yc**2))[None, :] * (1 - s.chi_u)
    n = int(cycles / dt)
    snap_every = int(1.0 / snapshots / dt)
    snaps, series = [], []
    for i in range(n):
        s.step()
        if s.t >= cycles - 1:
            if i % 10 == 0:
                q = s.fluxes()
                series.append({"t": s.t, "centreline_throat": s.centreline_u(2.0),
                               "wss_rate_throat": s.wall_shear_rate_throat(),
                               "q_in": q[0], "q_throat": q[1], "q_out": q[2]})
            if i % snap_every == 0 and len(snaps) < snapshots:
                xc, yc, uc, vc, p = s.fields_centred()
                snaps.append((s.t, uc.astype(np.float32), vc.astype(np.float32),
                              p.astype(np.float32)))
    return s, snaps, series

if __name__ == "__main__":
    store, cases = {}, {}
    for sten in [0.375, 0.625]:
        t0 = time.time()
        s, snaps, series = run_case(sten)
        xc, yc, uc, vc, p = s.fields_centred()
        store[f"s{sten}_t"] = np.array([q[0] for q in snaps])
        for j, c in enumerate("uvp"):
            store[f"s{sten}_{c}"] = np.stack([q[1 + j] for q in snaps])
        fluid = np.abs(yc[None, :]) < radius(xc[:, None], sten)
        rel = {k: [] for k in "uvp"}
        for (t, u_c, v_c, p_c) in snaps:
            X, Y = np.meshgrid(xc, yc, indexing="ij")
            ur, vr, pr = reference_field(X, Y, t % 1.0, 4.0, sten)
            for name, a, b in [("u", u_c, ur), ("v", v_c, vr),
                               ("p", p_c - p_c[fluid].mean(), pr - pr[fluid].mean())]:
                rel[name].append(float(np.linalg.norm((a - b)[fluid]) /
                                       np.linalg.norm(a[fluid])))
        qin = np.array([r["q_in"] for r in series])
        cases[str(sten)] = {
            "peak_centreline_throat": max(r["centreline_throat"] for r in series),
            "peak_wss_rate_throat": max(r["wss_rate_throat"] for r in series),
            "mass_imbalance_throat_pct_max": float(100 * np.max(
                np.abs(np.array([r["q_throat"] for r in series]) - qin) / np.abs(qin))),
            "divergence_rms": s.divergence_rms()[0],
            "analytic_vs_cfd_rel_l2_mean_over_snapshots":
                {k: float(np.mean(v)) for k, v in rel.items()},
            "seconds": round(time.time() - t0, 1),
        }
        print("heldout case", sten, cases[str(sten)], flush=True)
    store["xc"], store["yc"] = xc, yc
    np.savez_compressed("artifacts/cfd_heldout_snapshots.npz", **store)
    out = {"purpose": "Phase 2 MF held-out CFD (unseen stenosis)",
           "params": {"Re": 200, "alpha_phase": 4.0, "grid": "200x100",
                      "dt": 0.001, "cycles": 3, "snapshots": 20},
           "cases": cases}
    with open("artifacts/cfd_heldout_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved artifacts/cfd_heldout_snapshots.npz, artifacts/cfd_heldout_summary.json")
