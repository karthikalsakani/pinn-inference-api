# PINN Inference API — Pulsatile Flow in a Stenosed Artery

**Case study 1 of a 90-day ML proof-of-work plan.** A physics-informed neural
network (PINN) for 2-D pulsatile blood flow through a stenosed artery, served
as a production-style FastAPI service with (uncalibrated, see below)
seed-ensemble spread, an opt-in physics-residual check, MLflow tracking, Docker, and a CI eval gate.
Current serving model (WSS sprint, 2026-12-27): 3-seed
multi-fidelity discrepancy ensemble, analytic base + Delta_theta
trained on CFD snapshots + NS residual + near-wall oversampling +
direct wall-gradient (WSS) supervision; held-out CFD u/v/p =
0.143/0.804/0.147, peak WSS ratio 1.25x low (was ~3.1x), PDE
residual 0.94, latency p50 8.2 ms. See Phase 2 + WSS sprint below.
Deployment target: **GCP Cloud Run + Vertex AI Model Registry**.

## Problem

Estimating wall shear stress and pressure drop across a stenosis normally
needs a CFD run per geometry. A PINN trained once over geometry (stenosis %),
Womersley number α and cardiac phase answers in milliseconds, with the
Navier–Stokes residual as a built-in sanity check — the same pattern used in
scientific-ML / digital-twin products.

## Architecture

```mermaid
flowchart LR
    A[Reference solver<br/>analytic Womersley profile] --> B[PINN training<br/>PyTorch, data + NS residual loss]
    B --> C[MLflow tracking<br/>params, losses, artefact]
    B --> D[model.pt]
    D --> E[FastAPI service<br/>/predict /health /metrics]
    E --> F[MC-dropout uncertainty<br/>+ physics residual]
    G[Eval harness<br/>held-out rel-L2, latency] --> H[CI eval gate<br/>GitHub Actions]
    D -.-> I[Vertex AI Model Registry]
    E -.-> J[Cloud Run]
```

## Model

- Inputs `(x, y, t, α, stenosis)` → outputs `(u, v, p)`. v3: MLP 4×128 tanh,
dropout 0.02, 32 random Fourier features (σ=2) on (x, y, t).
- **Component-normalised loss:** the network predicts in normalised units and
  outputs are scaled by the reference RMS of each component
  (u 0.90, v 0.0076, p 0.91); data MSE is computed in normalised units.
  Without this, v — ~100× smaller than u/p — is invisible to plain MSE
  (baseline rel-L2(v) was 7.64).
- Loss = normalised data MSE + 0.01 × incompressible Navier–Stokes residual
  MSE (continuity + both momenta, autograd, Re = 200). Physics weight was
  tuned by pilot sweep: 0.1 suppressed v (rel-L2 0.97 at 800 steps), 0.003
  fit data slightly better but tripled the residual; 0.01 balances both.
- Fresh data/collocation batches (1,024 each) resampled every step — the
  analytic reference makes training points unlimited. v3: 8,000 Adam steps
  (lr 5e-3, cosine) + 100-iteration L-BFGS polish on a fixed batch,
  1,576 s on CPU. The NS residual is now computed in **physical
  coordinates** (chain-rule correction for the scaled input x/4); the
  legacy scaled-coordinate residual is still reported for comparability.
- MLflow tracking on `sqlite:///mlflow.db` (params, per-component losses,
  artefact). Fixed seed/config (`src/pinn_api/config.py`).
- Uncertainty: MC dropout, 10 samples by default — **uncalibrated spread,
  not intervals** (see Phase 1). Wall shear at the throat reported analytically
  (known to disagree strongly with CFD, see Phase 1).
- Reference field is an analytic Womersley-style profile (`reference.py`) —
  deliberately swappable for CFD data without touching training/serving code.

## Evaluation

Measured by `python -m pinn_api.evaluate` on 2,000 held-out points
(seed 123, disjoint from training) → `artifacts/eval_results.json`.

| Metric | Baseline | v2 | v3 (current) |
|---|---|---|---|
| Relative L2 — u | 0.319 | 0.227 | **0.156** |
| Relative L2 — v | 7.642 | 0.124 | **0.087** |
| Relative L2 — p | 0.170 | 0.109 | **0.049** |
| Rel-L2 u, stenosis 0.5–0.7 | — | 0.281 | **0.162** |
| Physics residual MSE (physical coords) | — | 1.04 | 2.71 |
| Physics residual MSE (legacy scaled coords) | 0.0445 | 1.175 | 16.7 |
| Latency p50 / p95 (ms) | 92 / 99 | 86 / 106 | 202 / 461 |

Baseline: plain MSE, fixed 4,096-point set, physics weight 0.1, 2,500 epochs.
v2: normalised loss + output scaling, fresh batches, physics weight 0.01,
14,000 steps (1,150 s CPU), MLP 4×64.
v3: MLP 4×128 + Fourier features, physical-coordinate residual, dropout
0.02, 8,000 Adam steps + L-BFGS polish (1,576 s CPU). Artefacts for all
three versions kept in `artifacts/model_{baseline,v2,v3}_2026-12-27.pt`
with matching eval JSON; the service loads architecture from each
checkpoint's config, so any version can be served.

### v3 ablation (2,500-step pilots, same held-out set, MLflow-logged)

| Variant | u | v | p | u @ stenosis 0.5–0.7 | residual (physical) |
|---|---|---|---|---|---|
| Control (v2 config) | 0.234 | 0.202 | 0.125 | 0.291 | 1.00 |
| Wider 4×128 | 0.226 | 0.131 | 0.110 | 0.280 | 1.03 |
| Fourier only (4×64) | 0.237 | 0.176 | 0.115 | 0.290 | 0.98 |
| Wide + Fourier | 0.226 | 0.118 | 0.105 | 0.280 | 1.08 |
| + stenosis/throat-stratified sampling | 0.235 | 0.101 | 0.137 | 0.281 | 1.23 |
| + physical-coordinate residual (no stratified) | 0.192 | 0.113 | 0.062 | 0.222 | 0.99 |
| Stratified + physical + dropout 0.02 | 0.194 | 0.086 | 0.096 | 0.212 | 1.05 |
| Physics weight 0.003 (stratified+physical) | 0.136 | 0.101 | 0.108 | 0.147 | 2.49 |
| Physics weight 0.03 (stratified+physical) | 0.263 | 0.097 | 0.105 | 0.283 | 0.34 |
| Physical pilot + 50-iter L-BFGS | 0.167 | 0.117 | 0.056 | 0.181 | 1.54 |

What helped: the **physical-coordinate residual** was the single biggest
win — the legacy scaled residual penalised x-derivatives 4× (16× for
u_xx), fighting exactly the sharp throat gradient the field needs.
Wider network helped modestly; Fourier features alone did not, but
combined with width they did. Stratified sampling helped v and
high-stenosis u but hurt p and low-stenosis v, so it was dropped for
the final run. L-BFGS polish improves data fit at some residual cost.
Physics weight trades data fit against residual almost linearly.

The residual MSE rises as fit improves because the analytic reference
is **not** an exact Navier–Stokes solution: on the same held-out points
the reference field's own residual MSE is ≈37 in scaled coordinates
(≈6.95 in physical coordinates; x-momentum dominates). Fitting u/v/p
accurately necessarily moves the residual toward the reference's. This
is now the central modelling limitation and the clear bottleneck:
further data-fit gains mostly buy residual, and vice versa. A
CFD/multi-fidelity reference that actually satisfies NS would remove
the data/physics conflict. Remaining v3 errors are flatter across
stenosis (u: 0.155 / 0.150 / 0.162 by band) — the high-stenosis regime
is no longer the outlier; worst stratum is now v at low stenosis
(0.156), where v is smallest. Latency roughly doubled with the wider
network (p50 ~200 ms including 20-sample MC dropout + residual check).

CI gate: relative L2(u) < 0.35 and p95 latency < 2000 ms, or the build fails.

## CFD-first plan, Phase 1 (2026-12-27)

Diagnosis adopted from external review: this is a conflicting-objective
problem (analytic reference is not an NS solution), not an optimisation
problem. Phase 1 = latency + calibration honesty + Pareto + CFD ground
truth. The MF discrepancy net is Phase 2.

### Latency: 202/461 ms -> 23.5/24.7 ms p50/p95

Profiled on the 375-point predict grid: one eval forward pass is
0.5-1.3 ms. The old latency was (1) MC-dropout in train mode with
torch defaulting to 4 threads on a ~1.5-CPU VM (MC20 sequential:
98 ms @4 threads vs 45 ms @1 thread; batched MC was worse, 108 ms)
and (2) computing the autograd residual twice (scaled + physical
coords) on every request (~27 ms @1 thread; sampled 63 pts: 3.5 ms).
Fixes: serving pinned to 1 torch thread (`PINN_TORCH_THREADS`),
physics residual opt-in (`include_physics_residual`, sampled ~75 pts,
physical coords only; null on the fast path), MC samples 20 -> 10
default (configurable 1-50). Measured after: **p50 23.5 ms /
p95 24.7 ms** default, 28.8/31.8 ms with sampled residual
(`artifacts/eval_results.json`, 30 reps). Target p50 < 50 ms met.

### Calibration: MC-dropout claim dropped

Held-out 2,000 pts (seed 123), 50 MC samples
(`experiments/calibration.py` -> `artifacts/calibration.json`):

| Component | 90% interval coverage | Spearman(sigma, \|err\|) | mean sigma / RMSE |
|---|---|---|---|
| u | 0.75 | 0.05 (uncorrelated) | 0.64 |
| v | 0.99 | 0.36 | 1.81 |
| p | 0.97 | 0.16 | 1.38 |

u sigma does not predict u error and intervals under-cover; v/p
over-cover. The API now returns `calibrated: false` and the spread
must not be presented as uncertainty intervals. A seed ensemble with
a reliability check is the Phase 2 replacement candidate.

### Pareto: no low-low corner

`experiments/pareto.py` -> `artifacts/pareto.json` / `pareto.png`.
L_data = component-normalised MSE vs analytic reference, L_PDE =
physical-coordinate residual MSE, both held-out 2,000 pts:

| Checkpoint | physics weight | L_data | L_PDE |
|---|---|---|---|
| pilot K | 0.003 | 0.0151 | 2.78 |
| pilot I/J | 0.01 | 0.0200 | 1.04-1.09 |
| pilot L | 0.03 | 0.0329 | 0.33 |
| v3 final | 0.01 | 0.0128 | 2.89 |

Raising the physics weight 10x halves L_PDE ~8x while doubling
L_data; longer training (v3) moves along the front, not toward a
low-low corner. The analytic reference itself sits at L_data=0,
L_PDE~6.95. Both losses cannot descend together against this
reference — the conflict is in the labels, confirming CFD-first.

### Non-dimensionalisation

x*=x/R0 in [0,4], y*=y/R0, u*=u/U0, t*=t/T in [0,1],
p*=p/(rho U0^2), with R0=U0=T=rho=1 (`config.NONDIM`). Residual
groups: Re=U0 R0/nu=200, Strouhal implicitly 1. **Caveat:** alpha
(Womersley) enters only as reference-profile phase lag and is not
consistent with Re=200/St=1 (which implies Wo^2=2 pi Re St~1257);
alpha is a profile parameter, not a physical group, until CFD data
with fixed (Re, Wo) per run replaces the reference.

### CFD ground truth

FEniCSx/OpenFOAM are not installable in this VM (no pip
fenics-dolfinx/dolfinx distribution; `apt-get update` did not
complete in 5 min; no conda/docker). Fallback implemented instead
of MMS-only: an in-repo CFD solver (`src/pinn_api/cfd.py`, MAC
staggered grid + Chorin projection + Brinkman penalisation,
upwind advection, DCT pressure Poisson) solving exactly the PDE
the PINN residual uses, with pulsatile parabolic inlet matching
the reference convention. `experiments/run_cfd.py` ->
`artifacts/cfd_summary.json`, snapshots (20 phases x
s in {0.25, 0.5, 0.75}, 200x100 cell-centred u/v/p) in
`artifacts/cfd_snapshots.npz`.

Validation (measured):
- Preserves exact Poiseuille flow: profile rel-L2 3.5e-5 after
  2,000 steps, flux 1.33340 vs analytic 4/3, max |v| 2.9e-5.
- Mesh independence at s=0.5 (100x50 / 200x100 / 320x160):
  peak centreline throat velocity 2.274 / 2.225 / 2.218
  (medium->fine change 0.28%); peak throat wall-shear rate
  41.9 / 67.3 / 67.6 (medium->fine 0.41%; coarse under-resolves
  the throat boundary layer). Acceptance (<1-2%) met at medium.
- Mass conservation: inlet/outlet/throat flux imbalance ~1e-13 %
  (exact by construction: outlet flux correction + Neumann
  projection; divergence RMS ~1.4e-6 medium is the independent
  check). Acceptance (<0.5%) met.
- Production peaks (medium): centreline throat 1.62 / 2.22 / 4.64
  and wall-shear rate 43.0 / 67.3 / 162.2 for s=0.25/0.5/0.75.
  The analytic reference's wall shear (2U/R^2, peak ~12.8 at
  s=0.5) underestimates CFD by ~5x: the throat profile is
  plug-like with a thin boundary layer, not parabolic.
- CFD vs analytic reference, mean rel-L2 over snapshots
  (fluid points, pressure mean-aligned): u 0.22/0.50/1.08,
  v 19.9/20.3/32.3, p 7.4/6.1/6.3 for s=0.25/0.5/0.75. The
  analytic labels are quantitatively wrong, worst exactly where
  the PINN was being tuned hardest.

Next (Phase 2): multi-fidelity discrepancy net
u_HF = u_analytic + Delta_theta trained on CFD snapshots +
exact NS residual, 4-way ablation on held-out stenosis/phase;
seed-ensemble uncertainty with reliability check; only then
Fourier/L-BFGS retuning.

## CFD-first plan, Phase 2: multi-fidelity discrepancy net (2026-12-27)

u_HF = u_analytic(alpha=4) + Delta_theta(x, y, t, stenosis)
(`src/pinn_api/mf.py`). Delta net: MLP 4x96 tanh + 32 Fourier
features on (x/4, eta=y/R, t), geometry inputs (eta, R), hard
y-symmetry (u/p even, v odd), hard wall/inlet BC factor on
Delta-u/v, zero-init output head (starts as analytic field),
discrepancy output scales (0.48, 0.20, 3.91). Trained on CFD
snapshots s in {0.25, 0.5, 0.75} (equal weight per stenosis);
held-out CFD generated at unseen s in {0.375, 0.625}
(`experiments/run_cfd_heldout.py`, same solver/settings;
peak throat WSS 47.8 / 106.9, divergence RMS ~1.4e-6).
Ablation (`experiments/phase2_mf.py`, 4,000 steps each, MLflow
phase2-* runs; physics weight 0.003, collocation s in [0.2, 0.8],
physical-coordinate residual, Re=200) ->
`artifacts/phase2_mf_results.json`. Rel-L2 vs held-out CFD
(CFD denominator, pressure gauge-aligned), pooled over both
held-out stenoses:

| Variant | u | v | p | peak WSS err | PDE resid MSE |
|---|---|---|---|---|---|
| (a) analytic only | 0.376 | 1.028 | 1.061 | 0.81 | 9.32 |
| v3 PINN (incumbent) | 0.383 | 1.028 | 1.057 | 0.65 | 3.69 |
| (b) data-only correction | 0.161 | 0.846 | 0.161 | 0.60 | 41.1 |
| (c) physics-only (PDE+BC) | 0.864 | 1.028 | 1.061 | 0.98 | 0.38 |
| (d) MF data+physics (seed 42) | 0.149 | 0.831 | 0.128 | 0.67 | 1.23 |
| (d) MF 3-seed ensemble | **0.148** | **0.809** | **0.127** | 0.68 | **0.91** |

Per held-out stenosis (ensemble): s=0.375 u/v/p = 0.065/0.320/0.046;
s=0.625 = 0.183/0.877/0.157. Findings, honestly:
- v3 is no better than the analytic reference on CFD ground truth
  (u 0.383 vs 0.376): it learned the wrong labels well.
- Physics alone collapses toward a low-residual, wrong field
  (residual 0.38, u 0.864) -- PDE+BC without data is not enough here.
- Data-only fits u/p but violates physics (residual 41); adding the
  PDE term (MF) improves u/p and cuts residual 45x vs data-only.
- v remains hard at s=0.625 (0.88): even linear-in-stenosis
  interpolation of the CFD snapshots themselves gives v rel-L2 1.08
  there (eta-coordinate interpolation 1.04), so the v structure
  changes non-interpolably between s=0.5 and 0.75; the net beats
  snapshot interpolation but is far from accurate.
- Peak throat WSS is still underestimated ~3x (ensemble 15.4 vs CFD
  47.8 at s=0.375; 34.6 vs 106.9 at s=0.625): near-wall gradient is
  not captured by uniform fluid-point sampling. Next fix candidates:
  near-wall/throat-weighted sampling or a WSS loss term, more
  training stenoses (s=0.625 in training would trivially help v/WSS
  but must stay held out for honest eval), longer training.

Ensemble calibration (held-out CFD fluid points): 90% interval
coverage u/v/p = 0.44/0.48/0.42, Spearman(sigma,|err|) =
0.29/0.50/0.15, mean sigma only 0.10-0.17x RMSE. **Not calibrated**
-- ensemble spread is far too narrow; API returns
`calibrated: false`. Sigma does rank v error moderately (0.50).

Serving decision: MF ensemble **promoted** to `artifacts/model.pt`
(beats v3 on held-out CFD on every component + residual; v3 kept as
`model_v3_2026-12-27.pt`). Latency p50/p95 8.4/8.9 ms default
(3 members, 375-pt grid), 61/89 ms with opt-in residual. Wall shear
now from model throat profile; alpha input ignored (trained at
alpha=4) and flagged in response. Tests 7/7.

## WSS sprint (2026-12-27): peak wall shear 3.1x -> 1.25x low, gate passed

Bounded sprint with a pre-registered keep/revert gate: keep only if
mean CFD/model peak-WSS ratio <=1.5 or improves >=30% vs Phase 2
ensemble (3.09), AND held-out u<=0.17, p<=0.15, PDE residual
<=1.37; otherwise revert to the preserved Phase 2 ensemble
(`artifacts/model_mf_ensemble_pre_wss_2026-12-27.pt`).
Intervention (`experiments/wss_sprint.py`, same 4,000-step budget/
config as Phase 2 MF): near-wall oversampling ~4x (15% of data
batch from the near-wall throat stratum d<0.08, |x-2|<0.9, natural
share ~4%; dedicated near-wall collocation, wall distance
log-uniform in [0.002, 0.08]), direct wall-gradient supervision
against CFD gamma(x, phase) targets from **training** snapshots
only (s=0.25/0.5/0.75; held-out geometries never targets),
two-stage curriculum (WSS weight 0 for first 40% of steps,
interior/BC warm-up; linear ramp to cap by 70%; bounded smooth-L1
on relative gamma error). One architecture finding: the Phase 2
quadratic BC factor (1-eta^2) caps Delta wall gradient at
2*scale*raw/R (raw~33 needed at s=0.625), so arm A2+ replaces it
with a boundary-layer factor tanh(d/0.03) (wall gradient
scale*raw/0.03, Delta still exactly 0 at the wall;
`mf.MFNet(bc_factor=...)`, old checkpoints load unchanged).
Ablation, held-out CFD s=0.375/0.625 (`artifacts/wss_sprint_results.json`):

| Variant (seed 42 unless noted) | u | v | p | peak WSS err | WSS ratio | PDE resid |
|---|---|---|---|---|---|---|
| Phase 2 MF ensemble (base) | 0.148 | 0.809 | 0.127 | 0.68 | 3.09 | 0.91 |
| A1 near-wall+WSS, quadratic BC | 0.149 | 0.817 | 0.163 | 0.24 | 1.35 | 3.15 |
| A2 = A1 + tanh-BL BC | 0.157 | 0.816 | 0.149 | 0.16 | 1.23 | 2.04 |
| A3 = A2, physics w 0.01, WSS cap 1.5 | 0.157 | 0.831 | 0.189 | 0.23 | 1.33 | 1.43 |
| A4 = A2, physics w 0.005, WSS cap 1.5, near-wall colloc. 0.10 | 0.148 | 0.779 | 0.150 | 0.22 | 1.30 | 1.55 |
| **A4 3-seed ensemble (serving)** | **0.143** | **0.804** | **0.147** | **0.18** | **1.25** | **0.94** |

Gate: **passed** on every term (ratio 1.25 <= 1.5, 60% ratio /
73% WSS-error improvement; u 0.143, p 0.147, residual 0.94).
Per held-out stenosis (ensemble): s=0.375 u/v/p 0.055/0.322/0.078,
peak WSS 44.5 vs CFD 47.8; s=0.625 0.178/0.871/0.176, peak WSS
75.0 vs CFD 106.9. Honest costs: p degraded 0.127 -> 0.147 and
residual 0.91 -> 0.94 vs Phase 2 (both inside gate); v is
unchanged and still weak at s=0.625 (0.87). WSS supervision fixes
the wall gradient, not the v structure. Promoted to
`artifacts/model.pt`; latency p50/p95 8.2/8.7 ms default,
68.5/72.3 ms with opt-in residual; tests 7/7. Ensemble calibration
still **not calibrated**: 90% coverage u/v/p = 0.49/0.51/0.30,
mean sigma 0.12-0.17x RMSE; API returns `calibrated: false`.

### CFD WSS grid convergence + wall-gradient audit

`experiments/wss_grid_convergence.py` ->
`artifacts/wss_grid_convergence.json` (s=0.375/0.625, grids
100x50 / 200x100 / 320x160, cycle-3 sampling). Medium->fine
changes: peak throat WSS (quadratic-fit d<0.08 estimator)
47.8->50.4 (+5.2%) at s=0.375 and 106.9->102.2 (-4.6%) at
s=0.625; mean integrated throat shear (integral of gamma over
x in [1.1, 2.9]) 18.48->18.04 (-2.5%) and 23.06->22.35 (-3.2%);
peak centreline velocity changes <=0.21%. So the production
200x100 grid is adequate at the ~5% level for peak WSS, not the
<1% level seen at s=0.5 in Phase 1. Coarse 100x50 is invalid for
WSS: at s=0.375 it gives peak 194 (4x medium) because the nearest
fluid row sits d=0.005 from the nominal wall while the
stair-stepped penalisation wall is ~O(dy) further out -- a
wall/grid alignment artefact. Estimator audit at the throat
(fine grid, peak): quadratic d<0.08 gives 50.4/102.2, cubic
extrapolated fit d<0.08 gives 65.3/132.9 (+30%), quadratic d<0.04
gives 67.5/136.0, one-sided FD gives 74.8/148.2 (+45%): the
quadratic d<0.08 estimator used for both CFD targets and model
evaluation likely **underestimates** true wall gradient by tens
of percent, and CFD peak-WSS "ground truth" carries that
estimator uncertainty. Gate comparisons are like-for-like
(same estimator both sides), but absolute WSS values should be
quoted with this caveat.

### Geometry-stratified conformal: exploratory only

`experiments/conformal_exploratory.py` ->
`artifacts/conformal_exploratory.json`. Split-conformal scaling
of ensemble sigma, group-conditional (throat stratum vs bulk),
90% nominal. Phase-split pooled (same geometries): coverage
0.88-0.91 in both groups, throat intervals wider than bulk
(e.g. u width 0.58 vs 0.39). Cross-geometry (calibrate one
held-out stenosis, test the other): fails asymmetrically --
calibrate s=0.375, test s=0.625 under-covers (u bulk 0.67,
p bulk 0.53); reverse over-covers (~0.99). Geometry shift
dominates; stratification does not fix it, and with only 2
held-out geometries no calibration claim is made. The API
`calibrated` flag is unchanged (false).

## Run locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m pinn_api.train --epochs 8000 --hidden 128 \
  --fourier-features 32 --physical-residual --dropout 0.02 --lbfgs-steps 100  # v3, CPU ~26 min
PYTHONPATH=src .venv/bin/python -m pinn_api.evaluate
PYTHONPATH=src .venv/bin/pytest -q
PYTHONPATH=src .venv/bin/uvicorn pinn_api.app:app --port 8080
curl -X POST localhost:8080/predict -H 'content-type: application/json' \
  -d '{"womersley_alpha": 4.0, "stenosis_percent": 50}'
curl localhost:8080/health && curl localhost:8080/metrics
docker build -t pinn-api . && docker run -p 8080:8080 pinn-api
```

## GCP deployment path (documented, not yet executed)

1. `gcloud builds submit --tag gcr.io/$PROJECT/pinn-api` (or Artifact Registry).
2. Register the model in **Vertex AI Model Registry** with the eval table as
   model metadata; promote only versions passing the CI eval gate.
3. `gcloud run deploy pinn-api --image ... --region asia-south1 --allow-unauthenticated`
   (Cloud Run scales to zero; the image already honours `$PORT`).
4. Point Cloud Monitoring at `/metrics`; alert on residual-MSE drift as a
   physics-based data-drift signal.

## Stack

Python 3.12 · PyTorch · FastAPI/Pydantic · MLflow · Docker · GitHub Actions ·
GCP (Cloud Run, Vertex AI) · pytest

## Limitations

2-D, Newtonian, rigid wall, alpha fixed at 4 for the MF model.
CFD ground truth is an in-repo penalisation solver, not
FEniCSx/OpenFOAM, with a stair-stepped wall at O(dy) and pulsatile
parabolic (not true Womersley) inlet; its peak-WSS values are
estimator-dependent at the tens-of-percent level (quadratic
d<0.08 fit vs cubic/FD, see WSS sprint audit) and medium-grid
peak WSS is converged only to ~5%. After the WSS sprint, held-out
peak WSS is 1.25x low (was ~3.1x) at a small p/residual cost
(p 0.147, residual 0.94); held-out v (0.80, 0.87 at s=0.625)
remains the weak component -- its structure between s=0.5 and
0.75 does not interpolate. Ensemble spread is uncalibrated
(90% coverage u/v/p 0.49/0.51/0.30); exploratory conformal
scaling does not transfer across geometries. Next: more training
stenoses (with a fresh held-out set), calibrated uncertainty with
more geometries, ONNX export, GCP deployment (documented above,
not executed).
