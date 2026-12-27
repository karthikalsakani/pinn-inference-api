from dataclasses import dataclass, asdict, fields

# RMS of (u, v, p) over a 4,096-point reference sample (seed 42).
# v is ~100x smaller than u/p, so plain MSE effectively ignores it
# (baseline rel-L2(v) = 7.64). Outputs are scaled by these values and
# the data loss is computed in normalised units, giving each component
# comparable weight (see train.py / model.py).
OUTPUT_SCALES = (0.8955, 0.007565, 0.9110)

@dataclass(frozen=True)
class Config:
    seed: int = 42
    hidden: int = 64
    depth: int = 4
    dropout: float = 0.05
    epochs: int = 14000  # optimiser steps; fresh batches resampled each step
    lr: float = 5e-3
    batch_data: int = 1024
    batch_collocation: int = 1024
    # Baseline used 0.1, which (with the analytic reference not being an
    # exact Navier-Stokes solution) fought the data term and suppressed v.
    # Pilot sweep (800 steps): 0.1 -> rel-L2 v=0.97, 0.01 -> v=0.31 with
    # residual MSE ~1.17, 0.003 -> v=0.25 but residual MSE ~3.34.
    # 0.01 is the chosen data/physics balance.
    physics_weight: float = 0.01
    reynolds: float = 200.0  # laminar arterial regime, non-dimensional
    output_scales: tuple = OUTPUT_SCALES
    # --- v3 options (defaults reproduce v2 exactly) ---
    fourier_features: int = 0       # random Fourier features on (x, y, t); 0 = off
    fourier_sigma: float = 2.0      # frequency scale of the Fourier embedding
    stratified_sampling: bool = False  # oversample high stenosis + throat x
    physical_residual: bool = False    # NS residual in physical coordinates
    lbfgs_steps: int = 0            # L-BFGS polish iterations after Adam

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Build from a checkpoint dict, ignoring unknown/missing keys so
        older checkpoints (baseline/v2) still load under newer code."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in (d or {}).items() if k in known}
        if "output_scales" in kwargs:
            kwargs["output_scales"] = tuple(kwargs["output_scales"])
        return cls(**kwargs)

DEFAULT = Config()

# --- Non-dimensionalisation (CFD-first plan, Phase 1) ---
# Reference scales: vessel radius (channel half-height) R0, centreline
# velocity scale U0, cardiac period T, density rho. All model variables
# are already non-dimensional with these scales set to 1:
#   x* = x/R0 in [0,4]   (domain length L = 4*R0; network input is x*/4)
#   y* = y/R0 in [-R(x*), R(x*)],  R(0)=1
#   u* = u/U0,  v* = v/U0
#   t* = t/T  in [0,1]   (one cardiac cycle)
#   p* = p/(rho*U0^2)
# Dimensionless groups in the NS residual (model.py): Re = U0*R0/nu = 200
# (viscous coefficient 1/Re) and Strouhal St = R0/(U0*T) implicitly = 1
# (coefficient of u*_t* is 1). NOTE: the Womersley number alpha
# (Wo = R0*sqrt(omega/nu), omega=2*pi/T) enters only as a phase lag in
# the analytic reference profile; it is NOT consistent with Re=200/St=1
# (which would give Wo^2 = 2*pi*Re*St ~ 1257). Alpha is therefore a
# reference-profile parameter, not a physical group of the residual --
# to be fixed when CFD data (fixed Re, Wo per run) replaces the
# analytic reference. Network input alpha/6 is pure input normalisation.
NONDIM = {
    "R0": 1.0, "U0": 1.0, "T": 1.0, "rho": 1.0,
    "Re": 200.0, "Strouhal_implicit": 1.0,
    "x_star": "x/R0 in [0,4]", "y_star": "y/R0", "u_star": "u/U0",
    "t_star": "t/T in [0,1]", "p_star": "p/(rho*U0^2)",
}
