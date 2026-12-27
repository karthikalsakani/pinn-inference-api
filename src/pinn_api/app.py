import time
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from .service import Predictor

app = FastAPI(title="PINN Stenosed-Artery Inference API", version="0.1.0")
predictor = Predictor()
_stats = {"requests": 0, "predictions": 0, "latency_s_total": 0.0}

class PredictRequest(BaseModel):
    womersley_alpha: float = Field(..., ge=1.0, le=10.0, examples=[4.0])
    stenosis_percent: float = Field(..., ge=0.0, le=90.0, examples=[50.0])
    phase_t: float = Field(0.25, ge=0.0, le=1.0)
    # Physics-residual check is opt-in (autograd, sampled); default
    # fast path returns physics_residual_mse_physical=null.
    include_physics_residual: bool = False
    mc_samples: int = Field(10, ge=1, le=50)

@app.get("/health")
def health():
    _stats["requests"] += 1
    return {"status": "ok", "trained_model_loaded": predictor.trained}

@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    out = predictor.predict(req.womersley_alpha, req.stenosis_percent / 100.0, req.phase_t,
                            include_residual=req.include_physics_residual, mc_samples=req.mc_samples)
    dt = time.perf_counter() - t0
    _stats["requests"] += 1; _stats["predictions"] += 1; _stats["latency_s_total"] += dt
    out["latency_ms"] = round(dt * 1000, 2)
    return out

@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    n = max(_stats["predictions"], 1)
    return (f"# Prometheus-style metrics\n"
            f"pinn_requests_total {_stats['requests']}\n"
            f"pinn_predictions_total {_stats['predictions']}\n"
            f"pinn_prediction_latency_seconds_avg {_stats['latency_s_total']/n:.6f}\n"
            f"pinn_trained_model_loaded {int(predictor.trained)}\n")
