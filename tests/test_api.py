from fastapi.testclient import TestClient
from pinn_api.app import app
from pinn_api.reference import reference_field, wall_shear
import numpy as np

client = TestClient(app)

def test_health():
    r = client.get("/health"); assert r.status_code == 200 and r.json()["status"] == "ok"

def test_predict_shape_and_bounds():
    r = client.post("/predict", json={"womersley_alpha": 4.0, "stenosis_percent": 50})
    assert r.status_code == 200
    body = r.json()
    assert body["velocity"]["u_max"] > 0
    assert body["uncertainty"]["u_std_mean"] >= 0
    assert body["uncertainty"]["calibrated"] is False
    # residual is opt-in: null on the default fast path
    assert body["physics_residual_mse_physical"] is None
    assert body["wall_shear_throat"] > 0

def test_predict_validation():
    assert client.post("/predict", json={"womersley_alpha": 99, "stenosis_percent": 50}).status_code == 422

def test_metrics():
    r = client.get("/metrics"); assert "pinn_predictions_total" in r.text

def test_reference_no_slip_and_stenosis_effect():
    u, _, _ = reference_field(2.0, 0.5, 0.25, 4.0, 0.5)  # y at wall R=0.5
    assert abs(float(u)) < 1e-9
    assert wall_shear(4.0, 0.6) > wall_shear(4.0, 0.2)


def test_predict_with_residual_opt_in():
    r = client.post("/predict", json={"womersley_alpha": 4.0, "stenosis_percent": 50,
                                      "include_physics_residual": True})
    assert r.status_code == 200
    body = r.json()
    assert body["physics_residual_mse_physical"] >= 0
    assert 0 < body["physics_residual_points"] <= body["grid_points"]


def test_mf_ensemble_serving():
    # Phase 2: promoted MF ensemble checkpoint serves with model-based
    # wall shear and honest (measured, uncalibrated) ensemble spread.
    r = client.post("/predict", json={"womersley_alpha": 4.0, "stenosis_percent": 50})
    body = r.json()
    assert body["model_kind"] == "mf_ensemble"
    assert "model throat profile" in body["wall_shear_method"]
    assert "seed ensemble" in body["uncertainty"]["method"]
