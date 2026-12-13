"""Integration and edge-case tests for the FastAPI REST prediction service."""

import io
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def _valid_student(**overrides) -> dict:
    payload = {
        "school": "GP",
        "sex": "M",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 3,
        "Fedu": 2,
        "Mjob": "services",
        "Fjob": "other",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 3,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 2,
        "Dalc": 1,
        "Walc": 1,
        "health": 5,
        "absences": 2,
        "subject": "Portuguese",
    }
    payload.update(overrides)
    return payload


def test_health_and_metadata_endpoints():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert set(body["models_loaded"]) == {"early", "early_fair", "trajectory"}

    info = client.get("/model/info")
    assert info.status_code == 200
    assert "models" in info.json()

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert len(metrics.json()["test_metrics"]) >= 3

    fairness = client.get("/fairness")
    assert fairness.status_code == 200
    assert len(fairness.json()["disparity_summary"]) >= 4

    summary = client.get("/dataset/summary")
    assert summary.status_code == 200
    assert summary.json()["total_records"] == 1044

    sample = client.get("/dataset/sample-test")
    assert sample.status_code == 200
    assert sample.json()["count"] == 166

    fig_resp = client.get("/artifacts/figures/fig1_eda_grade_distribution.png")
    assert fig_resp.status_code == 200

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Student Academic Performance Prediction System" in root_resp.text


def test_predict_early_and_trajectory_modes():
    # Early-intervention mode (no G1/G2)
    r_early = client.post("/predict", json={"student": _valid_student()})
    assert r_early.status_code == 200
    d_early = r_early.json()
    assert d_early["mode_used"] == "early"
    assert 0.0 <= d_early["predicted_g3"] <= 20.0
    assert 0.0 <= d_early["at_risk_probability"] <= 1.0

    # Fair early-intervention mode
    r_fair = client.post("/predict", json={"student": _valid_student(), "mode": "early_fair"})
    assert r_fair.status_code == 200
    assert r_fair.json()["mode_used"] == "early_fair"

    # Trajectory mode (with G1/G2)
    r_traj = client.post("/predict", json={"student": _valid_student(G1=15.0, G2=16.0)})
    assert r_traj.status_code == 200
    d_traj = r_traj.json()
    assert d_traj["mode_used"] == "trajectory"
    assert d_traj["model_used"] == "AcademicTrajectoryLSTM"


def test_predict_boundary_edge_cases():
    min_student = _valid_student(
        age=15, Medu=0, Fedu=0, traveltime=1, studytime=1, failures=4,
        famrel=1, freetime=1, goout=1, Dalc=1, Walc=1, health=1, absences=0,
        G1=0.0, G2=0.0,
    )
    max_student = _valid_student(
        age=22, Medu=4, Fedu=4, traveltime=4, studytime=4, failures=0,
        famrel=5, freetime=5, goout=5, Dalc=5, Walc=5, health=5, absences=93,
        G1=20.0, G2=20.0,
    )
    resp = client.post("/predict/batch", json={"students": [min_student, max_student]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2


def test_predict_invalid_inputs_return_422():
    # Out-of-bounds age
    assert client.post("/predict", json={"student": _valid_student(age=10)}).status_code == 422
    # Out-of-bounds G1
    assert client.post("/predict", json={"student": _valid_student(G1=25.0, G2=12.0)}).status_code == 422
    # Incomplete grade pair (G1 without G2)
    assert client.post("/predict", json={"student": _valid_student(G1=12.0)}).status_code == 422
    # Trajectory mode requested without grades
    assert client.post("/predict", json={"student": _valid_student(), "mode": "trajectory"}).status_code == 422
    # Invalid categorical value
    assert client.post("/predict", json={"student": _valid_student(sex="Other")}).status_code == 422
    # Extra unknown field forbidden
    assert client.post("/predict", json={"student": _valid_student(unknown_col=123)}).status_code == 422
    # Empty batch rejected
    assert client.post("/predict/batch", json={"students": []}).status_code == 422
    # Over-limit batch (>500) rejected
    assert client.post("/predict/batch", json={"students": [_valid_student()] * 501}).status_code == 422


def test_predict_early_with_explicit_none_grades():
    resp = client.post("/predict", json={"student": _valid_student(G1=None, G2=None)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode_used"] == "early"
    assert body["model_used"] == "EarlyInterventionANN"


def test_predict_batch_duplicate_and_mixed_batch_contract():
    # Identical duplicate records must return 1-to-1 count=2
    s_early = _valid_student(G1=None, G2=None)
    dup_resp = client.post("/predict/batch", json={"students": [s_early, s_early]})
    assert dup_resp.status_code == 200
    dup_body = dup_resp.json()
    assert dup_body["count"] == 2
    assert len(dup_body["predictions"]) == 2
    assert dup_body["predictions"][0]["predicted_g3"] == dup_body["predictions"][1]["predicted_g3"]

    # Mixed batch under Auto mode (mode=None) must return 422
    s_traj = _valid_student(G1=14.0, G2=15.0)
    mixed_auto = client.post("/predict/batch", json={"students": [s_early, s_traj]})
    assert mixed_auto.status_code == 422

    # Mixed batch under trajectory mode must return 422
    mixed_traj = client.post("/predict/batch", json={"students": [s_early, s_traj], "mode": "trajectory"})
    assert mixed_traj.status_code == 422

    # Mixed batch under explicit early / early_fair modes succeeds
    for explicit_mode in ("early", "early_fair"):
        mixed_ok = client.post(
            "/predict/batch",
            json={"students": [s_early, s_traj], "mode": explicit_mode},
        )
        assert mixed_ok.status_code == 200
        m_body = mixed_ok.json()
        assert m_body["count"] == 2
        assert all(p["mode_used"] == explicit_mode for p in m_body["predictions"])


def test_predict_risk_consistency_on_failing_grades():
    failing = _valid_student(failures=4, absences=40, studytime=1, G1=0.0, G2=0.0)
    resp = client.post("/predict", json={"student": failing, "mode": "trajectory"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["at_risk_flag"] is True
    assert body["risk_tier"] in {"Moderate Risk", "High Risk"}
    assert "On track" not in body["recommended_action"]


def test_static_spa_assets_docs_and_all_monochrome_figures():
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    asset_paths = re.findall(r'/(assets/[^"\'>\s]+\.(?:css|js))', root_resp.text)
    assert len(asset_paths) >= 2
    for asset_path in asset_paths:
        res = client.get(f"/{asset_path}")
        assert res.status_code == 200
        assert len(res.content) > 0

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    figure_names = [
        "fig1_eda_grade_distribution.png",
        "fig2_feature_correlations.png",
        "fig3_optimization_comparison.png",
        "fig4_training_curves.png",
        "fig5_test_evaluation.png",
        "fig6_fairness_audit.png",
    ]
    for name in figure_names:
        fig_resp = client.get(f"/artifacts/figures/{name}")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"].startswith("image/png")
        assert fig_resp.content.startswith(b"\x89PNG\r\n\x1a\n")
        arr = np.array(Image.open(io.BytesIO(fig_resp.content)).convert("RGB"))
        assert np.ptp(arr, axis=2).max() == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"age": 17.5},
        {"Medu": 2.5},
        {"absences": 2.5},
        {"studytime": 1.5},
        {"age": 23},
        {"Medu": 5},
        {"traveltime": 0},
        {"studytime": 5},
        {"failures": 5},
        {"famrel": 0},
        {"Dalc": 6},
        {"absences": 94},
        {"G1": -0.1, "G2": 10.0},
        {"G1": 10.0, "G2": 20.1},
        {"G2": 14.0},
    ],
)
def test_predict_float_int_and_bounds_edge_cases_422(overrides):
    resp = client.post("/predict", json={"student": _valid_student(**overrides)})
    assert resp.status_code == 422


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_predict_non_finite_json_values_422(bad_token):
    raw_body = json.dumps({"student": _valid_student(G1=12.0, G2=13.0)}).replace("12.0", bad_token, 1)
    resp = client.post(
        "/predict",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_predict_invalid_mode_and_batch_edge_cases_422():
    bad_single_mode = client.post("/predict", json={"student": _valid_student(), "mode": "invalid_mode"})
    assert bad_single_mode.status_code == 422

    bad_batch_mode = client.post(
        "/predict/batch",
        json={"students": [_valid_student()], "mode": "invalid_mode"},
    )
    assert bad_batch_mode.status_code == 422

    missing_students = client.post("/predict/batch", json={"mode": "early"})
    assert missing_students.status_code == 422

    # Query param mode is not part of the JSON body schema; verify strict schema rejects invalid body mode
    # and does not coerce unknown query param into an active mode override
    query_mode = client.post("/predict?mode=trajectory", json={"student": _valid_student()})
    assert query_mode.status_code == 200
    assert query_mode.json()["mode_used"] == "early"
