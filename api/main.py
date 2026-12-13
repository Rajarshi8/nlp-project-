"""FastAPI backend exposing trained PyTorch student performance models and serving the React SPA."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from src.inference import get_inference_service

app = FastAPI(
    title="Student Academic Performance Prediction API",
    description=(
        "REST API powered by PyTorch Deep Learning models (EarlyInterventionANN & "
        "AcademicTrajectoryLSTM) for predicting final student grades (G3) and academic at-risk status."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_validation_value(value: Any) -> Any:
    """Recursively convert non-finite floats and non-JSON types into JSON-safe values."""
    if isinstance(value, float):
        return str(value) if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {
            (str(k) if isinstance(k, float) and not math.isfinite(k) else k): _sanitize_validation_value(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_validation_value(item) for item in value]
    try:
        encoded = jsonable_encoder(value)
    except Exception:
        return str(value)
    if isinstance(encoded, float):
        return str(encoded) if not math.isfinite(encoded) else encoded
    if isinstance(encoded, dict):
        return {k: _sanitize_validation_value(v) for k, v in encoded.items()}
    if isinstance(encoded, (list, tuple)):
        return [_sanitize_validation_value(item) for item in encoded]
    return encoded


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return HTTP 422 with JSON-safe validation details when inputs contain NaN/Infinity."""
    sanitized_errors = _sanitize_validation_value(exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": sanitized_errors},
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify service readiness and loaded PyTorch checkpoints."""
    service = get_inference_service()
    return HealthResponse(
        status="healthy",
        models_loaded=sorted(list(service._loaded.keys())),
        device="cpu",
        details={
            "pass_threshold_g3": 10.0,
            "supported_modes": ["early", "early_fair", "trajectory"],
        },
    )


@app.get("/model/info", tags=["Metadata"])
def model_info():
    """Return model architectures, dataset metadata, and validation summaries."""
    service = get_inference_service()
    return service.get_metadata()


@app.get("/metrics", tags=["Evaluation"])
def evaluation_metrics():
    """Return held-out test metrics and hyperparameter optimization trial logs."""
    test_path = TABLES_DIR / "test_evaluation_metrics.csv"
    opt_path = TABLES_DIR / "optimization_experiments.csv"
    if not test_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics not generated yet.")
    return {
        "test_metrics": pd.read_csv(test_path).to_dict(orient="records"),
        "optimization_trials": (
            pd.read_csv(opt_path).to_dict(orient="records") if opt_path.exists() else []
        ),
    }


@app.get("/fairness", tags=["Fairness"])
def fairness_audit():
    """Return held-out subgroup fairness audit and disparity metrics."""
    sub_path = TABLES_DIR / "fairness_audit_subgroups.csv"
    disp_path = TABLES_DIR / "fairness_disparity_summary.csv"
    if not sub_path.exists() or not disp_path.exists():
        raise HTTPException(status_code=404, detail="Fairness audit tables not generated yet.")
    return {
        "disparity_summary": pd.read_csv(disp_path).to_dict(orient="records"),
        "subgroup_metrics": pd.read_csv(sub_path).to_dict(orient="records"),
    }


@app.get("/dataset/summary", tags=["Dataset"])
def dataset_summary():
    """Return cohort KPIs, G3 grade distribution, and failure-history risk summary."""
    cleaned_path = DATA_PROCESSED_DIR / "student_performance_cleaned.csv"
    if not cleaned_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned dataset not found.")
    df = pd.read_csv(cleaned_path)

    grade_dist = []
    for g in range(21):
        sub_g = df[df["G3"] == g]
        grade_dist.append(
            {
                "grade": g,
                "Math": int((sub_g["subject"] == "Math").sum()),
                "Portuguese": int((sub_g["subject"] == "Portuguese").sum()),
            }
        )

    failures_risk = []
    for f_val in sorted(df["failures"].unique()):
        row = {"failures": int(f_val)}
        for subj in ("Math", "Portuguese"):
            sub_f = df[(df["failures"] == f_val) & (df["subject"] == subj)]
            row[subj] = round(float(sub_f["at_risk"].mean() * 100.0), 2) if len(sub_f) > 0 else 0.0
        failures_risk.append(row)

    return {
        "total_records": int(len(df)),
        "unique_students": int(df["student_group_id"].nunique()),
        "at_risk_count": int(df["at_risk"].sum()),
        "at_risk_rate": round(float(df["at_risk"].mean()), 4),
        "mean_g3": round(float(df["G3"].mean()), 2),
        "math_records": int((df["subject"] == "Math").sum()),
        "portuguese_records": int((df["subject"] == "Portuguese").sum()),
        "grade_distribution": grade_dist,
        "risk_by_failures": failures_risk,
    }


@app.get("/dataset/sample-test", tags=["Dataset"])
def dataset_sample_test():
    """Return the held-out unseen test cohort (without targets) for batch screening."""
    test_path = DATA_PROCESSED_DIR / "test.csv"
    if not test_path.exists():
        raise HTTPException(status_code=404, detail="Held-out test dataset not found.")
    df = pd.read_csv(test_path)
    feature_cols = [
        "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
        "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
        "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
        "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
        "subject", "G1", "G2",
    ]
    return {
        "count": int(len(df)),
        "records": df[feature_cols].to_dict(orient="records"),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(payload: PredictionRequest) -> PredictionResponse:
    """Predict final grade (G3), grade band, and at-risk probability for one student."""
    service = get_inference_service()
    record = payload.student.model_dump()
    if payload.mode == "trajectory" and (record.get("G1") is None or record.get("G2") is None):
        raise HTTPException(
            status_code=422,
            detail="Trajectory mode requires both G1 and G2 period grades.",
        )
    try:
        result = service.predict_records([record], mode=payload.mode)[0]
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict academic performance indicators for a batch of up to 500 students."""
    service = get_inference_service()
    records = [s.model_dump() for s in payload.students]
    if payload.mode == "trajectory" and any(
        r.get("G1") is None or r.get("G2") is None for r in records
    ):
        raise HTTPException(
            status_code=422,
            detail="Trajectory mode requires G1 and G2 on every record in the batch.",
        )
    try:
        results = service.predict_records(records, mode=payload.mode)
        return BatchPredictionResponse(
            count=len(results),
            predictions=[PredictionResponse(**r) for r in results],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


if FIGURES_DIR.exists():
    app.mount(
        "/artifacts/figures",
        StaticFiles(directory=str(FIGURES_DIR)),
        name="figures",
    )

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True),
        name="frontend",
    )
