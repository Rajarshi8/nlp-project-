"""Streamlit frontend for the Student Academic Performance Prediction System."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import uvicorn

from src.config import CATEGORICAL_DOMAINS, NUMERIC_BOUNDS, PROJECT_ROOT

API_BASE_URL = os.getenv("STUDENT_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUIRED_FEATURE_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
    "subject",
]

DEFAULT_STUDENT: dict[str, Any] = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 2, "health": 4, "absences": 4, "subject": "Math", "G1": 12, "G2": 13,
}

PRESETS: dict[str, tuple[str, bool, dict[str, Any]]] = {
    "Balanced Baseline Student (Trajectory)": ("custom", True, DEFAULT_STUDENT),
    "On-Track STEM Student (Mid-Year Trajectory)": (
        "ontrack",
        True,
        {**DEFAULT_STUDENT, "studytime": 4, "failures": 0, "absences": 1, "higher": "yes", "G1": 16, "G2": 17},
    ),
    "At-Risk Early Warning Profile (Intake / No Grades)": (
        "atrisk",
        False,
        {**DEFAULT_STUDENT, "studytime": 1, "failures": 2, "absences": 16, "higher": "no", "goout": 5, "Walc": 4, "G1": 8, "G2": 8},
    ),
    "Borderline Recovery Trajectory (G1=8 -> G2=11)": (
        "recovery",
        True,
        {**DEFAULT_STUDENT, "studytime": 3, "failures": 1, "absences": 6, "schoolsup": "yes", "G1": 8, "G2": 11},
    ),
}

FIELD_LABELS = {
    "subject": "Subject", "school": "School", "sex": "Sex", "age": "Age (15–22)",
    "address": "Home Address (U/R)", "famsize": "Family Size", "Pstatus": "Parent Cohabitation",
    "Medu": "Mother Education (0–4)", "Fedu": "Father Education (0–4)",
    "Mjob": "Mother Job", "Fjob": "Father Job", "reason": "School Choice Reason",
    "guardian": "Guardian", "traveltime": "Travel Time (1–4)", "studytime": "Study Time (1–4)",
    "failures": "Past Failures (0–4)", "absences": "Absences (0–93)",
    "schoolsup": "School Support", "famsup": "Family Support", "paid": "Paid Classes",
    "higher": "Higher Ed Aspiration", "internet": "Home Internet",
    "activities": "Extracurriculars", "nursery": "Nursery School",
    "romantic": "Romantic Relationship", "famrel": "Family Relationship (1–5)",
    "freetime": "Free Time (1–5)", "goout": "Going Out (1–5)",
    "Dalc": "Workday Alcohol (1–5)", "Walc": "Weekend Alcohol (1–5)",
    "health": "Health Status (1–5)",
}

st.set_page_config(
    page_title="Student Academic Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f4f6fb; color: #0f172a; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stWidgetLabel"] p {
      color: #334155 !important; font-weight: 600;
    }
    [data-testid="stCaptionContainer"] { color: #475569 !important; }
    [data-testid="stAlert"] p { color: #1e293b !important; }
    .hero {
      padding: 1.25rem 1.6rem; border-radius: 0.7rem; color: white;
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      margin-bottom: 1.1rem;
    }
    .hero h1 { font-size: 1.55rem; margin: 0 0 .25rem 0; color: white; }
    .hero p { color: #cbd5e1; margin: 0; font-size: .88rem; }
    div[data-testid="stMetric"] {
      background: white; border: 1px solid #dce3ef; border-radius: 10px;
      padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,.05);
    }
    div[data-testid="stMetricLabel"] { color: #475569 !important; }
    div[data-testid="stMetricValue"] { color: #1e3a8a !important; }
    [data-testid="stSegmentedControl"] { margin: .25rem 0 1rem; }
    [data-testid="stSegmentedControl"] button { font-weight: 600; }
    div[data-testid="stDataFrame"] { background: white; }
    </style>
    """,
    unsafe_allow_html=True,
)


class APIError(RuntimeError):
    """Raised when the FastAPI backend request fails."""


class _ThreadedUvicornServer(uvicorn.Server):
    """Uvicorn server variant safe to run inside a background daemon thread."""

    def install_signal_handlers(self) -> None:
        return None


def _is_backend_reachable(api_base_url: str, timeout_seconds: float = 1.0) -> bool:
    """Return True if the FastAPI /health endpoint responds with HTTP 200."""
    try:
        with httpx.Client(trust_env=False, timeout=timeout_seconds) as client:
            response = client.get(f"{api_base_url}/health")
            return response.is_success
    except httpx.RequestError:
        return False


@st.cache_resource(show_spinner="Starting embedded FastAPI backend...")
def ensure_local_backend(api_base_url: str) -> bool:
    """Start an in-process FastAPI server when using the default local URL and none is running."""
    if api_base_url not in {"http://127.0.0.1:8000", "http://localhost:8000"}:
        return False
    if _is_backend_reachable(api_base_url):
        return True

    config = uvicorn.Config(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        log_level="warning",
    )
    server = _ThreadedUvicornServer(config)
    thread = threading.Thread(target=server.run, name="embedded-fastapi", daemon=True)
    thread.start()

    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if _is_backend_reachable(api_base_url, timeout_seconds=0.5):
            return True
        time.sleep(0.25)
    return False


def api_request(path: str, payload: dict[str, Any] | None = None) -> Any:
    """Call the FastAPI backend and surface its validation messages."""
    try:
        with httpx.Client(
            trust_env=False,
            timeout=httpx.Timeout(connect=3.0, read=60.0, write=10.0, pool=3.0),
        ) as client:
            response = client.request(
                "POST" if payload is not None else "GET",
                f"{API_BASE_URL}{path}",
                json=payload,
            )
    except httpx.RequestError as exc:
        raise APIError(
            f"Cannot connect to FastAPI at {API_BASE_URL}. Start the API server or set "
            "STUDENT_API_URL to its URL."
        ) from exc

    try:
        body = response.json()
    except ValueError:
        body = None
    if not response.is_success:
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, list):
            message = "; ".join(
                f"{'.'.join(map(str, item.get('loc', [])[1:])) or 'field'}: {item.get('msg', 'invalid value')}"
                for item in detail
            )
        else:
            message = str(detail or f"Request failed with HTTP {response.status_code}")
        raise APIError(message)
    return body


@st.cache_data(ttl=30, show_spinner=False)
def get_api_data(path: str, api_base_url: str) -> Any:
    """Fetch read-only dashboard data with a short cache to limit API traffic."""
    try:
        with httpx.Client(
            trust_env=False,
            timeout=httpx.Timeout(connect=3.0, read=20.0, write=5.0, pool=3.0),
        ) as client:
            response = client.get(f"{api_base_url}{path}")
    except httpx.RequestError as exc:
        raise APIError(f"Cannot connect to FastAPI at {api_base_url}. Start the API server.") from exc
    try:
        body = response.json()
    except ValueError as exc:
        raise APIError(f"FastAPI returned a non-JSON response for {path}.") from exc
    if not response.is_success:
        detail = body.get("detail") if isinstance(body, dict) else None
        raise APIError(str(detail or f"Request failed with HTTP {response.status_code}"))
    return body


def load_data(path: str) -> Any | None:
    """Render a visible error if a dashboard endpoint cannot be loaded."""
    try:
        return get_api_data(path, API_BASE_URL)
    except APIError as exc:
        st.error(str(exc))
        return None


def preset_changed() -> None:
    """Reset profile-specific form widgets when a new preset is selected."""
    for preset_id, _, values in PRESETS.values():
        for name in values:
            st.session_state.pop(f"form_{preset_id}_{name}", None)
        st.session_state.pop(f"include_grades_{preset_id}", None)
    st.session_state.pop("prediction_result", None)


def show_figure(filename: str, caption: str) -> None:
    """Render a report image if the generated artifact exists."""
    image_path = PROJECT_ROOT / "reports" / "figures" / filename
    if image_path.is_file():
        st.image(str(image_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: {image_path}")


def render_overview() -> None:
    summary = load_data("/dataset/summary")
    metrics = load_data("/metrics")
    if summary is None or metrics is None:
        return

    test_metrics = metrics.get("test_metrics", [])
    early = next(
        (row for row in test_metrics if row["mode"] == "early" and "PyTorch" in row["model_name"]),
        None,
    )
    trajectory = next(
        (row for row in test_metrics if row["mode"] == "trajectory" and "PyTorch" in row["model_name"]),
        None,
    )

    st.subheader("Problem Identification & Measurable Success Criteria")
    st.info(
        "**Genuine Problem:** Secondary school advisors often detect academic failure only after mid-year or final "
        "exams, when remediation options are narrow. This system predicts continuous final grades (G3, 0–20) and "
        "at-risk failure probability (G3 < 10.0) at two stages: **Early Intervention** (at intake, without prior "
        "grades) and **Mid-Year Trajectory** (using Period 1 and Period 2 grades)."
    )
    kpis = st.columns(2)
    kpis[0].metric("Dataset Enrollments", f"{summary['total_records']:,}", f"{summary['unique_students']:,} anonymized students")
    kpis[1].metric("At-Risk Prevalence", f"{summary['at_risk_rate'] * 100:.1f}%", "Final Grade G3 < 10.0")
    kpis = st.columns(2)
    kpis[0].metric("Early ANN Test ROC-AUC", f"{early['roc_auc']:.3f}" if early else "Unavailable", f"MAE: {early['mae']:.2f}" if early else "")
    kpis[1].metric("Trajectory LSTM Test AUC", f"{trajectory['roc_auc']:.3f}" if trajectory else "Unavailable", f"RMSE: {trajectory['rmse']:.2f} | R²: {trajectory['r2']:.3f}" if trajectory else "")

    st.markdown("#### Cohort Distributions")
    left, right = st.columns(2)
    grades = pd.DataFrame(summary["grade_distribution"])
    with left:
        chart = px.bar(
            grades, x="grade", y=["Math", "Portuguese"], barmode="group",
            labels={"grade": "Final grade (G3)", "value": "Enrollments", "variable": "Subject"},
            color_discrete_map={"Math": "#1d4ed8", "Portuguese": "#0f766e"},
        )
        chart.add_vline(x=9.5, line_dash="dash", line_color="#dc2626", annotation_text="Pass threshold (10)")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        failures = pd.DataFrame(summary["risk_by_failures"])
        chart = px.bar(
            failures, x="failures", y=["Math", "Portuguese"], barmode="group",
            labels={"failures": "Prior class failures", "value": "At-risk rate (%)", "variable": "Subject"},
            color_discrete_map={"Math": "#1d4ed8", "Portuguese": "#0f766e"},
        )
        st.plotly_chart(chart, use_container_width=True)

    st.markdown("#### Target Users, Objectives & Measurable Outcomes")
    st.dataframe(
        pd.DataFrame([
            ["Academic Advisors & Counselors", "Early outreach & study-skill coaching before term exams", "Early-Intervention ANN (early / early_fair)", "At-risk probability + recommended advisor action (non-punitive)"],
            ["Course Instructors & Tutors", "Mid-year tutoring allocation based on Period 1–2 momentum", "Academic Trajectory Bi-LSTM (trajectory)", "Predicted G3 (0–20), Erasmus grade band, ROC-AUC 0.964"],
            ["Institutional Leadership", "Cohort risk triage & subgroup equity auditing", "Batch Screening & Fairness Audit", "Demographic parity, equal opportunity, and FPR gaps across groups"],
        ], columns=["Stakeholder", "Decision Supported", "Operational Mode", "Key Indicator & Safeguard"]),
        hide_index=True,
        use_container_width=True,
    )


def render_predictor() -> None:
    st.subheader("Interactive Student Academic Performance Predictor")
    selected_preset = st.selectbox(
        "Load Demonstration Student Profile",
        list(PRESETS),
        key="preset_select",
        on_change=preset_changed,
    )
    preset_id, include_grades_default, profile_values = PRESETS[selected_preset]
    mode = st.selectbox(
        "Model Variant",
        ["auto", "early", "early_fair", "trajectory"],
        format_func={
            "auto": "Auto (Trajectory if G1/G2 included)",
            "early": "Early-Intervention ANN (early)",
            "early_fair": "Fairness-Ablated ANN (early_fair)",
            "trajectory": "Mid-Year Trajectory LSTM (trajectory)",
        }.get,
        key="predictor_mode",
    )

    with st.form("student_prediction_form"):
        st.markdown("##### Student Profile")
        field_order = [
            "subject", "school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
            "Fedu", "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime",
            "failures", "absences", "schoolsup", "famsup", "paid", "higher", "internet",
            "activities", "nursery", "romantic", "famrel", "freetime", "goout", "Dalc",
            "Walc", "health",
        ]
        columns = st.columns(4)
        student: dict[str, Any] = {}
        for index, name in enumerate(field_order):
            with columns[index % 4]:
                widget_key = f"form_{preset_id}_{name}"
                if name in CATEGORICAL_DOMAINS:
                    options = CATEGORICAL_DOMAINS[name]
                    student[name] = st.selectbox(
                        FIELD_LABELS[name],
                        options,
                        index=options.index(profile_values[name]),
                        key=widget_key,
                    )
                else:
                    low, high = NUMERIC_BOUNDS[name]
                    student[name] = st.number_input(
                        FIELD_LABELS[name], min_value=low, max_value=high,
                        value=int(profile_values[name]), step=1, key=widget_key,
                    )

        include_grades = st.checkbox(
            "Include Mid-Year Period Grades (G1 & G2)",
            value=include_grades_default,
            key=f"include_grades_{preset_id}",
        )
        if include_grades:
            grade_cols = st.columns(4)
            for name, column in zip(("G1", "G2"), grade_cols):
                with column:
                    student[name] = st.number_input(
                        f"Period {'1' if name == 'G1' else '2'} Grade {name} (0–20)",
                        min_value=0.0, max_value=20.0, step=0.5,
                        value=float(profile_values[name]),
                        key=f"form_{preset_id}_{name}",
                    )
        submitted = st.form_submit_button("Predict Academic Performance", type="primary")

    if submitted:
        if mode == "trajectory" and not include_grades:
            st.error("Trajectory LSTM mode requires Period 1 (G1) and Period 2 (G2) grades.")
        else:
            student["G1"] = student["G1"] if include_grades else None
            student["G2"] = student["G2"] if include_grades else None
            try:
                st.session_state["prediction_result"] = api_request(
                    "/predict", {"student": student, "mode": None if mode == "auto" else mode}
                )
            except APIError as exc:
                st.error(str(exc))

    result = st.session_state.get("prediction_result")
    if result:
        st.markdown("#### Prediction Result")
        st.markdown(f"**Risk tier:** `{result['risk_tier']}`")
        values = st.columns(2)
        values[0].metric("Predicted Final Grade (G3)", f"{result['predicted_g3']:.2f} / 20", result["predicted_grade_band"])
        values[1].metric("At-Risk Probability", f"{result['at_risk_probability'] * 100:.1f}%", "Triggered" if result["at_risk_flag"] else "Not triggered")
        values = st.columns(2)
        values[0].metric("PyTorch Model", result["model_used"], f"Mode: {result['mode_used']}")
        values[1].metric("Inference Latency", f"{result['inference_latency_ms']:.2f} ms", f"SHA-256 ID: {result['anonymized_group_id']}")
        if result["at_risk_flag"]:
            st.warning(f"**Advisor Action Recommended:** {result['recommended_action']}")
        else:
            st.success(f"**Advisor Guidance:** {result['recommended_action']}")


def parse_cohort_csv(uploaded_file: Any) -> list[dict[str, Any]]:
    """Parse and validate the uploaded cohort's required columns."""
    try:
        frame = pd.read_csv(uploaded_file, sep=None, engine="python")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Could not parse uploaded CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("Uploaded CSV must include a header row and at least one student row.")
    missing = [column for column in REQUIRED_FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required schema columns: {', '.join(missing)}")
    columns = REQUIRED_FEATURE_COLUMNS + [name for name in ("G1", "G2") if name in frame.columns]
    frame = frame[columns]
    for name in columns:
        if name in NUMERIC_BOUNDS or name in ("G1", "G2"):
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    required_empty = frame[REQUIRED_FEATURE_COLUMNS].isna()
    if required_empty.any().any():
        row, column = required_empty.stack()[lambda values: values].index[0]
        raise ValueError(f"Row {row + 2}: required column '{column}' is empty or non-numeric.")
    for name in ("G1", "G2"):
        if name in frame.columns:
            frame[name] = frame[name].where(frame[name].notna(), None)
    records = frame.to_dict(orient="records")
    for record in records:
        for key, value in record.items():
            if pd.isna(value):
                record[key] = None
            elif key in NUMERIC_BOUNDS or key in ("G1", "G2"):
                record[key] = int(value) if key in NUMERIC_BOUNDS else float(value)
    return records


def render_batch() -> None:
    st.subheader("Batch Cohort Academic Risk Screening")
    mode = st.selectbox(
        "Inference Mode",
        ["auto", "early", "early_fair", "trajectory"],
        format_func={
            "auto": "Auto (Homogeneous Batch)",
            "early": "early (Early-Intervention ANN)",
            "early_fair": "early_fair (Fairness-Ablated ANN)",
            "trajectory": "trajectory (Mid-Year LSTM)",
        }.get,
        key="batch_mode",
    )
    load_col, upload_col = st.columns(2)
    with load_col:
        if st.button("Load Held-Out Test Cohort (test.csv)", use_container_width=True):
            try:
                cohort = api_request("/dataset/sample-test")
                st.session_state["batch_records"] = cohort["records"]
                st.session_state["batch_source"] = f"Held-out unseen test cohort (test.csv, {cohort['count']} rows)"
                st.session_state.pop("batch_predictions", None)
            except APIError as exc:
                st.error(str(exc))
    with upload_col:
        uploaded = st.file_uploader("Or Upload Cohort CSV", type=["csv"], key="batch_upload")
        if uploaded is not None and st.session_state.get("batch_upload_name") != uploaded.name:
            try:
                records = parse_cohort_csv(uploaded)
                st.session_state["batch_records"] = records
                st.session_state["batch_source"] = f"Uploaded CSV ({uploaded.name}, {len(records)} rows)"
                st.session_state["batch_upload_name"] = uploaded.name
                st.session_state.pop("batch_predictions", None)
            except ValueError as exc:
                st.error(str(exc))

    records = st.session_state.get("batch_records")
    if records:
        st.caption(
            f"Loaded source: **{st.session_state.get('batch_source', 'cohort')}**"
            + (" — truncated to the API maximum of 500 records." if len(records) > 500 else "")
        )
        if st.button("Run Batch Screening", type="primary"):
            rows = records[:500]
            if mode in ("early", "early_fair"):
                rows = [{key: value for key, value in row.items() if key not in ("G1", "G2")} for row in rows]
            try:
                result = api_request(
                    "/predict/batch", {"students": rows, "mode": None if mode == "auto" else mode}
                )
                st.session_state["batch_predictions"] = result["predictions"]
            except APIError as exc:
                st.session_state.pop("batch_predictions", None)
                st.error(str(exc))

    predictions = st.session_state.get("batch_predictions")
    if predictions:
        tiers = ["Low Risk", "Moderate Risk", "High Risk"]
        counts = pd.Series([item["risk_tier"] for item in predictions]).value_counts()
        tier_frame = pd.DataFrame({"Risk tier": tiers, "Students": [int(counts.get(tier, 0)) for tier in tiers]})
        left, right = st.columns(2)
        with left:
            st.markdown(f"#### Cohort Risk Tier Distribution (n={len(predictions)})")
            figure = px.pie(
                tier_frame, names="Risk tier", values="Students",
                color="Risk tier",
                color_discrete_map={"Low Risk": "#16a34a", "Moderate Risk": "#f59e0b", "High Risk": "#dc2626"},
            )
            st.plotly_chart(figure, use_container_width=True)
            output = pd.DataFrame(predictions).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predictions CSV", output, "batch_academic_risk_predictions.csv",
                "text/csv", use_container_width=True,
            )
        with right:
            st.markdown("#### Sorted Advisor Intervention Queue")
            tier_filter = st.selectbox("Risk tier filter", ["All Tiers", *tiers], key="batch_tier_filter")
            result_frame = pd.DataFrame(predictions).sort_values("at_risk_probability", ascending=False)
            if tier_filter != "All Tiers":
                result_frame = result_frame[result_frame["risk_tier"] == tier_filter]
            visible_columns = [
                "anonymized_group_id", "predicted_g3", "at_risk_probability",
                "risk_tier", "recommended_action",
            ]
            result_frame = result_frame[visible_columns].rename(columns={
                "anonymized_group_id": "Anon. ID", "predicted_g3": "Pred G3",
                "at_risk_probability": "Risk Prob", "risk_tier": "Tier",
                "recommended_action": "Recommended Action",
            })
            result_frame["Risk Prob"] = result_frame["Risk Prob"].map(lambda value: f"{value * 100:.1f}%")
            result_frame["Pred G3"] = result_frame["Pred G3"].map(lambda value: f"{value:.2f}")
            st.dataframe(result_frame, hide_index=True, use_container_width=True, height=440)


def render_evaluation() -> None:
    metrics = load_data("/metrics")
    if metrics is None:
        return
    trials_all = metrics.get("optimization_trials", [])
    test_rows = metrics.get("test_metrics", [])
    st.subheader("Model Optimization Experiments & Held-Out Test Evaluation")
    mode_filter = st.selectbox("Optimization regime", ["All Regimes", "Early-Intervention ANN", "Mid-Year Trajectory LSTM"], key="evaluation_mode")
    selected_mode = {"All Regimes": None, "Early-Intervention ANN": "early", "Mid-Year Trajectory LSTM": "trajectory"}[mode_filter]
    trials = [trial for trial in trials_all if selected_mode is None or trial["mode"] == selected_mode]
    st.markdown(f"#### Validation Optimization Search ({len(trials)} Trials)")
    if trials:
        trial_frame = pd.DataFrame(trials)
        chart = px.bar(
            trial_frame, x="val_rmse", y="trial_id", orientation="h",
            labels={"val_rmse": "Validation RMSE (lower is better)", "trial_id": "Trial"},
        )
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(trial_frame, hide_index=True, use_container_width=True)
    st.markdown("#### Held-Out Test Benchmark (166 Unseen Enrollments / 100 Unseen Students)")
    if test_rows:
        st.dataframe(pd.DataFrame(test_rows), hide_index=True, use_container_width=True)
    figure_columns = st.columns(3)
    for column, filename, caption in zip(
        figure_columns,
        ["fig3_optimization_comparison.png", "fig4_training_curves.png", "fig5_test_evaluation.png"],
        ["Optimization Comparison", "Training Convergence Curves", "Held-Out ROC, PR & Residuals"],
    ):
        with column:
            st.markdown(f"#### {caption}")
            show_figure(filename, caption)


def render_fairness() -> None:
    fairness = load_data("/fairness")
    if fairness is None:
        return
    st.subheader("Fairness Audit, Sensitive-Attribute Ablation & Limitations")
    st.info(
        "**Key Fairness Finding (Proxy Amplification under Unawareness):** Removing explicit sensitive attributes "
        "(sex, age, address, family size, parent cohabitation) in `EarlyInterventionANN-Fair` reduces the "
        "`parent_edu_tier` MAE gap (0.1008 → 0.0033) and subject equal-opportunity gap (0.1190 → 0.0536), yet "
        "amplifies address and parent-education classification disparities because correlated proxies remain. "
        "The `AcademicTrajectoryLSTM` keeps false-positive rate gaps at ≤ 0.0245 across all four audited attributes."
    )
    st.markdown("#### Disparity Summary on Held-Out Test Set (Lower = More Equitable)")
    disparity = pd.DataFrame(fairness.get("disparity_summary", []))
    st.dataframe(disparity, hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    with left:
        model_names = ["All 3 Models"] + sorted({row["model"] for row in fairness.get("subgroup_metrics", [])})
        selected_model = st.selectbox("Subgroup model filter", model_names, key="fairness_model_filter")
        subgroup_rows = fairness.get("subgroup_metrics", [])
        if selected_model != "All 3 Models":
            subgroup_rows = [row for row in subgroup_rows if row["model"] == selected_model]
        st.markdown("#### Subgroup Breakdown")
        st.dataframe(pd.DataFrame(subgroup_rows), hide_index=True, use_container_width=True, height=430)
    with right:
        st.markdown("#### Subgroup MAE & Flag Rate Comparison")
        show_figure("fig6_fairness_audit.png", "Fairness subgroup comparison")

    st.warning(
        "**Ethical Safeguards & System Limitations**\n\n"
        "- **Historical & Geographic Scope:** Two Portuguese public schools (2005–2006, n=1,044); local recalibration is required before external deployment.\n"
        "- **Small-N Subgroup Variance:** Rural test subgroup (`address=R`) has n=34 (11 positives), widening confidence intervals on rural TPR.\n"
        "- **Zero-Inflated G3=0 Cliff:** 53 enrollments terminate at G3=0 despite positive G1/G2 grades, creating regression outliers.\n"
        "- **Supportive Advising Only:** Predictions should lead to tutoring, attendance outreach, and advisor support—never punitive tracking or automated exclusion."
    )


def render_architecture(health: Any, model_info: Any) -> None:
    st.subheader("REST API Integration & System Architecture")
    left, right = st.columns(2)
    with left:
        st.markdown("#### FastAPI REST Endpoints")
        endpoints = [
            ["/health", "GET", "Service readiness & loaded PyTorch checkpoints"],
            ["/model/info", "GET", "Model architectures, dataset summary & test metadata"],
            ["/metrics", "GET", "Optimization trials & held-out test benchmark"],
            ["/fairness", "GET", "Subgroup metrics & fairness disparity summary"],
            ["/dataset/summary", "GET", "Cohort KPIs, G3 histogram & prior-failure risk"],
            ["/dataset/sample-test", "GET", "Held-out test cohort features for batch screening"],
            ["/predict", "POST", "Single-student prediction (early, early_fair, trajectory)"],
            ["/predict/batch", "POST", "Batch screening (1–500 students)"],
        ]
        st.dataframe(pd.DataFrame(endpoints, columns=["Endpoint", "Method", "Purpose"]), hide_index=True, use_container_width=True)
        st.markdown(f"Interactive OpenAPI documentation: [{API_BASE_URL}/docs]({API_BASE_URL}/docs)")
    with right:
        st.markdown("#### Development & Production Launch Commands")
        st.code(
            "# Terminal 1: FastAPI backend\n"
            r".\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
            "\n\n# Terminal 2: Streamlit frontend\n"
            r".\.venv\Scripts\python.exe -m streamlit run streamlit_app.py",
            language="powershell",
        )
        st.markdown("**Live Health Payload**")
        st.code(json.dumps(health or {"status": "unavailable"}, indent=2), language="json")
    if model_info:
        st.markdown("#### Loaded PyTorch Model Configurations (`artifacts_metadata.json`)")
        st.code(json.dumps(model_info.get("models", {}), indent=2), language="json")


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Student Academic Performance Prediction System</h1>
          <p>PyTorch Deep Learning (Early-Intervention ANN &amp; Trajectory LSTM) + FastAPI + Streamlit | UCI Dataset (CC BY 4.0)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown("### Backend")
        st.caption(f"FastAPI: {API_BASE_URL}")
        if st.button("Refresh backend data", use_container_width=True):
            get_api_data.clear()
            st.rerun()

    ensure_local_backend(API_BASE_URL)
    health = load_data("/health")
    if health and health.get("status") == "healthy":
        st.success(f"FastAPI Connected ({len(health.get('models_loaded', []))} PyTorch Models)")
    elif health is not None:
        st.warning("FastAPI is responding but is not healthy.")

    sections = [
        "1. Overview & Problem",
        "2. Student Predictor",
        "3. Batch Risk Screening",
        "4. Optimization & Evaluation",
        "5. Fairness & Limitations",
        "6. API & Architecture",
    ]
    section = st.segmented_control(
        "Application section",
        sections,
        default=sections[0],
        key="main_section",
        width="stretch",
        label_visibility="collapsed",
    )
    if section == sections[0]:
        render_overview()
    elif section == sections[1]:
        render_predictor()
    elif section == sections[2]:
        render_batch()
    elif section == sections[3]:
        render_evaluation()
    elif section == sections[4]:
        render_fairness()
    else:
        model_info = load_data("/model/info")
        render_architecture(health, model_info)

    st.markdown("---")
    st.caption(
        "Student Academic Performance Prediction System • End-to-End Deep Learning Capstone "
        "(PyTorch, FastAPI, Streamlit) • Advising Support Only"
    )


if __name__ == "__main__":
    main()
