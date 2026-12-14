# Project Demonstration Walkthrough Script

**Project:** Student Academic Performance Prediction System  
**Stack:** PyTorch + FastAPI + Streamlit
**Target Duration:** 3–4 Minutes

## 1. Environment Startup (Before Recording)
Open a terminal in the project directory and start the FastAPI backend:
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open a second terminal and start the Streamlit frontend:
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```
- Open the Streamlit application at **`http://localhost:8501`**. Its header shows the live FastAPI and loaded-model status.
- Interactive OpenAPI Swagger documentation is available at **`http://127.0.0.1:8000/docs`**.

## 2. Walkthrough Sequence

### Scene 1: Problem & System Overview (Tab 1 — 0:00 to 0:45)
- **Action:** Open `http://localhost:8501` on Tab 1 (`1. Overview & Problem`). Point to the backend status, four KPI cards, grade/risk charts, and stakeholder outcomes.
- **Narration:** Introduce the real-world educational challenge—detecting academic failure risk before final exams—and highlight the UCI Student Performance dataset (1,044 enrollments, 662 anonymized students, 22.0% at-risk prevalence) and dual-stage architecture (`EarlyInterventionANN` at intake vs `AcademicTrajectoryLSTM` mid-year).

### Scene 2: Live Single-Student Prediction (Tab 2 — 0:45 to 1:45)
- **Action:** Switch to Tab 2 (`2. Student Predictor`).
  1. Select **"At-Risk Early Warning Profile (Intake / No Grades)"** and click **Predict Academic Performance**. Show predicted `G3`, risk tier, inference latency, SHA-256 anonymized ID, and advisor recommendations returned from `POST /predict`.
  2. Select **"Borderline Recovery Trajectory (G1=8 -> G2=11)"** and predict again, demonstrating the trajectory model's use of Period 1 and Period 2 grades.

### Scene 3: Batch Cohort Risk Screening (Tab 3 — 1:45 to 2:20)
- **Action:** Switch to Tab 3 (`3. Batch Risk Screening`), click **Load Held-Out Test Cohort (test.csv)**, then click **Run Batch Screening** (`POST /predict/batch`). Show the risk-tier pie chart, sorted advisor queue, and CSV export.

### Scene 4: Optimization, Evaluation & Fairness Audit (Tabs 4 & 5 — 2:20 to 3:15)
- **Action:** Switch to Tab 4 (`4. Optimization & Evaluation`) to show the 14 validation trials across activations (`ReLU`, `GELU`, `SiLU`, `LeakyReLU`), optimizers (`AdamW`, `Adam`, `SGD`), and regularization, plus the 7-model held-out test benchmark.
- **Action:** Switch to Tab 5 (`5. Fairness & Limitations`) to review subgroup parity metrics (`sex`, `address`, `parent_edu_tier`, `subject`), sensitive-attribute ablation (`EarlyInterventionANN-Fair`), and ethical safeguards.

### Scene 5: API & Automated Tests (Tab 6 & Terminal — 3:15 to 3:45)
- **Action:** Switch to Tab 6 (`6. API & Architecture`) to show the API endpoint catalog and model metadata. Open `http://127.0.0.1:8000/docs` to inspect Swagger, then run `.\.venv\Scripts\python.exe -m pytest -v tests` to verify the automated tests.
