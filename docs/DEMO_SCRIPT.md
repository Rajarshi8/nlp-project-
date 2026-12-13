# Project Demonstration Walkthrough Script

**Project:** Student Academic Performance Prediction System  
**Stack:** PyTorch + FastAPI + React (Vite)  
**Target Duration:** 3–4 Minutes  

## 1. Environment Startup (Before Recording)
Open a terminal in `d:\Capstone Project`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- The built React SPA (`frontend/dist`) is served directly at **`http://127.0.0.1:8000/`**.
- Interactive OpenAPI Swagger documentation is served at **`http://127.0.0.1:8000/docs`**.
- *(Optional Vite Hot-Reload Dev Mode)* Open a second terminal in `frontend/` with Node.js (`v26.12.1`) on `PATH` and run `npm run dev` (`http://localhost:5173`).

## 2. Walkthrough Sequence

### Scene 1: Problem & System Overview (Tab 1 — 0:00 to 0:45)
- **Action:** Open `http://127.0.0.1:8000/` on Tab 1 (`1. Overview & Problem`). Point to the header status badge showing `FastAPI Connected (3 PyTorch Models)`.
- **Narration:** Introduce the real-world educational challenge—detecting academic failure risk before final exams—and highlight the UCI Student Performance dataset (1,044 enrollments, 662 anonymized students, 22.0% at-risk prevalence), Recharts grade/risk visualizations, and the dual-stage architecture (`EarlyInterventionANN` at intake vs `AcademicTrajectoryLSTM` mid-year).

### Scene 2: Live Single-Student Prediction via React & FastAPI (Tab 2 — 0:45 to 1:45)
- **Action:** Switch to Tab 2 (`2. Student Predictor`).
  1. Select preset **"At-Risk Early Warning Profile (Intake / No Grades)"** and click **Predict Academic Performance**. Show the predicted `G3`, High Risk badge, latency in ms, SHA-256 anonymized ID, and actionable advisor recommendations returned from `POST /predict`.
  2. Switch preset to **"Borderline Recovery Trajectory (G1=8 -> G2=11)"** (using `AcademicTrajectoryLSTM`) and predict again, demonstrating how upward grade momentum lowers risk and updates recommendations.

### Scene 3: Batch Cohort Risk Screening (Tab 3 — 1:45 to 2:20)
- **Action:** Switch to Tab 3 (`3. Batch Risk Screening`), click **Load Held-Out Test Cohort (test.csv)**, then click **Run Batch Screening** (`POST /predict/batch`). Show the Recharts Risk Tier pie chart, sorted advisor queue, and CSV export download.

### Scene 4: Optimization, Evaluation & Fairness Audit (Tabs 4 & 5 — 2:20 to 3:15)
- **Action:** Switch to Tab 4 (`4. Optimization & Evaluation`) to show the 14 validation trials across activations (`ReLU`, `GELU`, `SiLU`, `LeakyReLU`), optimizers (`AdamW`, `Adam`, `SGD`), and regularization, plus the 7-model held-out test benchmark comparing PyTorch models against `Ridge/LogisticRegression` and `RandomForest` baselines.
- **Action:** Switch to Tab 5 (`5. Fairness & Limitations`) to walk through the subgroup parity audit (`sex`, `address`, `parent_edu_tier`, `subject`), the sensitive-attribute ablation (`EarlyInterventionANN-Fair`), and ethical safeguards.

### Scene 5: API Swagger & Automated Tests (Tab 6 & Terminal — 3:15 to 3:45)
- **Action:** Switch to Tab 6 (`6. API & Architecture`), open `http://127.0.0.1:8000/docs` in a new tab to inspect OpenAPI Swagger endpoints, and run `.\.venv\Scripts\python.exe -m pytest -v tests` in terminal to show all 63 unit, model, and API edge-case tests passing (25 data pipeline, 11 model/inference, and 27 FastAPI/SPA checks).
