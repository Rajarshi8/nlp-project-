# Student Academic Performance Prediction System

An end-to-end PyTorch deep learning, fairness auditing, FastAPI REST API, and interactive **React (Vite + Recharts)** web application for predicting secondary school final grades (`G3`, 0–20 Portuguese scale) and academic failure risk (`G3 < 10.0`) across **Early-Intervention (Intake)** and **Mid-Year Trajectory** stages.

Built on the **UCI Student Performance Dataset** (`ID 320`, Cortez & Silva, 2008; **CC BY 4.0**), covering **1,044 enrollments** across **662 unique anonymized students** in Mathematics (`395`) and Portuguese Language (`649`).

---

## Key Capabilities & System Architecture

1. **Leak-Free Data Engineering (`src/data_pipeline.py`):**
   - Validates all 18 categorical domains and 13 baseline numeric bounds (`NUMERIC_BOUNDS`) plus optional paired `G1`/`G2` period grades.
   - Anonymizes student profiles by hashing the 13-attribute quasi-identifier with **SHA-256** (`student_group_id`).
   - Engineers **8 early-intervention features** (`academic_engagement_score`, `alc_weighted_index`, `study_to_social_ratio`, `absence_log`, `support_count`, `parent_edu_avg`, `parent_edu_max`, `social_load_index`) and **5 mid-year trajectory features** (`G1`, `G2`, `grade_mean_g1_g2`, `grade_momentum`, `grade_volatility`), plus a `(N, 2, 4)` Period 1 to Period 2 sequence tensor.
   - Splits cohorts via two-stage `GroupShuffleSplit` on `student_group_id` (`train`: `725` rows / `462` students, `val`: `153` / `100`, `test`: `166` / `100`) with **zero cross-subject student overlap**.

2. **Multi-Task PyTorch Deep Learning Models (`src/models.py`):**
   - **`EarlyInterventionANN` (`early_ann.pt`, 84,290 params, `input_dim=66`):** Residual tabular MLP (`SiLU`, `BatchNorm1d`, `Dropout=0.25`) predicting `G3` and at-risk logits at course intake *without* `G1`/`G2`.
   - **`EarlyInterventionANN-Fair` (`early_ann_fair.pt`, 83,138 params, `input_dim=57`):** Sensitive-attribute ablation removing `sex`, `age`, `address`, `famsize`, and `Pstatus`.
   - **`AcademicTrajectoryLSTM` (`trajectory_lstm.pt`, 171,938 params, `tab_dim=71`, `seq_dim=4`):** Hybrid 2-layer Bidirectional LSTM (`hidden=64`) fused with a `LayerNorm` tabular context encoder.
   - **`MultiTaskAcademicLoss`:** Weighted `SmoothL1Loss(beta=0.5)` on normalized grades (`reg_weight=2.5`) + `BCEWithLogitsLoss(pos_weight=3.0)` (`cls_weight=1.0`).

3. **Production Inference, FastAPI Backend & React SPA (`frontend/`):**
   - **`src/inference.py`:** Unified CPU inference service with `deduplicate=False` (preserving 1-to-1 batch order), `Auto` routing, strict mixed-batch contract, and a **conservative advisor safety net** (`at_risk_flag = bool(prob >= 0.5 or predicted_g3 < 10.0)` with reconciled `risk_tier` and `recommended_action`).
   - **`api/main.py` & `api/schemas.py`:** Strict Pydantic v2 (`extra="forbid"`) REST endpoints (`/health`, `/model/info`, `/metrics`, `/fairness`, `/dataset/summary`, `/dataset/sample-test`, `/predict`, `/predict/batch`, `/docs`), custom `RequestValidationError` sanitization for non-finite JSON values (`NaN`, `Infinity`, `-Infinity`), CORS middleware, static figure serving (`/artifacts/figures`), and built React SPA hosting at `/`.
   - **`frontend/` (React 19 + Vite 6 + Recharts + Lucide):** 6-tab single-page React application (`OverviewTab`, `PredictorTab` with presets, `BatchTab` CSV Cohort Screening, `EvaluationTab`, `FairnessTab`, `ApiArchitectureTab`).

---

## Capstone Criteria Traceability (Criteria 66–76)

The original repository rubric table began at Criterion 67; Criterion 66 is mapped explicitly below to Project Scope, Repository Organization & Environment Reproducibility so all 11 mandatory criteria (66–76) are traceable:

| Criterion | Capstone Requirement | Primary Artifacts |
|---|---|---|
| **66** | Project Scope, Repository Structure & Reproducibility | `README.md`, `requirements.txt`, `src/config.py`, `.venv\pyvenv.cfg` (`cpython-3.14.10-windows-x86_64-none`), `frontend/package.json` (`node v26.12.1`) |
| **67** | Problem Identification & Measurable Success Criteria | `docs/TECHNICAL_REPORT.md` (§1), `src/config.py` (`PASS_THRESHOLD=10.0`, `map_grade_band`), `OverviewTab.jsx` |
| **68** | Dataset Documentation, Governance & EDA | `docs/DATASET_CARD.md`, `data/raw/*.csv`, monochrome `reports/figures/fig1_*.png`, `fig2_*.png` |
| **69** | Data Engineering, Anonymization & Leak-Free Splits | `src/data_pipeline.py`, `data/processed/*.csv` (`725/153/166` rows, 0 student overlap) |
| **70** | Deep Learning Architecture Design | `src/models.py`, `models/*.pt` (`EarlyInterventionANN`, `EarlyInterventionANN-Fair`, `AcademicTrajectoryLSTM`) |
| **71** | Optimization & Regularization Experiments | `src/train_and_optimize.py`, `models/selection_summary.json`, `optimization_experiments.csv`, `fig3`, `fig4` |
| **72** | Held-Out Evaluation & Classical Baselines | `src/evaluate_and_audit.py`, `test_evaluation_metrics.csv`, `artifacts_metadata.json`, `fig5` |
| **73** | Fairness Auditing & Ethical Limitations | `src/evaluate_and_audit.py`, `fairness_*.csv`, `fig6`, `FairnessTab.jsx` |
| **74** | Software, REST API & Interactive UI Integration | `src/inference.py`, `api/main.py`, `api/schemas.py`, `frontend/`, `docs/DEMO_SCRIPT.md` |
| **75** | Testing & Edge-Case Verification | `tests/test_data_pipeline.py` (25), `tests/test_models.py` (11), `tests/test_api.py` (27) — 63/63 passed + live SPA/API E2E |
| **76** | Technical Report, PDF/DOCX & Demo Docs | `docs/TECHNICAL_REPORT.md`, `src/build_technical_report.py`, `reports/Technical_Report_Student_Performance.{pdf,docx}`, `docs/DEMO_SCRIPT.md` |

---

## Observed Experimental Results

### 1. Held-Out Test Evaluation (`n = 166` enrollments, `100` unseen students, `at_risk_rate = 0.2229`)

Evaluation metrics in `reports/tables/test_evaluation_metrics.csv` benchmark the 3 PyTorch models against 4 classical Scikit-Learn baselines (`Ridge` + balanced `LogisticRegression`, `RandomForestRegressor` + balanced `RandomForestClassifier`) using `pred_prob >= 0.5` for binary classification (lower `MAE`, `RMSE`, and `Brier` are better; higher `R²`, `Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, and `PR-AUC` are better):

| Model | Mode | MAE | RMSE | R² | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **EarlyInterventionANN (PyTorch)** | `early` | **2.4475** | 3.7140 | 0.1150 | 0.7289 | 0.4200 | 0.5676 | 0.4828 | 0.7723 | 0.4726 | 0.1670 | 100 / 29 / 16 / 21 |
| **EarlyInterventionANN-Fair (PyTorch)** | `early_fair` | 2.6240 | 3.8653 | 0.0414 | **0.7470** | **0.4490** | 0.5946 | 0.5116 | 0.7656 | **0.5175** | 0.1729 | 102 / 27 / 15 / 22 |
| Baseline Linear/Logistic (`early`) | `early` | 2.6491 | 3.7427 | 0.1012 | 0.7169 | 0.4167 | **0.6757** | **0.5155** | 0.7607 | 0.5164 | 0.1858 | 94 / 35 / 12 / 25 |
| Baseline RandomForest (`early`) | `early` | 2.4919 | **3.5959** | **0.1704** | **0.7470** | 0.4324 | 0.4324 | 0.4324 | **0.8119** | 0.4718 | **0.1532** | 108 / 21 / 21 / 16 |
| **AcademicTrajectoryLSTM (PyTorch)** | `trajectory` | 1.2247 | 1.9669 | 0.7518 | 0.8976 | 0.7381 | 0.8378 | 0.7848 | 0.9640 | 0.8803 | 0.0776 | 118 / 11 / 6 / 31 |
| Baseline Linear/Logistic (`trajectory`) | `trajectory` | 0.9214 | 1.4824 | 0.8590 | 0.8855 | 0.7045 | 0.8378 | 0.7654 | 0.9692 | **0.9082** | 0.0745 | 116 / 13 / 6 / 31 |
| Baseline RandomForest (`trajectory`) | `trajectory` | **0.8669** | **1.4064** | **0.8731** | **0.9157** | **0.7556** | **0.9189** | **0.8293** | **0.9751** | 0.9039 | **0.0601** | 118 / 11 / 3 / 34 |

*Note on Thresholding:* `src/evaluate_and_audit.py` computes binary metrics at `pred_prob >= 0.5` for direct ROC/PR benchmarking, whereas `src/inference.py` uses `at_risk_flag = bool(prob >= 0.5 or predicted_g3 < 10.0)` with reconciled `risk_tier` / `recommended_action` as a conservative advisor safety net.

### 2. Optimization Summary (`models/selection_summary.json` & `reports/tables/optimization_experiments.csv`)
Across **14 validation trials** (`ReLU`, `GELU`, `SiLU`, `LeakyReLU`; `Adam`, `AdamW`, `SGD+Momentum`; dropout `0.0–0.35`):
- **Best Early ANN (`early_silu_adamw_reg`):** `best_epoch=5`, `best_val_loss=1.94778`, `val_rmse=3.5366`, `val_mae=2.4321`, `val_roc_auc=0.7361`, `val_f1=0.4651`.
- **Fair Early ANN (`early_fair_no_sensitive`):** `best_epoch=3`, `best_val_loss=1.92784`, `val_rmse=3.5150`, `val_mae=2.4489`, `val_roc_auc=0.7564`, `val_f1=0.4494`.
- **Best Trajectory LSTM (`traj_silu_adamw_deep`):** `best_epoch=9`, `best_val_loss=0.77525`, `val_rmse=1.8515`, `val_mae=1.2242`, `val_roc_auc=0.9581`, `val_f1=0.7692`.

### 3. Subgroup Fairness Audit (`reports/tables/fairness_disparity_summary.csv`)

Lower disparity values indicate closer parity across subgroups:

| Model | Attribute | Demographic Parity Diff | Equal Opportunity Diff | FPR Gap | MAE Gap |
|---|---|---:|---:|---:|---:|
| `EarlyInterventionANN` | `sex` / `address` / `parent_edu_tier` / `subject` | 0.0867 / 0.1021 / 0.1880 / 0.3300 | 0.1000 / 0.0979 / 0.3386 / 0.1190 | 0.0502 / 0.0439 / 0.0822 / 0.3373 | 0.3988 / 0.8736 / 0.1008 / 1.3940 |
| `EarlyInterventionANN (Fair)` | `sex` / `address` / `parent_edu_tier` / `subject` | 0.0765 / 0.2576 / 0.2965 / 0.2394 | 0.1067 / 0.3182 / 0.2671 / 0.0536 | 0.0859 / 0.1686 / 0.2375 / 0.2588 | 0.5600 / 0.7995 / **0.0033** / 1.2558 |
| **`AcademicTrajectoryLSTM`** | `sex` / `address` / `parent_edu_tier` / `subject` | 0.0798 / **0.0517** / **0.1530** / **0.1333** | **0.0067** / 0.1573 / **0.0839** / **0.0446** | **0.0245** / **0.0021** / **0.0211** / **0.0056** | 0.4709 / **0.2420** / 0.0811 / **0.6795** |

**Key Fairness Finding:** Removing `SENSITIVE_COLS` in `EarlyInterventionANN-Fair` ("fairness through unawareness") reduces `parent_edu_tier` `mae_gap` (`0.1008 -> 0.0033`) and `subject` `equal_opportunity_diff` (`0.1190 -> 0.0536`), yet **increases** `address` (`DP diff 0.1021 -> 0.2576`, `EO diff 0.0979 -> 0.3182`) and `parent_edu_tier` (`DP diff 0.1880 -> 0.2965`, `FPR gap 0.0822 -> 0.2375`) disparities due to correlated socioeconomic proxies (`Medu`, `Fedu`, `internet`, `traveltime`, `paid`). Incorporating objective mid-year trajectory (`AcademicTrajectoryLSTM`) reduces `fpr_gap` to **`<= 0.0245`** across all four attributes.

---

## Setup & Execution Commands

### 1. Environment Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Windows Environment & Node Note:** The local virtual environment `.venv\pyvenv.cfg` targets `cpython-3.14.10-windows-x86_64-none`. If `.venv\Scripts\uvicorn.exe` carries a stale executable shebang after relocating the folder, invoke modules via `.\.venv\Scripts\python.exe -m uvicorn ...` and `.\.venv\Scripts\python.exe -m pytest ...`. For the React frontend, Node.js (`node v26.12.1`) is used via `PATH`.

### 2. Run Data Pipeline, Training, Evaluation & Report Build
```powershell
# 1. Clean data, engineer features & generate leak-free splits
.\.venv\Scripts\python.exe -m src.data_pipeline

# 2. Run 14 PyTorch optimization experiments & save best checkpoints
.\.venv\Scripts\python.exe -m src.train_and_optimize

# 3. Run held-out test evaluation, classical baselines, fairness audit & 300-DPI monochrome figures
.\.venv\Scripts\python.exe -m src.evaluate_and_audit

# 4. Rebuild the formatted DOCX Technical Report (and export PDF via Word)
.\.venv\Scripts\python.exe -m src.build_technical_report
```

### 3. Build React Frontend & Launch Live FastAPI + React Application

#### Option A: Single-Server Production Mode (FastAPI serving built React SPA)
```powershell
# 1. Build React bundle into frontend/dist (if not already built)
cd frontend
npm install
npm run build
cd ..

# 2. Start FastAPI backend (serves React SPA at http://127.0.0.1:8000/ and Swagger at /docs)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

#### Option B: Hot-Reload Development Mode (FastAPI + Vite Dev Server)
Open two terminals:
```powershell
# Terminal 1: FastAPI REST Backend (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React Vite Dev Server (http://localhost:5173, proxies API routes to :8000)
cd frontend
npm run dev
```

### 4. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```
*(Note: On restricted Windows sandboxes blocking loopback socket creation, run `tests/test_api.py` and `uvicorn` outside the sandbox; `tests/test_data_pipeline.py` and `tests/test_models.py` run in-sandbox.)*

---

## Repository Layout

```text
Capstone Project/
├── api/
│   ├── __init__.py
│   ├── main.py                                    # FastAPI REST backend + non-finite 422 handler + CORS + React SPA static mount
│   └── schemas.py                                 # Pydantic v2 request/response schemas (extra="forbid", strict bounds)
├── frontend/
│   ├── index.html
│   ├── package.json                               # React 19, Vite 6, Recharts, Lucide, @rollup/wasm-node override
│   ├── vite.config.js                             # Dev proxy to FastAPI :8000
│   └── src/
│       ├── App.jsx                                # 6-tab React application shell + live API status
│       ├── main.jsx
│       ├── api/client.js                          # Fetch REST client with HTTP 422 error parsing
│       ├── data/presets.js                        # Student presets & schema domains
│       ├── styles/app.css                         # React SPA stylesheet
│       └── components/                            # OverviewTab, PredictorTab, BatchTab, EvaluationTab, FairnessTab, ApiArchitectureTab
├── data/
│   ├── raw/                                       # student-mat.csv (395 rows), student-por.csv (649 rows)
│   └── processed/                                 # student_performance_cleaned.csv, train.csv, val.csv, test.csv
├── docs/
│   ├── DATASET_CARD.md                            # UCI ID 320 provenance, CC BY 4.0 license, schema & biases
│   ├── DEMO_SCRIPT.md                             # 3-4 minute live demo walkthrough script
│   └── TECHNICAL_REPORT.md                        # Full technical report mapped to capstone criteria 66-76
├── models/
│   ├── early_ann.pt & preprocessor_early.joblib
│   ├── early_ann_fair.pt & preprocessor_early_fair.joblib
│   ├── trajectory_lstm.pt & preprocessor_trajectory.joblib
│   ├── selection_summary.json                     # Best validation trials from 14-run search
│   └── artifacts_metadata.json                    # Model configs, dataset summary, test & fairness metrics
├── reports/
│   ├── Technical_Report_Student_Performance.docx  # Compact monochrome DOCX report (no headers/footers, 6 figures)
│   ├── Technical_Report_Student_Performance.pdf   # Compact monochrome 7-page PDF report exported from DOCX
│   ├── figures/                                   # fig1_eda_grade_distribution.png ... fig6_fairness_audit.png (300 DPI monochrome)
│   └── tables/                                    # optimization_experiments.csv, test_evaluation_metrics.csv, fairness_*.csv
├── src/
│   ├── config.py                                  # Paths, schemas, bounds, Erasmus grade band mapper
│   ├── data_pipeline.py                           # Validation, SHA-256 anonymization, feature engineering, GroupShuffleSplit
│   ├── models.py                                  # EarlyInterventionANN, AcademicTrajectoryLSTM, MultiTaskAcademicLoss
│   ├── train_and_optimize.py                      # 14-trial optimization & checkpoint saving
│   ├── evaluate_and_audit.py                      # Held-out test evaluation, classical baselines, fairness audit, monochrome plots
│   ├── inference.py                               # Unified PyTorch inference service for API and UI
│   └── build_technical_report.py                  # Reproducible monochrome DOCX report generator
├── tests/
│   ├── test_api.py                                # 27 FastAPI, React SPA, dataset, monochrome figure & 422 edge-case tests
│   ├── test_data_pipeline.py                      # 25 data validation, leak-free split & boundary tests
│   └── test_models.py                             # 11 PyTorch architecture, monotonicity & risk-consistency tests
├── requirements.txt
└── README.md
```

---

## Verification Summary & Limitations

- **Automated Test Suite (`pytest -v`):** **63/63 passed** (`tests/test_data_pipeline.py` 25/25, `tests/test_models.py` 11/11, `tests/test_api.py` 27/27).
- **Frontend Production Build (`npm run build`):** `vite build` transformed **2,003** modules cleanly (`node v26.12.1`, exit code `0`) into `frontend/dist/`.
- **Live End-to-End Integration:** Verified live `uvicorn` serving both the React SPA (`/`, `/assets/index-*.js`, `/assets/index-*.css`) and all REST API routes (`/health`, `/model/info`, `/metrics`, `/fairness`, `/dataset/summary`, `/dataset/sample-test`, `/predict`, `/predict/batch`, `/artifacts/figures/fig1_*.png`..`fig6_*.png`, `/docs`) with HTTP 200 across normal payloads and HTTP 422 on invalid, non-finite (`NaN`/`Infinity`/`-Infinity`), and mixed-batch payloads.
- **Known Limitations:**
  1. **Historical Scope:** Data originates from two Portuguese secondary schools (`2005–2006`, `n = 1,044`); local recalibration is required for modern or external cohorts.
  2. **Zero-Inflated `G3 = 0` Cliff:** `53` records end at `G3 = 0` despite positive `G1`/`G2`, creating non-linear regression errors (`R² = 0.7518` for LSTM vs `0.8731` for RandomForest).
  3. **Proxy Fairness Effects:** Removing explicit sensitive features alone cannot neutralize socioeconomic proxy correlations; predictions must trigger **supportive academic advising**, never punitive gatekeeping.
