# Technical Report: Student Academic Performance Prediction System

**Project:** Student Academic Performance Prediction System (Capstone Project — Criteria 66–76)  
**Domain:** Educational Data Mining & Predictive Learning Analytics  
**Dataset:** UCI Machine Learning Repository — Student Performance (`ID 320`, Cortez & Silva, 2008; License: CC BY 4.0)  
**Technology Stack:** PyTorch, Scikit-Learn, FastAPI, Pydantic v2, React 19 (Vite 6 + Recharts), Pandas, Matplotlib/Seaborn, Pytest  

---

## Executive Summary

Early identification of students at risk of academic failure supports timely advising and targeted remediation, yet secondary-school interventions frequently occur only after final examinations. This capstone project delivers an end-to-end **Student Academic Performance Prediction System** powered by multi-task PyTorch deep learning models, evaluated against classical machine learning baselines on a leak-free held-out test cohort (`n = 166` enrollments across `100` unseen students), audited across demographic and course subgroups, and deployed behind a strict FastAPI REST backend and a six-tab interactive React web application.

The system addresses two distinct operational stages on the Portuguese 0–20 grading scale (where `G3 < 10.0` defines academic failure / at-risk status):

1. **Early Intervention Stage (Intake / Pre-Grade):** Uses `EarlyInterventionANN` (a residual multi-layer perceptron, 84,290 parameters) and a fairness-ablated counterpart `EarlyInterventionANN-Fair` (83,138 parameters, excluding explicit sensitive attributes) trained solely on intake demographic, family, and behavioral indicators—without Period 1 (`G1`) or Period 2 (`G2`) grade leakage. On the held-out test set, `EarlyInterventionANN` achieves **ROC-AUC = 0.7723**, **MAE = 2.4475**, and **RMSE = 3.7140**, while `EarlyInterventionANN-Fair` achieves **ROC-AUC = 0.7656**, **PR-AUC = 0.5175**, **F1 = 0.5116**, and **Recall = 0.5946**.
2. **Mid-Year Trajectory Stage (Sequential Progress):** Uses `AcademicTrajectoryLSTM` (a hybrid 2-layer bidirectional LSTM fused with a tabular context encoder, 171,938 parameters) incorporating normalized `(G1, G2)` sequence dynamics alongside tabular context. On the held-out test set, `AcademicTrajectoryLSTM` improves performance to **MAE = 1.2247**, **RMSE = 1.9669**, **R² = 0.7518**, **Accuracy = 0.8976**, **Recall = 0.8378**, **F1 = 0.7848**, **ROC-AUC = 0.9640**, **PR-AUC = 0.8803**, and **Brier Score = 0.0776**.

A subgroup fairness audit across `sex`, `address`, `parent_edu_tier`, and `subject` reveals a key empirical finding: naive sensitive-attribute removal ("fairness through unawareness") in `EarlyInterventionANN-Fair` lowers `parent_edu_tier` grade error disparity (`mae_gap`: `0.1008 -> 0.0033`) and `subject` equal-opportunity disparity (`0.1190 -> 0.0536`), but *amplifies* `address` and `parent_edu_tier` classification disparities (`address` demographic parity diff `0.1021 -> 0.2576`; `parent_edu_tier` FPR gap `0.0822 -> 0.2375`) due to correlated socioeconomic proxies. By contrast, incorporating objective mid-year academic trajectory (`AcademicTrajectoryLSTM`) reduces false-positive rate gaps below **`0.0245`** across all four audited attributes.

All automated unit, model, and API integration tests pass (**63/63 passed** under `pytest -v`: `25` in `tests/test_data_pipeline.py`, `11` in `tests/test_models.py`, and `27` in `tests/test_api.py`), the React production bundle transformed `2,003` modules cleanly (`node v26.12.1`, exit code `0`), and live FastAPI + React SPA end-to-end verification succeeded across normal, boundary, batch, and HTTP 422 edge-case workloads.

---

## Capstone Rubric Traceability (Criteria 66–76)

The original repository rubric table began at Criterion 67; Criterion 66 is mapped explicitly below to **Project Scope, Repository Structure & Environment Reproducibility** so all 11 mandatory criteria (66–76) are documented.

| Criterion | Capstone Requirement | Primary Evidence & Repository Artifacts | Section |
|---|---|---|---|
| **66** | Project Scope, Repository Structure & Reproducibility | `README.md`, `requirements.txt`, `src/config.py`, `.venv\pyvenv.cfg` (`cpython-3.14.10-windows-x86_64-none`), `frontend/package.json` (`node v26.12.1`) | Overview / Sec. 9–10 |
| **67** | Problem Identification & Measurable Success Criteria | Dual-stage framing (`early` vs. `trajectory`), `G3` regression + `G3 < 10.0` at-risk classification, React `OverviewTab.jsx` | Section 1 |
| **68** | Dataset Documentation & Governance | `docs/DATASET_CARD.md`, UCI ID 320 (CC BY 4.0), SHA-256 anonymization, monochrome EDA (`fig1`, `fig2`) | Section 2 |
| **69** | Data Engineering & Leak-Free Splits | `src/data_pipeline.py`, 8 early + 5 trajectory features, `GroupShuffleSplit` (`725/153/166`), zero student overlap | Section 3 |
| **70** | Deep Learning Architecture Design | `src/models.py`: `EarlyInterventionANN`, `EarlyInterventionANN-Fair`, `AcademicTrajectoryLSTM`, `MultiTaskAcademicLoss` | Section 4 |
| **71** | Optimization & Regularization Experiments | `src/train_and_optimize.py`, 14 trials (`optimization_experiments.csv`, `selection_summary.json`), monochrome `fig3`, `fig4` | Section 5 |
| **72** | Held-Out Evaluation & Classical Baselines | `src/evaluate_and_audit.py`, 7-model comparison (`test_evaluation_metrics.csv`), monochrome `fig5`, `artifacts_metadata.json` | Section 6 |
| **73** | Fairness Auditing & Ethical Limitations | `fairness_audit_subgroups.csv` (24 rows), `fairness_disparity_summary.csv` (12 rows), monochrome `fig6`, proxy-bias ablation | Section 7 |
| **74** | Software, REST API & UI Integration | `src/inference.py`, `api/main.py`, `api/schemas.py`, `frontend/` (6-tab React SPA), `docs/DEMO_SCRIPT.md` | Section 8 |
| **75** | Testing & Edge-Case Verification | `tests/test_*.py` (`63/63` `pytest` pass: `25/11/27`), `vite build` + live `uvicorn`/React SPA verification, 6 defect fixes | Section 9 |
| **76** | Technical Report, PDF/DOCX & Demo Docs | `docs/TECHNICAL_REPORT.md`, `src/build_technical_report.py`, `reports/Technical_Report_Student_Performance.{pdf,docx}`, `README.md` | All / Section 10 |

---

## 1. Problem Identification & Measurable Success Criteria (Criterion 67)

### 1.1 Educational Motivation
Academic attrition and course failure in secondary education impose substantial long-term costs on students and institutions. In the Portuguese secondary grading system (0–20 scale), a final grade of **`G3 < 10.0`** constitutes failure. Traditional warning mechanisms rely heavily on mid-year or end-of-year examination grades, leaving academic advisors little time to arrange tutoring, attendance outreach, or study-skills coaching before final transcripts are locked.

### 1.2 Dual-Stage Predictive Formulation
To support advising throughout the academic calendar without feature leakage, the problem is decomposed into two complementary prediction regimes:

1. **Early-Intervention Regime (`early` / `early_fair`):** Predicts final grade `G3` and failure risk at **course intake** using only demographic, household, prior failure, attendance, support, and behavioral attributes—strictly excluding `G1` and `G2`.
2. **Mid-Year Trajectory Regime (`trajectory`):** Updates predictions once **Period 1 (`G1`) and Period 2 (`G2`)** grades become available, capturing grade momentum (`G2 - G1`), volatility (`|G2 - G1|`), and sequential trajectory dynamics.

### 1.3 Measurable Success Criteria
Both regimes simultaneously produce:
- **Continuous Final Grade Prediction (`G3`):** Evaluated via Mean Absolute Error (**MAE**), Root Mean Squared Error (**RMSE**), and Coefficient of Determination (**R²**), plus 5-level European/Erasmus grade bands (`I: 16–20`, `II: 14–15.9`, `III: 12–13.9`, `IV: 10–11.9`, `V: <10` via `src.config.map_grade_band`).
- **Binary Academic Risk Classification (`at_risk = 1` iff `G3 < 10.0`):** Evaluated via **ROC-AUC**, **PR-AUC** (critical under 22.3% positive prevalence), **Recall** (sensitivity to struggling students), **F1-score**, **Precision**, **Accuracy**, and **Brier Score** (probability calibration).
- **Subgroup Equity & Production Readiness:** Audited via demographic parity, equal opportunity, false-positive rate (FPR) gap, and MAE gap across `sex`, `address`, `parent_edu_tier`, and `subject`, alongside low-millisecond CPU inference through FastAPI and the React frontend.

---

## 2. Dataset Documentation, Provenance & Exploratory Insights (Criterion 68)

Detailed dataset governance is maintained in `docs/DATASET_CARD.md`. Key provenance and empirical characteristics are summarized below:

- **Source & License:** UCI Machine Learning Repository (`ID 320`, *Student Performance*), collected by Paulo Cortez and Alice Maria Gonçalves Silva (2008) across two Portuguese public secondary schools—*Gabriel Pereira* (`GP`) and *Mousinho da Silveira* (`MS`)—during 2005–2006. Released under **CC BY 4.0**.
- **Combined Cohort:** Merging `data/raw/student-mat.csv` (Mathematics, **395** enrollments) and `data/raw/student-por.csv` (Portuguese Language, **649** enrollments) yields **1,044 subject enrollment records** with **33 raw attributes + `subject`**, zero missing values in raw CSVs, and **662 unique anonymized student profiles** (meaning 382 students appear in both subjects).
- **Target Distribution (`G3` & `at_risk`):**
  - Overall (`n = 1,044`): Mean `G3 = 11.34` (SD `3.86`), overall at-risk prevalence **`22.03%`** (`230` at-risk enrollments).
  - Subject asymmetry: Mathematics exhibits substantially higher failure prevalence (**`32.91%`**, `395` rows) than Portuguese Language (**`15.41%`**, `649` rows).
  - **Zero-Inflated Outcome Cliff:** Exactly **`53` records** (`5.08%`, comprising `38` Math and `15` Portuguese enrollments) record `G3 = 0` despite positive `G1`/`G2` scores, reflecting exam non-attendance or late course withdrawal.

![Final Grade Distribution and At-Risk Prevalence by Subject](../reports/figures/fig1_eda_grade_distribution.png)

*Figure 1: Monochrome final grade (`G3`) distribution with the dashed `G3 = 10` pass threshold (left) and subject-level academic risk prevalence using dark-gray Pass and hatched light-gray At-Risk bars across Mathematics (32.91% at-risk) and Portuguese (15.41% at-risk) (right).*

Correlation analysis across the cleaned cohort (`n = 1,044`) confirms two distinct predictive regimes:
- **Mid-year grade dominance:** `G2` (`r = 0.9107`) and `G1` (`r = 0.8091`) correlate most strongly with `G3` (and inversely with `at_risk`: `r = -0.6663` and `r = -0.6139`).
- **Intake behavioral signal:** Without period grades, `academic_engagement_score` (`r = 0.3862` with `G3`, `r = -0.3357` with `at_risk`) and `failures` (`r = -0.3831` with `G3`, `r = 0.3672` with `at_risk`) provide the strongest early predictors, supplemented by `parent_edu_avg` (`r = 0.1996`), `studytime` (`r = 0.1616`), `alc_weighted_index` (`r = -0.1369`), and `absences` (`r = 0.1191` with `at_risk`).

![Feature Correlation Matrix](../reports/figures/fig2_feature_correlations.png)

*Figure 2: Monochrome grayscale Pearson correlation matrix (`|r|` shading with signed `+.2f` annotations) across raw academic indicators, sequential grades (`G1`, `G2`, `G3`), `at_risk`, and domain-engineered features (`n = 1,044`).*

---

## 3. Data Engineering, Privacy Anonymization & Leak-Free Splits (Criterion 69)

All cleaning, validation, feature engineering, and splitting logic resides in `src/data_pipeline.py` and `src/config.py`.

### 3.1 Schema Validation & Privacy Anonymization
1. **Strict Domain & Bounds Checking (`clean_and_validate`):**
   - Normalizes whitespace on all 18 categorical attributes (`RAW_CATEGORICAL_COLS`) and validates membership against `CATEGORICAL_DOMAINS`.
   - Enforces numeric finiteness and exact domain bounds (`NUMERIC_BOUNDS`) across all 13 `RAW_NUMERIC_COLS` (`age in [15, 22]`, `Medu/Fedu in [0, 4]`, `traveltime/studytime in [1, 4]`, `failures in [0, 4]`, `famrel/freetime/goout/Dalc/Walc/health in [1, 5]`, `absences in [0, 93]`).
   - Enforces paired presence of optional `G1`/`G2` grades (`in [0, 20]`) during inference (`require_targets=False`) while rejecting half-specified `G1`/`G2` pairs or missing targets during dataset generation (`require_targets=True`).
   - Supports configurable `deduplicate: bool = True` so training/split generation removes exact duplicates while inference (`deduplicate=False`) preserves strict 1-to-1 row alignment and ordering for batch payloads.
2. **Quasi-Identifier Hashing:** Following Cortez & Silva (2008), the 13-attribute student quasi-identifier (`school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, nursery, internet`) is concatenated and hashed with **SHA-256** (truncated to 16 hex characters) into `student_group_id`.

### 3.2 Domain-Grounded Feature Engineering
`engineer_features()` constructs **8 early-intervention features** and **5 trajectory features** (2 of which are raw `G1`, `G2` plus 3 derived sequence descriptors):

| Feature Set | Feature Name | Mathematical Definition | Domain Rationale |
|---|---|---|---|
| **Early (8)** | `parent_edu_avg` | `(Medu + Fedu) / 2.0` | Household educational capital |
| Early | `parent_edu_max` | `max(Medu, Fedu)` | Peak parental schooling attainment |
| Early | `alc_weighted_index` | `(5 * Dalc + 2 * Walc) / 7.0` | Weekly weighted alcohol exposure |
| Early | `social_load_index` | `(freetime + goout) / 2.0` | Non-academic social time demand |
| Early | `study_to_social_ratio` | `studytime / (social_load_index + 0.5)` | Academic vs. leisure balance |
| Early | `absence_log` | `log1p(absences)` | Damped heavy-tailed absenteeism |
| Early | `support_count` | Sum of `yes` in `{schoolsup, famsup, paid, internet, higher}` | Cumulative support/aspiration index |
| Early | `academic_engagement_score` | `1.5*studytime + 2.0*(higher=='yes') - 2.0*failures - 0.5*alc_weighted_index` | Composite engagement index |
| **Trajectory (+5)** | `G1`, `G2` | Period 1 & Period 2 grades (`0–20`) | Sequential academic achievement |
| Trajectory | `grade_mean_g1_g2` | `(G1 + G2) / 2.0` | Mid-year cumulative grade level |
| Trajectory | `grade_momentum` | `G2 - G1` | Improvement or decline trajectory |
| Trajectory | `grade_volatility` | `|G2 - G1|` | Term-to-term stability |

In addition, `extract_sequence_tensor()` constructs a `(N, 2, 4)` normalized PyTorch sequence tensor over Period 1 (`[G1/20, studytime/4, failures/4, log1p(absences)/log1p(93)]`) and Period 2 (`[G2/20, studytime/4, (G2-G1)/20, log1p(absences)/log1p(93)]`).

Preprocessing uses a `ColumnTransformer` (`StandardScaler` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on categorical features) fitted exclusively on `train.csv`, producing **`66` input dimensions** for `early`, **`57` dimensions** for `early_fair` (dropping the 5 `SENSITIVE_COLS`: `sex`, `age`, `address`, `famsize`, `Pstatus`), and **`71` tabular dimensions** (+ `(2, 4)` sequence tensor) for `trajectory`.

### 3.3 Leak-Free Group Splitting
Because 382 students enroll in both Math and Portuguese, naive row-level random splitting leaks student profiles across splits. `split_data_leak_free()` applies two-stage `GroupShuffleSplit` (`RANDOM_SEED = 42`) grouped on `student_group_id` and enforces explicit disjoint set assertions:

| Split | File | Enrollments | Unique Students | At-Risk Count (`Rate`) | Mean `G3` (`SD`) | `G3 = 0` Count |
|---|---|---:|---:|---:|---:|---:|
| **Full Cleaned** | `student_performance_cleaned.csv` | 1,044 | 662 | 230 (`22.03%`) | 11.34 (`3.86`) | 53 |
| **Train** | `train.csv` | 725 | 462 | 158 (`21.79%`) | 11.46 (`3.83`) | 32 |
| **Validation** | `val.csv` | 153 | 100 | 35 (`22.88%`) | 10.97 (`3.92`) | 10 |
| **Held-Out Test** | `test.csv` | 166 | 100 | 37 (`22.29%`) | 11.19 (`3.96`) | 11 |

Set intersections between `train`, `val`, and `test` `student_group_id` sets are strictly empty (`0` shared students).

---

## 4. Deep Learning Architecture Design (Criterion 70)

All neural architectures are implemented in `src/models.py` as multi-task networks with dual output heads (`reg_head` for continuous `G3` prediction initialized at bias `11.3` near the cohort mean, and `cls_head` for at-risk logits).

### 4.1 `EarlyInterventionANN` (Tabular Residual MLP)
- **Purpose:** Early intake prediction without `G1`/`G2` features.
- **Structure:**
  1. `input_proj`: `Linear(input_dim, hidden_dim)` -> `BatchNorm1d` (or `LayerNorm`) -> Activation (`silu`/`gelu`/`relu`/`leaky_relu`) -> `Dropout(p)`.
  2. `blocks`: Stack of `num_blocks` `ResidualMLPBlock` modules, each computing `act(x + Linear(Dropout(act(Norm(Linear(x))))))`.
  3. `bottleneck`: `Linear(hidden_dim, max(32, hidden_dim // 2))` -> Activation -> `Dropout(p * 0.5)`.
  4. Dual heads: `reg_head` (`Linear(64, 1)`) and `cls_head` (`Linear(64, 1)`).
- **Deployed Checkpoints:**
  - `early_ann.pt`: `input_dim=66`, `hidden_dim=128`, `num_blocks=2`, `activation='silu'`, `dropout=0.25`, `use_batchnorm=True` (**84,290 trainable parameters**).
  - `early_ann_fair.pt`: Identical hyperparameters with `SENSITIVE_COLS` removed (`input_dim=57`, **83,138 trainable parameters**).

### 4.2 `AcademicTrajectoryLSTM` (Hybrid Bi-LSTM + Tabular Context Fusion)
- **Purpose:** Mid-year prediction fusing sequential Period 1 -> Period 2 trajectories with student context.
- **Structure:**
  1. **Sequence Branch:** 2-layer Bidirectional `nn.LSTM(input_size=4, hidden_size=64, num_layers=2, dropout=0.25)` over the `(N, 2, 4)` trajectory tensor; extracts final concatenated bidirectional hidden state `seq_last` of dimension `128`.
  2. **Tabular Branch:** `tab_encoder` MLP (`Linear(71, 128) -> LayerNorm -> SiLU -> Dropout(0.25) -> Linear(128, 64) -> LayerNorm -> SiLU`).
  3. **Fusion & Multi-Task Heads:** Concatenates `[seq_last (128), tab_rep (64)]` (`192`-dim) -> `Linear(192, 96) -> LayerNorm -> SiLU -> Dropout(0.125)` -> dual `reg_head` and `cls_head`.
- **Deployed Checkpoint:** `trajectory_lstm.pt` (**171,938 trainable parameters**).

### 4.3 `MultiTaskAcademicLoss`
Jointly optimizes grade accuracy and imbalanced risk detection:
$$\mathcal{L}_{\text{total}} = 2.5 \cdot \text{SmoothL1Loss}_{\beta=0.5}\left(\frac{\hat{y}_{\text{G3}}}{4.0},\, \frac{y_{\text{G3}}}{4.0}\right) + 1.0 \cdot \text{BCEWithLogitsLoss}_{\text{pos\_weight}=3.0}(z_{\text{risk}},\, y_{\text{risk}})$$
Dividing grades by `4.0` (~1 cohort standard deviation) scales regression gradients to match classification logits, while `pos_weight = min(3.0, neg_count / pos_count) = 3.0` compensates for the `21.79%` training positive rate. Training uses gradient norm clipping (`max_norm=1.0`), `CosineAnnealingLR`, and early stopping (`patience=16`, `max_epochs=90`).

---

## 5. Optimization, Regularization & Convergence Experiments (Criterion 71)

`src/train_and_optimize.py` executed **14 systematic trials** (8 `early` optimization trials, 5 `trajectory` optimization trials, and 1 `early_fair` ablation trial) evaluated on the disjoint validation split (`n = 153`, `100` students). Selection was governed by minimum validation multi-task loss (`best_val_loss`).

### 5.1 Complete Validation Optimization Table (`optimization_experiments.csv`)

| Trial ID | Family | Mode | Sens. | Act. | Opt. | LR | WD | Drop | Hid | Depth | Best Ep | Val Loss | Val RMSE | Val MAE | Val AUC | Val F1 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `early_relu_adam_noreg` | ANN | early | True | relu | adam | 0.001 | 0.0000 | 0.00 | 128 | 2 | 1 | 2.01067 | 3.7455 | 2.5663 | 0.6852 | 0.4110 |
| `early_relu_adamw_reg` | ANN | early | True | relu | adamw | 0.001 | 0.0010 | 0.25 | 128 | 2 | 5 | 2.00977 | 3.6067 | 2.4783 | 0.7213 | 0.4146 |
| `early_gelu_adamw_reg` | ANN | early | True | gelu | adamw | 0.001 | 0.0010 | 0.25 | 128 | 2 | 5 | 2.01537 | 3.5784 | 2.4571 | 0.7206 | 0.4524 |
| **`early_silu_adamw_reg` [Selected]** | **ANN** | **early** | **True** | **silu** | **adamw** | **0.001** | **0.0010** | **0.25** | **128** | **2** | **5** | **1.94778** | **3.5366** | **2.4321** | **0.7361** | **0.4651** |
| `early_leaky_adamw_reg` | ANN | early | True | leaky_relu | adamw | 0.001 | 0.0010 | 0.25 | 128 | 2 | 5 | 1.99669 | 3.5805 | 2.4658 | 0.7276 | 0.4096 |
| `early_gelu_sgd_reg` | ANN | early | True | gelu | sgd | 0.005 | 0.0010 | 0.25 | 128 | 2 | 5 | 1.98761 | 3.6890 | 2.5246 | 0.6939 | 0.4110 |
| `early_gelu_adamw_wide_hi_drop` | ANN | early | True | gelu | adamw | 0.0008 | 0.0020 | 0.35 | 192 | 3 | 7 | 2.06296 | 3.5939 | 2.4585 | 0.7412 | 0.5333 |
| `early_gelu_adamw_compact` | ANN | early | True | gelu | adamw | 0.0015 | 0.0005 | 0.20 | 64 | 2 | 6 | 1.96882 | 3.5371 | 2.3992 | 0.7305 | 0.4222 |
| `traj_relu_adam_noreg` | LSTM | traj. | True | relu | adam | 0.002 | 0.0000 | 0.00 | 96 | 2 | 4 | 0.87770 | 2.1596 | 1.3356 | 0.9518 | 0.7381 |
| `traj_gelu_adamw_reg` | LSTM | traj. | True | gelu | adamw | 0.002 | 0.0010 | 0.20 | 96 | 2 | 5 | 0.86129 | 2.1369 | 1.2944 | 0.9533 | 0.7250 |
| `traj_silu_adamw_reg` | LSTM | traj. | True | silu | adamw | 0.002 | 0.0010 | 0.20 | 96 | 2 | 5 | 0.82480 | 2.1185 | 1.2868 | 0.9574 | 0.7407 |
| `traj_silu_sgd_reg` | LSTM | traj. | True | silu | sgd | 0.010 | 0.0010 | 0.20 | 96 | 2 | 12 | 0.83614 | 2.0209 | 1.2468 | 0.9557 | 0.7945 |
| **`traj_silu_adamw_deep` [Selected]** | **LSTM** | **traj.** | **True** | **silu** | **adamw** | **0.0015** | **0.0020** | **0.25** | **128** | **2** | **9** | **0.77525** | **1.8515** | **1.2242** | **0.9581** | **0.7692** |
| **`early_fair_no_sensitive` [Selected]** | **ANN** | **early** | **False** | **silu** | **adamw** | **0.001** | **0.0010** | **0.25** | **128** | **2** | **3** | **1.92784** | **3.5150** | **2.4489** | **0.7564** | **0.4494** |

`[Selected]` indicates production checkpoints saved in `models/`.

### 5.2 Empirical Optimization Takeaways
1. **Regularization Prevents Immediate Overfitting:** Unregularized `early_relu_adam_noreg` peaks at epoch 1 (`val_rmse = 3.7455`, `val_roc_auc = 0.6852`) and degrades thereafter. Adding AdamW decoupled weight decay (`1e-3`) + Dropout (`0.25`) improves validation RMSE and ROC-AUC across all four activations (`ReLU`, `GELU`, `SiLU`, `LeakyReLU`).
2. **Smooth SiLU Activation Outperforms ReLU/GELU/SGD:** Pairing `SiLU` with `AdamW` yields the lowest validation multi-task loss in both families (`1.94778` for `early_silu_adamw_reg`, `0.77525` for `traj_silu_adamw_deep`), outperforming `SGD+Momentum` on convergence speed and loss floor.
3. **Capacity Scaling with Trajectory Signal:** Increasing `hidden_dim` from `96` to `128` with stronger regularization (`weight_decay=0.002`, `dropout=0.25`) in `traj_silu_adamw_deep` reduces trajectory `val_rmse` from `2.1185` down to `1.8515` (`val_roc_auc = 0.9581`).

![Optimization Experiments Comparison](../reports/figures/fig3_optimization_comparison.png)

*Figure 3: Monochrome validation RMSE across all Early-Intervention ANN trials (left) and Academic Trajectory LSTM trials (right), with selected checkpoints shaded in dark charcoal.*

![Training and Validation Loss Convergence Curves](../reports/figures/fig4_training_curves.png)

*Figure 4: Monochrome multi-task training (solid black) and validation (dashed dark gray) loss convergence curves for the selected `EarlyInterventionANN` (best at epoch 5) and `AcademicTrajectoryLSTM` (best at epoch 9) models.*

---

## 6. Held-Out Test Evaluation & Classical Baseline Benchmarking (Criterion 72)

`python -m src.evaluate_and_audit` (exit code 0) evaluated all three saved PyTorch models alongside four classical Scikit-Learn baselines (`Ridge` + balanced `LogisticRegression`, and `RandomForestRegressor` + balanced `RandomForestClassifier`, trained strictly on `train.csv`) on the **unseen held-out test set** (`n = 166` enrollments, `100` unique students, `37` at-risk positives / `129` negatives, `at_risk_rate = 0.2229`).

### 6.1 Held-Out Test Benchmark Table (`reports/tables/test_evaluation_metrics.csv`)

Lower `MAE`, `RMSE`, and `Brier` are better; higher `R²`, `Acc`, `Prec`, `Rec`, `F1`, `ROC-AUC`, and `PR-AUC` are better.

| Model | Mode | MAE | RMSE | R² | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Brier | Confusion (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **EarlyInterventionANN (PyTorch)** | `early` | **2.4475** | 3.7140 | 0.1150 | 0.7289 | 0.4200 | 0.5676 | 0.4828 | 0.7723 | 0.4726 | 0.1670 | 100 / 29 / 16 / 21 |
| **EarlyInterventionANN-Fair (PyTorch)** | `early_fair` | 2.6240 | 3.8653 | 0.0414 | **0.7470** | **0.4490** | 0.5946 | 0.5116 | 0.7656 | **0.5175** | 0.1729 | 102 / 27 / 15 / 22 |
| **AcademicTrajectoryLSTM (PyTorch)** | `trajectory` | 1.2247 | 1.9669 | 0.7518 | 0.8976 | 0.7381 | 0.8378 | 0.7848 | 0.9640 | 0.8803 | 0.0776 | 118 / 11 / 6 / 31 |
| Baseline Linear/Logistic (`early`) | `early` | 2.6491 | 3.7427 | 0.1012 | 0.7169 | 0.4167 | **0.6757** | **0.5155** | 0.7607 | 0.5164 | 0.1858 | 94 / 35 / 12 / 25 |
| Baseline RandomForest (`early`) | `early` | 2.4919 | **3.5959** | **0.1704** | **0.7470** | 0.4324 | 0.4324 | 0.4324 | **0.8119** | 0.4718 | **0.1532** | 108 / 21 / 21 / 16 |
| Baseline Linear/Logistic (`trajectory`) | `trajectory` | 0.9214 | 1.4824 | 0.8590 | 0.8855 | 0.7045 | 0.8378 | 0.7654 | 0.9692 | **0.9082** | 0.0745 | 116 / 13 / 6 / 31 |
| Baseline RandomForest (`trajectory`) | `trajectory` | **0.8669** | **1.4064** | **0.8731** | **0.9157** | **0.7556** | **0.9189** | **0.8293** | **0.9751** | 0.9039 | **0.0601** | 118 / 11 / 3 / 34 |

### 6.2 Analysis of Neural vs. Classical Baselines & Operational Thresholding
- **Early-Intervention Regime:** `EarlyInterventionANN` achieves the lowest MAE (**2.4475**) among all early models and outperforms `Linear/Logistic` on ROC-AUC (`0.7723` vs `0.7607`), RMSE (`3.7140` vs `3.7427`), and Brier Score (`0.1670` vs `0.1858`). `RandomForest (early)` achieves higher ROC-AUC (`0.8119`) and lower RMSE (`3.5959`) on small-N tabular data, yet exhibits lower sensitivity (`Recall = 0.4324`, missing `21` of `37` at-risk students), whereas the PyTorch models balance recall (`0.5676`–`0.5946`) and calibration in a single unified multi-task checkpoint.
- **Trajectory Regime:** Adding `(G1, G2)` improves neural `R²` from `0.1150` to `0.7518` and `ROC-AUC` from `0.7723` to `0.9640`, cutting false negatives from `16` (`early`) down to `6` (`trajectory`). Classical `RandomForest (trajectory)` (`RMSE = 1.4064`, `F1 = 0.8293`) and `Ridge/Logistic` (`RMSE = 1.4824`) match or slightly outperform `AcademicTrajectoryLSTM` (`RMSE = 1.9669`, `F1 = 0.7848`) because `n = 725` tabular training samples with a strong near-linear relationship (`G2 -> G3`, `r = 0.9107`) favor low-variance linear/tree estimators over 171k-parameter sequence networks.
- **Multi-Task Thresholding Distinction (Evaluation vs. Production Inference):**
  - In **held-out evaluation (`src/evaluate_and_audit.py`)**, binary classification metrics (`Accuracy`, `Precision`, `Recall`, `F1`, confusion matrices, and fairness rate gaps) are computed strictly at **`pred_prob >= 0.5`** on the classification head so ROC/PR thresholding and baseline comparisons remain direct.
  - In **production inference (`src/inference.py`)**, the operational advisor flag applies a **conservative dual-head safety net**: `at_risk_flag = bool(prob >= 0.5 or predicted_g3 < 10.0)`. Furthermore, `_risk_tier()` and `_recommended_action()` explicitly escalate records with `predicted_g3 < 10.0` (even if `prob < 0.35`) to at least `"Moderate Risk"` with proactive advising guidance so regression and classification outputs never contradict each other in advisor workflows.

![Held-Out Test Evaluation Curves and Predicted vs Actual G3](../reports/figures/fig5_test_evaluation.png)

*Figure 5: Monochrome held-out test ROC curves (left), Precision-Recall curves (center), and Predicted vs. Actual `G3` scatter plot (right) comparing the three PyTorch checkpoints using distinct line styles and marker shapes (`n = 166`).*

---

## 7. Fairness Auditing, Sensitive-Attribute Ablation & Ethical Limitations (Criterion 73)

To evaluate equity across student subpopulations, `compute_fairness_audit()` in `src/evaluate_and_audit.py` audits all three PyTorch models across four protected/contextual attributes on `test.csv`: **`sex`** (`F=98`, `M=68`), **`address`** (`R=34`, `U=132`), **`parent_edu_tier`** (`Higher_Parent_Edu=92`, `Lower_Parent_Edu=74`), and **`subject`** (`Math=66`, `Portuguese=100`).

### 7.1 Fairness Disparity Summary (`reports/tables/fairness_disparity_summary.csv`, 12 rows)

Lower disparity metrics indicate closer subgroup parity:

| Model | Attribute | Demographic Parity Diff | Equal Opportunity Diff (TPR Gap) | FPR Gap | MAE Gap |
|---|---|---:|---:|---:|---:|
| `EarlyInterventionANN` | `sex` | 0.0867 | 0.1000 | 0.0502 | 0.3988 |
| `EarlyInterventionANN` | `address` | 0.1021 | 0.0979 | 0.0439 | 0.8736 |
| `EarlyInterventionANN` | `parent_edu_tier` | 0.1880 | 0.3386 | 0.0822 | 0.1008 |
| `EarlyInterventionANN` | `subject` | 0.3300 | 0.1190 | 0.3373 | 1.3940 |
| `EarlyInterventionANN (Fair)` | `sex` | **0.0765** | 0.1067 | 0.0859 | 0.5600 |
| `EarlyInterventionANN (Fair)` | `address` | 0.2576 | 0.3182 | 0.1686 | 0.7995 |
| `EarlyInterventionANN (Fair)` | `parent_edu_tier` | 0.2965 | 0.2671 | 0.2375 | **0.0033** |
| `EarlyInterventionANN (Fair)` | `subject` | 0.2394 | 0.0536 | 0.2588 | 1.2558 |
| **`AcademicTrajectoryLSTM`** | `sex` | 0.0798 | **0.0067** | **0.0245** | 0.4709 |
| **`AcademicTrajectoryLSTM`** | `address` | **0.0517** | 0.1573 | **0.0021** | **0.2420** |
| **`AcademicTrajectoryLSTM`** | `parent_edu_tier` | **0.1530** | **0.0839** | **0.0211** | 0.0811 |
| **`AcademicTrajectoryLSTM`** | `subject` | **0.1333** | **0.0446** | **0.0056** | **0.6795** |

### 7.2 Full Subgroup Breakdown (`reports/tables/fairness_audit_subgroups.csv`, 24 rows)

| Model | Attr | Subgroup | `n` | Actual Risk | Pred. Risk | MAE | RMSE | TPR (Recall) | FPR | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EarlyInterventionANN` | `sex` | `F` | 98 | 0.2551 | 0.3367 | 2.6109 | 4.0166 | 0.6000 | 0.2466 | 0.5172 |
| `EarlyInterventionANN` | `sex` | `M` | 68 | 0.1765 | 0.2500 | 2.2121 | 3.2282 | 0.5000 | 0.1964 | 0.4138 |
| `EarlyInterventionANN` | `address` | `R` | 34 | 0.3235 | 0.3824 | 3.1422 | 4.4977 | 0.6364 | 0.2609 | 0.5833 |
| `EarlyInterventionANN` | `address` | `U` | 132 | 0.1970 | 0.2803 | 2.2686 | 3.4836 | 0.5385 | 0.2170 | 0.4444 |
| `EarlyInterventionANN` | `parent_edu_tier` | `Higher_Parent_Edu` | 92 | 0.1522 | 0.2174 | 2.4026 | 3.7513 | 0.3571 | 0.1923 | 0.2941 |
| `EarlyInterventionANN` | `parent_edu_tier` | `Lower_Parent_Edu` | 74 | 0.3108 | 0.4054 | 2.5034 | 3.6671 | 0.6957 | 0.2745 | 0.6038 |
| `EarlyInterventionANN` | `subject` | `Math` | 66 | 0.3182 | 0.5000 | 3.2873 | 4.8349 | 0.6190 | 0.4444 | 0.4815 |
| `EarlyInterventionANN` | `subject` | `Portuguese` | 100 | 0.1600 | 0.1700 | 1.8933 | 2.7329 | 0.5000 | 0.1071 | 0.4848 |
| `EarlyInterventionANN (Fair)` | `sex` | `F` | 98 | 0.2551 | 0.3265 | 2.8534 | 4.2594 | 0.5600 | 0.2466 | 0.4912 |
| `EarlyInterventionANN (Fair)` | `sex` | `M` | 68 | 0.1765 | 0.2500 | 2.2934 | 3.2135 | 0.6667 | 0.1607 | 0.5517 |
| `EarlyInterventionANN (Fair)` | `address` | `R` | 34 | 0.3235 | 0.5000 | 3.2597 | 4.6585 | 0.8182 | 0.3478 | 0.6429 |
| `EarlyInterventionANN (Fair)` | `address` | `U` | 132 | 0.1970 | 0.2424 | 2.4602 | 3.6330 | 0.5000 | 0.1792 | 0.4483 |
| `EarlyInterventionANN (Fair)` | `parent_edu_tier` | `Higher_Parent_Edu` | 92 | 0.1522 | 0.1630 | 2.6225 | 3.9279 | 0.4286 | 0.1154 | 0.4138 |
| `EarlyInterventionANN (Fair)` | `parent_edu_tier` | `Lower_Parent_Edu` | 74 | 0.3108 | 0.4595 | 2.6258 | 3.7860 | 0.6957 | 0.3529 | 0.5614 |
| `EarlyInterventionANN (Fair)` | `subject` | `Math` | 66 | 0.3182 | 0.4394 | 3.3805 | 4.9273 | 0.5714 | 0.3778 | 0.4800 |
| `EarlyInterventionANN (Fair)` | `subject` | `Portuguese` | 100 | 0.1600 | 0.2000 | 2.1247 | 2.9627 | 0.6250 | 0.1190 | 0.5556 |
| `AcademicTrajectoryLSTM` | `sex` | `F` | 98 | 0.2551 | 0.2857 | 1.4176 | 2.2657 | 0.8400 | 0.0959 | 0.7925 |
| `AcademicTrajectoryLSTM` | `sex` | `M` | 68 | 0.1765 | 0.2059 | 0.9467 | 1.4303 | 0.8333 | 0.0714 | 0.7692 |
| `AcademicTrajectoryLSTM` | `address` | `R` | 34 | 0.3235 | 0.2941 | 1.4172 | 2.1257 | 0.7273 | 0.0870 | 0.7619 |
| `AcademicTrajectoryLSTM` | `address` | `U` | 132 | 0.1970 | 0.2424 | 1.1752 | 1.9239 | 0.8846 | 0.0849 | 0.7931 |
| `AcademicTrajectoryLSTM` | `parent_edu_tier` | `Higher_Parent_Edu` | 92 | 0.1522 | 0.1848 | 1.2609 | 1.9327 | 0.7857 | 0.0769 | 0.7097 |
| `AcademicTrajectoryLSTM` | `parent_edu_tier` | `Lower_Parent_Edu` | 74 | 0.3108 | 0.3378 | 1.1798 | 2.0085 | 0.8696 | 0.0980 | 0.8333 |
| `AcademicTrajectoryLSTM` | `subject` | `Math` | 66 | 0.3182 | 0.3333 | 1.6341 | 2.5714 | 0.8571 | 0.0889 | 0.8372 |
| `AcademicTrajectoryLSTM` | `subject` | `Portuguese` | 100 | 0.1600 | 0.2000 | 0.9546 | 1.4345 | 0.8125 | 0.0833 | 0.7222 |

### 7.3 Key Fairness Insights & Ethical Safeguards
1. **Failure of "Fairness Through Unawareness" via Proxy Amplification:** Dropping `SENSITIVE_COLS` (`sex`, `age`, `address`, `famsize`, `Pstatus`) in `EarlyInterventionANN-Fair` reduced `parent_edu_tier` `mae_gap` (`0.1008 -> 0.0033`) and `subject` `equal_opportunity_diff` (`0.1190 -> 0.0536`), and modestly lowered `subject` FPR gap (`0.3373 -> 0.2588`). However, it **increased** `address` demographic parity diff (`0.1021 -> 0.2576`), `address` equal-opportunity diff (`0.0979 -> 0.3182`), `parent_edu_tier` demographic parity diff (`0.1880 -> 0.2965`), and `parent_edu_tier` FPR gap (`0.0822 -> 0.2375`). Because `traveltime`, `internet`, `Medu`/`Fedu`, and `paid` act as correlated socioeconomic proxies, blind attribute removal shifts decision weight onto proxies without constraining subgroup error rates.
2. **Evidence-Based Trajectory Mitigates Disparities:** `AcademicTrajectoryLSTM` lowers false-positive rate gaps across every audited attribute (`sex`: `0.0245`, `address`: `0.0021`, `parent_edu_tier`: `0.0211`, `subject`: `0.0056`), achieves near-exact equal opportunity on `sex` (`0.0067`) and `subject` (`0.0446`), and reduces `subject` MAE gap from `1.3940` to `0.6795`.
3. **Ethical Operational Policy:** Flags are designed strictly as **supportive intervention triggers** (1-on-1 advising, peer tutoring, attendance outreach, study scheduling) rather than punitive tracking or automated gatekeeping. Note also that `address=R` (`n=34`, `11` positives) has a small test sample size, contributing to higher variance in rural TPR estimates.

![Fairness Audit Across Subgroups](../reports/figures/fig6_fairness_audit.png)

*Figure 6: Monochrome subgroup grade error (MAE, left) and predicted at-risk rate (right) across `sex` and `address` using grayscale tones and hatch patterns for the three PyTorch models.*

---

## 8. Software, REST API & Interactive UI Architecture (Criterion 74)

### 8.1 Unified Inference Layer (`src/inference.py`)
`AcademicInferenceService` (singleton via `@lru_cache(maxsize=1)`) loads all three PyTorch checkpoints (`early_ann.pt`, `early_ann_fair.pt`, `trajectory_lstm.pt`) and fitted scikit-learn preprocessors once at startup, validates payloads via `clean_and_validate(..., require_targets=False, deduplicate=False)`, routes `Auto` (`mode=None`) requests automatically based on homogeneous `G1`/`G2` presence (rejecting mixed graded/ungraded batches unless `early` or `early_fair` is explicitly chosen), computes clipped `predicted_g3`, Erasmus `predicted_grade_band`, calibrated `at_risk_probability`, reconciled `at_risk_flag`/`risk_tier`/`recommended_action`, anonymized `student_group_id`, and per-item CPU latency (`inference_latency_ms`).

### 8.2 FastAPI REST Backend (`api/main.py` & `api/schemas.py`)
Strict Pydantic v2 schemas (`extra="forbid"`, integer/float bounds, categorical `Literal` domains, paired `G1`/`G2` model validator, batch `1–500` limit), a custom `RequestValidationError` handler sanitizing non-finite JSON literals, and `CORSMiddleware` protect eight REST endpoints plus static figure and SPA hosting:

| Method & Route | Purpose | Key Contract / Validation |
|---|---|---|
| `GET /health` | Service readiness & loaded models | Returns `status="healthy"`, `["early", "early_fair", "trajectory"]`, `device="cpu"` |
| `GET /model/info` | Model architectures & dataset stats | Serves `models/artifacts_metadata.json` |
| `GET /metrics` | Held-out & optimization benchmarks | Serves `test_evaluation_metrics.csv` + `optimization_experiments.csv` |
| `GET /fairness` | Subgroup audit & disparity summary | Serves `fairness_disparity_summary.csv` + `fairness_audit_subgroups.csv` |
| `GET /dataset/summary` | Cohort KPIs, `G3` bins & failure risk | Aggregates `student_performance_cleaned.csv` (`1,044` records) for React charts |
| `GET /dataset/sample-test` | Held-out test cohort inputs | Serves `test.csv` features (`166` rows, targets stripped) for Batch Screening |
| `POST /predict` | Single-student multi-task inference | Supports `mode in {None, "early", "early_fair", "trajectory"}`; HTTP 422 on invalid/non-finite input |
| `POST /predict/batch` | Batch cohort screening (`1–500`) | Preserves 1-to-1 ordering (including duplicates); HTTP 422 on mixed-batch `mode=None` |
| `GET /` & `/artifacts/figures/*` | Production React SPA & 300-DPI PNGs | Serves compiled `frontend/dist` bundle and monochrome `reports/figures/` |

### 8.3 Six-Tab React Application (`frontend/`)
Built with **React 19, Vite 6, Recharts, and Lucide** (`frontend/src/App.jsx` and `frontend/src/components/*`), communicating exclusively with FastAPI via `frontend/src/api/client.js` (with Vite dev-server proxying in development and single-server FastAPI static serving from `frontend/dist` in production):
1. **Tab 1 — Overview & Problem (`OverviewTab.jsx`):** Problem framing, 4 KPI scorecards, interactive Recharts `G3` histogram and prior-failures risk bar chart, and stakeholder table.
2. **Tab 2 — Student Predictor (`PredictorTab.jsx`):** 4 preset profiles (`Balanced Baseline`, `On-Track STEM`, `At-Risk Early Warning`, `Borderline Recovery`), full 31+2 feature form, live REST prediction cards, and advisor recommendations.
3. **Tab 3 — Batch Risk Screening (`BatchTab.jsx`):** 1-click loading of unseen `test.csv` via `/dataset/sample-test` or custom client-side CSV parsing (validating required schema columns, `G1`/`G2` pairing, and up to `500` records per batch), rendering a Recharts risk-tier pie chart, filterable intervention table, and CSV download.
4. **Tab 4 — Optimization & Evaluation (`EvaluationTab.jsx`):** Displays the 14 validation trials with Recharts bar comparison, 7-model test benchmark table, and Figures 3–5 served from `/artifacts/figures/`.
5. **Tab 5 — Fairness & Limitations (`FairnessTab.jsx`):** Displays disparity summary, 24-row subgroup breakdown, Figure 6, and ethical limitations.
6. **Tab 6 — API & Architecture (`ApiArchitectureTab.jsx`):** Displays live `/health` status, REST endpoint catalog, launch commands, and `artifacts_metadata.json`.

A structured 3–4 minute presentation walkthrough is provided in `docs/DEMO_SCRIPT.md`.

---

## 9. Automated Testing, Bug Remediation & End-to-End Verification (Criterion 75)

### 9.1 Defects Identified and Remediated During Verification
1. **`api/__init__.py` Encoding Corruption:** Contained null bytes (`UTF-16LE` artifact), causing `SyntaxError` on `import api.main`. Rewritten as clean UTF-8.
2. **Early-Mode `G1=None, G2=None` Validation Bug (`src/data_pipeline.py`):** `clean_and_validate()` rejected `G1=None, G2=None` passed by `StudentFeaturesInput.model_dump()`. Fixed to allow paired null `G1`/`G2` when `require_targets=False`, while rejecting single-column `G1`-without-`G2`, row-wise half-missing pairs, non-finite values, and out-of-bounds grades.
3. **Batch Inference Row Misalignment (`src/data_pipeline.py` & `src/inference.py`):** `clean_and_validate()` dropped duplicate rows unconditionally, breaking 1-to-1 indexing in `predict_records()`. Added `deduplicate: bool = True` (passing `deduplicate=False` in inference).
4. **Risk-Tier / Action Contradiction & Mixed-Batch Contract (`src/inference.py`):** Reconciled `_risk_tier()` and `_recommended_action()` so `predicted_g3 < 10.0` never pairs `"at_risk_flag=True"` with `"Low Risk"` / `"On track"`. Enforced HTTP 422 rejection for mixed graded/ungraded batches under `mode=None` (`Auto`).
5. **Non-Finite JSON `RequestValidationError` Crash (`api/main.py`):** FastAPI's default `RequestValidationError` handler crashed with `ValueError` (HTTP 500) when JSON payloads contained non-finite literals (`NaN`, `Infinity`, `-Infinity`). Fixed with a custom `@app.exception_handler(RequestValidationError)` using `_sanitize_validation_value()` to convert non-finite floats into JSON-safe strings so HTTP 422 JSON is returned cleanly.
6. **Virtual Environment, Monochrome Figures & React Build (`frontend/` & `.venv`):** Repaired `.venv\pyvenv.cfg` to `cpython-3.14.10-windows-x86_64-none`; re-rendered all 6 figures in `reports/figures/` at 300 DPI in pure grayscale (`max_chroma == 0`), fixing `fig1` right-panel legend overlap; added `"rollup": "npm:@rollup/wasm-node@^4.34.0"` in `frontend/package.json` to resolve Windows Rollup native allocation panics (`npm run build` transformed `2,003` modules cleanly, `node v26.12.1`, exit code `0`).

### 9.2 Verification Results Summary
- **Automated Test Suite (`.\.venv\Scripts\python.exe -m pytest -v tests`):** **63/63 tests passed** (100% pass, exit code 0):
  - `tests/test_data_pipeline.py` (**25/25 passed**): Raw loading (`1,044` rows), leak-free `GroupShuffleSplit`, `0`/`20` boundary values, domain/bounds exceptions, sensitive-attribute exclusion, optional/half-present `G1`/`G2`, `deduplicate` flag behavior, mode validation, missing-column/non-finite schema checks, and missing raw-directory errors.
  - `tests/test_models.py` (**11/11 passed**): `EarlyInterventionANN` (`BatchNorm1d` & `LayerNorm` single-sample paths) and `AcademicTrajectoryLSTM` (multi-layer & 1-layer) forward shapes and `MultiTaskAcademicLoss`, invalid activation error handling, trajectory monotonicity, duplicate batch alignment, empty/invalid-mode errors, Erasmus grade band boundaries, risk-tier/action consistency, and mixed-batch contract.
  - `tests/test_api.py` (**27/27 passed**): `/health`, `/model/info`, `/metrics`, `/fairness`, `/dataset/summary`, `/dataset/sample-test`, `/artifacts/figures/fig1_...png`..`fig6_...png` (verifying `max_chroma == 0`), `/` React SPA HTML & `/assets/*` bundles, `/docs`, `/predict` (`early`, `early_fair`, `trajectory`, explicit `G1=None/G2=None`), boundary min/max batch, HTTP 422 validation checks (float-for-int, out-of-bounds, non-finite `NaN`/`Infinity`/`-Infinity`, invalid `mode`, missing `students`), duplicate & mixed-batch contracts, and failing-grade risk consistency.
- **Live End-to-End Integration & Sandbox Behavior:**
  - **FastAPI + React SPA (`.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000`):** Verified HTTP 200 across `/`, `/assets/*`, `/health`, `/model/info`, `/metrics`, `/fairness`, `/dataset/summary` (`1,044` records), `/dataset/sample-test` (`166` rows), `/artifacts/figures/fig1_*.png`..`fig6_*.png`, `/docs`, `POST /predict` (`early`, `trajectory`), and `POST /predict/batch`, plus HTTP 422 on invalid and mixed payloads.
  - **Windows Sandbox Note:** On Windows Python 3.14 inside restricted sandboxes that block loopback socket creation, `TestClient` (`anyio` / `asyncio.ProactorEventLoop._make_self_pipe`) and `uvicorn` loopback bindings require unsandboxed execution, whereas `tests/test_data_pipeline.py` and `tests/test_models.py` run cleanly inside or outside the sandbox.

---

## 10. Limitations & Future Work (Criterion 76)

1. **Historical & Geographic Generalizability:** Data comes from two Portuguese public secondary schools (`2005–2006`, `n = 1,044`). Transferring to contemporary cohorts or different grading rubrics requires local recalibration.
2. **Zero-Inflated `G3 = 0` Cliff:** The 53 `G3 = 0` exam-absence/withdrawal cases create sharp discontinuities in grade regression (`R² = 0.7518` for LSTM vs. `0.8731` for RandomForest). Explicit two-stage hurdle modeling (zero-grade probability × non-zero conditional grade) is a natural extension.
3. **Small-N Neural vs. Classical Trade-Off:** On 725 training rows with strong linear `G2 -> G3` correlation, classical `RandomForest` and `Ridge` match or slightly exceed neural RMSE/R². Ensembles or pre-trained tabular foundation embeddings could combine neural calibration with tree-based tabular precision.
4. **In-Processing Fairness Constraints:** Because dropping `SENSITIVE_COLS` alone worsens proxy disparities (`address`, `parent_edu_tier`), future iterations should incorporate explicit fairness regularization (e.g., adversarial debiasing, equalized-odds post-processing, or subgroup-calibrated thresholds).
5. **Operational Invocation & Report Deliverables:** Batch API inference caps payloads at `500` records per request (`BatchPredictionRequest`), and relocated Windows virtual environments should invoke Python modules via `.\.venv\Scripts\python.exe -m uvicorn api.main:app` (and `-m pytest`). `reports/Technical_Report_Student_Performance.docx` is generated from shared CSV/JSON artifacts via `src/build_technical_report.py`, with `reports/Technical_Report_Student_Performance.pdf` exported identically from the monochrome DOCX via Microsoft Word.
