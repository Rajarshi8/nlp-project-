# Dataset Card: UCI Student Performance Dataset

## 1. Source & Provenance
- **Dataset Name:** Student Performance (UCI Machine Learning Repository ID: `320`)
- **Original Creators:** Paulo Cortez and Alice Maria Gonçalves Silva (University of Minho, Guimarães, Portugal)
- **Foundational Publication:** Cortez, P., & Silva, A. M. G. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5–12.
- **Collection Method:** Real academic records and questionnaire responses collected during the 2005–2006 school year from two Portuguese public secondary schools: *Gabriel Pereira* (`GP`) and *Mousinho da Silveira* (`MS`).
- **Local Raw Files:** `data/raw/student-mat.csv` (Mathematics, 395 enrollments) and `data/raw/student-por.csv` (Portuguese Language, 649 enrollments), combined into 1,044 subject enrollment records across 662 distinct anonymized student profiles.

## 2. License & Usage Conditions
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Usage Conditions:** Permitted to share, copy, redistribute, adapt, and build upon the dataset for academic, research, and commercial purposes provided appropriate attribution is given to Cortez & Silva (2008) and the UCI Machine Learning Repository.
- **Privacy & Anonymization:** The dataset contains no direct personally identifiable information (PII) such as student names, national IDs, or addresses. In `src/data_pipeline.py`, the 13-attribute student quasi-identifier (`school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, nursery, internet`) is hashed via SHA-256 into a 16-character opaque `student_group_id` solely to prevent cross-subject student leakage during train/validation/test splitting.

## 3. Schema & Target Indicators
- **33 Raw Attributes + `subject`:**
  - **Demographic & Household Context:** `school`, `sex`, `age`, `address` (`U`/`R`), `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, `famrel`
  - **Academic History & Study Behavior:** `reason`, `traveltime`, `studytime`, `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `absences`
  - **Lifestyle & Well-being:** `romantic`, `freetime`, `goout`, `Dalc`, `Walc`, `health`
  - **Sequential Grading Periods (0–20 Portuguese scale):** `G1` (Period 1), `G2` (Period 2), `G3` (Final Year Grade)
- **Derived Indicators:**
  - `G3` (Continuous regression target, 0–20)
  - `at_risk` (Binary classification target: `1` if `G3 < 10.0`, else `0`)
  - `grade_band` (5-level Erasmus classification: `I` 16–20, `II` 14–15.9, `III` 12–13.9, `IV` 10–11.9, `V` <10)

## 4. Known Biases & Limitations
1. **Small Sample & Historical Era:** 1,044 enrollments from two regional schools in 2005–2006; digital learning habits and post-2020 educational dynamics are not represented.
2. **Cross-Subject Overlap:** 382 students appear in both `student-mat.csv` and `student-por.csv`; naive row-level random splitting leaks student identities across splits (resolved here via `GroupShuffleSplit`).
3. **Zero-Inflated Outcome Cliff:** 53 records (38 Math, 15 Portuguese) have `G3 = 0` despite non-zero `G1`/`G2`, typically reflecting unrecorded exam absence or late withdrawal.
4. **Socioeconomic Proxy Effects:** Parental education (`Medu`, `Fedu`), `internet`, and `paid` classes correlate with academic outcomes and can act as proxies for socioeconomic status even when explicit demographic attributes are excluded.
