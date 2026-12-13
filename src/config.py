"""Centralized configuration, schemas, feature sets, and evaluation constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
DOCS_DIR = PROJECT_ROOT / "docs"

RANDOM_SEED = 42
PASS_THRESHOLD = 10.0  # Portuguese 0-20 grading scale: >= 10 passes, < 10 is at-risk/fail

# 13-attribute quasi-identifier used in Cortez & Silva (2008) to identify students across Math & Portuguese
STUDENT_QUASI_ID_COLS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

RAW_CATEGORICAL_COLS = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic", "subject",
]

BINARY_YES_NO_COLS = [
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

RAW_NUMERIC_COLS = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

SENSITIVE_COLS = ["sex", "age", "address", "famsize", "Pstatus"]

# Engineered features added in data_pipeline.py
ENGINEERED_EARLY_NUMERIC_COLS = [
    "parent_edu_avg",
    "parent_edu_max",
    "alc_weighted_index",
    "social_load_index",
    "study_to_social_ratio",
    "absence_log",
    "support_count",
    "academic_engagement_score",
]

ENGINEERED_TRAJECTORY_NUMERIC_COLS = [
    "G1",
    "G2",
    "grade_mean_g1_g2",
    "grade_momentum",
    "grade_volatility",
]

# Allowed domain values for schema validation
CATEGORICAL_DOMAINS = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"],
    "subject": ["Math", "Portuguese"],
}

NUMERIC_BOUNDS = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
}

# Five-level European/Erasmus academic performance band (Cortez & Silva, 2008)
def map_grade_band(grade: float) -> str:
    """Map a 0-20 grade to the 5-level Erasmus performance classification."""
    if grade >= 16.0:
        return "I - Very Good (16-20)"
    if grade >= 14.0:
        return "II - Good (14-15.9)"
    if grade >= 12.0:
        return "III - Satisfactory (12-13.9)"
    if grade >= 10.0:
        return "IV - Sufficient (10-11.9)"
    return "V - Fail / At-Risk (<10)"
