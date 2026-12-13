"""Data cleaning, anonymization, feature engineering, and leak-free splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_DOMAINS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ENGINEERED_EARLY_NUMERIC_COLS,
    ENGINEERED_TRAJECTORY_NUMERIC_COLS,
    NUMERIC_BOUNDS,
    PASS_THRESHOLD,
    RANDOM_SEED,
    RAW_CATEGORICAL_COLS,
    RAW_NUMERIC_COLS,
    SENSITIVE_COLS,
    STUDENT_QUASI_ID_COLS,
    map_grade_band,
)


def _read_uci_csv(path: Path) -> pd.DataFrame:
    """Load a UCI Student Performance CSV supporting both comma and semicolon delimiters."""
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def load_raw_datasets(raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load Math and Portuguese raw datasets and combine with explicit subject indicator."""
    mat_path = raw_dir / "student-mat.csv"
    por_path = raw_dir / "student-por.csv"
    if not mat_path.exists() or not por_path.exists():
        raise FileNotFoundError(
            f"Expected raw dataset files at {mat_path} and {por_path}."
        )

    df_mat = _read_uci_csv(mat_path)
    df_mat["subject"] = "Math"

    df_por = _read_uci_csv(por_path)
    df_por["subject"] = "Portuguese"

    combined = pd.concat([df_mat, df_por], ignore_index=True)
    return combined


def _compute_anonymized_group_id(row: pd.Series) -> str:
    """Hash the 13-attribute student quasi-identifier into an anonymized group token."""
    raw_key = "|".join(str(row[col]) for col in STUDENT_QUASI_ID_COLS)
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]


def clean_and_validate(
    df: pd.DataFrame,
    require_targets: bool = True,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Clean string columns, validate domain bounds, optionally deduplicate, and anonymize IDs."""
    cleaned = df.copy()

    # Normalize string whitespace
    for col in RAW_CATEGORICAL_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Validate categorical domains
    for col, allowed in CATEGORICAL_DOMAINS.items():
        if col not in cleaned.columns:
            raise ValueError(f"Missing required categorical column: {col}")
        invalid = set(cleaned[col].unique()) - set(allowed)
        if invalid:
            raise ValueError(f"Invalid values in '{col}': {sorted(invalid)}")

    # Validate required baseline numeric columns and bounds
    for col in RAW_NUMERIC_COLS:
        if col not in cleaned.columns:
            raise ValueError(f"Missing required numeric column: {col}")
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")
        if cleaned[col].isna().any() or np.isinf(cleaned[col]).any():
            raise ValueError(f"Column '{col}' contains NaN or Inf values.")
        lo, hi = NUMERIC_BOUNDS[col]
        out_of_bounds = cleaned[(cleaned[col] < lo) | (cleaned[col] > hi)]
        if not out_of_bounds.empty:
            raise ValueError(
                f"Column '{col}' has {len(out_of_bounds)} values outside [{lo}, {hi}]."
            )

    # Validate optional mid-year period grades (G1, G2)
    has_g1 = "G1" in cleaned.columns
    has_g2 = "G2" in cleaned.columns
    if has_g1 != has_g2:
        raise ValueError("Both 'G1' and 'G2' columns must be provided together.")
    if has_g1 and has_g2:
        for col in ("G1", "G2"):
            cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")
            non_null = cleaned[col].dropna()
            if np.isinf(non_null.to_numpy(dtype=float)).any():
                raise ValueError(f"Column '{col}' contains NaN or Inf values.")
            if require_targets and cleaned[col].isna().any():
                raise ValueError(f"Column '{col}' contains NaN or Inf values.")
            lo, hi = NUMERIC_BOUNDS[col]
            out_of_bounds = non_null[(non_null < lo) | (non_null > hi)]
            if not out_of_bounds.empty:
                raise ValueError(
                    f"Column '{col}' has {len(out_of_bounds)} values outside [{lo}, {hi}]."
                )
        if (cleaned["G1"].isna() != cleaned["G2"].isna()).any():
            raise ValueError("Each row must provide both G1 and G2 together, or omit both.")

    if require_targets:
        if "G3" not in cleaned.columns:
            raise ValueError("Missing target column 'G3'.")
        cleaned["G3"] = pd.to_numeric(cleaned["G3"], errors="raise")
        if (
            cleaned["G3"].isna().any()
            or np.isinf(cleaned["G3"].to_numpy(dtype=float)).any()
            or ((cleaned["G3"] < 0) | (cleaned["G3"] > 20)).any()
        ):
            raise ValueError("Target 'G3' must be numeric in [0, 20] with no nulls.")

    # Drop exact duplicate enrollment records when building datasets (preserve 1-to-1 order in inference)
    if deduplicate:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    # Anonymized student group identifier (prevents cross-subject leakage)
    cleaned["student_group_id"] = cleaned.apply(_compute_anonymized_group_id, axis=1)

    if require_targets:
        cleaned["at_risk"] = (cleaned["G3"] < PASS_THRESHOLD).astype(int)
        cleaned["pass_flag"] = (cleaned["G3"] >= PASS_THRESHOLD).astype(int)
        cleaned["grade_band"] = cleaned["G3"].apply(map_grade_band)

    # Helper fairness tier for parental education
    cleaned["parent_edu_tier"] = np.where(
        (cleaned["Medu"] + cleaned["Fedu"]) / 2.0 >= 2.5,
        "Higher_Parent_Edu",
        "Lower_Parent_Edu",
    )

    return cleaned


def engineer_features(df: pd.DataFrame, include_trajectory: bool = True) -> pd.DataFrame:
    """Derive domain-grounded academic, behavioral, and grade-trajectory features."""
    feat = df.copy()

    feat["parent_edu_avg"] = (feat["Medu"] + feat["Fedu"]) / 2.0
    feat["parent_edu_max"] = np.maximum(feat["Medu"], feat["Fedu"])
    feat["alc_weighted_index"] = (5.0 * feat["Dalc"] + 2.0 * feat["Walc"]) / 7.0
    feat["social_load_index"] = (feat["freetime"] + feat["goout"]) / 2.0
    feat["study_to_social_ratio"] = feat["studytime"] / (feat["social_load_index"] + 0.5)
    feat["absence_log"] = np.log1p(feat["absences"])
    feat["support_count"] = (
        (feat["schoolsup"] == "yes").astype(int)
        + (feat["famsup"] == "yes").astype(int)
        + (feat["paid"] == "yes").astype(int)
        + (feat["internet"] == "yes").astype(int)
        + (feat["higher"] == "yes").astype(int)
    )
    feat["academic_engagement_score"] = (
        feat["studytime"] * 1.5
        + (feat["higher"] == "yes").astype(float) * 2.0
        - feat["failures"] * 2.0
        - 0.5 * feat["alc_weighted_index"]
    )

    if include_trajectory and "G1" in feat.columns and "G2" in feat.columns:
        feat["grade_mean_g1_g2"] = (feat["G1"] + feat["G2"]) / 2.0
        feat["grade_momentum"] = feat["G2"] - feat["G1"]
        feat["grade_volatility"] = np.abs(feat["G2"] - feat["G1"])

    return feat


def get_feature_columns(
    mode: str = "early", include_sensitive: bool = True
) -> Tuple[List[str], List[str]]:
    """Return (numeric_cols, categorical_cols) for the specified modeling mode."""
    if mode not in {"early", "trajectory"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'early' or 'trajectory'.")

    numeric_cols = list(RAW_NUMERIC_COLS) + list(ENGINEERED_EARLY_NUMERIC_COLS)
    categorical_cols = list(RAW_CATEGORICAL_COLS)

    if not include_sensitive:
        numeric_cols = [c for c in numeric_cols if c not in SENSITIVE_COLS]
        categorical_cols = [c for c in categorical_cols if c not in SENSITIVE_COLS]

    if mode == "trajectory":
        numeric_cols.extend(ENGINEERED_TRAJECTORY_NUMERIC_COLS)

    return numeric_cols, categorical_cols


def build_preprocessor(mode: str = "early", include_sensitive: bool = True) -> ColumnTransformer:
    """Create an unfitted scikit-learn ColumnTransformer for scaling and one-hot encoding."""
    numeric_cols, categorical_cols = get_feature_columns(
        mode=mode, include_sensitive=include_sensitive
    )
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def extract_sequence_tensor(df: pd.DataFrame) -> np.ndarray:
    """Build a (N, 2, 4) normalized sequential tensor over Period 1 (G1) and Period 2 (G2)."""
    if "G1" not in df.columns or "G2" not in df.columns:
        raise ValueError("Sequence extraction requires G1 and G2 columns.")

    g1_norm = df["G1"].to_numpy(dtype=np.float32) / 20.0
    g2_norm = df["G2"].to_numpy(dtype=np.float32) / 20.0
    study_norm = df["studytime"].to_numpy(dtype=np.float32) / 4.0
    failures_norm = df["failures"].to_numpy(dtype=np.float32) / 4.0
    abs_norm = np.log1p(df["absences"].to_numpy(dtype=np.float32)) / np.log1p(93.0)
    momentum_norm = (df["G2"].to_numpy(dtype=np.float32) - df["G1"].to_numpy(dtype=np.float32)) / 20.0

    step_1 = np.stack([g1_norm, study_norm, failures_norm, abs_norm], axis=1)
    step_2 = np.stack([g2_norm, study_norm, momentum_norm, abs_norm], axis=1)
    return np.stack([step_1, step_2], axis=1).astype(np.float32)


def split_data_leak_free(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and held-out test sets with zero student overlap."""
    if "student_group_id" not in df.columns:
        raise ValueError("Dataset must contain 'student_group_id' before splitting.")

    groups = df["student_group_id"].to_numpy()
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(df, df["G3"], groups=groups))

    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    relative_val_size = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed + 1)
    train_idx, val_idx = next(
        gss_val.split(df_train_val, df_train_val["G3"], groups=df_train_val["student_group_id"])
    )

    df_train = df_train_val.iloc[train_idx].reset_index(drop=True)
    df_val = df_train_val.iloc[val_idx].reset_index(drop=True)

    # Strict zero-leakage assertions
    train_groups = set(df_train["student_group_id"])
    val_groups = set(df_val["student_group_id"])
    test_groups = set(df_test["student_group_id"])
    assert train_groups.isdisjoint(val_groups), "Student leakage between train and val!"
    assert train_groups.isdisjoint(test_groups), "Student leakage between train and test!"
    assert val_groups.isdisjoint(test_groups), "Student leakage between val and test!"

    return df_train, df_val, df_test


def prepare_and_save_splits(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """Execute end-to-end data engineering and persist cleaned splits."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_datasets(raw_dir)
    cleaned_df = clean_and_validate(raw_df, require_targets=True)
    engineered_df = engineer_features(cleaned_df, include_trajectory=True)

    df_train, df_val, df_test = split_data_leak_free(engineered_df, seed=seed)

    engineered_df.to_csv(processed_dir / "student_performance_cleaned.csv", index=False)
    df_train.to_csv(processed_dir / "train.csv", index=False)
    df_val.to_csv(processed_dir / "val.csv", index=False)
    df_test.to_csv(processed_dir / "test.csv", index=False)

    return {
        "full": engineered_df,
        "train": df_train,
        "val": df_val,
        "test": df_test,
    }


if __name__ == "__main__":
    splits = prepare_and_save_splits()
    for name, frame in splits.items():
        print(
            f"{name}: rows={len(frame)}, unique_students={frame['student_group_id'].nunique()}, "
            f"at_risk_rate={frame['at_risk'].mean():.3f}"
        )
