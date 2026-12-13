"""Unit and edge-case tests for the data engineering pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    build_preprocessor,
    clean_and_validate,
    engineer_features,
    extract_sequence_tensor,
    get_feature_columns,
    load_raw_datasets,
    split_data_leak_free,
)


def _sample_record(**overrides) -> dict:
    base = {
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 3,
        "Fedu": 3,
        "Mjob": "services",
        "Fjob": "other",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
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
        "goout": 3,
        "Dalc": 1,
        "Walc": 2,
        "health": 4,
        "absences": 4,
        "subject": "Math",
        "G1": 12,
        "G2": 13,
        "G3": 14,
    }
    base.update(overrides)
    return base


def test_raw_datasets_load_and_combine():
    df = load_raw_datasets()
    assert len(df) == 1044
    assert set(df["subject"].unique()) == {"Math", "Portuguese"}
    assert df.isna().sum().sum() == 0


def test_leak_free_group_split():
    raw = load_raw_datasets()
    cleaned = clean_and_validate(raw, require_targets=True)
    feat = engineer_features(cleaned, include_trajectory=True)
    train_df, val_df, test_df = split_data_leak_free(feat)

    assert len(train_df) + len(val_df) + len(test_df) == len(feat)
    tr_ids = set(train_df["student_group_id"])
    va_ids = set(val_df["student_group_id"])
    te_ids = set(test_df["student_group_id"])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)


def test_edge_case_boundary_values():
    df_min = pd.DataFrame([_sample_record(age=15, Medu=0, Fedu=0, absences=0, failures=0, G1=0, G2=0, G3=0)])
    df_max = pd.DataFrame([_sample_record(age=22, Medu=4, Fedu=4, absences=93, failures=4, G1=20, G2=20, G3=20)])
    df = pd.concat([df_min, df_max], ignore_index=True)

    cleaned = clean_and_validate(df, require_targets=True)
    feat = engineer_features(cleaned, include_trajectory=True)
    seq = extract_sequence_tensor(feat)

    assert list(cleaned["at_risk"]) == [1, 0]
    assert np.isfinite(feat.select_dtypes(include=[np.number]).to_numpy()).all()
    assert seq.shape == (2, 2, 4)
    assert np.isfinite(seq).all()


def test_invalid_domain_and_bounds_raise_errors():
    bad_sex = pd.DataFrame([_sample_record(sex="X")])
    with pytest.raises(ValueError, match="Invalid values in 'sex'"):
        clean_and_validate(bad_sex, require_targets=False)

    bad_age = pd.DataFrame([_sample_record(age=30)])
    with pytest.raises(ValueError, match="outside \\[15, 22\\]"):
        clean_and_validate(bad_age, require_targets=False)

    bad_absences = pd.DataFrame([_sample_record(absences=-3)])
    with pytest.raises(ValueError, match="outside \\[0, 93\\]"):
        clean_and_validate(bad_absences, require_targets=False)


def test_fair_preprocessor_excludes_sensitive_attributes():
    raw = load_raw_datasets().head(20)
    cleaned = clean_and_validate(raw, require_targets=True)
    feat = engineer_features(cleaned, include_trajectory=False)
    prep = build_preprocessor(mode="early", include_sensitive=False)
    prep.fit(feat)
    feature_names = list(prep.get_feature_names_out())
    for sensitive in ["sex", "age", "address", "famsize", "Pstatus"]:
        assert not any(fn == sensitive or fn.startswith(f"{sensitive}_") for fn in feature_names)


def test_clean_and_validate_optional_and_half_present_grades():
    # G1=None, G2=None allowed when require_targets=False (early-intervention inference)
    early_df = pd.DataFrame([_sample_record(G1=None, G2=None)])
    early_df = early_df.drop(columns=["G3"])
    cleaned = clean_and_validate(early_df, require_targets=False, deduplicate=False)
    assert len(cleaned) == 1
    assert cleaned["G1"].isna().all() and cleaned["G2"].isna().all()

    # Still rejected when require_targets=True
    with pytest.raises(ValueError, match="NaN or Inf"):
        clean_and_validate(pd.DataFrame([_sample_record(G1=None, G2=None)]), require_targets=True)

    # Half-present columns rejected
    only_g1 = early_df.drop(columns=["G2"])
    with pytest.raises(ValueError, match="G1.*G2"):
        clean_and_validate(only_g1, require_targets=False)

    # Partially missing pair within a row rejected
    half_row = pd.DataFrame([_sample_record(G1=12.0, G2=None)]).drop(columns=["G3"])
    with pytest.raises(ValueError, match="both G1 and G2"):
        clean_and_validate(half_row, require_targets=False)

    # Out-of-bounds non-null grade rejected even when require_targets=False
    oob_grade = pd.DataFrame([_sample_record(G1=21.0, G2=12.0)]).drop(columns=["G3"])
    with pytest.raises(ValueError, match="outside \\[0, 20\\]"):
        clean_and_validate(oob_grade, require_targets=False)


def test_clean_and_validate_deduplicate_flag():
    rec = _sample_record(G1=None, G2=None)
    rec.pop("G3")
    dup_df = pd.DataFrame([rec, rec])
    deduped = clean_and_validate(dup_df, require_targets=False, deduplicate=True)
    preserved = clean_and_validate(dup_df, require_targets=False, deduplicate=False)
    assert len(deduped) == 1
    assert len(preserved) == 2


def test_get_feature_columns_modes_and_invalid():
    early_num, early_cat = get_feature_columns(mode="early", include_sensitive=True)
    traj_num, traj_cat = get_feature_columns(mode="trajectory", include_sensitive=True)
    assert "G1" not in early_num and "G2" not in early_num
    assert {"G1", "G2", "grade_mean_g1_g2", "grade_momentum", "grade_volatility"}.issubset(traj_num)
    assert early_cat == traj_cat

    fair_num, fair_cat = get_feature_columns(mode="early", include_sensitive=False)
    assert "age" not in fair_num
    for sensitive_cat in ("sex", "address", "famsize", "Pstatus"):
        assert sensitive_cat not in fair_cat

    with pytest.raises(ValueError, match="Unsupported mode"):
        get_feature_columns(mode="invalid_mode")


def test_extract_sequence_tensor_missing_grades_raises():
    df = pd.DataFrame([_sample_record()]).drop(columns=["G1"])
    with pytest.raises(ValueError, match="requires G1 and G2"):
        extract_sequence_tensor(df)

    df_no_g2 = pd.DataFrame([_sample_record()]).drop(columns=["G2"])
    with pytest.raises(ValueError, match="requires G1 and G2"):
        extract_sequence_tensor(df_no_g2)


def test_split_data_leak_free_missing_group_id_raises():
    df = pd.DataFrame([_sample_record()])
    with pytest.raises(ValueError, match="student_group_id"):
        split_data_leak_free(df)


@pytest.mark.parametrize(
    "drop_col,override,require_targets,match_msg",
    [
        ("school", {}, False, "Missing required categorical column: school"),
        ("absences", {}, False, "Missing required numeric column: absences"),
        (None, {"absences": np.nan}, False, "NaN or Inf"),
        (None, {"absences": np.inf}, False, "NaN or Inf"),
        (None, {"G1": np.inf, "G2": 12.0}, False, "NaN or Inf"),
        ("G3", {}, True, "Missing target column 'G3'"),
        (None, {"G3": 21}, True, "Target 'G3'"),
        (None, {"G3": -1}, True, "Target 'G3'"),
        (None, {"G3": np.nan}, True, "Target 'G3'"),
        (None, {"traveltime": 0}, False, "outside \\[1, 4\\]"),
        (None, {"studytime": 5}, False, "outside \\[1, 4\\]"),
        (None, {"failures": 5}, False, "outside \\[0, 4\\]"),
        (None, {"famrel": 0}, False, "outside \\[1, 5\\]"),
        (None, {"Dalc": 6}, False, "outside \\[1, 5\\]"),
    ],
)
def test_clean_and_validate_schema_and_bounds_edge_cases(drop_col, override, require_targets, match_msg):
    rec = _sample_record(**override)
    if drop_col is not None:
        rec.pop(drop_col, None)
    df = pd.DataFrame([rec])
    with pytest.raises(ValueError, match=match_msg):
        clean_and_validate(df, require_targets=require_targets)


def test_load_raw_datasets_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Expected raw dataset files"):
        load_raw_datasets(raw_dir=tmp_path)
