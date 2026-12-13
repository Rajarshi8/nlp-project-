"""Unit tests for PyTorch model architectures, determinism, and inference behavior."""

import pytest
import torch

from src.config import map_grade_band
from src.inference import get_inference_service
from src.models import AcademicTrajectoryLSTM, EarlyInterventionANN, MultiTaskAcademicLoss


def test_early_ann_forward_shapes_and_loss():
    model = EarlyInterventionANN(input_dim=40, hidden_dim=64, num_blocks=2, activation="gelu", dropout=0.2)
    model.eval()
    x = torch.randn(8, 40)
    pred_g, logit_r = model(x)
    assert pred_g.shape == (8,)
    assert logit_r.shape == (8,)
    assert torch.isfinite(pred_g).all()
    assert torch.isfinite(logit_r).all()

    loss_fn = MultiTaskAcademicLoss()
    loss, l_reg, l_cls = loss_fn(pred_g, logit_r, torch.full((8,), 12.0), torch.zeros(8))
    assert loss.item() > 0.0
    assert l_reg >= 0.0 and l_cls >= 0.0


def test_trajectory_lstm_forward_shapes():
    model = AcademicTrajectoryLSTM(tab_dim=45, seq_dim=4, lstm_hidden=32, lstm_layers=2, activation="silu")
    model.eval()
    x_tab = torch.randn(5, 45)
    x_seq = torch.randn(5, 2, 4)
    pred_g, logit_r = model(x_tab, x_seq)
    assert pred_g.shape == (5,)
    assert logit_r.shape == (5,)
    assert torch.isfinite(pred_g).all()
    assert torch.isfinite(logit_r).all()


def test_invalid_activation_raises():
    with pytest.raises(ValueError, match="Unknown activation"):
        EarlyInterventionANN(input_dim=10, activation="invalid_act")


def test_inference_service_trajectory_monotonicity():
    service = get_inference_service()
    base = {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
        "Pstatus": "T", "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "other",
        "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
        "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
        "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
        "Walc": 1, "health": 4, "absences": 2, "subject": "Math",
    }
    low_student = {**base, "G1": 5.0, "G2": 5.0, "failures": 2, "absences": 18}
    high_student = {**base, "G1": 17.0, "G2": 18.0, "failures": 0, "absences": 0}

    preds = service.predict_records([low_student, high_student], mode="trajectory")
    assert preds[0]["predicted_g3"] < preds[1]["predicted_g3"]
    assert preds[0]["at_risk_probability"] > preds[1]["at_risk_probability"]
    assert preds[0]["at_risk_flag"] is True
    assert preds[1]["at_risk_flag"] is False


def test_inference_service_duplicate_batch_preserves_length_and_order():
    service = get_inference_service()
    early_student = {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
        "Pstatus": "T", "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "other",
        "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
        "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
        "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
        "Walc": 1, "health": 4, "absences": 2, "subject": "Math",
        "G1": None, "G2": None,
    }
    preds = service.predict_records([early_student, dict(early_student)], mode=None)
    assert len(preds) == 2
    assert preds[0]["mode_used"] == "early"
    assert preds[0]["predicted_g3"] == preds[1]["predicted_g3"]
    assert preds[0]["anonymized_group_id"] == preds[1]["anonymized_group_id"]


def test_inference_service_risk_tier_and_action_consistency():
    service = get_inference_service()
    # Direct reconciliation check when prob < 0.35 yet predicted_g3 < 10.0
    assert service._risk_tier(0.20, predicted_g3=8.5) == "Moderate Risk"
    action = service._recommended_action(
        0.20, {"failures": 0, "absences": 0, "studytime": 2}, predicted_g3=8.5
    )
    assert "On track" not in action
    assert "below passing threshold" in action

    # End-to-end check on failing vs passing profiles
    base = {
        "school": "GP", "sex": "M", "age": 18, "address": "R", "famsize": "GT3",
        "Pstatus": "T", "Medu": 1, "Fedu": 1, "Mjob": "other", "Fjob": "other",
        "reason": "course", "guardian": "mother", "traveltime": 2, "studytime": 1,
        "failures": 3, "schoolsup": "no", "famsup": "no", "paid": "no",
        "activities": "no", "nursery": "no", "higher": "no", "internet": "no",
        "romantic": "yes", "famrel": 3, "freetime": 4, "goout": 4, "Dalc": 2,
        "Walc": 3, "health": 3, "absences": 20, "subject": "Math",
    }
    preds = service.predict_records(
        [{**base, "G1": 3.0, "G2": 4.0}, {**base, "G1": 17.0, "G2": 18.0, "failures": 0, "absences": 0}],
        mode="trajectory",
    )
    for res in preds:
        if res["at_risk_flag"]:
            assert res["risk_tier"] != "Low Risk"
            assert "On track" not in res["recommended_action"]


def test_inference_service_mixed_batch_contract():
    service = get_inference_service()
    base = {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
        "Pstatus": "T", "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "other",
        "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
        "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
        "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
        "Walc": 1, "health": 4, "absences": 2, "subject": "Math",
    }
    mixed = [{**base, "G1": None, "G2": None}, {**base, "G1": 14.0, "G2": 15.0}]

    with pytest.raises(ValueError, match="Mixed batch"):
        service.predict_records(mixed, mode=None)

    with pytest.raises(ValueError, match="Trajectory mode"):
        service.predict_records(mixed, mode="trajectory")

    early_preds = service.predict_records(mixed, mode="early")
    fair_preds = service.predict_records(mixed, mode="early_fair")
    assert len(early_preds) == 2 and all(p["mode_used"] == "early" for p in early_preds)
    assert len(fair_preds) == 2 and all(p["mode_used"] == "early_fair" for p in fair_preds)


def test_early_ann_layernorm_branch_supports_single_sample_train():
    model = EarlyInterventionANN(
        input_dim=20,
        hidden_dim=32,
        num_blocks=1,
        activation="relu",
        dropout=0.1,
        use_batchnorm=False,
    )
    assert model.config["use_batchnorm"] is False
    assert any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())

    model.train()
    pred_g, logit_r = model(torch.randn(1, 20))
    assert pred_g.shape == (1,)
    assert logit_r.shape == (1,)
    assert torch.isfinite(pred_g).all() and torch.isfinite(logit_r).all()


def test_trajectory_lstm_single_layer_and_invalid_activation():
    model = AcademicTrajectoryLSTM(
        tab_dim=30,
        seq_dim=4,
        lstm_hidden=16,
        lstm_layers=1,
        tab_hidden=32,
        activation="leaky_relu",
        dropout=0.2,
    )
    assert model.lstm.num_layers == 1
    assert model.lstm.dropout == 0.0

    model.eval()
    pred_g, logit_r = model(torch.randn(4, 30), torch.randn(4, 2, 4))
    assert pred_g.shape == (4,)
    assert logit_r.shape == (4,)
    assert torch.isfinite(pred_g).all() and torch.isfinite(logit_r).all()

    with pytest.raises(ValueError, match="Unknown activation"):
        AcademicTrajectoryLSTM(tab_dim=30, activation="invalid_act")


def test_inference_service_empty_and_invalid_mode():
    service = get_inference_service()
    with pytest.raises(ValueError, match="must not be empty"):
        service.predict_records([])

    base = {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
        "Pstatus": "T", "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "other",
        "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
        "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
        "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
        "Walc": 1, "health": 4, "absences": 2, "subject": "Math",
    }
    with pytest.raises(ValueError, match="Unsupported mode"):
        service.predict_records([base], mode="invalid_variant")  # type: ignore[arg-type]

    meta = service.get_metadata()
    assert isinstance(meta, dict)
    assert "models" in meta


def test_inference_boundary_grade_bands_tiers_and_actions():
    assert map_grade_band(0.0) == "V - Fail / At-Risk (<10)"
    assert map_grade_band(9.99) == "V - Fail / At-Risk (<10)"
    assert map_grade_band(10.0) == "IV - Sufficient (10-11.9)"
    assert map_grade_band(11.99) == "IV - Sufficient (10-11.9)"
    assert map_grade_band(12.0) == "III - Satisfactory (12-13.9)"
    assert map_grade_band(13.99) == "III - Satisfactory (12-13.9)"
    assert map_grade_band(14.0) == "II - Good (14-15.9)"
    assert map_grade_band(15.99) == "II - Good (14-15.9)"
    assert map_grade_band(16.0) == "I - Very Good (16-20)"
    assert map_grade_band(20.0) == "I - Very Good (16-20)"

    service = get_inference_service()
    assert service._risk_tier(0.3499, predicted_g3=10.0) == "Low Risk"
    assert service._risk_tier(0.35, predicted_g3=14.0) == "Moderate Risk"
    assert service._risk_tier(0.6499, predicted_g3=14.0) == "Moderate Risk"
    assert service._risk_tier(0.65, predicted_g3=14.0) == "High Risk"
    assert service._risk_tier(0.10, predicted_g3=9.99) == "Moderate Risk"

    action_high = service._recommended_action(
        0.70, {"failures": 1, "absences": 10, "studytime": 1}, predicted_g3=7.0
    )
    assert "immediate 1-on-1 academic advisor" in action_high
    assert "Prior course failures" in action_high
    assert "Elevated absenteeism" in action_high
    assert "Low weekly study time" in action_high
