"""Unified PyTorch inference service used by the FastAPI backend and Streamlit app."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import MODELS_DIR, PASS_THRESHOLD, map_grade_band
from src.data_pipeline import clean_and_validate, engineer_features, extract_sequence_tensor
from src.models import AcademicTrajectoryLSTM, EarlyInterventionANN

ModelVariant = Literal["early", "early_fair", "trajectory"]


class AcademicInferenceService:
    """Thread-safe inference wrapper for trained PyTorch academic prediction models."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._loaded: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    def _load_variant(self, key: str, ckpt_name: str, prep_name: str) -> None:
        ckpt_path = self.models_dir / ckpt_name
        prep_path = self.models_dir / prep_name
        if not ckpt_path.exists() or not prep_path.exists():
            raise FileNotFoundError(
                f"Missing model artifacts ({ckpt_path}, {prep_path}). Run training first."
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["model_config"]
        if cfg["arch"] == "EarlyInterventionANN":
            model: torch.nn.Module = EarlyInterventionANN(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_blocks=cfg["num_blocks"],
                activation=cfg["activation"],
                dropout=cfg["dropout"],
                use_batchnorm=cfg.get("use_batchnorm", True),
            )
        else:
            model = AcademicTrajectoryLSTM(
                tab_dim=cfg["tab_dim"],
                seq_dim=cfg["seq_dim"],
                lstm_hidden=cfg["lstm_hidden"],
                lstm_layers=cfg["lstm_layers"],
                tab_hidden=cfg["tab_hidden"],
                activation=cfg["activation"],
                dropout=cfg["dropout"],
            )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        prep = joblib.load(prep_path)
        self._loaded[key] = {
            "model": model,
            "preprocessor": prep,
            "config": cfg,
            "val_metrics": ckpt.get("val_metrics", {}),
        }

    def _load_all(self) -> None:
        self._load_variant("early", "early_ann.pt", "preprocessor_early.joblib")
        self._load_variant("early_fair", "early_ann_fair.pt", "preprocessor_early_fair.joblib")
        self._load_variant("trajectory", "trajectory_lstm.pt", "preprocessor_trajectory.joblib")

    def get_metadata(self) -> Dict[str, Any]:
        meta_path = self.models_dir / "artifacts_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {"models": {k: v["config"] for k, v in self._loaded.items()}}

    @staticmethod
    def _risk_tier(prob: float, predicted_g3: float = PASS_THRESHOLD) -> str:
        if prob >= 0.65:
            return "High Risk"
        if prob >= 0.35 or predicted_g3 < PASS_THRESHOLD:
            return "Moderate Risk"
        return "Low Risk"

    @staticmethod
    def _recommended_action(
        prob: float,
        record: Dict[str, Any],
        predicted_g3: float = PASS_THRESHOLD,
    ) -> str:
        actions: List[str] = []
        if prob >= 0.65:
            actions.append("Schedule immediate 1-on-1 academic advisor intervention.")
        elif prob >= 0.35:
            actions.append("Monitor bi-weekly and offer targeted peer tutoring.")
        elif predicted_g3 < PASS_THRESHOLD:
            actions.append(
                "Predicted grade below passing threshold (<10.0): schedule proactive academic advising and targeted tutoring."
            )
        else:
            actions.append("On track; maintain current study cadence.")

        if int(record.get("failures", 0)) >= 1:
            actions.append("Prior course failures detected: review prerequisite fundamentals.")
        if int(record.get("absences", 0)) >= 10:
            actions.append("Elevated absenteeism: initiate attendance outreach.")
        if int(record.get("studytime", 2)) == 1:
            actions.append("Low weekly study time (<2h): build structured study schedule.")
        return " ".join(actions)

    def predict_records(
        self,
        records: List[Dict[str, Any]],
        mode: Optional[ModelVariant] = None,
    ) -> List[Dict[str, Any]]:
        """Validate, preprocess, and run neural inference for one or more student records."""
        if not records:
            raise ValueError("Input records list must not be empty.")

        start_t = time.perf_counter()
        raw_df = pd.DataFrame(records)
        cleaned_df = clean_and_validate(raw_df, require_targets=False, deduplicate=False)
        has_grade_cols = "G1" in cleaned_df.columns and "G2" in cleaned_df.columns
        if has_grade_cols:
            g1_notna = cleaned_df["G1"].notna()
            g2_notna = cleaned_df["G2"].notna()
            all_have_grades = bool(g1_notna.all() and g2_notna.all())
            any_have_grades = bool(g1_notna.any() or g2_notna.any())
            is_mixed_grades = any_have_grades and not all_have_grades
        else:
            all_have_grades = False
            is_mixed_grades = False

        selected_mode: ModelVariant
        if mode is None:
            if is_mixed_grades:
                raise ValueError(
                    "Mixed batch contains both graded (G1/G2) and ungraded records under Auto mode. "
                    "Specify mode='early' or mode='early_fair' explicitly, or submit homogeneous batches."
                )
            selected_mode = "trajectory" if all_have_grades else "early"
        else:
            selected_mode = mode

        if selected_mode not in self._loaded:
            raise ValueError(f"Unsupported mode '{selected_mode}'.")

        if selected_mode == "trajectory" and not all_have_grades:
            raise ValueError(
                "Trajectory mode requires non-null G1 and G2 period grades on all records."
            )

        feat_df = engineer_features(cleaned_df, include_trajectory=(selected_mode == "trajectory"))
        bundle = self._loaded[selected_mode]
        model: torch.nn.Module = bundle["model"]
        prep = bundle["preprocessor"]

        X_tab = prep.transform(feat_df).astype(np.float32)
        with torch.no_grad():
            t_tab = torch.from_numpy(X_tab)
            if selected_mode == "trajectory":
                t_seq = torch.from_numpy(extract_sequence_tensor(feat_df))
                pred_g, logit_r = model(t_tab, t_seq)
            else:
                pred_g, logit_r = model(t_tab)
            grades = np.clip(pred_g.numpy(), 0.0, 20.0)
            probs = torch.sigmoid(logit_r).numpy()

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        per_item_ms = round(elapsed_ms / len(records), 3)

        outputs: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            g = round(float(grades[idx]), 2)
            p = round(float(probs[idx]), 4)
            at_risk_flag = bool(p >= 0.5 or g < PASS_THRESHOLD)
            outputs.append(
                {
                    "predicted_g3": g,
                    "predicted_grade_band": map_grade_band(g),
                    "at_risk_probability": p,
                    "at_risk_flag": at_risk_flag,
                    "risk_tier": self._risk_tier(p, predicted_g3=g),
                    "model_used": bundle["config"]["arch"],
                    "mode_used": selected_mode,
                    "anonymized_group_id": str(cleaned_df.loc[idx, "student_group_id"]),
                    "recommended_action": self._recommended_action(p, rec, predicted_g3=g),
                    "inference_latency_ms": per_item_ms,
                }
            )
        return outputs


@lru_cache(maxsize=1)
def get_inference_service() -> AcademicInferenceService:
    """Singleton cached inference service instance."""
    return AcademicInferenceService()
