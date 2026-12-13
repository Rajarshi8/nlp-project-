"""Training and systematic optimization experiments for PyTorch academic prediction models."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, RANDOM_SEED, TABLES_DIR
from src.data_pipeline import (
    build_preprocessor,
    extract_sequence_tensor,
    prepare_and_save_splits,
)
from src.models import AcademicTrajectoryLSTM, EarlyInterventionANN, MultiTaskAcademicLoss


def set_deterministic_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ExperimentConfig:
    trial_id: str
    model_family: str  # "EarlyInterventionANN" or "AcademicTrajectoryLSTM"
    mode: str          # "early" or "trajectory"
    include_sensitive: bool
    activation: str
    optimizer_name: str
    lr: float
    weight_decay: float
    dropout: float
    hidden_dim: int
    depth: int
    batch_size: int = 32
    max_epochs: int = 90
    patience: int = 16
    use_batchnorm: bool = True


def _build_optimizer(
    params, optimizer_name: str, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    name = optimizer_name.lower().strip()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'")


def _compute_metrics_from_outputs(
    y_grade: np.ndarray,
    y_risk: np.ndarray,
    pred_grade: np.ndarray,
    pred_prob: np.ndarray,
) -> Dict[str, float]:
    pred_clipped = np.clip(pred_grade, 0.0, 20.0)
    mae = float(mean_absolute_error(y_grade, pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_grade, pred_clipped)))
    pred_label = (pred_prob >= 0.5).astype(int)
    f1 = float(f1_score(y_risk, pred_label, zero_division=0))
    auc = float(roc_auc_score(y_risk, pred_prob)) if len(np.unique(y_risk)) > 1 else 0.5
    return {"rmse": rmse, "mae": mae, "roc_auc": auc, "f1": f1}


def train_single_experiment(
    cfg: ExperimentConfig,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    """Train one PyTorch configuration on train set and select best epoch on validation set."""
    set_deterministic_seed(seed)

    preprocessor = build_preprocessor(
        mode=cfg.mode, include_sensitive=cfg.include_sensitive
    )
    X_train_tab = preprocessor.fit_transform(df_train).astype(np.float32)
    X_val_tab = preprocessor.transform(df_val).astype(np.float32)

    y_train_grade = df_train["G3"].to_numpy(dtype=np.float32)
    y_train_risk = df_train["at_risk"].to_numpy(dtype=np.float32)
    y_val_grade = df_val["G3"].to_numpy(dtype=np.float32)
    y_val_risk = df_val["at_risk"].to_numpy(dtype=np.float32)

    if cfg.mode == "trajectory":
        X_train_seq = extract_sequence_tensor(df_train)
        X_val_seq = extract_sequence_tensor(df_val)
        train_ds = TensorDataset(
            torch.from_numpy(X_train_tab),
            torch.from_numpy(X_train_seq),
            torch.from_numpy(y_train_grade),
            torch.from_numpy(y_train_risk),
        )
        model: torch.nn.Module = AcademicTrajectoryLSTM(
            tab_dim=X_train_tab.shape[1],
            seq_dim=X_train_seq.shape[2],
            lstm_hidden=cfg.hidden_dim // 2,
            lstm_layers=cfg.depth,
            tab_hidden=cfg.hidden_dim,
            activation=cfg.activation,
            dropout=cfg.dropout,
        )
    else:
        X_val_seq = None
        train_ds = TensorDataset(
            torch.from_numpy(X_train_tab),
            torch.from_numpy(y_train_grade),
            torch.from_numpy(y_train_risk),
        )
        model = EarlyInterventionANN(
            input_dim=X_train_tab.shape[1],
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.depth,
            activation=cfg.activation,
            dropout=cfg.dropout,
            use_batchnorm=cfg.use_batchnorm,
        )

    pos_count = float((y_train_risk == 1).sum())
    neg_count = float((y_train_risk == 0).sum())
    pos_weight = min(3.0, max(1.0, neg_count / max(1.0, pos_count)))

    criterion = MultiTaskAcademicLoss(reg_weight=2.5, cls_weight=1.0, pos_weight=pos_weight)
    optimizer = _build_optimizer(model.parameters(), cfg.optimizer_name, cfg.lr, cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    epochs_without_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_rmse": [],
        "val_roc_auc": [],
    }

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            optimizer.zero_grad()
            if cfg.mode == "trajectory":
                xb_tab, xb_seq, yb_g, yb_r = batch
                pred_g, logit_r = model(xb_tab, xb_seq)
            else:
                xb_tab, yb_g, yb_r = batch
                pred_g, logit_r = model(xb_tab)

            loss, _, _ = criterion(pred_g, logit_r, yb_g, yb_r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * xb_tab.size(0)
            n_samples += xb_tab.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)

        model.eval()
        with torch.no_grad():
            vt_tab = torch.from_numpy(X_val_tab)
            vt_g = torch.from_numpy(y_val_grade)
            vt_r = torch.from_numpy(y_val_risk)
            if cfg.mode == "trajectory":
                vt_seq = torch.from_numpy(X_val_seq)
                v_pred_g, v_logit_r = model(vt_tab, vt_seq)
            else:
                v_pred_g, v_logit_r = model(vt_tab)
            val_loss_t, _, _ = criterion(v_pred_g, v_logit_r, vt_g, vt_r)
            val_loss = float(val_loss_t.item())
            v_prob = torch.sigmoid(v_logit_r).numpy()
            v_metrics = _compute_metrics_from_outputs(
                y_val_grade, y_val_risk, v_pred_g.numpy(), v_prob
            )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(v_metrics["rmse"])
        history["val_roc_auc"].append(v_metrics["roc_auc"])

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val_metrics = v_metrics
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= cfg.patience:
            break

    model.load_state_dict(best_state)
    result = {
        **asdict(cfg),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "val_rmse": round(best_val_metrics["rmse"], 4),
        "val_mae": round(best_val_metrics["mae"], 4),
        "val_roc_auc": round(best_val_metrics["roc_auc"], 4),
        "val_f1": round(best_val_metrics["f1"], 4),
        "history": history,
    }
    return model, preprocessor, result


def get_optimization_grid() -> List[ExperimentConfig]:
    """Define systematic optimization experiments across activations, optimizers, and regularization."""
    return [
        # --- Early-Intervention ANN Optimization Grid ---
        ExperimentConfig("early_relu_adam_noreg", "EarlyInterventionANN", "early", True, "relu", "adam", 1e-3, 0.0, 0.0, 128, 2),
        ExperimentConfig("early_relu_adamw_reg", "EarlyInterventionANN", "early", True, "relu", "adamw", 1e-3, 1e-3, 0.25, 128, 2),
        ExperimentConfig("early_gelu_adamw_reg", "EarlyInterventionANN", "early", True, "gelu", "adamw", 1e-3, 1e-3, 0.25, 128, 2),
        ExperimentConfig("early_silu_adamw_reg", "EarlyInterventionANN", "early", True, "silu", "adamw", 1e-3, 1e-3, 0.25, 128, 2),
        ExperimentConfig("early_leaky_adamw_reg", "EarlyInterventionANN", "early", True, "leaky_relu", "adamw", 1e-3, 1e-3, 0.25, 128, 2),
        ExperimentConfig("early_gelu_sgd_reg", "EarlyInterventionANN", "early", True, "gelu", "sgd", 5e-3, 1e-3, 0.25, 128, 2),
        ExperimentConfig("early_gelu_adamw_wide_hi_drop", "EarlyInterventionANN", "early", True, "gelu", "adamw", 8e-4, 2e-3, 0.35, 192, 3),
        ExperimentConfig("early_gelu_adamw_compact", "EarlyInterventionANN", "early", True, "gelu", "adamw", 1.5e-3, 5e-4, 0.20, 64, 2),
        # --- Trajectory Hybrid LSTM Optimization Grid ---
        ExperimentConfig("traj_relu_adam_noreg", "AcademicTrajectoryLSTM", "trajectory", True, "relu", "adam", 2e-3, 0.0, 0.0, 96, 2),
        ExperimentConfig("traj_gelu_adamw_reg", "AcademicTrajectoryLSTM", "trajectory", True, "gelu", "adamw", 2e-3, 1e-3, 0.20, 96, 2),
        ExperimentConfig("traj_silu_adamw_reg", "AcademicTrajectoryLSTM", "trajectory", True, "silu", "adamw", 2e-3, 1e-3, 0.20, 96, 2),
        ExperimentConfig("traj_silu_sgd_reg", "AcademicTrajectoryLSTM", "trajectory", True, "silu", "sgd", 1e-2, 1e-3, 0.20, 96, 2),
        ExperimentConfig("traj_silu_adamw_deep", "AcademicTrajectoryLSTM", "trajectory", True, "silu", "adamw", 1.5e-3, 2e-3, 0.25, 128, 2),
    ]


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    preprocessor: Any,
    prep_path: Path,
    result_summary: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.config,
            "val_metrics": {
                k: v for k, v in result_summary.items() if k != "history"
            },
            "history": result_summary["history"],
        },
        path,
    )
    joblib.dump(preprocessor, prep_path)


def run_all_training_and_optimization(
    force_resplit: bool = True,
) -> Dict[str, Any]:
    """Run data preparation, optimization grid, and train fairness-ablated model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if force_resplit or not (DATA_PROCESSED_DIR / "train.csv").exists():
        splits = prepare_and_save_splits()
        df_train, df_val = splits["train"], splits["val"]
    else:
        df_train = pd.read_csv(DATA_PROCESSED_DIR / "train.csv")
        df_val = pd.read_csv(DATA_PROCESSED_DIR / "val.csv")

    grid = get_optimization_grid()
    trial_records: List[Dict[str, Any]] = []

    best_early = {"score": float("inf"), "model": None, "prep": None, "res": None}
    best_traj = {"score": float("inf"), "model": None, "prep": None, "res": None}

    for cfg in grid:
        model, prep, res = train_single_experiment(cfg, df_train, df_val, seed=RANDOM_SEED)
        summary_row = {k: v for k, v in res.items() if k != "history"}
        trial_records.append(summary_row)

        if cfg.mode == "early" and res["best_val_loss"] < best_early["score"]:
            best_early = {"score": res["best_val_loss"], "model": model, "prep": prep, "res": res}
        elif cfg.mode == "trajectory" and res["best_val_loss"] < best_traj["score"]:
            best_traj = {"score": res["best_val_loss"], "model": model, "prep": prep, "res": res}

        print(
            f"[{cfg.trial_id}] val_loss={res['best_val_loss']:.4f} | "
            f"val_RMSE={res['val_rmse']:.3f} | val_AUC={res['val_roc_auc']:.3f} | "
            f"best_ep={res['best_epoch']}"
        )

    # Save best early and trajectory models
    _save_checkpoint(
        MODELS_DIR / "early_ann.pt",
        best_early["model"],
        best_early["prep"],
        MODELS_DIR / "preprocessor_early.joblib",
        best_early["res"],
    )
    _save_checkpoint(
        MODELS_DIR / "trajectory_lstm.pt",
        best_traj["model"],
        best_traj["prep"],
        MODELS_DIR / "preprocessor_trajectory.joblib",
        best_traj["res"],
    )

    # Train fairness-ablated EarlyInterventionANN (same winning hyperparameters, without sensitive features)
    win_early = best_early["res"]
    fair_cfg = ExperimentConfig(
        trial_id="early_fair_no_sensitive",
        model_family="EarlyInterventionANN",
        mode="early",
        include_sensitive=False,
        activation=win_early["activation"],
        optimizer_name=win_early["optimizer_name"],
        lr=win_early["lr"],
        weight_decay=win_early["weight_decay"],
        dropout=win_early["dropout"],
        hidden_dim=win_early["hidden_dim"],
        depth=win_early["depth"],
    )
    fair_model, fair_prep, fair_res = train_single_experiment(
        fair_cfg, df_train, df_val, seed=RANDOM_SEED
    )
    _save_checkpoint(
        MODELS_DIR / "early_ann_fair.pt",
        fair_model,
        fair_prep,
        MODELS_DIR / "preprocessor_early_fair.joblib",
        fair_res,
    )
    trial_records.append({k: v for k, v in fair_res.items() if k != "history"})

    trials_df = pd.DataFrame(trial_records)
    trials_df.to_csv(TABLES_DIR / "optimization_experiments.csv", index=False)

    selection_summary = {
        "best_early_trial": {k: v for k, v in best_early["res"].items() if k != "history"},
        "best_trajectory_trial": {k: v for k, v in best_traj["res"].items() if k != "history"},
        "early_fair_trial": {k: v for k, v in fair_res.items() if k != "history"},
    }
    with open(MODELS_DIR / "selection_summary.json", "w", encoding="utf-8") as fh:
        json.dump(selection_summary, fh, indent=2)

    return selection_summary


if __name__ == "__main__":
    summary = run_all_training_and_optimization()
    print("\nSelected Best Models:")
    print(json.dumps(summary, indent=2))
