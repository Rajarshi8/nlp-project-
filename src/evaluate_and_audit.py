"""Held-out test evaluation, classical ML baselines, fairness auditing, and 300 DPI plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PASS_THRESHOLD,
    RANDOM_SEED,
    TABLES_DIR,
)
from src.data_pipeline import build_preprocessor, extract_sequence_tensor
from src.models import AcademicTrajectoryLSTM, EarlyInterventionANN

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["savefig.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["grid.color"] = "#D9D9D9"
plt.rcParams["text.color"] = "#000000"
plt.rcParams["axes.labelcolor"] = "#000000"
plt.rcParams["xtick.color"] = "#000000"
plt.rcParams["ytick.color"] = "#000000"
plt.rcParams["legend.facecolor"] = "#FFFFFF"
plt.rcParams["legend.edgecolor"] = "#737373"
plt.rcParams["hatch.color"] = "#000000"
plt.rcParams["hatch.linewidth"] = 0.8


def _load_pytorch_checkpoint(ckpt_path: Path, prep_path: Path) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    arch = cfg["arch"]
    if arch == "EarlyInterventionANN":
        model: torch.nn.Module = EarlyInterventionANN(
            input_dim=cfg["input_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_blocks=cfg["num_blocks"],
            activation=cfg["activation"],
            dropout=cfg["dropout"],
            use_batchnorm=cfg.get("use_batchnorm", True),
        )
    elif arch == "AcademicTrajectoryLSTM":
        model = AcademicTrajectoryLSTM(
            tab_dim=cfg["tab_dim"],
            seq_dim=cfg["seq_dim"],
            lstm_hidden=cfg["lstm_hidden"],
            lstm_layers=cfg["lstm_layers"],
            tab_hidden=cfg["tab_hidden"],
            activation=cfg["activation"],
            dropout=cfg["dropout"],
        )
    else:
        raise ValueError(f"Unknown model arch: {arch}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    prep = joblib.load(prep_path)
    return model, prep, ckpt


def _predict_pytorch(
    model: torch.nn.Module, prep: Any, df: pd.DataFrame, mode: str
) -> Tuple[np.ndarray, np.ndarray]:
    X_tab = prep.transform(df).astype(np.float32)
    with torch.no_grad():
        t_tab = torch.from_numpy(X_tab)
        if mode == "trajectory":
            t_seq = torch.from_numpy(extract_sequence_tensor(df))
            pred_g, logit_r = model(t_tab, t_seq)
        else:
            pred_g, logit_r = model(t_tab)
        pred_grade = np.clip(pred_g.numpy(), 0.0, 20.0)
        pred_prob = torch.sigmoid(logit_r).numpy()
    return pred_grade, pred_prob


def compute_full_metrics(
    model_name: str,
    mode: str,
    y_grade: np.ndarray,
    y_risk: np.ndarray,
    pred_grade: np.ndarray,
    pred_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute regression and binary classification metrics on held-out predictions."""
    pred_grade_clipped = np.clip(pred_grade, 0.0, 20.0)
    pred_label = (pred_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_risk, pred_label, labels=[0, 1]).ravel()
    return {
        "model_name": model_name,
        "mode": mode,
        "mae": round(float(mean_absolute_error(y_grade, pred_grade_clipped)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_grade, pred_grade_clipped))), 4),
        "r2": round(float(r2_score(y_grade, pred_grade_clipped)), 4),
        "accuracy": round(float(accuracy_score(y_risk, pred_label)), 4),
        "precision": round(float(precision_score(y_risk, pred_label, zero_division=0)), 4),
        "recall": round(float(recall_score(y_risk, pred_label, zero_division=0)), 4),
        "f1": round(float(f1_score(y_risk, pred_label, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_risk, pred_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_risk, pred_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_risk, pred_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _train_and_eval_baselines(
    df_train: pd.DataFrame, df_test: pd.DataFrame
) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
    """Train classical ML baselines (Linear/Logistic & RandomForest) on train.csv and predict test.csv."""
    results: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
    y_tr_g = df_train["G3"].to_numpy()
    y_tr_r = df_train["at_risk"].to_numpy()

    for mode in ["early", "trajectory"]:
        prep = build_preprocessor(mode=mode, include_sensitive=True)
        X_tr = prep.fit_transform(df_train)
        X_te = prep.transform(df_test)

        # Linear / Logistic baseline
        ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        ridge.fit(X_tr, y_tr_g)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)
        lr.fit(X_tr, y_tr_r)
        results.append(
            (
                f"Baseline Linear/Logistic ({mode})",
                mode,
                np.clip(ridge.predict(X_te), 0.0, 20.0),
                lr.predict_proba(X_te)[:, 1],
            )
        )

        # Random Forest baseline
        rf_reg = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_SEED)
        rf_reg.fit(X_tr, y_tr_g)
        rf_cls = RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=RANDOM_SEED
        )
        rf_cls.fit(X_tr, y_tr_r)
        results.append(
            (
                f"Baseline RandomForest ({mode})",
                mode,
                np.clip(rf_reg.predict(X_te), 0.0, 20.0),
                rf_cls.predict_proba(X_te)[:, 1],
            )
        )

    return results


def compute_fairness_audit(
    df_test: pd.DataFrame,
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute subgroup performance and fairness parity gaps across sensitive attributes."""
    audit_attributes = ["sex", "address", "parent_edu_tier", "subject"]
    subgroup_rows: List[Dict[str, Any]] = []
    disparity_rows: List[Dict[str, Any]] = []

    y_true_g = df_test["G3"].to_numpy()
    y_true_r = df_test["at_risk"].to_numpy()

    for model_label, (pred_g, pred_prob) in predictions.items():
        pred_lbl = (pred_prob >= 0.5).astype(int)
        for attr in audit_attributes:
            group_metrics: List[Dict[str, Any]] = []
            for group_val in sorted(df_test[attr].unique()):
                mask = (df_test[attr] == group_val).to_numpy()
                yg = y_true_g[mask]
                yr = y_true_r[mask]
                pg = np.clip(pred_g[mask], 0.0, 20.0)
                pl = pred_lbl[mask]

                positives = int((yr == 1).sum())
                negatives = int((yr == 0).sum())
                tp = int(((yr == 1) & (pl == 1)).sum())
                fp = int(((yr == 0) & (pl == 1)).sum())
                tpr = tp / positives if positives > 0 else np.nan
                fpr = fp / negatives if negatives > 0 else np.nan

                row = {
                    "model": model_label,
                    "attribute": attr,
                    "subgroup": str(group_val),
                    "n": int(mask.sum()),
                    "actual_at_risk_rate": round(float(yr.mean()), 4),
                    "predicted_at_risk_rate": round(float(pl.mean()), 4),
                    "mae": round(float(mean_absolute_error(yg, pg)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(yg, pg))), 4),
                    "tpr_recall": round(float(tpr), 4) if not np.isnan(tpr) else None,
                    "fpr": round(float(fpr), 4) if not np.isnan(fpr) else None,
                    "f1": round(float(f1_score(yr, pl, zero_division=0)), 4),
                }
                subgroup_rows.append(row)
                group_metrics.append(row)

            pred_rates = [r["predicted_at_risk_rate"] for r in group_metrics]
            tprs = [r["tpr_recall"] for r in group_metrics if r["tpr_recall"] is not None]
            fprs = [r["fpr"] for r in group_metrics if r["fpr"] is not None]
            maes = [r["mae"] for r in group_metrics]
            disparity_rows.append(
                {
                    "model": model_label,
                    "attribute": attr,
                    "demographic_parity_diff": round(max(pred_rates) - min(pred_rates), 4),
                    "equal_opportunity_diff": round(max(tprs) - min(tprs), 4) if len(tprs) >= 2 else 0.0,
                    "fpr_gap": round(max(fprs) - min(fprs), 4) if len(fprs) >= 2 else 0.0,
                    "mae_gap": round(max(maes) - min(maes), 4),
                }
            )

    return pd.DataFrame(subgroup_rows), pd.DataFrame(disparity_rows)


def _generate_figures(
    df_full: pd.DataFrame,
    df_test: pd.DataFrame,
    opt_df: pd.DataFrame,
    histories: Dict[str, Dict[str, List[float]]],
    nn_preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fairness_sub_df: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: EDA Grade Distributions & Pass/Fail by Subject (300 DPI Monochrome)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sub_pt = df_full[df_full["subject"] == "Portuguese"]
    sub_ma = df_full[df_full["subject"] == "Math"]
    n_pt, _, _ = axes[0].hist(
        sub_pt["G3"],
        bins=21,
        range=(0, 20),
        facecolor="#D9D9D9",
        edgecolor="#000000",
        linewidth=0.8,
        alpha=0.85,
        label=f"Portuguese (n={len(sub_pt)})",
    )
    n_ma, _, _ = axes[0].hist(
        sub_ma["G3"],
        bins=21,
        range=(0, 20),
        facecolor="#404040",
        edgecolor="#000000",
        linewidth=0.9,
        alpha=0.55,
        hatch="///",
        label=f"Math (n={len(sub_ma)})",
    )
    axes[0].axvline(
        PASS_THRESHOLD,
        color="#000000",
        linestyle="--",
        linewidth=1.6,
        label="Pass Threshold (G3 = 10)",
    )
    max_hist = float(max(n_pt.max(), n_ma.max()))
    axes[0].set_ylim(0, max_hist * 1.30)
    axes[0].set_title("Final Grade (G3) Distribution by Subject")
    axes[0].set_xlabel("Final Grade G3 (0-20 scale)")
    axes[0].set_ylabel("Student Enrollments")
    axes[0].legend(fontsize=8, loc="upper left", frameon=True)

    band_counts = df_full.groupby(["subject", "at_risk"]).size().unstack(fill_value=0)
    band_pct = band_counts.div(band_counts.sum(axis=1), axis=0) * 100
    pass_vals = band_pct[0].to_numpy()
    risk_vals = band_pct[1].to_numpy()
    x_pos = np.arange(len(band_pct))
    axes[1].bar(
        x_pos,
        pass_vals,
        width=0.5,
        color="#333333",
        edgecolor="#000000",
        linewidth=0.9,
        label="Pass (G3 >= 10)",
    )
    axes[1].bar(
        x_pos,
        risk_vals,
        width=0.5,
        bottom=pass_vals,
        color="#D9D9D9",
        edgecolor="#000000",
        linewidth=0.9,
        hatch="///",
        label="At-Risk (G3 < 10)",
    )
    for idx, (pv, rv) in enumerate(zip(pass_vals, risk_vals)):
        axes[1].text(
            idx,
            pv / 2.0,
            f"{pv:.1f}%",
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[1].text(
            idx,
            pv + rv / 2.0,
            f"{rv:.1f}%",
            ha="center",
            va="center",
            color="#000000",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
    axes[1].set_ylim(0, 118)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(band_pct.index.tolist())
    axes[1].set_title("Academic Risk Prevalence by Subject")
    axes[1].set_ylabel("Share of Enrollments (%)")
    axes[1].legend(fontsize=8, loc="upper center", ncol=2, frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_eda_grade_distribution.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 2: Feature Correlations with G3 and At-Risk (Magnitude Greys + Signed Text)
    corr_cols = [
        "G1", "G2", "G3", "at_risk", "failures", "studytime",
        "absences", "absence_log", "parent_edu_avg", "alc_weighted_index",
        "academic_engagement_score", "goout",
    ]
    corr_mat = df_full[corr_cols].corr()
    corr_abs = corr_mat.abs()
    fig, ax = plt.subplots(figsize=(9.8, 7.8))
    sns.heatmap(
        corr_abs,
        annot=False,
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        linecolor="#B0B0B0",
        cbar_kws={"label": "Correlation Magnitude |r|"},
        ax=ax,
    )
    for row_i in range(corr_mat.shape[0]):
        for col_j in range(corr_mat.shape[1]):
            val = float(corr_mat.iloc[row_i, col_j])
            txt_color = "#FFFFFF" if abs(val) >= 0.48 else "#000000"
            ax.text(
                col_j + 0.5,
                row_i + 0.5,
                f"{val:+.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.5,
                fontweight="normal",
            )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.5)
    ax.set_title("Feature Correlation Matrix (Academic Indicators & Engineered Features)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_feature_correlations.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 3: Optimization Experiments Comparison (Selected vs Candidate Trials)
    selected_trials = {"early_silu_adamw_reg", "early_fair_no_sensitive", "traj_silu_adamw_deep"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    early_opt = opt_df[opt_df["mode"] == "early"].sort_values("val_rmse")
    traj_opt = opt_df[opt_df["mode"] == "trajectory"].sort_values("val_rmse")

    for ax, sub_df, title in [
        (axes[0], early_opt, "Early-Intervention ANN Optimization (Val RMSE)"),
        (axes[1], traj_opt, "Trajectory LSTM Optimization (Val RMSE)"),
    ]:
        y_idx = np.arange(len(sub_df))
        vals = sub_df["val_rmse"].to_numpy()
        tids = sub_df["trial_id"].tolist()
        bar_colors = ["#262626" if tid in selected_trials else "#BDBDBD" for tid in tids]
        bars = ax.barh(y_idx, vals, color=bar_colors, edgecolor="#000000", linewidth=0.8, height=0.62)
        for bar, tid, val in zip(bars, tids, vals):
            tag = f"{val:.4f} [Selected]" if tid in selected_trials else f"{val:.4f}"
            weight = "bold" if tid in selected_trials else "normal"
            ax.text(
                val + float(vals.max()) * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                tag,
                va="center",
                ha="left",
                fontsize=8,
                fontweight=weight,
                color="#000000",
            )
        ax.set_yticks(y_idx)
        ax.set_yticklabels(tids, fontsize=8.5)
        ax.set_xlim(0, float(vals.max()) * 1.38)
        ax.set_title(title)
        ax.set_xlabel("Validation RMSE (Lower is Better)")
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_optimization_comparison.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 4: Training & Validation Loss Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for idx, (label, hist) in enumerate(histories.items()):
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        best_ep = int(np.argmin(hist["val_loss"])) + 1
        axes[idx].plot(
            epochs,
            hist["train_loss"],
            label="Train Loss",
            color="#000000",
            linestyle="-",
            linewidth=1.8,
            marker="o",
            markersize=4.5,
            markevery=2,
        )
        axes[idx].plot(
            epochs,
            hist["val_loss"],
            label="Validation Loss",
            color="#525252",
            linestyle="--",
            linewidth=1.8,
            marker="s",
            markerfacecolor="#FFFFFF",
            markeredgecolor="#525252",
            markersize=4.5,
            markevery=2,
        )
        axes[idx].axvline(
            best_ep,
            color="#000000",
            linestyle=":",
            linewidth=1.5,
            label=f"Best Epoch (ep={best_ep})",
        )
        all_vals = hist["train_loss"] + hist["val_loss"]
        y_min = min(all_vals)
        y_max = max(all_vals)
        span = y_max - y_min
        axes[idx].set_ylim(max(0.0, y_min - 0.08 * span), y_max + 0.24 * span)
        axes[idx].set_title(f"{label} Convergence Curve")
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("Multi-Task Loss")
        axes[idx].legend(fontsize=8, loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_training_curves.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 5: Held-Out Test ROC, PR, and Predicted vs Actual G3
    y_test_g = df_test["G3"].to_numpy()
    y_test_r = df_test["at_risk"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    curve_styles = {
        "AcademicTrajectoryLSTM": {"color": "#000000", "linestyle": "-", "linewidth": 2.0},
        "EarlyInterventionANN": {"color": "#333333", "linestyle": "--", "linewidth": 1.6},
        "EarlyInterventionANN (Fair)": {"color": "#666666", "linestyle": "-.", "linewidth": 1.6},
    }
    for name, (pg, pp) in nn_preds.items():
        st = curve_styles.get(name, {"color": "#404040", "linestyle": "-", "linewidth": 1.5})
        fpr, tpr, _ = roc_curve(y_test_r, pp)
        auc_val = roc_auc_score(y_test_r, pp)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", **st)

        prec, rec, _ = precision_recall_curve(y_test_r, pp)
        ap_val = average_precision_score(y_test_r, pp)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})", **st)

    axes[0].plot([0, 1], [0, 1], color="#737373", linestyle=":", linewidth=1.2, label="Random Baseline")
    axes[0].set_title("Held-Out Test ROC Curves (At-Risk)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.2, loc="lower right", frameon=True)

    axes[1].set_title("Held-Out Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.2, loc="lower left", frameon=True)

    traj_pg, _ = nn_preds["AcademicTrajectoryLSTM"]
    early_pg, _ = nn_preds["EarlyInterventionANN"]
    axes[2].scatter(
        y_test_g,
        traj_pg,
        alpha=0.82,
        facecolor="#1A1A1A",
        edgecolor="#000000",
        linewidth=0.4,
        label="Trajectory LSTM",
        s=26,
        marker="o",
        zorder=3,
    )
    axes[2].scatter(
        y_test_g,
        early_pg,
        alpha=0.75,
        facecolor="#D9D9D9",
        edgecolor="#000000",
        linewidth=0.7,
        label="Early ANN",
        s=28,
        marker="^",
        zorder=2,
    )
    axes[2].plot([0, 20], [0, 20], color="#000000", linestyle="--", linewidth=1.3, label="Ideal y = x", zorder=4)
    axes[2].set_xlim(-0.5, 20.5)
    axes[2].set_ylim(-0.5, 20.5)
    axes[2].set_title("Held-Out Actual vs Predicted G3")
    axes[2].set_xlabel("Actual G3")
    axes[2].set_ylabel("Predicted G3")
    axes[2].legend(fontsize=7.5, loc="upper left", frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_test_evaluation.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 6: Fairness Audit Across Subgroups (Grayscale + Hatch Patterns)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    sub_sex_addr = fairness_sub_df[fairness_sub_df["attribute"].isin(["sex", "address"])].copy()
    sub_sex_addr["group_label"] = sub_sex_addr["attribute"] + "=" + sub_sex_addr["subgroup"]
    group_order = ["sex=F", "sex=M", "address=R", "address=U"]
    model_styles = [
        ("EarlyInterventionANN", "#262626", ""),
        ("EarlyInterventionANN (Fair)", "#8C8C8C", "///"),
        ("AcademicTrajectoryLSTM", "#E0E0E0", "..."),
    ]
    x_base = np.arange(len(group_order))
    bar_w = 0.25

    for ax, metric_col, title, ylabel, y_pad in [
        (axes[0], "mae", "Subgroup Grade Error (MAE) Across Sex & Address", "Test MAE (Lower is Better)", 1.32),
        (axes[1], "predicted_at_risk_rate", "Predicted At-Risk Flag Rate Across Subgroups", "Predicted At-Risk Rate", 1.36),
    ]:
        max_y = 0.0
        for m_idx, (m_name, m_color, m_hatch) in enumerate(model_styles):
            m_df = sub_sex_addr[sub_sex_addr["model"] == m_name].set_index("group_label")
            vals = [float(m_df.loc[g, metric_col]) for g in group_order]
            max_y = max(max_y, max(vals))
            offset = (m_idx - 1) * bar_w
            ax.bar(
                x_base + offset,
                vals,
                width=bar_w,
                color=m_color,
                edgecolor="#000000",
                linewidth=0.85,
                hatch=m_hatch,
                label=m_name,
            )
        ax.set_xticks(x_base)
        ax.set_xticklabels(group_order, fontsize=9)
        ax.set_ylim(0, max_y * y_pad)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_fairness_audit.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def run_evaluation_and_audit() -> Dict[str, Any]:
    """Run held-out test evaluation, baseline benchmarks, fairness audit, and plots."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_full = pd.read_csv(DATA_PROCESSED_DIR / "student_performance_cleaned.csv")
    df_train = pd.read_csv(DATA_PROCESSED_DIR / "train.csv")
    df_val = pd.read_csv(DATA_PROCESSED_DIR / "val.csv")
    df_test = pd.read_csv(DATA_PROCESSED_DIR / "test.csv")
    opt_df = pd.read_csv(TABLES_DIR / "optimization_experiments.csv")

    early_model, early_prep, early_ckpt = _load_pytorch_checkpoint(
        MODELS_DIR / "early_ann.pt", MODELS_DIR / "preprocessor_early.joblib"
    )
    fair_model, fair_prep, fair_ckpt = _load_pytorch_checkpoint(
        MODELS_DIR / "early_ann_fair.pt", MODELS_DIR / "preprocessor_early_fair.joblib"
    )
    traj_model, traj_prep, traj_ckpt = _load_pytorch_checkpoint(
        MODELS_DIR / "trajectory_lstm.pt", MODELS_DIR / "preprocessor_trajectory.joblib"
    )

    y_test_g = df_test["G3"].to_numpy()
    y_test_r = df_test["at_risk"].to_numpy()

    early_pg, early_pp = _predict_pytorch(early_model, early_prep, df_test, "early")
    fair_pg, fair_pp = _predict_pytorch(fair_model, fair_prep, df_test, "early")
    traj_pg, traj_pp = _predict_pytorch(traj_model, traj_prep, df_test, "trajectory")

    nn_preds = {
        "EarlyInterventionANN": (early_pg, early_pp),
        "EarlyInterventionANN (Fair)": (fair_pg, fair_pp),
        "AcademicTrajectoryLSTM": (traj_pg, traj_pp),
    }

    eval_rows: List[Dict[str, Any]] = [
        compute_full_metrics("EarlyInterventionANN (PyTorch)", "early", y_test_g, y_test_r, early_pg, early_pp),
        compute_full_metrics("EarlyInterventionANN-Fair (PyTorch)", "early_fair", y_test_g, y_test_r, fair_pg, fair_pp),
        compute_full_metrics("AcademicTrajectoryLSTM (PyTorch)", "trajectory", y_test_g, y_test_r, traj_pg, traj_pp),
    ]

    for b_name, b_mode, b_pg, b_pp in _train_and_eval_baselines(df_train, df_test):
        eval_rows.append(compute_full_metrics(b_name, b_mode, y_test_g, y_test_r, b_pg, b_pp))

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(TABLES_DIR / "test_evaluation_metrics.csv", index=False)

    fairness_sub_df, fairness_disp_df = compute_fairness_audit(df_test, nn_preds)
    fairness_sub_df.to_csv(TABLES_DIR / "fairness_audit_subgroups.csv", index=False)
    fairness_disp_df.to_csv(TABLES_DIR / "fairness_disparity_summary.csv", index=False)

    histories = {
        "EarlyInterventionANN": early_ckpt["history"],
        "AcademicTrajectoryLSTM": traj_ckpt["history"],
    }
    _generate_figures(df_full, df_test, opt_df, histories, nn_preds, fairness_sub_df)

    metadata = {
        "dataset": {
            "source": "UCI Machine Learning Repository (ID 320) - Student Performance (Cortez & Silva, 2008)",
            "license": "CC BY 4.0",
            "total_records": int(len(df_full)),
            "unique_anonymized_students": int(df_full["student_group_id"].nunique()),
            "train_rows": int(len(df_train)),
            "val_rows": int(len(df_val)),
            "test_rows": int(len(df_test)),
            "test_at_risk_rate": round(float(y_test_r.mean()), 4),
        },
        "models": {
            "early_ann": early_ckpt["model_config"],
            "early_ann_fair": fair_ckpt["model_config"],
            "trajectory_lstm": traj_ckpt["model_config"],
        },
        "test_metrics": eval_rows,
        "fairness_disparities": fairness_disp_df.to_dict(orient="records"),
    }
    with open(MODELS_DIR / "artifacts_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    meta = run_evaluation_and_audit()
    print("Held-out Test Metrics:")
    print(pd.DataFrame(meta["test_metrics"]).to_string(index=False))
    print("\nFairness Disparity Summary:")
    print(pd.DataFrame(meta["fairness_disparities"]).to_string(index=False))
