"""Clean monochrome DOCX and PDF Capstone Submission Report generator."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR

BLACK = RGBColor(0x00, 0x00, 0x00)
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)

FONT_SERIF = "Times New Roman"
HAIRLINE_HEX = "D9D9D9"


@dataclass(frozen=True)
class HeadingBlock:
    text: str
    level: int = 1


@dataclass(frozen=True)
class ParagraphBlock:
    text: str
    bold_prefix: str = ""


@dataclass(frozen=True)
class BulletBlock:
    text: str


@dataclass(frozen=True)
class EquationBlock:
    text: str


@dataclass(frozen=True)
class TableBlock:
    caption: str
    headers: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    font_size: float = 8.5
    right_align_cols: Tuple[int, ...] = ()
    col_widths_in: Tuple[float, ...] = ()
    keep_together: bool = True


@dataclass(frozen=True)
class FigureBlock:
    filename: str
    caption: str
    width_in: float = 5.8


ReportBlock = HeadingBlock | ParagraphBlock | BulletBlock | EquationBlock | TableBlock | FigureBlock


def _fmt_float(value: object, fmt: str = ".4f", fallback: str = "N/A") -> str:
    if pd.notna(value):
        return format(float(value), fmt)
    return fallback


def _apply_font(run, size_pt: float, color: RGBColor, bold: bool = False, italic: bool = False) -> None:
    run.font.name = FONT_SERIF
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.bold = bold
    run.italic = italic
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_SERIF)
    rFonts.set(qn("w:hAnsi"), FONT_SERIF)
    rFonts.set(qn("w:cs"), FONT_SERIF)


def _set_cell_margins(cell, top: int = 75, bottom: int = 75, left: int = 85, right: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_width_dxa(cell, width_dxa: int) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(width_dxa))
    tcW.set(qn("w:type"), "dxa")


def _set_table_layout(table, col_widths_in: Sequence[float]) -> None:
    total_dxa = int(round(sum(col_widths_in) * 1440))
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")

    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")

    table.autofit = False
    for idx, width_in in enumerate(col_widths_in):
        table.columns[idx].width = Inches(width_in)


def _set_booktabs_borders(table) -> None:
    """Clean booktabs-style horizontal rules: crisp top/bottom, hairline rows, no vertical bars."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="2" w:space="0" w:color="{HAIRLINE_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_header_bottom_rule(cell) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)


def _add_paragraph_bottom_rule(paragraph, sz: str = "6", color_hex: str = "000000") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def _add_table_docx(doc: Document, block: TableBlock) -> None:
    if block.caption:
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(2)
        p_cap.paragraph_format.keep_with_next = True
        rc = p_cap.add_run(block.caption)
        _apply_font(rc, 9.5, BLACK, bold=True)

    n_cols = len(block.headers)
    col_widths = block.col_widths_in if block.col_widths_in else tuple([7.0 / n_cols] * n_cols)
    if sum(col_widths) > 7.05:
        raise ValueError(f"Table width exceeds 7.0in limit: {sum(col_widths):.2f}in")

    table = doc.add_table(rows=1 + len(block.rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(table)
    _set_table_layout(table, col_widths)

    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for idx, text in enumerate(block.headers):
        cell = table.rows[0].cells[idx]
        _set_cell_width_dxa(cell, int(round(col_widths[idx] * 1440)))
        _set_cell_margins(cell, top=52, bottom=52, left=55, right=55)
        _set_header_bottom_rule(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if block.keep_together and block.rows:
            p.paragraph_format.keep_with_next = True
        if idx in block.right_align_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = p.add_run(str(text))
        _apply_font(run, block.font_size, BLACK, bold=True)

    last_row_idx = len(block.rows) - 1
    for r_idx, row in enumerate(block.rows):
        row_trPr = table.rows[r_idx + 1]._tr.get_or_add_trPr()
        row_trPr.append(OxmlElement("w:cantSplit"))
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            _set_cell_width_dxa(cell, int(round(col_widths[c_idx] * 1440)))
            _set_cell_margins(cell, top=42, bottom=42, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if block.keep_together and r_idx < last_row_idx:
                p.paragraph_format.keep_with_next = True
            if c_idx in block.right_align_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(str(val))
            _apply_font(run, block.font_size, INK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def _add_heading_docx(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    size = 12.2 if level == 1 else 10.5
    for run in p.runs:
        _apply_font(run, size, BLACK, bold=True)


def _add_body_docx(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _apply_font(rb, 10.2, BLACK, bold=True)
    r = p.add_run(text)
    _apply_font(r, 10.2, INK)


def _add_bullet_docx(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.10
    r = p.add_run(text)
    _apply_font(r, 9.8, INK)


def _add_figure_docx(doc: Document, image_path: Path, caption: str, width_in: float = 5.5) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Expected figure not found: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(image_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5)
    rc = p_cap.add_run(caption)
    _apply_font(rc, 8.8, MUTED, italic=True)


def _collect_report_blocks() -> Tuple[dict, List[ReportBlock]]:
    opt_df = pd.read_csv(TABLES_DIR / "optimization_experiments.csv").set_index("trial_id")
    test_df = pd.read_csv(TABLES_DIR / "test_evaluation_metrics.csv").set_index("model_name")
    disp_df = pd.read_csv(TABLES_DIR / "fairness_disparity_summary.csv")

    meta = {
        "tag": "AM791 · NEURAL NETWORKS AND DEEP LEARNING LAB",
        "title": "Student Academic Performance Prediction System",
        "subtitle": "Capstone Project Report — End-to-End Deep Learning Application (PyTorch, FastAPI & Streamlit)",
    }

    # Curated optimization trials for clean readability
    trial_labels = [
        ("early_relu_adam_noreg", "Early ANN — ReLU, Adam (No Reg.)"),
        ("early_relu_adamw_reg", "Early ANN — ReLU, AdamW, Dropout 0.25"),
        ("early_gelu_adamw_reg", "Early ANN — GELU, AdamW, Dropout 0.25"),
        ("early_silu_adamw_reg", "Early ANN — SiLU, AdamW, Dropout 0.25 (Selected)"),
        ("early_fair_no_sensitive", "Early ANN (Fair) — SiLU, AdamW, No Sensitive Attrs"),
        ("traj_relu_adam_noreg", "Trajectory Bi-LSTM — ReLU, Adam (No Reg.)"),
        ("traj_silu_adamw_reg", "Trajectory Bi-LSTM — SiLU, AdamW, Width 96"),
        ("traj_silu_adamw_deep", "Trajectory Bi-LSTM — SiLU, AdamW, Width 128 (Selected)"),
    ]
    opt_rows = tuple(
        (
            label,
            str(opt_df.loc[tid, "activation"]).upper(),
            str(opt_df.loc[tid, "optimizer_name"]).upper(),
            str(int(opt_df.loc[tid, "best_epoch"])),
            _fmt_float(opt_df.loc[tid, "best_val_loss"], ".4f"),
            _fmt_float(opt_df.loc[tid, "val_rmse"], ".3f"),
            _fmt_float(opt_df.loc[tid, "val_roc_auc"], ".3f"),
            _fmt_float(opt_df.loc[tid, "val_f1"], ".3f"),
        )
        for tid, label in trial_labels
    )

    test_labels = [
        ("EarlyInterventionANN (PyTorch)", "Early ANN (PyTorch)"),
        ("EarlyInterventionANN-Fair (PyTorch)", "Early ANN Fair (PyTorch)"),
        ("Baseline Linear/Logistic (early)", "Ridge / Logistic (Early)"),
        ("Baseline RandomForest (early)", "Random Forest (Early)"),
        ("AcademicTrajectoryLSTM (PyTorch)", "Trajectory Bi-LSTM (PyTorch)"),
        ("Baseline Linear/Logistic (trajectory)", "Ridge / Logistic (Trajectory)"),
        ("Baseline RandomForest (trajectory)", "Random Forest (Trajectory)"),
    ]
    test_rows = tuple(
        (
            label,
            _fmt_float(test_df.loc[raw_name, "mae"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "rmse"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "r2"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "accuracy"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "recall"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "f1"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "roc_auc"], ".3f"),
            _fmt_float(test_df.loc[raw_name, "brier_score"], ".3f"),
        )
        for raw_name, label in test_labels
    )

    disp_name_map = {
        "EarlyInterventionANN": "Early ANN",
        "EarlyInterventionANN (Fair)": "Early ANN (Fair)",
        "AcademicTrajectoryLSTM": "Trajectory Bi-LSTM",
    }
    attr_name_map = {
        "sex": "Sex (F / M)",
        "address": "Address (Rural / Urban)",
        "parent_edu_tier": "Parental Education",
        "subject": "Subject (Math / Port.)",
    }
    disp_rows = tuple(
        (
            disp_name_map.get(str(r["model"]), str(r["model"])),
            attr_name_map.get(str(r["attribute"]), str(r["attribute"])),
            _fmt_float(r["demographic_parity_diff"], ".4f"),
            _fmt_float(r["equal_opportunity_diff"], ".4f"),
            _fmt_float(r["fpr_gap"], ".4f"),
            _fmt_float(r["mae_gap"], ".4f"),
        )
        for _, r in disp_df.iterrows()
    )

    blocks: List[ReportBlock] = [
        TableBlock(
            caption="",
            headers=("Submission Details", "Value"),
            rows=(
                ("Student Name", "Chirag Nahata"),
                ("Roll Number", "123231211015"),
                ("Registration Number", "231230110242"),
                ("Course", "AM791 — Neural Networks and Deep Learning Lab"),
                ("Live Application", "https://capstoneproject.chiragnahata.dpdns.org"),
                ("GitHub Repository", "https://github.com/chiragnahata/Capstone-Project"),
                ("Dataset & License", "UCI Student Performance (ID 320, Cortez & Silva 2008) — CC BY 4.0"),
                ("Technology Stack", "PyTorch 2.15, Scikit-Learn, FastAPI, Streamlit, Plotly, Pytest (63/63 passing)"),
            ),
            font_size=8.8,
            col_widths_in=(1.85, 5.15),
        ),
        HeadingBlock("1. Problem Definition & Objectives", level=1),
        ParagraphBlock(
            "In secondary education, academic failure is often recognized only after final term examinations, leaving advisors "
            "minimal time for corrective tutoring or attendance outreach. On the Portuguese 0–20 grading scale, a final grade "
            "below 10.0 constitutes failure. This project builds an end-to-end decision-support system for academic advisors, "
            "instructors, and administrators to predict both final course grades (G3) and academic failure risk (G3 < 10.0) at two "
            "distinct stages: early intake before term grades exist, and mid-year once Period 1 (G1) and Period 2 (G2) grades are recorded."
        ),
        ParagraphBlock(
            "Success is measured across regression accuracy (MAE, RMSE, R²), imbalanced risk detection (ROC-AUC, PR-AUC, Recall, "
            "F1-score, and Brier calibration), subgroup fairness parity (demographic parity, equal opportunity, and false-positive rate gaps), "
            "and production readiness through a validated REST API and interactive Streamlit web interface."
        ),
        HeadingBlock("2. Dataset, Preprocessing & Feature Engineering", level=1),
        ParagraphBlock(
            "The system uses the anonymized UCI Student Performance dataset (CC BY 4.0), combining Mathematics (395 records) and "
            "Portuguese Language (649 records) enrollments from two Portuguese public schools into 1,044 records with 33 attributes "
            "and zero missing values. Overall failure prevalence is 22.03% (32.91% in Mathematics versus 15.41% in Portuguese), including "
            "53 enrollments ending with G3 = 0 due to exam non-attendance or withdrawal. Prior term grades G2 (r = 0.911) and G1 (r = 0.809) "
            "correlate most strongly with final outcomes, whereas composite engagement and prior failures dominate at intake."
        ),
        FigureBlock(
            "fig1_eda_grade_distribution.png",
            "Figure 1: Distribution of final grades (G3) relative to the pass threshold of 10 (left) and subject-level at-risk rates (right).",
            width_in=5.15,
        ),
        FigureBlock(
            "fig2_feature_correlations.png",
            "Figure 2: Monochrome Pearson correlation matrix across raw academic indicators, period grades, risk flag, and engineered features.",
            width_in=4.0,
        ),
        ParagraphBlock(
            "Because 382 students are enrolled in both Mathematics and Portuguese, splitting records at random would leak the same student's "
            "profile across training and evaluation sets. After validating all 18 categorical domains and 13 numeric bounds, the pipeline hashes "
            "each student's 13 identifying attributes via SHA-256 into an anonymized group key and applies a two-stage GroupShuffleSplit so every "
            "student appears in only one partition. Statistics are computed strictly from the training split, yielding 66 early-intake features, "
            "57 fairness-ablated features (without sex, age, address, family size, or parent cohabitation), and 71 trajectory features paired with "
            "a normalized Period 1 → Period 2 sequence tensor."
        ),
        TableBlock(
            caption="Table 1: Leak-Free Dataset Partitions and Engineered Features Summary",
            headers=("Partition", "Enrollments", "Unique Students", "At-Risk Count (Rate)", "Mean G3 (SD)"),
            rows=(
                ("Full Cleaned Cohort", "1,044", "662", "230 (22.03%)", "11.34 (3.86)"),
                ("Training Set (70%)", "725", "462", "158 (21.79%)", "11.46 (3.83)"),
                ("Validation Set (15%)", "153", "100", "35 (22.88%)", "10.97 (3.92)"),
                ("Held-Out Test Set (15%)", "166", "100", "37 (22.29%)", "11.19 (3.96)"),
            ),
            font_size=8.5,
            right_align_cols=(1, 2, 3, 4),
            col_widths_in=(1.95, 1.05, 1.25, 1.50, 1.25),
        ),
        ParagraphBlock(
            "Eight intake features capture domain signals without grade leakage: average and maximum parental education, weighted "
            "weekly alcohol load, social load index, study-to-social ratio, log-transformed absences, cumulative support count, and "
            "composite academic engagement score. Five trajectory features add G1, G2, cumulative average, term momentum (G2 − G1), and volatility."
        ),
        HeadingBlock("3. Deep Learning Models & Optimization", level=1),
        ParagraphBlock(
            "Two neural networks address the two stages of an academic term, each predicting both the numeric final grade (G3) and failure risk "
            "probability simultaneously. At term intake, EarlyInterventionANN (84,290 parameters; 83,138 without sensitive attributes) processes "
            "tabular features through a 128-unit residual MLP with BatchNorm1d, SiLU activations, and Dropout (0.25). Mid-year, once Period 1 "
            "and Period 2 scores exist, AcademicTrajectoryLSTM (171,938 parameters) combines a 2-layer bidirectional LSTM over normalized (G1, G2) "
            "sequences with a LayerNorm tabular encoder fused into a 96-unit bottleneck."
        ),
        EquationBlock(
            "Multi-Task Loss = 2.5 × SmoothL1(G3_pred / 4.0, G3_true / 4.0) + 1.0 × WeightedBCE(risk_logit, at_risk; pos_weight = 3.0)"
        ),
        ParagraphBlock(
            "Fourteen optimization trials on the validation set compared ReLU, GELU, SiLU, and LeakyReLU activations alongside Adam, AdamW, "
            "and SGD with momentum, CosineAnnealingLR scheduling, gradient clipping, and early stopping (patience = 16). Unregularized ReLU "
            "with Adam overfit at epoch 1, whereas SiLU paired with AdamW and Dropout (0.25) achieved the lowest validation loss in both regimes."
        ),
        TableBlock(
            caption="Table 2: Representative Validation Optimization Trials (n = 153)",
            headers=("Configuration", "Act.", "Opt.", "Epoch", "Val Loss", "Val RMSE", "Val AUC", "Val F1"),
            rows=opt_rows,
            font_size=8.2,
            right_align_cols=(3, 4, 5, 6, 7),
            col_widths_in=(3.15, 0.55, 0.65, 0.50, 0.60, 0.58, 0.50, 0.47),
        ),
        FigureBlock(
            "fig3_optimization_comparison.png",
            "Figure 3: Validation RMSE across all 14 Early-Intervention ANN (left) and Academic Trajectory LSTM (right) optimization trials.",
            width_in=5.35,
        ),
        FigureBlock(
            "fig4_training_curves.png",
            "Figure 4: Multi-task training and validation loss convergence curves for the selected Early ANN and Trajectory Bi-LSTM models.",
            width_in=5.35,
        ),
        HeadingBlock("4. Held-Out Test Evaluation & Baseline Comparison", level=1),
        ParagraphBlock(
            "All three PyTorch models were benchmarked alongside four Scikit-Learn baselines (Ridge regression with balanced Logistic Regression, "
            "and Random Forest regressor/classifier) on the unseen test set of 166 enrollments (100 unseen students, 37 at-risk cases). "
            "Before term grades exist, demographic and study habits alone provide an early warning signal: EarlyInterventionANN achieved the "
            "lowest grade error (MAE = 2.4475) and edged out Logistic Regression on ROC-AUC (0.772 vs. 0.761), while Random Forest scored higher "
            "ROC-AUC (0.812) at lower recall (0.432 vs. 0.568–0.595). Once G1 and G2 grades become available, AcademicTrajectoryLSTM cuts grade "
            "error by half (MAE = 1.225) and detects at-risk students reliably (ROC-AUC = 0.964, Accuracy = 89.8%, F1 = 0.785), while tree-based "
            "Random Forest retains slightly lower RMSE (1.406) on this 725-row split due to near-linear G2-to-G3 scaling."
        ),
        TableBlock(
            caption="Table 3: Held-Out Test Performance vs. Classical Baselines (n = 166)",
            headers=("Model", "MAE", "RMSE", "R²", "Acc.", "Recall", "F1", "ROC-AUC", "Brier"),
            rows=test_rows,
            font_size=8.4,
            right_align_cols=(1, 2, 3, 4, 5, 6, 7, 8),
            col_widths_in=(2.20, 0.56, 0.58, 0.56, 0.56, 0.58, 0.56, 0.80, 0.60),
        ),
        FigureBlock(
            "fig5_test_evaluation.png",
            "Figure 5: Held-out test ROC curves (left), Precision-Recall curves (center), and Predicted vs. Actual G3 scatter (right).",
            width_in=5.5,
        ),
        ParagraphBlock(
            "Held-out evaluation computes binary metrics strictly at risk probability ≥ 0.5 for direct ROC/PR comparison, "
            "whereas live API inference triggers an advisor flag whenever probability ≥ 0.5 or predicted G3 < 10.0.",
            bold_prefix="Operational thresholding: ",
        ),
        HeadingBlock("5. Fairness Analysis & Limitations", level=1),
        ParagraphBlock(
            "Fairness parity was audited across sex, urban/rural address, parental education tier, and course subject. Simply deleting explicit "
            "demographic columns in EarlyInterventionANN-Fair narrowed parental-education MAE disparity (0.1008 → 0.0033) and subject "
            "equal-opportunity gap (0.1190 → 0.0536), yet widened urban/rural gaps (demographic parity 0.1021 → 0.2576; equal opportunity "
            "0.0979 → 0.3182) because travel time, home internet access, and parental education still act as socioeconomic proxies. "
            "In contrast, conditioning mid-year predictions on observed G1/G2 progress in AcademicTrajectoryLSTM kept false-positive rate gaps ≤ 0.0245 across all groups."
        ),
        TableBlock(
            caption="Table 4: Held-Out Subgroup Fairness Disparity Gaps (Lower Indicates Closer Parity)",
            headers=("Model", "Protected / Context Attribute", "Dem. Parity Gap", "Equal Opp. Gap", "FPR Gap", "MAE Gap"),
            rows=disp_rows,
            font_size=8.4,
            right_align_cols=(2, 3, 4, 5),
            col_widths_in=(1.55, 1.85, 0.95, 0.95, 0.85, 0.85),
        ),
        FigureBlock(
            "fig6_fairness_audit.png",
            "Figure 6: Subgroup grade error (left) and predicted at-risk flag rates (right) across sex and urban/rural address.",
            width_in=5.25,
        ),
        ParagraphBlock(
            "Three structural constraints bound deployment: historical data originates from two Portuguese public schools (2005–2006, n = 1,044) "
            "and requires local recalibration on new cohorts; 53 students scored G3 = 0 despite positive G1/G2 grades due to exam absence or withdrawal; "
            "and rural test records (n = 34) exhibit higher true-positive-rate variance. Predictions must support supportive advising rather than punitive screening.",
            bold_prefix="Limitations: ",
        ),
        HeadingBlock("6. Application Architecture, Testing & Deployment", level=1),
        ParagraphBlock(
            "The trained PyTorch checkpoints are served through a FastAPI backend validated with strict Pydantic v2 domain bounds and non-finite "
            "JSON (NaN/Infinity) sanitization, paired with a six-tab Streamlit web frontend covering cohort analytics, "
            "single-student prediction presets, batch CSV screening (1–500 records), optimization benchmarks, fairness audits, and system status. "
            "The Streamlit frontend is containerized in a Python runtime and connects to the FastAPI backend through "
            "the configurable STUDENT_API_URL setting."
        ),
        TableBlock(
            caption="Table 5: System Components, API Contract & Verification Results",
            headers=("Component / Verification", "Implementation & Observed Outcome"),
            rows=(
                ("REST Endpoints", "GET /health, /model/info, /metrics, /fairness, /dataset/summary, /dataset/sample-test; POST /predict, /predict/batch"),
                ("Streamlit Frontend", "Six-tab UI for cohort analytics, prediction, batch screening, evaluation, and fairness audits"),
                ("Automated Testing", "63/63 pytest tests passing (25 data pipeline/leakage, 11 PyTorch models, 27 API normal & HTTP 422 edge cases)"),
                ("Containerization", "Python 3.12 CPU PyTorch and Streamlit frontend image; configure FastAPI URL with STUDENT_API_URL"),
            ),
            font_size=8.5,
            col_widths_in=(1.85, 5.15),
        ),
        HeadingBlock("7. Local Setup & Live Demonstration Steps", level=1),
        ParagraphBlock(
            "Start FastAPI with python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 and Streamlit with python -m streamlit run "
            "streamlit_app.py, then open http://localhost:8501 (or visit the live deployment URL). Run "
            ".\\.venv\\Scripts\\python.exe -m pytest -v tests to verify all 63 tests. "
            "During evaluation, review cohort metrics (Tab 1), compare intake vs. mid-year student predictions (Tab 2), run batch CSV screening (Tab 3), "
            "inspect optimization and fairness charts (Tabs 4–5), and verify live backend readiness (Tab 6)."
        ),
    ]
    return meta, blocks


def _render_docx(meta: dict, blocks: Sequence[ReportBlock], out_path: Path) -> Path:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.header_distance = Inches(0.25)
    section.footer_distance = Inches(0.25)

    for hf in (section.header, section.footer):
        hf.is_linked_to_previous = False
        for p in hf.paragraphs:
            p.text = ""

    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_SERIF
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = INK

    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_before = Pt(0)
    p_tag.paragraph_format.space_after = Pt(2)
    r_tag = p_tag.add_run(meta["tag"])
    _apply_font(r_tag, 9.0, MUTED, bold=True)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    r_title = p_title.add_run(meta["title"])
    _apply_font(r_title, 19.0, BLACK, bold=True)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(8)
    r_sub = p_sub.add_run(meta["subtitle"])
    _apply_font(r_sub, 10.5, MUTED, italic=True)
    _add_paragraph_bottom_rule(p_sub, sz="8", color_hex="000000")

    for block in blocks:
        if isinstance(block, HeadingBlock):
            _add_heading_docx(doc, block.text, level=block.level)
        elif isinstance(block, ParagraphBlock):
            _add_body_docx(doc, block.text, bold_prefix=block.bold_prefix)
        elif isinstance(block, BulletBlock):
            _add_bullet_docx(doc, block.text)
        elif isinstance(block, EquationBlock):
            p_eq = doc.add_paragraph()
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(4)
            p_eq.paragraph_format.space_after = Pt(6)
            re_eq = p_eq.add_run(block.text)
            _apply_font(re_eq, 9.5, BLACK, italic=True)
        elif isinstance(block, TableBlock):
            _add_table_docx(doc, block)
        elif isinstance(block, FigureBlock):
            _add_figure_docx(doc, FIGURES_DIR / block.filename, block.caption, width_in=block.width_in)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def export_docx_to_pdf(docx_path: Path, pdf_path: Path) -> bool:
    """Export the generated DOCX file to PDF via Microsoft Word COM."""
    ps_script = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "try { "
        f"$doc = $word.Documents.Open('{docx_path}', $false, $true); "
        f"$doc.ExportAsFixedFormat('{pdf_path}', 17); "
        "$doc.Close($false); "
        "} finally { $word.Quit() }"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0 and pdf_path.exists()


def build_technical_report(
    docx_output_path: Path | None = None,
    pdf_output_path: Path | None = None,
    export_pdf: bool = True,
) -> Tuple[Path, Path | None]:
    """Build the clean monochrome DOCX report and export matching PDF."""
    docx_out = docx_output_path or (REPORTS_DIR / "Technical_Report_Student_Performance.docx")
    pdf_out = pdf_output_path or (REPORTS_DIR / "Technical_Report_Student_Performance.pdf")
    meta, blocks = _collect_report_blocks()
    _render_docx(meta, blocks, docx_out)
    exported_pdf: Path | None = None
    if export_pdf and export_docx_to_pdf(docx_out, pdf_out):
        exported_pdf = pdf_out
    return docx_out, exported_pdf


if __name__ == "__main__":
    docx_path, pdf_path = build_technical_report()
    print(f"Generated DOCX: {docx_path} ({docx_path.stat().st_size} bytes)")
    if pdf_path is not None:
        print(f"Generated PDF:  {pdf_path} ({pdf_path.stat().st_size} bytes)")
    else:
        print("PDF export skipped (Microsoft Word COM unavailable in current environment).")
