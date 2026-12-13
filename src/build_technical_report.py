"""Single-source-of-truth builder for the monochrome DOCX and PDF technical report."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR

# Strict monochrome palette for DOCX
BLACK = RGBColor(0x00, 0x00, 0x00)
BODY_GRAY = RGBColor(0x26, 0x26, 0x26)
MUTED_GRAY = RGBColor(0x52, 0x52, 0x52)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_SERIF = "Times New Roman"
BORDER_GRAY_HEX = "BFBFBF"
HEADER_FILL_HEX = "1A1A1A"
ZEBRA_FILL_HEX = "F5F5F5"
CALLOUT_FILL_HEX = "F2F2F2"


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
    bold_prefix: str
    text: str


@dataclass(frozen=True)
class CalloutBlock:
    title: str
    body: str


@dataclass(frozen=True)
class EquationBlock:
    plain_text: str


@dataclass(frozen=True)
class TableBlock:
    caption: str
    headers: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    font_size: float = 8.5
    right_align_cols: Tuple[int, ...] = ()
    col_widths_in: Tuple[float, ...] = ()
    compact_padding: bool = False


@dataclass(frozen=True)
class FigureBlock:
    filename: str
    caption: str
    width_in: float = 5.3


ReportBlock = (
    HeadingBlock
    | ParagraphBlock
    | BulletBlock
    | CalloutBlock
    | EquationBlock
    | TableBlock
    | FigureBlock
)


def _fmt_float(value: object, fmt: str = ".4f", fallback: str = "N/A") -> str:
    if pd.notna(value):
        return format(float(value), fmt)
    return fallback


def _fmt_int(value: object, fallback: str = "0") -> str:
    if pd.notna(value):
        return str(int(value))
    return fallback


def _apply_run_font(run, size_pt: float, color: RGBColor, bold: bool = False, italic: bool = False) -> None:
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


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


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


def _set_table_layout_and_width(table, col_widths_in: Sequence[float]) -> None:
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


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_callout_docx(doc: Document, title: str, body: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_layout_and_width(tbl, (7.25,))
    cell = tbl.cell(0, 0)
    _set_cell_width_dxa(cell, int(round(7.25 * 1440)))
    _set_cell_shading(cell, CALLOUT_FILL_HEX)
    _set_cell_margins(cell, top=65, bottom=65, left=120, right=100)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="000000"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY_HEX}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.06
    r_title = p.add_run(f"{title}: ")
    _apply_run_font(r_title, 9.0, BLACK, bold=True)
    r_body = p.add_run(body)
    _apply_run_font(r_body, 9.0, BODY_GRAY)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def _add_table_docx(doc: Document, block: TableBlock) -> None:
    if block.caption:
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(3)
        p_cap.paragraph_format.space_after = Pt(1)
        p_cap.paragraph_format.keep_with_next = True
        rc = p_cap.add_run(block.caption)
        _apply_run_font(rc, 8.8, BLACK, bold=True)

    n_cols = len(block.headers)
    col_widths = block.col_widths_in if block.col_widths_in else tuple([7.25 / n_cols] * n_cols)
    if sum(col_widths) > 7.31:
        raise ValueError(f"Table width exceeds 7.3in limit: {sum(col_widths):.2f}in")

    table = doc.add_table(rows=1 + len(block.rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)
    _set_table_layout_and_width(table, col_widths)

    pad_lr = 20 if block.compact_padding else 55
    pad_tb = 38 if block.compact_padding else 48

    # Header row: keep together and repeat across pages
    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(block.headers):
        cell = hdr_cells[idx]
        _set_cell_width_dxa(cell, int(round(col_widths[idx] * 1440)))
        _set_cell_shading(cell, HEADER_FILL_HEX)
        _set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if idx in block.right_align_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = p.add_run(str(text))
        _apply_run_font(run, block.font_size, WHITE, bold=True)

    for r_idx, row in enumerate(block.rows):
        row_trPr = table.rows[r_idx + 1]._tr.get_or_add_trPr()
        row_trPr.append(OxmlElement("w:cantSplit"))
        row_cells = table.rows[r_idx + 1].cells
        bg = ZEBRA_FILL_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = row_cells[c_idx]
            _set_cell_width_dxa(cell, int(round(col_widths[c_idx] * 1440)))
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=max(20, pad_tb - 12), bottom=max(20, pad_tb - 12), left=pad_lr, right=pad_lr)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if c_idx in block.right_align_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(str(val))
            _apply_run_font(run, block.font_size, BODY_GRAY)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def _add_heading_docx(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(7 if level == 1 else 5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    size = 12.0 if level == 1 else 10.5
    for run in p.runs:
        _apply_run_font(run, size, BLACK, bold=True)


def _add_body_docx(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.06
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _apply_run_font(rb, 9.5, BLACK, bold=True)
    r = p.add_run(text)
    _apply_run_font(r, 9.5, BODY_GRAY)


def _add_bullet_docx(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.line_spacing = 1.05
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _apply_run_font(rb, 9.2, BLACK, bold=True)
    r = p.add_run(text)
    _apply_run_font(r, 9.2, BODY_GRAY)


def _add_figure_docx(doc: Document, image_path: Path, caption: str, width_in: float = 5.3) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Expected figure not found: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(1)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(image_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    rc = p_cap.add_run(caption)
    _apply_run_font(rc, 8.2, MUTED_GRAY, italic=True)


def _collect_report_blocks() -> Tuple[dict, List[ReportBlock]]:
    """Load verified CSV artifacts and build the single-source-of-truth block list."""
    opt_df = pd.read_csv(TABLES_DIR / "optimization_experiments.csv")
    test_df = pd.read_csv(TABLES_DIR / "test_evaluation_metrics.csv")
    disp_df = pd.read_csv(TABLES_DIR / "fairness_disparity_summary.csv")
    sub_df = pd.read_csv(TABLES_DIR / "fairness_audit_subgroups.csv")

    meta = {
        "tag": "CAPSTONE PROJECT SUBMISSION REPORT",
        "title": "Student Academic Performance Prediction System",
        "subtitle": (
            "End-to-End Deep Learning Application (PyTorch Early-Intervention ANN & Trajectory Bi-LSTM, "
            "FastAPI REST API, and React Web Frontend)"
        ),
    }

    blocks: List[ReportBlock] = [
        TableBlock(
            caption="Submission Details and Project Links",
            headers=("Field", "Details"),
            rows=(
                ("Student Name / Roll No.", "[Insert Name / Roll No.]"),
                ("Course / Exam Submission", "[Insert Course Code / Capstone Exam Title]"),
                ("GitHub Repository URL", "[Insert GitHub Repository URL] (local workspace: d:\\Capstone Project)"),
                ("Live Demo / Video Link", "[Insert Live Demo or Video URL] (local React app: http://127.0.0.1:8000/)"),
                ("API Documentation (Swagger)", "http://127.0.0.1:8000/docs (/health, /predict, /predict/batch, /metrics, /fairness)"),
                ("Dataset & License", "UCI Student Performance (ID 320, Cortez & Silva 2008, CC BY 4.0) -- 1,044 rows / 662 students"),
                ("Technology Stack", "PyTorch >=2.5 (Python 3.14.10), Scikit-Learn, FastAPI, React 19 (Vite 6 + Recharts), Pytest (63/63 pass)"),
            ),
            font_size=8.2,
            col_widths_in=(1.85, 5.40),
            compact_padding=True,
        ),
        CalloutBlock(
            "Submission Summary",
            "End-to-end deep learning system predicting final grades (G3, 0-20 scale) and academic failure risk (G3 < 10.0) "
            "at intake (EarlyInterventionANN: MAE 2.4475, ROC-AUC 0.7723) and mid-year (AcademicTrajectoryLSTM: MAE 1.2247, "
            "RMSE 1.9669, R² 0.7518, Accuracy 89.76%, F1 0.7848, ROC-AUC 0.9640). All 63 pytest tests pass, React builds "
            "cleanly (2,003 modules), and FastAPI + React SPA end-to-end checks succeed.",
        ),
        # Section 1
        HeadingBlock("1. Objective & Problem Statement", level=1),
        ParagraphBlock(
            "On the Portuguese 0-20 grading scale, final grades below 10.0 fail the course. Identifying struggling students only "
            "after final exams leaves too little time for academic remediation. This application supports advisors, instructors, and "
            "administrators across two checkpoints: (1) intake screening without Period 1 (G1) or Period 2 (G2) grades, and "
            "(2) mid-year trajectory prediction incorporating G1 and G2."
        ),
        BulletBlock("Regression Goal (G3): ", "Predict continuous final grade (0-20) evaluated by MAE, RMSE, and R², mapped to 5 Erasmus bands (I: 16-20 to V: <10)."),
        BulletBlock("Classification Goal (At-Risk): ", "Predict G3 < 10.0 risk evaluated by ROC-AUC, PR-AUC, Recall, F1, Precision, Accuracy, and Brier Score."),
        BulletBlock("System & Fairness Goals: ", "Expose models via a validated REST API + React UI and audit subgroup parity across sex, address, parental education, and subject."),
        # Section 2
        HeadingBlock("2. Dataset, Preprocessing & Feature Engineering", level=1),
        ParagraphBlock(
            "The dataset combines Mathematics (395 rows) and Portuguese (649 rows) from two Portuguese public schools (Cortez & Silva, 2008; "
            "UCI ID 320, CC BY 4.0) into 1,044 enrollments with 33 raw attributes plus subject, zero missing values, no direct PII, and "
            "662 unique students (382 enrolled in both subjects). Overall at-risk prevalence is 22.03% (Math 32.91%, Portuguese 15.41%), "
            "with 53 zero-grade (G3 = 0) exam-absence/withdrawal cases. G2 (r = 0.9107) and G1 (r = 0.8091) correlate strongest with G3; "
            "at intake, academic_engagement_score (r = 0.3862) and prior failures (r = -0.3831) lead."
        ),
        FigureBlock(
            "fig1_eda_grade_distribution.png",
            "Figure 1: Monochrome G3 grade distribution with G3 = 10 pass line (left) and subject at-risk breakdown (right).",
            width_in=5.0,
        ),
        FigureBlock(
            "fig2_feature_correlations.png",
            "Figure 2: Monochrome Pearson correlation matrix across academic indicators, G1/G2/G3, at_risk, and engineered features.",
            width_in=4.2,
        ),
        ParagraphBlock(
            "In src/data_pipeline.py, clean_and_validate() verifies all 18 categorical domains and 13 numeric bounds (plus optional paired G1/G2), "
            "hashes the 13-attribute student quasi-ID via SHA-256 into student_group_id, and supports deduplicate=False for 1-to-1 batch inference. "
            "Two-stage GroupShuffleSplit on student_group_id yields zero student overlap across Train (725 rows / 462 students, 21.79% at-risk), "
            "Validation (153 / 100, 22.88%), and Held-Out Test (166 / 100, 22.29%). ColumnTransformer (StandardScaler + OneHotEncoder, fit on train only) "
            "outputs 66 early features, 57 fair-early features (dropping sex, age, address, famsize, Pstatus), and 71 trajectory tabular features plus a (N, 2, 4) sequence tensor."
        ),
        TableBlock(
            caption="Engineered Features (8 Early-Intervention + 5 Mid-Year Trajectory)",
            headers=("Group", "Feature", "Formula / Definition", "Purpose"),
            rows=(
                ("Early", "parent_edu_avg / max", "(Medu + Fedu)/2; max(Medu, Fedu)", "Household education level"),
                ("Early", "alc_weighted_index", "(5*Dalc + 2*Walc) / 7.0", "Weekly alcohol load"),
                ("Early", "social_load_index", "(freetime + goout) / 2.0", "Non-academic time demand"),
                ("Early", "study_to_social_ratio", "studytime / (social_load_index + 0.5)", "Study vs. leisure balance"),
                ("Early", "absence_log", "log1p(absences)", "Damped absenteeism"),
                ("Early", "support_count", "Sum of yes in {schoolsup, famsup, paid, internet, higher}", "Total academic support"),
                ("Early", "academic_engagement_score", "1.5*studytime + 2*(higher=='yes') - 2*failures - 0.5*alc_weighted_index", "Composite engagement"),
                ("Traj.", "G1, G2, grade_mean_g1_g2", "Period 1 & 2 grades; (G1 + G2)/2", "Mid-year achievement"),
                ("Traj.", "grade_momentum / volatility", "G2 - G1; |G2 - G1|", "Term trend & stability"),
            ),
            font_size=7.8,
            col_widths_in=(0.65, 1.75, 3.05, 1.80),
            compact_padding=True,
        ),
        # Section 3
        HeadingBlock("3. Deep Learning Models & Hyperparameter Optimization", level=1),
        BulletBlock(
            "EarlyInterventionANN (84,290 params; Fair 83,138 params): ",
            "Residual tabular MLP (66 or 57 -> 128 dims, Linear -> BatchNorm1d -> SiLU -> Dropout(0.25), 2 ResidualMLPBlock layers, 64-dim bottleneck) with dual reg_head (bias 11.3) and cls_head.",
        ),
        BulletBlock(
            "AcademicTrajectoryLSTM (171,938 params): ",
            "2-layer Bidirectional LSTM (input=4, hidden=64 -> 128-dim) over (N, 2, 4) Period 1->2 sequences fused with a LayerNorm tabular encoder (71 -> 128 -> 64) into a 96-dim dual-head layer.",
        ),
        EquationBlock(
            plain_text="L_total = 2.5 * SmoothL1Loss(pred_g3 / 4.0, true_g3 / 4.0, beta=0.5) + 1.0 * BCEWithLogitsLoss(logit_risk, y_risk, pos_weight=3.0)",
        ),
        ParagraphBlock(
            "Fourteen optimization trials in src/train_and_optimize.py varied activations (ReLU, GELU, SiLU, LeakyReLU), optimizers (Adam, AdamW, SGD+Momentum), "
            "dropout, weight decay, and hidden size with CosineAnnealingLR and early stopping (patience=16). Unregularized ReLU+Adam overfit at epoch 1 (val_rmse=3.7455); "
            "SiLU + AdamW + Dropout(0.25) achieved the lowest validation loss in both families (early_silu_adamw_reg: 1.94778; traj_silu_adamw_deep: 0.77525)."
        ),
        TableBlock(
            caption="Validation Optimization Results (14 Trials on val.csv, n = 153)",
            headers=("Trial ID", "Mode", "Sens", "Act", "Opt", "LR", "WD", "Drop", "Hid", "Ep", "Val Loss", "Val RMSE", "Val MAE", "Val AUC", "Val F1"),
            rows=tuple(
                (
                    str(r["trial_id"]),
                    str(r["mode"]),
                    str(r["include_sensitive"]),
                    str(r["activation"]),
                    str(r["optimizer_name"]),
                    f"{float(r['lr']):.4g}",
                    f"{float(r['weight_decay']):.4g}",
                    f"{float(r['dropout']):.2f}",
                    _fmt_int(r["hidden_dim"]),
                    _fmt_int(r["best_epoch"]),
                    _fmt_float(r["best_val_loss"], ".5f"),
                    _fmt_float(r["val_rmse"]),
                    _fmt_float(r["val_mae"]),
                    _fmt_float(r["val_roc_auc"]),
                    _fmt_float(r["val_f1"]),
                )
                for _, r in opt_df.iterrows()
            ),
            font_size=6.5,
            right_align_cols=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
            col_widths_in=(1.65, 0.52, 0.36, 0.48, 0.40, 0.40, 0.40, 0.35, 0.30, 0.26, 0.48, 0.42, 0.40, 0.38, 0.45),
            compact_padding=True,
        ),
        FigureBlock(
            "fig3_optimization_comparison.png",
            "Figure 3: Monochrome validation RMSE across Early-Intervention ANN (left) and Trajectory LSTM (right) trials.",
            width_in=5.0,
        ),
        FigureBlock(
            "fig4_training_curves.png",
            "Figure 4: Monochrome multi-task train (solid) and validation (dashed) loss curves for selected models.",
            width_in=5.0,
        ),
        # Section 4
        HeadingBlock("4. Held-Out Test Evaluation & Baseline Comparison", level=1),
        ParagraphBlock(
            "All three PyTorch checkpoints and four Scikit-Learn baselines (Ridge + balanced LogisticRegression; RandomForestRegressor + balanced RandomForestClassifier) "
            "were evaluated strictly on the unseen test split (n = 166 enrollments, 100 students, 37 positives / 129 negatives)."
        ),
        TableBlock(
            caption="Held-Out Test Metrics Across PyTorch Models and Classical Baselines (n = 166)",
            headers=("Model", "Mode", "MAE", "RMSE", "R²", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "PR-AUC", "Brier", "TN/FP/FN/TP"),
            rows=tuple(
                (
                    str(r["model_name"]),
                    str(r["mode"]),
                    _fmt_float(r["mae"]),
                    _fmt_float(r["rmse"]),
                    _fmt_float(r["r2"]),
                    _fmt_float(r["accuracy"]),
                    _fmt_float(r["precision"]),
                    _fmt_float(r["recall"]),
                    _fmt_float(r["f1"]),
                    _fmt_float(r["roc_auc"]),
                    _fmt_float(r["pr_auc"]),
                    _fmt_float(r["brier_score"]),
                    f"{_fmt_int(r['tn'])}/{_fmt_int(r['fp'])}/{_fmt_int(r['fn'])}/{_fmt_int(r['tp'])}",
                )
                for _, r in test_df.iterrows()
            ),
            font_size=7.0,
            right_align_cols=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            col_widths_in=(1.52, 0.56, 0.42, 0.44, 0.40, 0.42, 0.42, 0.42, 0.40, 0.49, 0.46, 0.44, 0.86),
            compact_padding=True,
        ),
        ParagraphBlock(
            "At intake, EarlyInterventionANN achieves the lowest MAE (2.4475) and beats Linear/Logistic on ROC-AUC (0.7723 vs 0.7607); RandomForest (early) "
            "gets higher ROC-AUC (0.8119) but lower Recall (0.4324 vs 0.5676-0.5946). With mid-year grades, AcademicTrajectoryLSTM cuts MAE by 50% (1.2247) "
            "and reaches ROC-AUC 0.9640 (F1 0.7848), while RandomForest (trajectory) remains slightly lower in RMSE (1.4064) on 725 linear-dominated rows. "
            "Evaluation computes binary metrics at pred_prob >= 0.5, whereas production inference (src/inference.py) applies a conservative advisor flag: "
            "at_risk_flag = bool(prob >= 0.5 or predicted_g3 < 10.0) and escalates predicted_g3 < 10.0 to at least Moderate Risk."
        ),
        FigureBlock(
            "fig5_test_evaluation.png",
            "Figure 5: Monochrome held-out test ROC curves (left), PR curves (center), and Predicted vs. Actual G3 scatter (right).",
            width_in=5.2,
        ),
        # Section 5
        HeadingBlock("5. Fairness Analysis & Limitations", level=1),
        TableBlock(
            caption="Held-Out Subgroup Fairness Disparity Summary (test.csv, n = 166)",
            headers=("Model", "Attribute", "DP Diff", "EO Diff (TPR Gap)", "FPR Gap", "MAE Gap"),
            rows=tuple(
                (
                    str(r["model"]),
                    str(r["attribute"]),
                    _fmt_float(r["demographic_parity_diff"]),
                    _fmt_float(r["equal_opportunity_diff"]),
                    _fmt_float(r["fpr_gap"]),
                    _fmt_float(r["mae_gap"]),
                )
                for _, r in disp_df.iterrows()
            ),
            font_size=7.6,
            right_align_cols=(2, 3, 4, 5),
            col_widths_in=(1.85, 1.15, 1.00, 1.25, 1.00, 1.00),
            compact_padding=True,
        ),
        BulletBlock(
            "Proxy Amplification vs. Trajectory Stabilization: ",
            "Removing explicit sensitive attributes in EarlyInterventionANN-Fair reduced parent_edu_tier MAE gap (0.1008 -> 0.0033) and subject EO diff (0.1190 -> 0.0536), "
            "but increased address disparities (DP diff 0.1021 -> 0.2576; EO diff 0.0979 -> 0.3182) and parent_edu_tier FPR gap (0.0822 -> 0.2375) due to socioeconomic "
            "proxies (Medu, Fedu, internet, traveltime, paid). Adding G1/G2 in AcademicTrajectoryLSTM reduced FPR gaps below 0.0245 across all four attributes (sex EO diff = 0.0067).",
        ),
        BulletBlock(
            "Limitations & Ethical Policy: ",
            "(1) 2005-2006 Portuguese public-school data (n=1,044) requires local recalibration elsewhere; (2) 53 zero-grade (G3=0) withdrawals create regression outliers; "
            "(3) Rural test subgroup (address=R, n=34) has wider TPR variance; (4) Predictions must trigger supportive advising and tutoring only, never punitive exclusion.",
        ),
        FigureBlock(
            "fig6_fairness_audit.png",
            "Figure 6: Monochrome subgroup MAE (left) and predicted at-risk rate (right) across sex and address.",
            width_in=5.0,
        ),
        # Section 6
        HeadingBlock("6. Software Implementation, API Integration & Testing", level=1),
        ParagraphBlock(
            "The application pairs a FastAPI backend (api/main.py, api/schemas.py, src/inference.py) with a 6-tab React 19 + Vite 6 + Recharts SPA (frontend/): "
            "OverviewTab, PredictorTab (4 student presets + live /predict), BatchTab (test.csv loader / CSV upload + /predict/batch), EvaluationTab, FairnessTab, and ApiArchitectureTab."
        ),
        TableBlock(
            caption="REST API Endpoints and Automated Verification Summary",
            headers=("Endpoint / Check", "Contract & Observed Result"),
            rows=(
                ("GET /health, /model/info", "CPU readiness, loaded checkpoints ['early', 'early_fair', 'trajectory'], and model configs"),
                ("GET /metrics, /fairness", "Serves optimization_experiments.csv, test_evaluation_metrics.csv, and fairness CSV tables"),
                ("GET /dataset/summary, /sample-test", "Serves 1,044-record cohort stats and 166-row unseen test inputs for React UI"),
                ("POST /predict, /predict/batch", "Pydantic v2 extra='forbid' bounds; 1-500 batch order preserved; HTTP 422 on invalid, non-finite NaN/Inf, or mixed batches"),
                ("GET / & /artifacts/figures/*", "Serves built React SPA (frontend/dist, 2,003 modules built) and monochrome 300-DPI figures"),
                ("Automated & Live Verification", "pytest -v tests: 63/63 passed (data pipeline 25, models 11, API/SPA 27); live uvicorn E2E HTTP 200/422 verified"),
            ),
            font_size=7.8,
            col_widths_in=(2.15, 5.10),
            compact_padding=True,
        ),
        BulletBlock(
            "Fixes Applied During Testing: ",
            "Fixed api/__init__.py UTF-16LE encoding; allowed paired G1=None/G2=None at intake; added deduplicate=False for 1-to-1 batch order; "
            "reconciled risk_tier/action when predicted_g3 < 10.0; added custom RequestValidationError handler for NaN/Infinity (HTTP 422); added @rollup/wasm-node override for React build.",
        ),
        # Section 7
        HeadingBlock("7. Execution Commands & Demo Walkthrough", level=1),
        BulletBlock(
            "Build & Run Commands: ",
            "Run .\\.venv\\Scripts\\python.exe -m src.data_pipeline, -m src.train_and_optimize, -m src.evaluate_and_audit, and -m src.build_technical_report; "
            "build React via cd frontend && npm install && npm run build; launch via .\\.venv\\Scripts\\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 "
            "(SPA at http://127.0.0.1:8000/, Swagger at /docs); run tests via .\\.venv\\Scripts\\python.exe -m pytest -v tests.",
        ),
        BulletBlock(
            "Exam Demonstration Steps: ",
            "(1) Tab 1 Overview: show FastAPI Connected status, 1,044-record KPIs, and G3/failure charts; (2) Tab 2 Predictor: run At-Risk Early Warning Profile "
            "(EarlyInterventionANN) and Borderline Recovery G1=8->G2=11 (AcademicTrajectoryLSTM); (3) Tab 3 Batch Screening: load test.csv (166 rows), score via /predict/batch, "
            "and export CSV; (4) Tabs 4-5: inspect 14 trials, 7-model benchmark, and fairness audit; (5) Tab 6 & /docs: verify OpenAPI endpoints and 63/63 pytest pass.",
        ),
    ]
    return meta, blocks


def _render_docx(meta: dict, blocks: Sequence[ReportBlock], out_path: Path) -> Path:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.60)
    section.right_margin = Inches(0.60)
    section.header_distance = Inches(0.20)
    section.footer_distance = Inches(0.20)

    # Ensure page headers and footers are completely empty
    for hf in (section.header, section.footer):
        hf.is_linked_to_previous = False
        for p in hf.paragraphs:
            p.text = ""

    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_SERIF
    normal_style.font.size = Pt(9.5)
    normal_style.font.color.rgb = BODY_GRAY

    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_before = Pt(0)
    p_tag.paragraph_format.space_after = Pt(1)
    r_tag = p_tag.add_run(meta["tag"])
    _apply_run_font(r_tag, 8.5, BLACK, bold=True)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run(meta["title"])
    _apply_run_font(r_title, 18.0, BLACK, bold=True)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(6)
    r_sub = p_sub.add_run(meta["subtitle"])
    _apply_run_font(r_sub, 9.5, MUTED_GRAY, italic=True)

    for block in blocks:
        if isinstance(block, HeadingBlock):
            _add_heading_docx(doc, block.text, level=block.level)
        elif isinstance(block, ParagraphBlock):
            _add_body_docx(doc, block.text, bold_prefix=block.bold_prefix)
        elif isinstance(block, BulletBlock):
            _add_bullet_docx(doc, block.bold_prefix, block.text)
        elif isinstance(block, CalloutBlock):
            _add_callout_docx(doc, block.title, block.body)
        elif isinstance(block, EquationBlock):
            p_eq = doc.add_paragraph()
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(3)
            p_eq.paragraph_format.space_after = Pt(6)
            re_eq = p_eq.add_run(block.plain_text)
            _apply_run_font(re_eq, 9.5, BLACK, italic=True)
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
    """Build the monochrome DOCX report (and export matching PDF when Word COM is available)."""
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
