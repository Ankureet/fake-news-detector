"""
6-Page Academic Research Paper PDF Generator using ReportLab.

Generates a strictly 6-page research paper PDF from the framework's
persisted metrics, audits, and visualization PNGs, authored by
Ankureet Cheema (School of Computer Science and Engineering, Lovely
Professional University).
"""

import io
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADED_MEDIA_DIR = Path(
    r"C:/Users/Hp/.gemini/antigravity/brain/900d3978-0e9d-49da-ba45-9bc0cd635267/.user_uploaded"
)
SCREENSHOT_SEARCH_DIRS = (
    PROJECT_ROOT / "paper" / "screenshots",
    UPLOADED_MEDIA_DIR,
)


def _draw_page_chrome(canvas, doc):
    """Draws consistent running header (pages 2-6) and footer (pages 1-6)."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = A4

    if page_num > 1:
        canvas.setFont("Times-Italic", 7.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(40, height - 28, "Evaluating Temporal and Cross-Domain Robustness in Fake News Detection")
        canvas.drawRightString(width - 40, height - 28, "Ankureet Cheema | LPU")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.5)
        canvas.line(40, height - 32, width - 40, height - 32)

    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.setLineWidth(0.5)
    canvas.line(40, 32, width - 40, 32)
    canvas.setFont("Times-Italic", 7.5)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawString(40, 22, "Fake News Robustness Framework (Protocols R0-R3) | /test-article")
    canvas.drawRightString(width - 40, 22, f"Page {page_num} of 6")
    canvas.restoreState()


def _safe_image(filename: str, width: float, height: float):
    """Loads a GUI screenshot preserving aspect ratio if present, otherwise returns a subtle placeholder."""
    for base_dir in SCREENSHOT_SEARCH_DIRS:
        img_path = base_dir / filename
        if img_path.exists():
            return Image(str(img_path), width=width, height=height, kind="proportional")
    return Paragraph(f"<i>[Screenshot unavailable: {filename}]</i>", getSampleStyleSheet()["Normal"])


def generate_6page_research_paper_pdf(output_path: Optional[Path] = None) -> bytes:
    """Builds and returns bytes for the strictly 6-page research paper PDF."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else str(output_path),
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    c_dark = colors.HexColor("#0f172a")
    c_accent = colors.HexColor("#4c1d95")
    c_slate = colors.HexColor("#334155")
    c_bg = colors.HexColor("#f8fafc")
    c_header_bg = colors.HexColor("#f1f5f9")
    c_border = colors.HexColor("#cbd5e1")

    s_title = ParagraphStyle(
        "PaperTitle",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=15,
        leading=18,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceAfter=5,
    )
    s_author = ParagraphStyle(
        "PaperAuthor",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13,
        alignment=TA_CENTER,
        textColor=c_dark,
    )
    s_affil = ParagraphStyle(
        "PaperAffil",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=8.8,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=c_slate,
        spaceAfter=6,
    )
    s_h1 = ParagraphStyle(
        "SecH1",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13,
        textColor=c_dark,
        spaceBefore=7,
        spaceAfter=3,
    )
    s_h2 = ParagraphStyle(
        "SecH2",
        parent=styles["Normal"],
        fontName="Times-BoldItalic",
        fontSize=9.3,
        leading=12,
        textColor=c_dark,
        spaceBefore=5,
        spaceAfter=2,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9,
        leading=11.8,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#111827"),
        spaceAfter=4,
    )
    s_bullet = ParagraphStyle(
        "BulletItem",
        parent=s_body,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=2.5,
    )
    s_abstract = ParagraphStyle(
        "Abstract",
        parent=s_body,
        fontSize=8.7,
        leading=11.4,
        leftIndent=8,
        rightIndent=8,
        spaceAfter=4,
    )
    s_eq = ParagraphStyle(
        "Equation",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceBefore=3,
        spaceAfter=4,
    )
    s_cap = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=8,
        leading=10.5,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceBefore=3,
        spaceAfter=2,
    )
    s_fig_cap = ParagraphStyle(
        "FigCap",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=7.8,
        leading=10,
        alignment=TA_JUSTIFY,
        textColor=c_slate,
        spaceBefore=2,
        spaceAfter=4,
    )
    s_th = ParagraphStyle(
        "TH",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=7.8,
        leading=9.5,
        textColor=c_dark,
    )
    s_td = ParagraphStyle(
        "TD",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=7.8,
        leading=9.5,
        textColor=colors.HexColor("#111827"),
    )
    s_ref = ParagraphStyle(
        "RefItem",
        parent=s_body,
        fontSize=8.2,
        leading=10.6,
        leftIndent=16,
        firstLineIndent=-16,
        spaceAfter=3,
    )

    def make_table(rows, col_widths):
        t = Table(rows, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), c_header_bg),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, c_dark),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, c_dark),
            ("LINEBELOW", (0, 1), (-1, -2), 0.4, c_border),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, c_dark),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    elements = []

    # =========================================================================
    # PAGE 1: Title, Author, Abstract, Introduction, Problem Formulation
    # =========================================================================
    elements.append(Paragraph(
        "A Framework for Evaluating Temporal and Cross-Domain Robustness in Fake News Detection",
        s_title,
    ))
    elements.append(Paragraph("Ankureet Cheema", s_author))
    elements.append(Paragraph(
        "School of Computer Science and Engineering<br/>"
        "Lovely Professional University<br/>"
        "Phagwara, Punjab, India<br/>"
        "Email: ankureetkaur@gmail.com",
        s_affil,
    ))
    elements.append(HRFlowable(width="100%", thickness=1.0, color=c_dark, spaceAfter=6))

    abs_table = Table([[Paragraph(
        "<b>Abstract:</b> Standard random splits often give an optimistic picture of fake news classifiers because "
        "training and test sets end up sharing speakers, near-identical wording, or coverage of the same breaking event. "
        "To measure what happens when those assumptions break, we built a reproducible evaluation framework and a Flask "
        "web application covering four split regimes (<b>R0&#8211;R3</b>) across two benchmarks: <b>LIAR</b> (12,836 "
        "political statements from PolitiFact) and <b>PHEME</b> (1,705 verified rumour source tweets from 9 crisis events "
        "between August 2014 and March 2015). Before running any classifier, the preprocessing stage applies Unicode NFKC "
        "normalization, masks links and user handles, groups duplicates with a Disjoint Set Union (DSU) structure, and "
        "audits dataset bias. That audit finds strong speaker-label dependence in LIAR (Chi-squared = 649.73, p = 4.16e-83, "
        "Cramer's V = 0.3724) along with 9 verbatim statements leaking across official splits. Using a balanced TF-IDF "
        "(unigrams and bigrams) and Logistic Regression baseline, speaker-disjoint splitting on LIAR (<b>R1</b>) lowers "
        "Macro-F1 only slightly from 0.6167 (<b>R0</b>) to 0.6124 (delta -0.0043). On PHEME, however, Macro-F1 falls from 0.8749 "
        "under random splitting (<b>R0</b>) to 0.5051 on unseen events (<b>R2</b>, delta -0.3698) and 0.4219 under chronological "
        "forward-chaining (<b>R3</b>, delta -0.4530), where Fake recall drops to 0.1097. All trained pipelines are served "
        "through a live testing page at <b>http://127.0.0.1:5000/test-article</b> that outputs a binary "
        "<b>TRUE</b> or <b>FALSE</b> classification alongside the 8 key influential n-grams.",
        s_abstract,
    )]], colWidths=[515])
    abs_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), c_bg),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, c_accent),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(abs_table)
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(
        "<b><i>Index Terms:</i></b> Fake news detection, distribution shift, temporal drift, event-disjoint splitting, "
        "lexical shortcuts, TF-IDF, Logistic Regression.",
        s_body,
    ))

    elements.append(Paragraph("I. INTRODUCTION", s_h1))
    elements.append(Paragraph(
        "Most fake news detection studies evaluate classifiers by shuffling a dataset and holding out a random 0.20 test "
        "set. That setup assumes future articles look statistically similar to the examples seen during training. In "
        "practice, misinformation detection rarely works under such tidy conditions. New speakers enter public debate, "
        "unexpected breaking events introduce unfamiliar names and hashtags, and news phrasing drifts from month to month.",
        s_body,
    ))
    elements.append(Paragraph(
        "When training and test folds share recurring politicians, repeated tweets, or coverage of the same crisis, text "
        "classifiers can score well simply by picking up topic or speaker clues instead of general signs of deception. We "
        "built this project to separate in-distribution accuracy from out-of-distribution generalization using verified, "
        "non-overlapping data partitions, and wrapped the saved models inside a Flask dashboard whose <b>/test-article</b> "
        "console lets users inspect token weights on live inputs:",
        s_body,
    ))
    elements.append(Paragraph("&#8226; Unified preprocessing across LIAR and PHEME under a 14-column schema with fixed seed 42, Unicode NFKC normalization, [URL]/[USER] masking, and DSU duplicate grouping.", s_bullet))
    elements.append(Paragraph("&#8226; Dataset quality audits checking verbatim cross-split leaks, speaker concentration (entropy, HHI, Gini), speaker-label Chi-squared tests, topic JSD, and PMI shortcut words.", s_bullet))
    elements.append(Paragraph("&#8226; Four progressively stricter split protocols (R0 random, R1 speaker-disjoint, R2 event-disjoint, and R3 chronological forward-chaining) with automated zero-overlap checks.", s_bullet))
    elements.append(Paragraph("&#8226; A live Flask interface (/test-article and /api/predict) that applies the exact training preprocessor and prints token-level weight contributions.", s_bullet))

    elements.append(Paragraph("II. PROBLEM FORMULATION &amp; SHIFT LADDER", s_h1))
    elements.append(Paragraph(
        "We treat veracity prediction as binary classification over normalized text <i>x</i> predicting <i>y</i> &#8712; {0, 1}, "
        "where 0 means <b>Real</b> and 1 means <b>Fake</b>. Because LIAR contains curated political fact-checks while PHEME "
        "contains short crisis tweets, comparing a score on LIAR directly against PHEME mixes two completely different text "
        "styles. Every performance drop is therefore measured strictly within the same dataset:",
        s_body,
    ))
    elements.append(Paragraph("RelDrop(R0 &#8594; Rk) = [ Macro-F1(R0) &#8722; Macro-F1(Rk) ] / Macro-F1(R0)   (1)", s_eq))
    elements.append(Paragraph(
        "The shift ladder tests four conditions: <b>R0 (Random Split)</b> checks standard 70/10/20 generalization after "
        "clustering exact and near-duplicates; <b>R1 (Source-Disjoint)</b> separates speakers so no politician appears in "
        "both training and evaluation; <b>R2 (Event-Disjoint)</b> holds out entire breaking events; and <b>R3 (Temporal "
        "Forward-Chaining)</b> sorts records by UTC timestamp so max(T_train) &#8804; min(T_val) and max(T_val) &#8804; min(T_test).",
        s_body,
    ))

    elements.append(PageBreak())

    # =========================================================================
    # PAGE 2: Datasets, Preprocessing & Bias Audits
    # =========================================================================
    elements.append(Paragraph("III. DATASETS, PREPROCESSING &amp; BIAS AUDIT", s_h1))
    elements.append(Paragraph("A. Benchmark Corpora and Label Mapping", s_h2))
    elements.append(Paragraph(
        "<b>LIAR (PolitiFact):</b> Holds 12,836 statements across official splits (10,269 train, 1,284 valid, 1,283 test). "
        "Using the Wang (2017) binary mapping, <i>pants-fire</i>, <i>false</i>, and <i>barely-true</i> become Fake (1), while "
        "<i>half-true</i>, <i>mostly-true</i>, and <i>true</i> become Real (0) (Train Fake proportion: 0.4379). "
        "<b>PHEME (Twitter Crisis Rumours):</b> Extracted from PHEME_veracity.tar.bz2, mapping true rumours to Real (0) and "
        "false rumours to Fake (1) while excluding non-rumours and unverified threads. That leaves <b>1,705</b> source tweets "
        "across <b>9 breaking events</b> covering 229.85 days (2014-08-09 to 2015-03-27 UTC), all with valid UTC timestamps.",
        s_body,
    ))
    elements.append(Paragraph(
        "The cleaner <i>clean_text_statement</i> in <i>src/preprocessing.py</i> converts text to Unicode NFKC form, swaps URLs "
        "for [URL] and @-mentions for [USER], and collapses extra whitespace while keeping normal punctuation intact. Before "
        "splitting, Disjoint Set Union (DSU) clustering merges 11 MinHash pairs (Jaccard &#8805; 0.80) and 26 exact duplicate "
        "rows in LIAR into <b>12,808</b> clusters, and groups 69 exact duplicate rows (32 distinct texts) in PHEME into "
        "<b>1,641</b> clusters.",
        s_body,
    ))

    elements.append(Paragraph("B. LIAR Quality &amp; Shortcut Bias Diagnostics", s_h2))
    t1_rows = [
        [Paragraph("Audit Dimension", s_th), Paragraph("Metric / Scope", s_th), Paragraph("Observed Value", s_th)],
        [Paragraph("Corpus Size", s_td), Paragraph("Official Train / Valid / Test", s_td), Paragraph("10,269 / 1,284 / 1,283 (12,836 total)", s_td)],
        [Paragraph("Duplicate Leakage", s_td), Paragraph("Within-train / Cross-split leaks", s_td), Paragraph("17 within-train / 9 leaks (5 valid, 4 test)", s_td)],
        [Paragraph("Near-Duplicates", s_td), Paragraph("5,000 evaluated (J &#8805; 0.80)", s_td), Paragraph("11 pairs (12,808 DSU clusters)", s_td)],
        [Paragraph("Metadata Missing", s_td), Paragraph("speaker_job / state_info (Train)", s_td), Paragraph("0.2826 / 0.2155 unknown ratio", s_td)],
        [Paragraph("Source Diversity", s_td), Paragraph("2,916 unique speakers", s_td), Paragraph("Entropy 9.6502b (0.8384 norm), HHI 61.87, Gini 0.6407", s_td)],
        [Paragraph("Top-3 Speakers", s_td), Paragraph("obama, trump, clinton", s_td), Paragraph("493 (0.0480), 274 (0.0267), 239 (0.0233) share", s_td)],
        [Paragraph("Source Dependence", s_td), Paragraph("97 speakers (4,686 claims)", s_td), Paragraph("Chi2 = 649.73, df = 96, p = 4.16e-83, Cramer V = 0.3724", s_td)],
        [Paragraph("Topic Shift &amp; PMI", s_td), Paragraph("142 topics JSD / 1,317 words", s_td), Paragraph("JSD = 0.0125 | Fake: ken (1.098), radical (0.985)", s_td)],
    ]
    elements.append(Paragraph("TABLE I: LIAR CORPUS QUALITY AND SHORTCUT BIAS AUDIT", s_cap))
    elements.append(make_table(t1_rows, [110, 165, 240]))
    elements.append(Spacer(1, 4))

    elements.append(Paragraph("C. Chronological Audit of PHEME Crisis Events", s_h2))
    t2_rows = [
        [Paragraph("Event Identifier", s_th), Paragraph("UTC Window", s_th), Paragraph("Total", s_th), Paragraph("Real (0)", s_th), Paragraph("Fake (1)", s_th), Paragraph("Fake Ratio", s_th)],
        [Paragraph("ferguson", s_td), Paragraph("2014-08-09 to 2014-08-15", s_td), Paragraph("18", s_td), Paragraph("10", s_td), Paragraph("8", s_td), Paragraph("0.4444", s_td)],
        [Paragraph("ebola-essien", s_td), Paragraph("2014-10-12 to 2014-10-15", s_td), Paragraph("14", s_td), Paragraph("0", s_td), Paragraph("14", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("ottawashooting", s_td), Paragraph("2014-10-22", s_td), Paragraph("401", s_td), Paragraph("329", s_td), Paragraph("72", s_td), Paragraph("0.1796", s_td)],
        [Paragraph("prince-toronto", s_td), Paragraph("2014-11-03 to 2014-11-05", s_td), Paragraph("222", s_td), Paragraph("0", s_td), Paragraph("222", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("gurlitt", s_td), Paragraph("2014-11-20 to 2014-11-24", s_td), Paragraph("59", s_td), Paragraph("59", s_td), Paragraph("0", s_td), Paragraph("0.0000", s_td)],
        [Paragraph("sydneysiege", s_td), Paragraph("2014-12-14 to 2014-12-15", s_td), Paragraph("468", s_td), Paragraph("382", s_td), Paragraph("86", s_td), Paragraph("0.1838", s_td)],
        [Paragraph("charliehebdo", s_td), Paragraph("2015-01-07 to 2015-01-09", s_td), Paragraph("309", s_td), Paragraph("193", s_td), Paragraph("116", s_td), Paragraph("0.3754", s_td)],
        [Paragraph("putinmissing", s_td), Paragraph("2015-03-13 to 2015-03-14", s_td), Paragraph("9", s_td), Paragraph("0", s_td), Paragraph("9", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("germanwings-crash", s_td), Paragraph("2015-03-24 to 2015-03-27", s_td), Paragraph("205", s_td), Paragraph("94", s_td), Paragraph("111", s_td), Paragraph("0.5415", s_td)],
    ]
    elements.append(Paragraph("TABLE II: CHRONOLOGICAL AUDIT OF PHEME EVENTS (N = 1,705)", s_cap))
    elements.append(make_table(t2_rows, [120, 155, 55, 60, 60, 65]))
    elements.append(Spacer(1, 3))
    elements.append(Paragraph(
        "Unlike LIAR, four of nine PHEME events contain only Fake or only Real examples, so crisis identity, timestamp, and class ratio are tightly tangled together.",
        s_body,
    ))

    elements.append(PageBreak())

    # =========================================================================
    # PAGE 3: Experimental Methodology (R0-R3) & Split Figures
    # =========================================================================
    elements.append(Paragraph("IV. EXPERIMENTAL METHODOLOGY (R0&#8211;R3)", s_h1))
    elements.append(Paragraph("A. Shared Model Pipeline and Tuning Protocol", s_h2))
    elements.append(Paragraph(
        "To keep comparisons fair across split protocols, all four experiments use the same scikit-learn Pipeline (seed = 42): "
        "<b>TfidfVectorizer</b> (word unigrams and bigrams (1, 2), min_df = 2, sublinear_tf = True, L2 norm) paired with "
        "<b>LogisticRegression</b> (class_weight = 'balanced', L-BFGS solver, max_iter = 1000). In each run, we sweep "
        "<i>C</i> &#8712; {0.01, 0.1, 1.0, 10.0, 100.0} on the Validation fold only, picking the value that maximizes "
        "Validation Macro-F1 before scoring once on the held-out Test fold.",
        s_body,
    ))

    elements.append(Paragraph("B. Verified Shift-Ladder Split Implementations", s_h2))
    elements.append(Paragraph("&#8226; <b>R0 (LIAR Random Baseline):</b> Re-partitions all 12,836 records by DSU duplicate cluster into 8,985 Train (0.70), 1,283 Val (0.10), and 2,568 Test (0.20) rows.", s_bullet))
    elements.append(Paragraph("&#8226; <b>R1 (LIAR Source-Disjoint):</b> Groups claims by speaker into 8,086 Train (2,293 speakers), 1,155 Val (193 speakers), and 2,311 Test (626 speakers) with verified 0 shared speakers.", s_bullet))
    elements.append(Paragraph("&#8226; <b>R2 (PHEME Event-Disjoint):</b> Places 6 events in Train (1,173 rows, 0.6880), 1 event in Val (germanwings-crash, 205 rows, 0.1202), and 2 events in Test (charliehebdo, ferguson, 327 rows, 0.1918) with 0 event overlap.", s_bullet))
    elements.append(Paragraph("&#8226; <b>R3 (PHEME Temporal Forward-Chaining):</b> Orders all 1,705 tweets by UTC timestamp into Train (1,194 rows, 0.7003, 2014-08-09 to 2015-01-07), Val (170 rows, 0.0997, Jan 07&#8211;09, charliehebdo), and Test (341 rows, 0.2000, Jan 09&#8211;Mar 27 across charliehebdo [127], germanwings-crash [205], putinmissing [9]) with 0 temporal or cluster leakage.", s_bullet))

    t3_rows = [
        [Paragraph("Regularization C", s_th), Paragraph("R0 (LIAR)", s_th), Paragraph("R1 (LIAR)", s_th), Paragraph("R2 (PHEME)", s_th), Paragraph("R3 (PHEME)", s_th)],
        [Paragraph("0.01", s_td), Paragraph("<b>0.6055*</b>", s_td), Paragraph("0.5690", s_td), Paragraph("0.3147", s_td), Paragraph("0.3436", s_td)],
        [Paragraph("0.10", s_td), Paragraph("0.5961", s_td), Paragraph("0.5715", s_td), Paragraph("0.3295", s_td), Paragraph("0.3436", s_td)],
        [Paragraph("1.00", s_td), Paragraph("0.6013", s_td), Paragraph("<b>0.5790*</b>", s_td), Paragraph("0.3742", s_td), Paragraph("0.3618", s_td)],
        [Paragraph("10.00", s_td), Paragraph("0.5925", s_td), Paragraph("0.5503", s_td), Paragraph("<b>0.3937*</b>", s_td), Paragraph("0.3646", s_td)],
        [Paragraph("100.00", s_td), Paragraph("0.5787", s_td), Paragraph("0.5391", s_td), Paragraph("0.3758", s_td), Paragraph("<b>0.3801*</b>", s_td)],
    ]
    elements.append(Paragraph("TABLE III: VALIDATION MACRO-F1 GRID SEARCH (*SELECTED)", s_cap))
    elements.append(make_table(t3_rows, [115, 100, 100, 100, 100]))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph("V. EMPIRICAL RESULTS &amp; DEGRADATION ANALYSIS", s_h1))
    elements.append(Paragraph(
        "Table IV summarizes test-set results across R0&#8211;R3 alongside the PHEME R0 stratified reference (Macro-F1 = 0.8749). "
        "Table V (on Page 4) breaks those predictions down by class and confusion matrix count.",
        s_body,
    ))

    t4_rows = [
        [Paragraph("Protocol (Dataset)", s_th), Paragraph("C", s_th), Paragraph("Macro-F1", s_th), Paragraph("Accuracy", s_th), Paragraph("FPR", s_th), Paragraph("Drop Ratio / Delta vs R0", s_th)],
        [Paragraph("R0: Random Split (LIAR)", s_td), Paragraph("0.01", s_td), Paragraph("<b>0.6167</b>", s_td), Paragraph("0.6188", s_td), Paragraph("0.3865", s_td), Paragraph("Baseline", s_td)],
        [Paragraph("R1: Source-Disjoint (LIAR)", s_td), Paragraph("1.00", s_td), Paragraph("<b>0.6124</b>", s_td), Paragraph("0.6170", s_td), Paragraph("0.3341", s_td), Paragraph("-0.0070 (-0.0043)", s_td)],
        [Paragraph("R0: Random Split (PHEME)*", s_td), Paragraph("10.00", s_td), Paragraph("<b>0.8749</b>", s_td), Paragraph("0.8856", s_td), Paragraph("0.0980", s_td), Paragraph("Baseline", s_td)],
        [Paragraph("R2: Event-Disjoint (PHEME)", s_td), Paragraph("10.00", s_td), Paragraph("<b>0.5051</b>", s_td), Paragraph("0.5933", s_td), Paragraph("0.1823", s_td), Paragraph("<b>-0.4227</b> (-0.3698)", s_td)],
        [Paragraph("R3: Temporal (PHEME)", s_td), Paragraph("100.00", s_td), Paragraph("<b>0.4219</b>", s_td), Paragraph("0.5279", s_td), Paragraph("0.1237", s_td), Paragraph("<b>-0.5178</b> (-0.4530)", s_td)],
    ]
    elements.append(Paragraph("TABLE IV: HELD-OUT TEST PERFORMANCE &amp; INTRA-DATASET DEGRADATION", s_cap))
    elements.append(make_table(t4_rows, [145, 45, 65, 65, 55, 140]))

    elements.append(PageBreak())

    # =========================================================================
    # PAGE 4: Class Breakdown, Analysis & Live GUI Screenshot (Fig. 1)
    # =========================================================================
    t5_rows = [
        [Paragraph("Exp.", s_th), Paragraph("Class (Support)", s_th), Paragraph("Prec.", s_th), Paragraph("Rec.", s_th), Paragraph("F1", s_th), Paragraph("TN / FP | FN / TP", s_th)],
        [Paragraph("R0", s_td), Paragraph("Real (1,449) / Fake (1,119)", s_td), Paragraph("0.68 / 0.56", s_td), Paragraph("0.61 / 0.63", s_td), Paragraph("0.64 / 0.59", s_td), Paragraph("889 / 560 | 419 / 700", s_td)],
        [Paragraph("R1", s_td), Paragraph("Real (1,260) / Fake (1,051)", s_td), Paragraph("0.64 / 0.58", s_td), Paragraph("0.67 / 0.56", s_td), Paragraph("0.65 / 0.57", s_td), Paragraph("839 / 421 | 464 / 587", s_td)],
        [Paragraph("R2", s_td), Paragraph("Real (203) / Fake (124)", s_td), Paragraph("0.63 / 0.43", s_td), Paragraph("0.82 / <b>0.23</b>", s_td), Paragraph("0.71 / 0.30", s_td), Paragraph("166 / 37 | 96 / 28", s_td)],
        [Paragraph("R3", s_td), Paragraph("Real (186) / Fake (155)", s_td), Paragraph("0.54 / 0.43", s_td), Paragraph("0.88 / <b>0.11</b>", s_td), Paragraph("0.67 / 0.17", s_td), Paragraph("163 / 23 | 138 / 17", s_td)],
    ]
    elements.append(Paragraph("TABLE V: CLASS-WISE BREAKDOWN &amp; CONFUSION MATRIX COUNTS", s_cap))
    elements.append(make_table(t5_rows, [35, 150, 75, 75, 75, 105]))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph(
        "<b>Source Stability (LIAR R0 &#8594; R1):</b> Removing speaker overlap lowers Macro-F1 by only 0.0043 (rel. drop 0.0070) "
        "because the model sees only cleaned statement text and not speaker metadata. <b>Event &amp; Temporal Drop (PHEME "
        "R0 &#8594; R2 &#8594; R3):</b> IID accuracy (0.8856) drops sharply on unseen events (-0.3698 Macro-F1, ratio 0.4227) and future "
        "chronological windows (-0.4530 Macro-F1, ratio 0.5178; -0.1647 below R2), with Fake recall hitting <b>0.1097</b> (138 of 155 "
        "future false rumours missed) due to new event names such as the March 2015 Germanwings crash.",
        s_body,
    ))
    elements.append(Spacer(1, 8))

    fig1_block = Table([
        [_safe_image("media_1796678767241_7b7de7d1.jpg", 495, 278)],
        [Paragraph(
            "<b>Fig. 1.</b> Live <i>/test-article</i> Flask dashboard verification showing a real parliamentary news excerpt "
            "classified under the Combined Robust Veracity Model (LIAR + PHEME) as <b>TRUE</b>.",
            s_fig_cap,
        )],
    ], colWidths=[510])
    fig1_block.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    elements.append(fig1_block)

    elements.append(PageBreak())

    # =========================================================================
    # PAGE 5: Interactive System & /test-article Console (Fig. 2)
    # =========================================================================
    elements.append(Paragraph("VI. INTERACTIVE SYSTEM &amp; /TEST-ARTICLE CONSOLE", s_h1))
    elements.append(Paragraph(
        "To make the audit metrics and saved models easy to inspect without editing code, we built a Flask web interface "
        "(<i>app.py</i>) backed by live file loaders (<i>gui/data_loader.py</i>), a background job manager (<i>gui/runner.py</i>), "
        "ReportLab PDF exports (<i>gui/report_gen.py</i>), and an interactive testing page at "
        "<b>http://127.0.0.1:5000/test-article</b> (<i>gui/predictor.py</i>), as shown in Fig. 1 and Fig. 2.",
        s_body,
    ))

    t6_rows = [
        [Paragraph("Route / Endpoint", s_th), Paragraph("Module", s_th), Paragraph("Primary Functionality", s_th)],
        [Paragraph("/, /overview, /comparison", s_td), Paragraph("data_loader", s_td), Paragraph("R0&#8211;R3 summary cards, overlap checks, intra-dataset tables", s_td)],
        [Paragraph("/audit, /experiment/&lt;exp_id&gt;", s_td), Paragraph("data_loader", s_td), Paragraph("Bias audits, C-grid tuning, confusion matrices &amp; R3 timeline", s_td)],
        [Paragraph("/api/experiments/run/&lt;exp_id&gt;", s_td), Paragraph("runner", s_td), Paragraph("Whitelisted, threading.Lock()-guarded background execution", s_td)],
        [Paragraph("/download/pdf-report, /reports", s_td), Paragraph("report_gen", s_td), Paragraph("ReportLab PDF export &amp; metrics/CSV/PNG download center", s_td)],
        [Paragraph("/test-article, /api/predict", s_td), Paragraph("predictor", s_td), Paragraph("Live TRUE/FALSE classification &amp; top-8 n-grams", s_td)],
    ]
    elements.append(Paragraph("TABLE VI: CORE FLASK APPLICATION ROUTES &amp; CAPABILITIES", s_cap))
    elements.append(make_table(t6_rows, [155, 85, 275]))
    elements.append(Spacer(1, 5))

    elements.append(Paragraph("A. Matching Training Preprocessing and Token Weights on /test-article", s_h2))
    elements.append(Paragraph(
        "Every pasted article or uploaded .txt file (UTF-8 with Latin-1 fallback; at least 10 characters and 3 alphabetic words) "
        "submitted to <b>/test-article</b> runs through the exact <i>clean_text_statement</i> normalizer used during training before "
        "calling the <b>Combined Robust Veracity Model</b> (default, C = 2.0) or any of the four cached .joblib models: "
        "<b>R0 Random</b> (C = 0.01), <b>R1 Source-Disjoint</b> (C = 1.0), <b>R2 Event-Disjoint</b> (C = 10.0), or <b>R3 Temporal</b> "
        "(C = 100.0). The predictor outputs a binary <b>TRUE</b> or <b>FALSE</b> decision and ranks the <b>8 highest-magnitude n-grams</b> by |w_i|:",
        s_body,
    ))
    elements.append(Paragraph("w_i = beta_i * TF-IDF(t_i, x),   w_i &gt; 0 =&gt; Fake (1),   w_i &lt; 0 =&gt; Real (0)   (2)", s_eq))
    elements.append(Paragraph(
        "Four verified sample buttons (Real/Fake Claim on LIAR and Real/Fake Breaking Tweet on PHEME), an expandable cleaned-text "
        "preview, a 10-entry session log, and a disclaimer remind users that predictions reflect statistical patterns rather than "
        "factual verification.",
        s_body,
    ))
    elements.append(Spacer(1, 6))

    fig2_block = Table([
        [_safe_image("media_1796678767239_bb836bea.jpg", 480, 250)],
        [Paragraph(
            "<b>Fig. 2.</b> Detailed forensic breakdown in <i>/test-article</i> showing the four verified sample buttons, "
            ".txt upload, R0&#8211;R3 stress-test trigger, Top-8 influential n-gram contributions (supporting TRUE vs. FALSE), "
            "and the Inference Mechanism explanation box.",
            s_fig_cap,
        )],
    ], colWidths=[510])
    fig2_block.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    elements.append(fig2_block)

    elements.append(PageBreak())

    # =========================================================================
    # PAGE 6: Discussion, Limitations, Conclusion & References
    # =========================================================================
    elements.append(Paragraph("VII. DISCUSSION, LIMITATIONS &amp; FUTURE WORK", s_h1))
    elements.append(Paragraph("A. What the Degradation Numbers Mean", s_h2))
    elements.append(Paragraph(
        "The PHEME experiments show how misleading a random-split score can be. In R3, Real recall stays at 0.8763 while "
        "Fake recall drops to 0.1097. Because words from a new breaking event lack positive Fake coefficients from the past, "
        "the linear boundary defaults to Real and lets 138 of 155 future false rumours slip through. Furthermore, R3 "
        "chronological splitting captures both time drift and unseen-event shift together, and four of nine PHEME events "
        "contain only Fake or only Real examples.",
        s_body,
    ))
    elements.append(Paragraph("B. Next Steps Beyond R3", s_h2))
    elements.append(Paragraph(
        "Future work covers four additions beyond R0&#8211;R3: implementing <b>R4 cross-dataset transfer</b> (training on LIAR "
        "and testing zero-shot on PHEME and FakeNewsNet), evaluating fine-tuned transformer encoders (BERT/RoBERTa) under "
        "the exact same zero-overlap splits, testing entity-masking to curb event memorization, and pairing statistical "
        "predictions in /test-article with retrieval-based evidence checks.",
        s_body,
    ))

    elements.append(Paragraph("VIII. CONCLUSION", s_h1))
    elements.append(Paragraph(
        "We built an audit-first robustness framework and interactive Flask verification tool across 12,836 LIAR claims and "
        "1,705 timestamped PHEME rumours. Running the same TF-IDF + Logistic Regression pipeline across the R0&#8211;R3 shift "
        "ladder shows that high IID accuracy (0.8856 on PHEME) drops sharply on unseen events (Macro-F1 delta -0.3698) and future "
        "timelines (Macro-F1 delta -0.4530, 0.1097 Fake recall). Combining overlap-verified splits, bias audits, and live token "
        "inspection at <b>http://127.0.0.1:5000/test-article</b> gives researchers a practical way to see both what a "
        "model scores and why it fails under shift.",
        s_body,
    ))

    elements.append(Paragraph("REFERENCES", s_h1))
    refs = [
        "[1] W. Y. Wang, \"Liar, liar pants on fire: A new benchmark dataset for fake news detection,\" in <i>Proc. 55th Annu. Meeting Assoc. Comput. Linguist. (ACL)</i>, vol. 2, pp. 422&#8211;426, 2017.",
        "[2] A. Zubiaga, M. Liakata, R. Procter, G. Wong Sak Hoi, and P. Tolmie, \"Analysing how people orient to and spread rumours in social media by looking at conversational threads,\" <i>PLoS ONE</i>, vol. 11, no. 3, e0150989, 2016.",
        "[3] E. Kochkina, M. Liakata, and A. Zubiaga, \"All-in-one: Multi-task learning for rumour verification,\" in <i>Proc. 27th Int. Conf. Comput. Linguist. (COLING)</i>, pp. 3402&#8211;3413, 2018.",
        "[4] R. Geirhos et al., \"Shortcut learning in deep neural networks,\" <i>Nature Machine Intelligence</i>, vol. 2, no. 11, pp. 665&#8211;673, 2020.",
        "[5] P. W. Koh et al., \"WILDS: A benchmark of in-the-wild distribution shifts,\" in <i>Proc. 38th Int. Conf. Mach. Learn. (ICML)</i>, PMLR 139, pp. 5637&#8211;5664, 2021.",
        "[6] T. Schuster, D. Shah, Y. J. S. Yeo, D. Filizzola, E. Santus, and R. Barzilay, \"Towards debiasing fact verification models,\" in <i>Proc. EMNLP</i>, pp. 3419&#8211;3425, 2019.",
        "[7] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825&#8211;2830, 2011.",
        "[8] A. Cheema, \"Fake News Robustness Framework &amp; Interactive Flask Inference Console (app.py, gui/predictor.py, results/metrics/),\" Lovely Professional University, 2026.",
    ]
    for r in refs:
        elements.append(Paragraph(r, s_ref))

    doc.build(elements, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)

    if output_path is not None:
        return output_path.read_bytes()

    buffer.seek(0)
    return buffer.getvalue()
