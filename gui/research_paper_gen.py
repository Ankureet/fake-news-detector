"""
6-Page Academic Research Paper Generators (ReportLab PDF, Word MHTML .doc, and RTF).

Generates a strictly 6-page research paper from the framework's persisted metrics,
audits, and live GUI verification screenshots, authored by Ankureet Cheema
(School of Computer Science and Engineering, Lovely Professional University).
"""

import base64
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
    r"C:/Users/Hp/.gemini/antigravity/brain/41313f70-1862-4cca-aff1-8ba2c86553d7/.user_uploaded"
)
SCREENSHOT_SEARCH_DIRS = (
    PROJECT_ROOT / "paper" / "screenshots",
    UPLOADED_MEDIA_DIR,
)


def _find_screenshot(filename: str) -> Optional[Path]:
    """Locates a GUI screenshot file across configured search directories."""
    for base_dir in SCREENSHOT_SEARCH_DIRS:
        img_path = base_dir / filename
        if img_path.exists():
            return img_path
    return None


def _detect_image_info(raw: bytes) -> tuple[str, int, int]:
    """Detects image format ('png' or 'jpeg') and (width, height) from magic bytes."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        w = int.from_bytes(raw[16:20], "big")
        h = int.from_bytes(raw[20:24], "big")
        if w > 0 and h > 0:
            return ("png", w, h)
        return ("png", 1000, 560)

    if len(raw) >= 4 and raw[0] == 0xFF and raw[1] == 0xD8:
        i = 2
        n = len(raw)
        sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while i < n:
            while i < n and raw[i] != 0xFF:
                i += 1
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw[i]
            i += 1
            if marker in (0x01, 0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 1 >= n:
                break
            seg_len = int.from_bytes(raw[i:i + 2], "big")
            if marker in sof_markers and i + 7 <= n:
                h = int.from_bytes(raw[i + 3:i + 5], "big")
                w = int.from_bytes(raw[i + 5:i + 7], "big")
                if w > 0 and h > 0:
                    return ("jpeg", w, h)
            i += max(2, seg_len)
        return ("jpeg", 1000, 560)

    return ("jpeg", 1000, 560)


def _jpeg_dimensions(raw: bytes) -> tuple[int, int]:
    """Backwards-compatible pixel dimension helper."""
    _, w, h = _detect_image_info(raw)
    return (w, h)


def _draw_page_chrome(canvas, doc):
    """Draws consistent running header (pages 2+) and footer on every page."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = A4

    if page_num > 1:
        canvas.setFont("Times-Italic", 7.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(
            36,
            height - 23,
            "A Robustness Evaluation and Evidence-Based Four-Class Verification Framework for Fake News Detection",
        )
        canvas.drawRightString(width - 36, height - 23, "Ankureet Cheema | LPU")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.5)
        canvas.line(36, height - 27, width - 36, height - 27)

    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.setLineWidth(0.5)
    canvas.line(36, 26, width - 36, 26)
    canvas.setFont("Times-Italic", 7.5)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawString(36, 16, "Fake News Robustness Framework (Protocols R0-R3) | /test-article")
    canvas.drawRightString(width - 36, 16, f"Page {page_num} of 6")
    canvas.restoreState()


def _safe_image(filename: str, width: float, height: float):
    """Loads a GUI screenshot preserving aspect ratio if present, otherwise returns a subtle placeholder."""
    img_path = _find_screenshot(filename)
    if img_path is not None:
        try:
            return Image(str(img_path), width=width, height=height, kind="proportional")
        except Exception as exc:
            return Paragraph(
                f"<i>[Screenshot could not be decoded ({filename}): {exc}]</i>",
                getSampleStyleSheet()["Normal"],
            )
    return Paragraph(f"<i>[Screenshot unavailable: {filename}]</i>", getSampleStyleSheet()["Normal"])


def generate_6page_research_paper_pdf(output_path: Optional[Path] = None) -> bytes:
    """Builds and returns bytes for the strictly 6-page balanced research paper PDF."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else str(output_path),
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=34,
        bottomMargin=32,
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
        fontSize=15.0,
        leading=18.0,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceAfter=3,
    )
    s_author = ParagraphStyle(
        "PaperAuthor",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13.0,
        alignment=TA_CENTER,
        textColor=c_dark,
    )
    s_affil = ParagraphStyle(
        "PaperAffil",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=8.6,
        leading=11.0,
        alignment=TA_CENTER,
        textColor=c_slate,
        spaceAfter=4,
    )
    s_h1 = ParagraphStyle(
        "SecH1",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=11.0,
        leading=13.5,
        textColor=c_dark,
        spaceBefore=7,
        spaceAfter=2.5,
        keepWithNext=True,
    )
    s_h2 = ParagraphStyle(
        "SecH2",
        parent=styles["Normal"],
        fontName="Times-BoldItalic",
        fontSize=9.8,
        leading=12.0,
        textColor=c_dark,
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=12.4,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#111827"),
        spaceAfter=3.8,
    )
    s_bullet = ParagraphStyle(
        "BulletItem",
        parent=s_body,
        alignment=0,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=2.5,
    )
    s_abstract = ParagraphStyle(
        "Abstract",
        parent=s_body,
        fontSize=9.1,
        leading=11.9,
        leftIndent=6,
        rightIndent=6,
        spaceAfter=2.5,
    )
    s_eq = ParagraphStyle(
        "Equation",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=9.5,
        leading=12.2,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceBefore=2.5,
        spaceAfter=3.5,
    )
    s_cap = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=8.4,
        leading=10.5,
        alignment=TA_CENTER,
        textColor=c_dark,
        spaceBefore=4,
        spaceAfter=2,
        keepWithNext=True,
    )
    s_note = ParagraphStyle(
        "TableNote",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=8.0,
        leading=10.2,
        alignment=0,
        textColor=c_slate,
        spaceBefore=2,
        spaceAfter=3.5,
    )
    s_fig_cap = ParagraphStyle(
        "FigCap",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.4,
        leading=10.8,
        alignment=TA_JUSTIFY,
        textColor=c_slate,
        spaceBefore=3,
        spaceAfter=4,
    )
    s_th = ParagraphStyle(
        "TH",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=8.4,
        leading=10.2,
        textColor=c_dark,
    )
    s_td = ParagraphStyle(
        "TD",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.4,
        leading=10.2,
        textColor=colors.HexColor("#111827"),
    )
    s_ref = ParagraphStyle(
        "RefItem",
        parent=s_body,
        alignment=0,
        fontSize=8.3,
        leading=10.8,
        leftIndent=15,
        firstLineIndent=-15,
        spaceAfter=2.2,
    )

    def make_table(rows, col_widths, highlight_last: bool = False):
        t = Table(rows, colWidths=col_widths)
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), c_header_bg),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, c_dark),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, c_dark),
            ("LINEBELOW", (0, 1), (-1, -2), 0.4, c_border),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, c_dark),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
        if highlight_last:
            cmds.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f5f3ff")))
        t.setStyle(TableStyle(cmds))
        return t

    elements = []

    # =========================================================================
    # PAGE 1: Header, Abstract, Keywords, Sec I, Sec II
    # =========================================================================
    elements.append(Paragraph(
        "A Robustness Evaluation and Evidence-Based Four-Class Verification Framework for Fake News Detection",
        s_title,
    ))
    elements.append(Paragraph("Ankureet Cheema", s_author))
    elements.append(Paragraph(
        "School of Computer Science and Engineering &bull; Lovely Professional University, Phagwara, Punjab, India &bull; ankureetkaur@gmail.com",
        s_affil,
    ))
    elements.append(HRFlowable(width="100%", thickness=1.0, color=c_dark, spaceAfter=4))

    abs_table = Table([[Paragraph(
        "<b>Abstract:</b> Fake news classifiers often appear strong when examples from one combined pool are split at random "
        "for testing, yet their reliability collapses once deployed on unfamiliar stories. Sharing speakers or breaking-news "
        "threads across training and evaluation lets text models lean on familiar names and topic clues instead of spotting "
        "false claims. We designed a structured evaluation suite and a companion Flask web application to measure how sharply "
        "accuracy falls once those easy shortcuts are blocked across four data splits (<b>R0&#8211;R3</b>). Experiments cover two "
        "benchmark collections: <b>LIAR</b> (12,836 short PolitiFact claims) and <b>PHEME</b> (1,705 annotated tweets spanning "
        "nine breaking incidents between August 2014 and March 2015). Before model fitting, a unified preprocessing routine "
        "normalizes Unicode, expands shortened negatives so negation words stay visible, masks URLs and mentions, groups "
        "duplicate phrasing together, and checks for source skew. This check uncovered nine identical LIAR statements crossing "
        "split lines alongside heavy concentration on recurring public figures. On a standard TF-IDF and Logistic Regression "
        "model, isolating speakers in LIAR (<b>R1</b>) leaves Macro-F1 nearly unchanged (0.6167 down to 0.6124). Under PHEME "
        "event holdout (<b>R2</b>) and forward time ordering (<b>R3</b>), however, random-split performance at 0.8749 plunges to "
        "0.5051 and 0.4219, with fake recall dropping to 0.1097. Since historical word frequencies alone cannot verify current "
        "events or spot tampered reports, the interactive console at <b>/test-article</b> pairs a calibrated multi-domain "
        "ensemble (0.7027 validation Macro-F1) with live publisher checks and side-by-side comparison to emit one of four "
        "clear decisions: <b>TRUE</b>, <b>FALSE</b>, <b>MANIPULATED</b>, or <b>UNVERIFIED</b>.",
        s_abstract,
    )]], colWidths=[520])
    abs_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), c_bg),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, c_accent),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(abs_table)
    elements.append(Spacer(1, 3))
    elements.append(Paragraph(
        "<b><i>Keywords:</i></b> fake news verification, distribution shift, temporal evaluation, unseen events, "
        "evidence matching, tampered articles, TF-IDF.",
        s_body,
    ))

    elements.append(Paragraph("I. INTRODUCTION", s_h1))
    elements.append(Paragraph(
        "Standard practice in automated fact checking gathers labeled posts into a single table, draws a random twenty-percent "
        "holdout, and treats the resulting score as proof of real-world readiness. That shortcut rests on an unrealistic premise: "
        "that next month's newsroom copy and social chatter will mirror yesterday's wording. Everyday reporting shifts rapidly "
        "as public officials change, unexpected disasters introduce unfamiliar locations, and online rumors mutate over hours.",
        s_body,
    ))
    elements.append(Paragraph(
        "When both training and evaluation sets contain claims by the same speaker or posts written during the same ongoing "
        "crisis, statistical learners can memorize recurring nouns, personal names, or local jargon rather than truthful "
        "structure [4], [5]. Furthermore, static models trained on archival corpora face two practical blind spots when users "
        "check breaking items: they cannot inspect live news wires to verify whether a reported event occurred, and they cannot "
        "separate an authentic story from an edited clone in which a single number, location, year, or quotation was reversed. "
        "This work addresses both the measurement gap and the verification gap through four engineering components [8]:",
        s_body,
    ))
    elements.append(Paragraph("1. <b>Unified ingestion &amp; cleanup:</b> LIAR and PHEME records map to one 14-column schema (seed 42); Unicode anomalies are fixed, contractions such as didn't become did not, links and handles become [URL] and [USER], and matching phrasing clusters together via Disjoint Set Union.", s_bullet))
    elements.append(Paragraph("2. <b>Dataset bias diagnostics:</b> Audit scripts track duplicate crossover across folds, measure speaker skew (entropy, HHI, Gini, Chi2, Cramer's V), check topic shift, and rank skewed unigrams.", s_bullet))
    elements.append(Paragraph("3. <b>Progressive split protocols (R0&#8211;R3):</b> Four partitioning levels escalate from clustered random (R0) to disjoint speakers (R1), unseen crises (R2), and strict chronology (R3), each verified leak-free.", s_bullet))
    elements.append(Paragraph("4. <b>Four-class live console (/test-article):</b> A Flask app merges Combined Robust v3 with online publisher lookup and reference comparison to output TRUE, FALSE, MANIPULATED, or UNVERIFIED.", s_bullet))

    elements.append(Paragraph("II. PROBLEM FORMULATION &amp; STRESS LADDER", s_h1))
    elements.append(Paragraph(
        "Every item in our R0&#8211;R3 experiments is cast as binary classification after cleaning, assigning 0 to <i>Real</i> "
        "and 1 to <i>Fake</i>. Because LIAR collects political talking points while PHEME gathers eyewitness tweets, comparing "
        "raw F1 values between those two corpora mixes domain difficulty with model failure. We quantify robustness inside each "
        "dataset by measuring how sharply scores fall relative to its own random-split baseline:",
        s_body,
    ))
    elements.append(Paragraph("Relative Drop = (R0 Score &#8722; Rk Score) / R0 Score     (1)", s_eq))
    elements.append(Paragraph(
        "The four protocols raise difficulty one barrier at a time: <b>R0 (Clustered Random)</b> creates a 70/10/20 split without "
        "dividing duplicate clusters; <b>R1 (Disjoint Speakers)</b> ensures zero speaker names cross partitions; <b>R2 (Disjoint "
        "Events)</b> withholds complete crisis incidents from training; and <b>R3 (Chronological)</b> keeps training posts strictly "
        "older than validation, which predates test posts. In the console, binary probabilities feed four clear outcomes: TRUE, "
        "FALSE, MANIPULATED, and UNVERIFIED.",
        s_body,
    ))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 2: Sec III (A, B, C, Table I, D, Table II)
    # =========================================================================
    elements.append(Paragraph("III. DATASETS, PREPROCESSING &amp; BIAS AUDITS", s_h1))
    elements.append(Paragraph("A. Harmonized Benchmark Collections", s_h2))
    elements.append(Paragraph(
        "Both corpora map to identical 14-column tables in <i>src/config.py</i> with seed 42. <b>LIAR (PolitiFact claims)</b> holds "
        "<b>12,836</b> political statements across 10,269 training, 1,284 validation, and 1,283 test rows [1]; mapping pants-fire, "
        "false, and barely-true to <b>Fake (1)</b> vs. half-true, mostly-true, and true to <b>Real (0)</b> yields Fake shares of "
        "0.4379 (train), 0.4798 (valid), and 0.4334 (test). <b>PHEME (Crisis tweets)</b> unpacks from PHEME_veracity.tar.bz2 "
        "after omitting unverified rumors and non-rumors [2], [3], retaining <b>1,705</b> source tweets from <b>9 news incidents</b> "
        "spanning 229.85 days (9 Aug 2014 23:47:46 to 27 Mar 2015 20:17:38 UTC) with intact UTC timestamps.",
        s_body,
    ))
    elements.append(Paragraph("B. Text Normalization &amp; Duplicate Clustering", s_h2))
    elements.append(Paragraph(
        "<i>clean_text_statement</i> in <i>src/preprocessing.py</i> repairs Unicode strings, expands short negations such as "
        "didn't to did not so negation survives tokenization, replaces web links and @handles with [URL] and [USER], and removes "
        "extra spaces while leaving punctuation untouched. Before splitting, Disjoint Set Union merges exact matches and 11 "
        "near-identical LIAR pairs (Jaccard similarity &ge; 0.80) into <b>12,808</b> clusters; across PHEME, 69 duplicate posts "
        "(32 distinct texts) map into <b>1,641</b> clusters.",
        s_body,
    ))
    elements.append(Paragraph("C. LIAR Leakage &amp; Speaker Concentration", s_h2))
    elements.append(Paragraph(
        "Diagnostic scripts (Table I) flagged 17 repeated statements inside LIAR training plus <b>9 exact leaks</b> crossing splits "
        "(5 validation, 4 test). Cluster-level R0 re-splitting prevents memorized claims from inflating baseline accuracy. Meanwhile, "
        "speaker job is missing in 28.26% of training rows and home state in 21.55%, whereas every assertion and verdict is filled. "
        "Training spans 2,916 speakers (9.6502 bits entropy, Gini 0.6407), led by Barack Obama (493), Donald Trump (274), and "
        "Hillary Clinton (239). Across the top 97 speakers (4,686 rows), speaker identity correlates with truth label (Chi2 = "
        "649.73, p = 4.16e-83, Cramer's V = 0.3724) [6]. Across 142 topics, class distributions barely differ (JSD = 0.0125), "
        "though unigrams such as ken (1.0979), radical (0.9845), and benghazi (0.8829) skew Fake while twenty (0.8309) and "
        "decades (0.7667) lean Real.",
        s_body,
    ))

    t1_rows = [
        [Paragraph("Audit Dimension", s_th), Paragraph("Metric / Scope", s_th), Paragraph("Observed Value", s_th)],
        [Paragraph("Corpus Volume", s_td), Paragraph("Official Train / Valid / Test", s_td), Paragraph("10,269 / 1,284 / 1,283 (12,836 total)", s_td)],
        [Paragraph("Duplicate Leakage", s_td), Paragraph("Within-train / Cross-split leaks", s_td), Paragraph("17 within-train / 9 leaks (5 val, 4 test)", s_td)],
        [Paragraph("Near-Duplicates", s_td), Paragraph("Sampled 5,000 claims (Jaccard >= 0.80)", s_td), Paragraph("11 pairs (12,808 DSU clusters)", s_td)],
        [Paragraph("Metadata Gaps", s_td), Paragraph("Missing speaker_job / state_info (Train)", s_td), Paragraph("28.26% / 21.55% unknown", s_td)],
        [Paragraph("Speaker Spread", s_td), Paragraph("2,916 speakers (Entropy / HHI / Gini)", s_td), Paragraph("9.6502 bits (0.8384 norm) / HHI 61.87 / Gini 0.6407", s_td)],
        [Paragraph("Speaker-Label Link", s_td), Paragraph("Top 97 active speakers (4,686 claims)", s_td), Paragraph("Chi2 = 649.73, p = 4.16e-83, Cramer V = 0.3724", s_td)],
        [Paragraph("Topic &amp; Word PMI", s_td), Paragraph("142 topics JSD / 1,317 unigrams", s_td), Paragraph("JSD = 0.0125 | Fake: ken 1.098; Real: twenty 0.831", s_td)],
    ]
    elements.append(Paragraph("TABLE I: LIAR CORPUS AUDIT &amp; BIAS DIAGNOSTICS", s_cap))
    elements.append(make_table(t1_rows, [115, 175, 230]))

    elements.append(Paragraph("D. PHEME Event Timelines &amp; Class Skew", s_h2))
    elements.append(Paragraph(
        "Table II orders all nine PHEME news incidents chronologically. Three events contain solely Fake tweets (ebola-essien, "
        "prince-toronto, putinmissing), one holds solely Real tweets (gurlitt), and sydneysiege carries 18.38% Fake. Because each "
        "story unfolds in a narrow UTC window, incident terms, timestamps, and truth ratios become tightly locked together.",
        s_body,
    ))
    t2_rows = [
        [Paragraph("Event Identifier", s_th), Paragraph("UTC Window", s_th), Paragraph("Total", s_th), Paragraph("Real (0)", s_th), Paragraph("Fake (1)", s_th), Paragraph("Fake Ratio", s_th)],
        [Paragraph("ferguson", s_td), Paragraph("2014-08-09 to 08-15", s_td), Paragraph("18", s_td), Paragraph("10", s_td), Paragraph("8", s_td), Paragraph("0.4444", s_td)],
        [Paragraph("ebola-essien", s_td), Paragraph("2014-10-12 to 10-15", s_td), Paragraph("14", s_td), Paragraph("0", s_td), Paragraph("14", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("ottawashooting", s_td), Paragraph("2014-10-22", s_td), Paragraph("401", s_td), Paragraph("329", s_td), Paragraph("72", s_td), Paragraph("0.1796", s_td)],
        [Paragraph("prince-toronto", s_td), Paragraph("2014-11-03 to 11-05", s_td), Paragraph("222", s_td), Paragraph("0", s_td), Paragraph("222", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("gurlitt", s_td), Paragraph("2014-11-20 to 11-24", s_td), Paragraph("59", s_td), Paragraph("59", s_td), Paragraph("0", s_td), Paragraph("0.0000", s_td)],
        [Paragraph("sydneysiege", s_td), Paragraph("2014-12-14 to 12-15", s_td), Paragraph("468", s_td), Paragraph("382", s_td), Paragraph("86", s_td), Paragraph("0.1838", s_td)],
        [Paragraph("charliehebdo", s_td), Paragraph("2015-01-07 to 01-09", s_td), Paragraph("309", s_td), Paragraph("193", s_td), Paragraph("116", s_td), Paragraph("0.3754", s_td)],
        [Paragraph("putinmissing", s_td), Paragraph("2015-03-13 to 03-14", s_td), Paragraph("9", s_td), Paragraph("0", s_td), Paragraph("9", s_td), Paragraph("1.0000", s_td)],
        [Paragraph("germanwings-crash", s_td), Paragraph("2015-03-24 to 03-27", s_td), Paragraph("205", s_td), Paragraph("94", s_td), Paragraph("111", s_td), Paragraph("0.5415", s_td)],
    ]
    elements.append(Paragraph("TABLE II: CHRONOLOGICAL AUDIT OF PHEME EVENTS (N = 1,705)", s_cap))
    elements.append(make_table(t2_rows, [120, 145, 58, 65, 65, 67]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 3: Sec IV, Table III, Table VI, Sec V intro, Table IV
    # =========================================================================
    elements.append(Paragraph("IV. EXPERIMENTAL SETUP (R0&#8211;R3)", s_h1))
    elements.append(Paragraph("A. Fixed Model Pipeline &amp; Hyperparameter Tuning", s_h2))
    elements.append(Paragraph(
        "To attribute accuracy swings strictly to data partitioning rather than algorithm switching, all four protocols evaluate the "
        "identical scikit-learn <i>Pipeline</i> (<i>src/models_lr.py</i>) [7]: unigram and bigram TF-IDF filtering out terms below "
        "min_df = 2 with sublinear scaling and L2 normalization, followed by Logistic Regression (balanced class weights, L-BFGS, "
        "up to 1,000 iterations, seed 42). Each run sweeps five regularization values C &#8712; {0.01, 0.1, 1.0, 10.0, 100.0} on "
        "validation, freezes the top Macro-F1 model, and scores held-out test records once.",
        s_body,
    ))
    elements.append(Paragraph("B. Verified Leak-Free Split Boundaries", s_h2))
    elements.append(Paragraph("&#8226; <b>R0 (LIAR clustered random):</b> Re-partitions all 12,836 records by duplicate cluster into 8,985 training (0.70), 1,283 validation (0.10), and 2,568 test (0.20) rows.", s_bullet))
    elements.append(Paragraph("&#8226; <b>R1 (LIAR disjoint speakers):</b> Assigns complete speaker histories into 8,086 train (2,293 speakers, 0.4332 Fake), 1,155 validation (193 speakers, 0.4320 Fake), and 2,311 test (626 speakers, 0.4548 Fake), verified zero shared speakers.", s_bullet))
    elements.append(Paragraph("&#8226; <b>R2 (PHEME unseen crises):</b> Assigns 6 events to training (1,173 rows, 0.6880 Fake), germanwings-crash to validation (205 rows, 0.1202 Fake), and charliehebdo + ferguson to test (327 rows, 0.1918 Fake).", s_bullet))
    elements.append(Paragraph("&#8226; <b>R3 (PHEME chronological):</b> Orders all 1,705 tweets by UTC time: 1,194 training (9 Aug 2014&#8211;7 Jan 2015 11:20 UTC, 0.3367 Fake), 170 validation (7&#8211;9 Jan 09:12 UTC, charliehebdo), and 341 test (9 Jan 09:15&#8211;27 Mar 20:17 UTC: charliehebdo [127], germanwings-crash [205], putinmissing [9]), passing chronological and duplicate guards.", s_bullet))

    t3_rows = [
        [Paragraph("Reg. C", s_th), Paragraph("R0 (LIAR)", s_th), Paragraph("R1 (LIAR)", s_th), Paragraph("R2 (PHEME)", s_th), Paragraph("R3 (PHEME)", s_th)],
        [Paragraph("0.01", s_td), Paragraph("<b>0.6055*</b>", s_td), Paragraph("0.5690", s_td), Paragraph("0.3147", s_td), Paragraph("0.3436", s_td)],
        [Paragraph("0.10", s_td), Paragraph("0.5961", s_td), Paragraph("0.5715", s_td), Paragraph("0.3295", s_td), Paragraph("0.3436", s_td)],
        [Paragraph("1.00", s_td), Paragraph("0.6013", s_td), Paragraph("<b>0.5790*</b>", s_td), Paragraph("0.3742", s_td), Paragraph("0.3618", s_td)],
        [Paragraph("10.0", s_td), Paragraph("0.5925", s_td), Paragraph("0.5503", s_td), Paragraph("<b>0.3937*</b>", s_td), Paragraph("0.3646", s_td)],
        [Paragraph("100.0", s_td), Paragraph("0.5787", s_td), Paragraph("0.5391", s_td), Paragraph("0.3758", s_td), Paragraph("<b>0.3801*</b>", s_td)],
    ]
    elements.append(Paragraph("TABLE III: VALIDATION MACRO-F1 GRID SEARCH (*SELECTED)", s_cap))
    elements.append(make_table(t3_rows, [92, 107, 107, 107, 107]))
    elements.append(Paragraph(
        "*Weaker regularization (C=10, 100) wins on PHEME R2/R3 validation folds, yet scores stay under 0.40 as crisis vocabulary turns over.",
        s_note,
    ))

    elements.append(Paragraph("C. Combined Robust Ensemble (v3)", s_h2))
    elements.append(Paragraph(
        "Alongside fixed baselines, <i>combined_robust_v3</i> trains on unambiguous LIAR verdicts plus verified PHEME tweets "
        "(7,597 train, 1,341 validation; isolated from test.csv), merging word 1&#8211;3 n-grams, char 3&#8211;5 n-grams, and "
        "14 linguistic features across three classifiers to reach <b>0.7027</b> validation Macro-F1 (Table VI).",
        s_body,
    ))
    tv3_rows = [
        [Paragraph("Candidate Classifier (v3)", s_th), Paragraph("Accuracy", s_th), Paragraph("Macro-F1", s_th), Paragraph("Recall (Real / Fake)", s_th)],
        [Paragraph("ComplementNB (alpha=0.1)", s_td), Paragraph("0.6957", s_td), Paragraph("0.6877", s_td), Paragraph("0.748 / 0.625", s_td)],
        [Paragraph("CalibratedLinearSVC (C=0.25)", s_td), Paragraph("0.6980", s_td), Paragraph("0.6955", s_td), Paragraph("0.688 / 0.711", s_td)],
        [Paragraph("LogisticRegression (C=1.0)", s_td), Paragraph("0.7025", s_td), Paragraph("0.6977", s_td), Paragraph("0.724 / 0.674", s_td)],
        [Paragraph("<b>SoftVotingEnsemble (v3)</b>", s_td), Paragraph("<b>0.7077</b>", s_td), Paragraph("<b>0.7027</b>", s_td), Paragraph("<b>0.731 / 0.676</b>", s_td)],
    ]
    elements.append(Paragraph("TABLE VI: COMBINED ROBUST V3 VALIDATION COMPARISON", s_cap))
    elements.append(make_table(tv3_rows, [200, 95, 95, 130], highlight_last=True))

    elements.append(Paragraph("V. EMPIRICAL RESULTS &amp; BREAKDOWN UNDER SHIFT", s_h1))
    elements.append(Paragraph(
        "Table IV summarizes held-out accuracy, false alarm rates, and relative drops from each dataset's random split (R0).",
        s_body,
    ))
    t4_rows = [
        [Paragraph("Evaluation Protocol (Dataset)", s_th), Paragraph("C", s_th), Paragraph("Macro-F1", s_th), Paragraph("Accuracy", s_th), Paragraph("FPR", s_th), Paragraph("Rel. Change vs R0", s_th)],
        [Paragraph("R0: Clustered Random (LIAR)", s_td), Paragraph("0.01", s_td), Paragraph("<b>0.6167</b>", s_td), Paragraph("0.6188", s_td), Paragraph("0.3865", s_td), Paragraph("Baseline", s_td)],
        [Paragraph("R1: Speaker-Disjoint (LIAR)", s_td), Paragraph("1.0", s_td), Paragraph("<b>0.6124</b>", s_td), Paragraph("0.6170", s_td), Paragraph("0.3341", s_td), Paragraph("-0.0070 (-0.0043)", s_td)],
        [Paragraph("R0: Random Reference (PHEME)*", s_td), Paragraph("10.0", s_td), Paragraph("<b>0.8749</b>", s_td), Paragraph("0.8856", s_td), Paragraph("0.0980", s_td), Paragraph("Baseline", s_td)],
        [Paragraph("R2: Event-Disjoint (PHEME)", s_td), Paragraph("10.0", s_td), Paragraph("<b>0.5051</b>", s_td), Paragraph("0.5933", s_td), Paragraph("0.1823", s_td), Paragraph("<b>-0.4227</b> (-0.3698)", s_td)],
        [Paragraph("R3: Chronological (PHEME)", s_td), Paragraph("100.0", s_td), Paragraph("<b>0.4219</b>", s_td), Paragraph("0.5279", s_td), Paragraph("0.1237", s_td), Paragraph("<b>-0.5178</b> (-0.4530)", s_td)],
    ]
    elements.append(Paragraph("TABLE IV: HELD-OUT TEST PERFORMANCE &amp; INTRA-DATASET DEGRADATION", s_cap))
    elements.append(make_table(t4_rows, [155, 45, 65, 65, 58, 132]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 4: Table V, V.A, V.B, Fig. 1, Sec VI Intro
    # =========================================================================
    t5_rows = [
        [Paragraph("Experiment", s_th), Paragraph("Class (Support)", s_th), Paragraph("Precision", s_th), Paragraph("Recall", s_th), Paragraph("Class F1", s_th), Paragraph("TN / FP or FN / TP", s_th)],
        [Paragraph("R0 (LIAR)", s_td), Paragraph("Real (1,449)", s_td), Paragraph("0.6797", s_td), Paragraph("0.6135", s_td), Paragraph("0.6449", s_td), Paragraph("889 / 560", s_td)],
        [Paragraph("R0 (LIAR)", s_td), Paragraph("Fake (1,119)", s_td), Paragraph("0.5556", s_td), Paragraph("0.6256", s_td), Paragraph("0.5885", s_td), Paragraph("419 / 700", s_td)],
        [Paragraph("R1 (LIAR)", s_td), Paragraph("Real (1,260)", s_td), Paragraph("0.6439", s_td), Paragraph("0.6659", s_td), Paragraph("0.6547", s_td), Paragraph("839 / 421", s_td)],
        [Paragraph("R1 (LIAR)", s_td), Paragraph("Fake (1,051)", s_td), Paragraph("0.5823", s_td), Paragraph("0.5585", s_td), Paragraph("0.5702", s_td), Paragraph("464 / 587", s_td)],
        [Paragraph("R2 (PHEME)", s_td), Paragraph("Real (203)", s_td), Paragraph("0.6336", s_td), Paragraph("0.8177", s_td), Paragraph("0.7140", s_td), Paragraph("166 / 37", s_td)],
        [Paragraph("R2 (PHEME)", s_td), Paragraph("Fake (124)", s_td), Paragraph("0.4308", s_td), Paragraph("<b>0.2258</b>", s_td), Paragraph("0.2963", s_td), Paragraph("96 / 28", s_td)],
        [Paragraph("R3 (PHEME)", s_td), Paragraph("Real (186)", s_td), Paragraph("0.5415", s_td), Paragraph("0.8763", s_td), Paragraph("0.6694", s_td), Paragraph("163 / 23", s_td)],
        [Paragraph("R3 (PHEME)", s_td), Paragraph("Fake (155)", s_td), Paragraph("0.4250", s_td), Paragraph("<b>0.1097</b>", s_td), Paragraph("0.1744", s_td), Paragraph("138 / 17", s_td)],
    ]
    elements.append(Paragraph("TABLE V: CLASS-WISE BREAKDOWN &amp; CONFUSION MATRIX COUNTS", s_cap))
    elements.append(make_table(t5_rows, [85, 105, 72, 72, 72, 114]))

    elements.append(Paragraph("A. Stability on LIAR (R0 vs. R1)", s_h2))
    elements.append(Paragraph(
        "Removing speaker overlap shrinks LIAR Macro-F1 by merely <b>0.0043</b> points (0.6167 down to 0.6124, relative slip -0.0070) "
        "while trimming false positives from 0.3865 to 0.3341. Because the linear classifier receives only normalized claim wording "
        "and never speaker metadata, identity hints were not leaked into n-gram weights, matching the near-zero topic divergence (0.0125).",
        s_body,
    ))
    elements.append(Paragraph("B. Severe Collapse on PHEME (R0 vs. R2 &amp; R3)", s_h2))
    elements.append(Paragraph(
        "On social rumor streams, ordinary splitting masks catastrophic failure. A random split posts <b>0.8749</b> Macro-F1 solely "
        "because tweets about the same story sit in both partitions. Testing on held-out incidents (R2) cuts Macro-F1 by 0.3698 points "
        "(-42.27% relative) to <b>0.5051</b>, missing 96 of 124 Fake posts (recall 0.2258). Chronological evaluation (R3) falls further "
        "to <b>0.4219</b> (-51.78% relative), catching only 17 out of 155 future Fake posts (recall <b>0.1097</b>) once events like "
        "germanwings-crash bring words absent from 2014 training data.",
        s_body,
    ))

    fig1_block = Table([
        [_safe_image("media_1796844527232_f5b24d3b.jpg", 510, 275)],
        [Paragraph(
            "<b>Fig. 1.</b> Live verification view (<i>/test-article</i>) returning <b>TRUE</b> (75.6% confidence) for an authentic "
            "India&#8211;Bangladesh diplomatic report corroborated across 5 independent credible domains with intact text, overriding "
            "the n-gram classifier's 65.9% FAKE lean.",
            s_fig_cap,
        )],
    ], colWidths=[520])
    fig1_block.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    elements.append(Spacer(1, 4))
    elements.append(fig1_block)

    elements.append(Paragraph("VI. INTERACTIVE LIVE VERIFICATION SYSTEM (/TEST-ARTICLE)", s_h1))
    elements.append(Paragraph(
        "Because word frequencies falter whenever unfamiliar stories break or small factual edits preserve fluent phrasing, "
        "<i>gui/predictor.py</i> integrates trained scoring with external corroboration (<i>src/fact_verifier.py</i>), "
        "original-text alignment (<i>src/manipulation_detector.py</i>), and RSS ingestion (<i>src/live_news_updater.py</i>) inside "
        "a Flask server summarized in Table VII (Page 5).",
        s_body,
    ))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 5: Fig. 2, Table VII, VI.A, VI.B
    # =========================================================================
    fig2_block = Table([
        [_safe_image("media_1796844527248_8c8fb3d2.jpg", 510, 275)],
        [Paragraph(
            "<b>Fig. 2.</b> Side-by-side comparison catching election-year edits (2027 rewritten as 2025 and 2023, 96.4% alignment to "
            "reference copy) as <b>MANIPULATED</b> (96.2% confidence), correcting the text model's 68.7% REAL estimate.",
            s_fig_cap,
        )],
    ], colWidths=[520])
    fig2_block.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    elements.append(fig2_block)
    elements.append(Spacer(1, 4))

    t7_rows = [
        [Paragraph("Route / API Endpoint", s_th), Paragraph("Backend Module", s_th), Paragraph("Primary Responsibility", s_th)],
        [Paragraph("/, /overview, /audit", s_td), Paragraph("gui/data_loader.py", s_td), Paragraph("Metric summaries for R0&#8211;R3, corpus audits, and speaker/event charts", s_td)],
        [Paragraph("/experiment/&lt;id&gt;, /comparison", s_td), Paragraph("gui/data_loader.py", s_td), Paragraph("Per-regime C sweeps, confusion counts, and intra-dataset drop analysis", s_td)],
        [Paragraph("/api/experiments/run/&lt;id&gt;", s_td), Paragraph("gui/runner.py", s_td), Paragraph("Launches locked background experiment jobs and exposes live task status", s_td)],
        [Paragraph("/download/research-paper", s_td), Paragraph("gui/research_paper_gen.py", s_td), Paragraph("Generates downloadable 6-page PDF and embedded Word (.doc) exports", s_td)],
        [Paragraph("/test-article, /api/predict", s_td), Paragraph("predictor + fact_verifier", s_td), Paragraph("Four-class verdict logic, diff highlighting, feature bars, reference links", s_td)],
    ]
    elements.append(Paragraph("TABLE VII: WEB APPLICATION ROUTES &amp; FUNCTIONAL MODULES", s_cap))
    elements.append(make_table(t7_rows, [145, 118, 257]))

    elements.append(Paragraph("A. Six-Stage Article Check Pipeline", s_h2))
    elements.append(Paragraph(
        "Submitted text or uploaded .txt articles pass normalization before executing six sequential checks: (1) Combined Robust v3 "
        "extracts its top eight influential tokens; (2) semantic alignment compares text against any pasted original, cached story, "
        "or fetched headline; (3) rule validators scan for negated contradictions or impossible timelines; (4) structured entity "
        "matching inspects named actors, years, rupee/dollar sums, and direct quotes; (5) five-tier search queries government "
        "portals, WHO/UN agencies, wire desks (Reuters, BBC, AP, PTI), fact-checkers (Snopes, AltNews), and Wikipedia/CrossRef; "
        "and (6) evidence calibration resolves the final outcome.",
        s_body,
    ))
    elements.append(Paragraph("B. Evidence-First Verdict Rules", s_h2))
    elements.append(Paragraph("&#8226; <b>TRUE:</b> Returned when credible news wires confirm core facts, or when source diff shows purely harmless typos, grammar tweaks, contractions, or sentence reordering. Stylistic rewrites never override corroborated stories.", s_bullet))
    elements.append(Paragraph("&#8226; <b>FALSE:</b> Assigned when independent fact-checkers refute the central event, or fabricated assertions contradict settled facts without a genuine anchor story.", s_bullet))
    elements.append(Paragraph("&#8226; <b>MANIPULATED:</b> Triggered strictly when a verifiable base report exists whose concrete specifics&#8212;monetary sums, dates, speaker quotes, profit/loss polarity, or key actors&#8212;were distorted.", s_bullet))
    elements.append(Paragraph("&#8226; <b>UNVERIFIED:</b> Issued whenever reliable sources neither confirm nor disprove claims (such as offline operation), never forced from model probabilities alone.", s_bullet))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 6: Fig. 3, Sec VII, Sec VIII, References [1]-[8]
    # =========================================================================
    fig3_block = Table([
        [_safe_image("media_1796844527253_1037947a.jpg", 490, 255)],
        [Paragraph(
            "<b>Fig. 3.</b> Fabricated claim (Martian penguins seceding from the Red Planet) labeled <b>FALSE</b> under Combined "
            "Robust Veracity Model v3 alongside ranked stylistic and lexical token attributions.",
            s_fig_cap,
        )],
    ], colWidths=[520])
    fig3_block.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    elements.append(fig3_block)

    elements.append(Paragraph("VII. DISCUSSION, LIMITATIONS &amp; ROADMAP", s_h1))
    elements.append(Paragraph("A. Why Evidence Lookup Outperforms Bag-of-Words", s_h2))
    elements.append(Paragraph(
        "Evaluating crisis chatter chronologically exposes an accuracy illusion missed by textbook cross-validation: although "
        "recall on Real tweets holds at 0.8763 under R3, detection on emergent Fake claims plunges to 0.1097 simply because novel "
        "events bring unseen terms. Pairing ensemble scoring with live news lookup rescues real-time judgment when trained "
        "lexicons lean the wrong way, while demanding explicit falsification for FALSE and an identifiable original for MANIPULATED "
        "spares paraphrased true stories from false flags. On political claims, omitting speaker tokens keeps R1 within 0.0043 F1 "
        "of R0, yet Cramer's V = 0.3724 cautions that speaker metadata would leak priors if fed directly into features.",
        s_body,
    ))
    elements.append(Paragraph("B. Scope Boundaries &amp; Planned Extensions", s_h2))
    elements.append(Paragraph(
        "Chronological cutoffs in PHEME cross unseen incidents (four carrying a single class), live lookup requires network "
        "access (offline inputs safely default to UNVERIFIED), and R0&#8211;R3 pipelines currently benchmark fast linear TF-IDF and "
        "Naive Bayes baselines rather than dense neural transformers. Planned iterations add an <b>R4 cross-corpus protocol</b> "
        "(LIAR to PHEME/FakeNewsNet), run fine-tuned BERT and RoBERTa encoders across identical leak-free folds, and mask proper nouns.",
        s_body,
    ))

    elements.append(Paragraph("VIII. CONCLUSION", s_h1))
    elements.append(Paragraph(
        "Evaluating 12,836 PolitiFact statements and 1,705 dated PHEME posts proves that standard random splits obscure steep "
        "real-world degradation, most visibly when crisis F1 drops by more than half across future events (R3: 0.4219). Uniting "
        "cluster-safe evaluation splits and the 0.7027 Macro-F1 ensemble with external fact checks and side-by-side text diffing "
        "at <b>/test-article</b> turns fragile probability guesses into four actionable verdicts: TRUE for verified or reworded "
        "facts, FALSE for proven fabrications, MANIPULATED for distorted originals, and UNVERIFIED where evidence stops short.",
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
        "[8] A. Cheema, \"Fake News Robustness Framework &amp; Four-Class Forensic Verification Console (app.py, gui/predictor.py, src/fact_verifier.py, src/manipulation_detector.py, src/improved_detector.py),\" Lovely Professional University, 2026.",
    ]
    for r in refs:
        elements.append(Paragraph(r, s_ref))

    doc.build(elements, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)

    if output_path is not None:
        return output_path.read_bytes()

    buffer.seek(0)
    return buffer.getvalue()


def _html_to_mhtml_word_doc(
    html_text: str,
    wrapper_marker: str,
    section_class: str,
    output_path: Optional[Path] = None,
    extra_images: Optional[list[tuple[str, Path, str]]] = None,
) -> bytes:
    """Converts a printable HTML deliverable into a self-contained Word MHTML (.doc) with Base64 screenshots."""
    toolbar_start = html_text.find('<div class="toolbar">')
    wrapper_start = html_text.find(wrapper_marker)
    if toolbar_start != -1 and wrapper_start != -1:
        html_text = html_text[:toolbar_start] + html_text[wrapper_start:]

    html_text = html_text.replace(f'<section class="{section_class}"', f'<div class="{section_class}"')
    html_text = html_text.replace("</section>", "</div>")

    screenshot_map = [
        ("media_1796844527232_f5b24d3b.jpg", "fig1"),
        ("media_1796844527248_8c8fb3d2.jpg", "fig2"),
        ("media_1796844527253_1037947a.jpg", "fig3"),
    ]

    boundary = "----=_NextPart_FNR_RESEARCH_DOC"
    mime_parts = []
    for fname, cid_base in screenshot_map:
        img_path = _find_screenshot(fname)
        if img_path is None:
            continue
        raw = img_path.read_bytes()
        img_fmt, _, _ = _detect_image_info(raw)
        rel_name = f"{cid_base}.{img_fmt}"
        file_uri = (
            "file:///C:/Users/Hp/.gemini/antigravity/brain/"
            f"41313f70-1862-4cca-aff1-8ba2c86553d7/.user_uploaded/{fname}"
        )
        html_text = html_text.replace(file_uri, rel_name)
        b64_raw = base64.encodebytes(raw).decode("ascii").strip()
        mime_parts.append(
            f"--{boundary}\r\n"
            f"Content-Location: file:///C:/{rel_name}\r\n"
            f"Content-Transfer-Encoding: base64\r\n"
            f"Content-Type: image/{img_fmt}\r\n\r\n"
            f"{b64_raw}\r\n"
        )

    for src_ref, img_file, rel_base in extra_images or []:
        if img_file is None or not img_file.exists():
            continue
        raw = img_file.read_bytes()
        img_fmt, _, _ = _detect_image_info(raw)
        rel_name = f"{rel_base}.{img_fmt}"
        html_text = html_text.replace(src_ref, rel_name)
        b64_raw = base64.encodebytes(raw).decode("ascii").strip()
        mime_parts.append(
            f"--{boundary}\r\n"
            f"Content-Location: file:///C:/{rel_name}\r\n"
            f"Content-Transfer-Encoding: base64\r\n"
            f"Content-Type: image/{img_fmt}\r\n\r\n"
            f"{b64_raw}\r\n"
        )

    html_text = html_text.replace(
        '<html lang="en">',
        '<html xmlns:o="urn:schemas-microsoft-com:office:office"\r\n'
        '      xmlns:w="urn:schemas-microsoft-com:office:word"\r\n'
        '      xmlns="http://www.w3.org/TR/REC-html40"\r\n'
        '      lang="en">',
        1,
    )
    word_xml = (
        "<!--[if gte mso 9]><xml>\r\n"
        " <w:WordDocument>\r\n"
        "  <w:View>Print</w:View>\r\n"
        "  <w:Zoom>100</w:Zoom>\r\n"
        "  <w:DoNotOptimizeForBrowser/>\r\n"
        " </w:WordDocument>\r\n"
        "</xml><![endif]-->\r\n</head>"
    )
    html_text = html_text.replace("</head>", word_xml, 1)

    mhtml_sections = [
        "MIME-Version: 1.0\r\n",
        f'Content-Type: multipart/related; boundary="{boundary}"; type="text/html"\r\n\r\n',
        f"--{boundary}\r\n",
        'Content-Location: file:///C:/paper.htm\r\n',
        'Content-Transfer-Encoding: 8bit\r\n',
        'Content-Type: text/html; charset="utf-8"\r\n\r\n',
        html_text.replace("\r\n", "\n").replace("\n", "\r\n"),
        "\r\n",
    ]
    mhtml_sections.extend(mime_parts)
    mhtml_sections.append(f"--{boundary}--\r\n")

    doc_bytes = "".join(mhtml_sections).encode("utf-8")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(doc_bytes)
    return doc_bytes


def generate_6page_research_paper_doc(output_path: Optional[Path] = None) -> bytes:
    """
    Generates a self-contained Microsoft Word (.doc) MHTML single-file document from
    paper/research_paper_6pages.html with all three GUI screenshots embedded directly.
    """
    html_path = PROJECT_ROOT / "paper" / "research_paper_6pages.html"
    html_text = html_path.read_text(encoding="utf-8")

    # Make CSS Word-safe inside .doc (avoid fixed height clipping & unsupported CSS grid in MS Word)
    html_text = html_text.replace(
        "      width: 210mm;\n      height: 297mm;\n      background: #ffffff;\n      padding: 10mm 12mm 9mm 12mm;\n      box-shadow: 0 6px 24px rgba(15, 23, 42, 0.18);\n      position: relative;\n      display: flex;\n      flex-direction: column;\n      overflow: hidden;",
        "      width: 100%;\n      background: #ffffff;\n      padding: 0;\n      margin: 0;",
    )
    html_text = html_text.replace(
        "font-size: 9.7pt;\n      line-height: 1.42;",
        "font-size: 9.2pt;\n      line-height: 1.28;",
    )
    html_text = html_text.replace(
        '@page {\n      size: A4 portrait;\n      margin: 0;\n    }',
        '@page {\n      size: 210mm 297mm;\n      margin: 10mm 12mm 10mm 12mm;\n    }',
    )
    html_text = html_text.replace(
        '<div class="full-span-block" style="display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; align-items: start; margin-top: 3pt;">',
        '<div class="full-span-block" style="margin-top: 3pt;">',
    )
    return _html_to_mhtml_word_doc(
        html_text,
        wrapper_marker='<div class="document-wrapper">',
        section_class="page",
        output_path=output_path,
    )


def generate_capstone_report_doc(output_path: Optional[Path] = None) -> bytes:
    """
    Generates a self-contained Microsoft Word (.doc) MHTML Capstone Project-1 Technical Report
    from paper/capstone_project1_report.html with embedded GUI screenshots and LPU logo.
    """
    from gui.capstone_report_gen import _ensure_lpu_logo_file

    html_path = PROJECT_ROOT / "paper" / "capstone_project1_report.html"
    html_text = html_path.read_text(encoding="utf-8")
    html_text = html_text.replace(
        "      background: #ffffff;\n      width: 210mm;\n      min-height: 297mm;\n      padding: 16mm 17mm 16mm 17mm;\n      box-shadow: 0 6px 24px rgba(15, 23, 42, 0.16);",
        "      background: #ffffff;\n      width: 100%;\n      padding: 0;\n      margin: 0;",
    )
    extra_imgs = []
    lpu_path = _ensure_lpu_logo_file()
    if lpu_path is not None:
        extra_imgs.append(("screenshots/lpu_logo.png", lpu_path, "lpu_logo"))
    return _html_to_mhtml_word_doc(
        html_text,
        wrapper_marker='<div class="report-wrap">',
        section_class="page-sheet",
        output_path=output_path,
        extra_images=extra_imgs,
    )


def _build_rtf_image_pict(filename: str, target_width_twips: int = 7600) -> Optional[str]:
    """Builds a self-contained RTF \\pict (auto-detecting PNG vs JPEG bytes) for Word."""
    img_path = _find_screenshot(filename)
    if img_path is None:
        return None
    raw = img_path.read_bytes()
    img_fmt, px_w, px_h = _detect_image_info(raw)
    blip_cmd = r"\pngblip" if img_fmt == "png" else r"\jpegblip"
    pichgoal = max(1200, int(target_width_twips * px_h / max(1, px_w)))
    hex_data = raw.hex()
    return (
        r"{\pard\plain\qc{\pict"
        + blip_cmd
        + f"\\picw{px_w}\\pich{px_h}\\picwgoal{target_width_twips}\\pichgoal{pichgoal} "
        + hex_data
        + r"}\par}"
    )


def _build_rtf_jpeg_pict(filename: str, target_width_twips: int = 7600) -> Optional[str]:
    """Backwards-compatible alias delegating to PNG/JPEG-aware _build_rtf_image_pict."""
    return _build_rtf_image_pict(filename, target_width_twips=target_width_twips)


def generate_6page_research_paper_rtf() -> bytes:
    """
    Loads paper/research_paper_6pages.rtf and embeds the updated GUI screenshots
    directly as self-contained RTF \\pict blocks (PNG/JPEG auto-detected).
    """
    rtf_path = PROJECT_ROOT / "paper" / "research_paper_6pages.rtf"
    rtf_text = rtf_path.read_text(encoding="utf-8")

    screenshot_specs = [
        ("media_1796844527232_f5b24d3b.jpg", 8600),
        ("media_1796844527248_8c8fb3d2.jpg", 8600),
        ("media_1796844527253_1037947a.jpg", 8200),
    ]
    for fname, width_twips in screenshot_specs:
        pict_block = _build_rtf_image_pict(fname, target_width_twips=width_twips)
        if not pict_block:
            continue
        lines = rtf_text.splitlines()
        new_lines = []
        for ln in lines:
            if "INCLUDEPICTURE" in ln and fname in ln:
                new_lines.append(pict_block)
            else:
                new_lines.append(ln)
        rtf_text = "\n".join(new_lines)

    return rtf_text.encode("utf-8")
