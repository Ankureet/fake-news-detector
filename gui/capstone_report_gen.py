"""
Capstone Project-1 Technical Report PDF Generator using ReportLab.

Generates Capstone_Project1_Report_Fake_News_Robustness.pdf strictly following
the reference Capstone Project-1 report layout (Cover, Index i, Acknowledgement ii,
and Pages 1-16), rooted in the 6-page Fake News Robustness research paper.
"""

import io
from pathlib import Path
from typing import Optional

from reportlab.graphics.shapes import Circle, Drawing, Ellipse, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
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

from gui.research_paper_gen import _safe_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_REPORT_PDF = Path(
    r"C:/Users/Hp/.gemini/antigravity/brain/41313f70-1862-4cca-aff1-8ba2c86553d7/.user_uploaded/media_1796845859238_d0a0491c.pdf"
)

C_NAVY = colors.HexColor("#1b365d")
C_TEAL = colors.HexColor("#0f766e")
C_DARK = colors.HexColor("#0f172a")
C_TEXT = colors.HexColor("#1e293b")
C_MUTED = colors.HexColor("#475569")
C_ROW_ALT = colors.HexColor("#f8fafc")
C_ABS_BG = colors.HexColor("#f1f5f9")
C_BORDER = colors.HexColor("#cbd5e1")


def _draw_capstone_chrome(canvas, doc):
    """Draws cover (unnumbered), Roman i/ii pages, and numbered pages 1-16."""
    canvas.saveState()
    sheet = canvas.getPageNumber()
    width, height = A4
    if sheet == 1:
        canvas.restoreState()
        return

    header_title = (
        "Capstone Project-1 Report: A Robustness Evaluation and Evidence-Based "
        "Four-Class Verification Framework for Fake News Detection"
    )
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(C_MUTED)
    canvas.drawString(44, height - 28, header_title[:105])
    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(44, height - 33, width - 44, height - 33)

    canvas.line(44, 34, width - 44, 34)
    canvas.drawString(44, 22, "Capstone Project-1 Report: Fake News Robustness & Verification Framework")
    if sheet == 2:
        page_lbl = "i"
    elif sheet == 3:
        page_lbl = "ii"
    else:
        num = sheet - 3
        page_lbl = f"Page {num} of 16" if num == 16 else str(num)
    canvas.drawRightString(width - 44, 22, page_lbl)
    canvas.restoreState()


def _build_use_case_drawing() -> Drawing:
    """Vector Use Case Diagram (Figure 1.1) in ReportLab Drawing coordinates."""
    w, h = 500, 215
    d = Drawing(w, h)

    def y_top(top_y: float, box_h: float = 0) -> float:
        return h - top_y - box_h

    d.add(Rect(102, y_top(6, 202), 270, 202, rx=6, ry=6, fillColor=C_ROW_ALT, strokeColor=C_NAVY, strokeWidth=1.5))
    d.add(String(237, y_top(19), "Fake News Robustness & Verification System", fontName="Helvetica-Bold", fontSize=8.5, fillColor=C_NAVY, textAnchor="middle"))

    def draw_stick(cx: float, top_y: float, label: str):
        d.add(Circle(cx, y_top(top_y + 9), 9, fillColor=colors.white, strokeColor=C_TEXT, strokeWidth=1.2))
        d.add(Line(cx, y_top(top_y + 18), cx, y_top(top_y + 38), strokeColor=C_TEXT, strokeWidth=1.2))
        d.add(Line(cx - 12, y_top(top_y + 25), cx + 12, y_top(top_y + 25), strokeColor=C_TEXT, strokeWidth=1.2))
        d.add(Line(cx, y_top(top_y + 38), cx - 10, y_top(top_y + 52), strokeColor=C_TEXT, strokeWidth=1.2))
        d.add(Line(cx, y_top(top_y + 38), cx + 10, y_top(top_y + 52), strokeColor=C_TEXT, strokeWidth=1.2))
        d.add(String(cx, y_top(top_y + 63), label, fontName="Helvetica-Bold", fontSize=7.5, fillColor=C_TEXT, textAnchor="middle"))

    draw_stick(42, 34, "News Analyst")
    draw_stick(42, 126, "ML Researcher")
    draw_stick(442, 126, "System Admin")

    d.add(Rect(392, y_top(34, 34), 100, 34, rx=4, ry=4, fillColor=colors.HexColor("#ecfdf5"), strokeColor=C_TEAL, strokeWidth=1.3))
    d.add(String(442, y_top(47), "<<system>>", fontName="Helvetica", fontSize=6.8, fillColor=C_TEAL, textAnchor="middle"))
    d.add(String(442, y_top(59), "Tier 1-5 & ML Engine", fontName="Helvetica-Bold", fontSize=7.2, fillColor=C_TEAL, textAnchor="middle"))

    use_cases = [
        "UC-01: Submit News / .txt for 4-Class Verdict",
        "UC-02: Compare Original vs. Edited Text",
        "UC-03: Compare All 4 Splits (R0-R3)",
        "UC-04: Query Tier 1-5 Publishers",
        "UC-05: Inspect LIAR / PHEME Bias Audits",
        "UC-06: Run & Monitor R0-R3 Jobs",
        "UC-07: Export 6-Page PDF / Word Paper",
        "UC-08: Sync Live Feeds & Retrain v3",
    ]
    for idx, text in enumerate(use_cases):
        cy_top = 36 + idx * 22
        cy = y_top(cy_top)
        d.add(Ellipse(237, cy, 102, 9.5, fillColor=colors.white, strokeColor=C_NAVY, strokeWidth=1.0))
        d.add(String(237, cy - 2.5, text, fontName="Helvetica", fontSize=6.8, fillColor=C_DARK, textAnchor="middle"))
        if idx < 3:
            d.add(Line(56, y_top(58), 135, cy, strokeColor=C_MUTED, strokeWidth=0.8))
        if idx in (4, 5, 6):
            d.add(Line(56, y_top(150), 135, cy, strokeColor=C_MUTED, strokeWidth=0.8))
        if idx in (6, 7):
            d.add(Line(339, cy, 428, y_top(150), strokeColor=C_MUTED, strokeWidth=0.8))
        if idx < 4:
            d.add(Line(339, cy, 392, y_top(51), strokeColor=C_TEAL, strokeWidth=0.8, strokeDashArray=[3, 2]))

    return d


def _build_er_drawing() -> Drawing:
    """Vector Entity-Relationship Diagram (Figure 3.2)."""
    w, h = 500, 295
    d = Drawing(w, h)

    def y_top(top_y: float, box_h: float = 0) -> float:
        return h - top_y - box_h

    def draw_entity(x: float, top_y: float, title: str, attrs: list[str]):
        ew, eh = 148, 72
        d.add(Rect(x, y_top(top_y, eh), ew, eh, rx=3, ry=3, fillColor=colors.white, strokeColor=C_NAVY, strokeWidth=1.2))
        d.add(Rect(x, y_top(top_y, 16), ew, 16, fillColor=C_NAVY, strokeColor=C_NAVY, strokeWidth=1.0))
        d.add(String(x + ew / 2, y_top(top_y + 11), title, fontName="Helvetica-Bold", fontSize=7.2, fillColor=colors.white, textAnchor="middle"))
        for i, line in enumerate(attrs[:4]):
            d.add(String(x + 5, y_top(top_y + 27 + i * 11), line, fontName="Helvetica", fontSize=6.5, fillColor=C_TEXT, textAnchor="start"))

    draw_entity(10, 12, "DATASET_RECORDS", ["PK record_id | FK cluster_id", "statement, cleaned_statement", "label (0/1), original_label", "speaker, event, timestamp, split"])
    draw_entity(176, 12, "DUPLICATE_CLUSTERS", ["PK cluster_id", "dataset (liar / pheme)", "jaccard_threshold (0.80)", "member_count, canonical_text"])
    draw_entity(342, 12, "EXPERIMENT_RUNS", ["PK exp_id (r0, r1, r2, r3, v3)", "optimal_c, val_macro_f1", "test_macro_f1, accuracy, fpr", "zero_overlap_verified, run_at"])

    draw_entity(10, 112, "VERIFICATION_REQUESTS", ["PK request_id | FK model_id", "raw_text, cleaned_text, ref_text", "ml_pred, ml_real_pct, ml_fake_pct", "final_verdict, confidence_pct"])
    draw_entity(176, 112, "TRAINED_MODELS", ["PK model_id | FK exp_id", "pipeline_path (.joblib)", "vectorizer (word/char), cues_cnt", "decision_threshold (0.50)"])
    draw_entity(342, 112, "LIVE_VERIFIED_NEWS", ["PK live_id", "statement, cleaned_statement", "label (0/1), source_tier (1..4)", "source_domain, source_url, utc"])

    draw_entity(10, 212, "EXTRACTED_CLAIMS", ["PK claim_id | FK request_id", "claim_text, salience_score", "entities, dates, stats, quotes", "claim_status, sup_cnt, con_cnt"])
    draw_entity(176, 212, "EVIDENCE_CITATIONS", ["PK evidence_id | FK claim_id", "source_name, domain, tier", "url, published_date, relevance", "stance (SUPPORTS/CONTRADICTS)"])
    draw_entity(342, 212, "MANIPULATION_DIFFS", ["PK diff_id | FK request_id", "comparison_status, similarity", "change_category, severity", "original_span, modified_span"])

    conns = [
        (158, y_top(48), 176, y_top(48), "N", "1"),
        (416, y_top(84), 324, y_top(135), "1", "1"),
        (176, y_top(148), 158, y_top(148), "1", "N"),
        (84, y_top(184), 84, y_top(212), "1", "N"),
        (158, y_top(248), 176, y_top(248), "1", "N"),
        (158, y_top(172), 342, y_top(225), "1", "N"),
    ]
    for x1, y1, x2, y2, c1, c2 in conns:
        d.add(Line(x1, y1, x2, y2, strokeColor=C_TEAL, strokeWidth=1.1))
        d.add(String((x1 * 0.8 + x2 * 0.2), (y1 * 0.8 + y2 * 0.2) + 3, c1, fontName="Helvetica-Bold", fontSize=6.8, fillColor=C_DARK))
        d.add(String((x1 * 0.2 + x2 * 0.8), (y1 * 0.2 + y2 * 0.8) + 3, c2, fontName="Helvetica-Bold", fontSize=6.8, fillColor=C_DARK))
    return d


def _build_dfd_level0_drawing() -> Drawing:
    """Vector Level 0 Context DFD (Figure 3.3)."""
    w, h = 500, 128
    d = Drawing(w, h)

    def y_top(top_y: float, box_h: float = 0) -> float:
        return h - top_y - box_h

    entities = [
        (10, 12, "News Analyst"),
        (10, 86, "ML Researcher"),
        (390, 12, "Tier 1-5 Sources"),
        (390, 86, "LIAR & PHEME Data"),
    ]
    for ex, ey, lbl in entities:
        d.add(Rect(ex, y_top(ey, 26), 100, 26, fillColor=colors.white, strokeColor=C_NAVY, strokeWidth=1.2))
        d.add(String(ex + 50, y_top(ey + 16), lbl, fontName="Helvetica-Bold", fontSize=7.5, fillColor=C_TEXT, textAnchor="middle"))

    d.add(Rect(175, y_top(34, 58), 150, 58, rx=10, ry=10, fillColor=C_ROW_ALT, strokeColor=C_NAVY, strokeWidth=1.6))
    d.add(String(250, y_top(50), "0.0", fontName="Helvetica-Bold", fontSize=8, fillColor=C_NAVY, textAnchor="middle"))
    d.add(String(250, y_top(63), "Fake News Robustness &", fontName="Helvetica-Bold", fontSize=7.8, fillColor=C_DARK, textAnchor="middle"))
    d.add(String(250, y_top(75), "Verification System", fontName="Helvetica-Bold", fontSize=7.8, fillColor=C_DARK, textAnchor="middle"))

    arrows = [
        (110, y_top(20), 175, y_top(48), "Article / Ref"),
        (175, y_top(60), 110, y_top(33), "4-Class Verdict"),
        (110, y_top(95), 175, y_top(72), "Run R0-R3"),
        (175, y_top(83), 110, y_top(108), "Audits & Paper"),
        (325, y_top(48), 390, y_top(20), "Claim Queries"),
        (390, y_top(33), 325, y_top(60), "RSS / DOIs"),
        (390, y_top(98), 325, y_top(78), "Labeled Corpora"),
    ]
    for x1, y1, x2, y2, lbl in arrows:
        d.add(Line(x1, y1, x2, y2, strokeColor=C_TEAL, strokeWidth=1.0))
        d.add(String((x1 + x2) / 2, (y1 + y2) / 2 + 2, lbl, fontName="Helvetica", fontSize=6.2, fillColor=C_TEAL, textAnchor="middle"))
    return d


def _build_dfd_level1_drawing() -> Drawing:
    """Vector Level 1 Core Process Decomposition DFD (Figure 3.4)."""
    w, h = 500, 162
    d = Drawing(w, h)

    def y_top(top_y: float, box_h: float = 0) -> float:
        return h - top_y - box_h

    d.add(Rect(8, y_top(16, 22), 68, 22, fillColor=colors.white, strokeColor=C_NAVY, strokeWidth=1.2))
    d.add(String(42, y_top(30), "Analyst", fontName="Helvetica-Bold", fontSize=7.5, fillColor=C_TEXT, textAnchor="middle"))
    d.add(Rect(8, y_top(116, 22), 68, 22, fillColor=colors.white, strokeColor=C_NAVY, strokeWidth=1.2))
    d.add(String(42, y_top(130), "Researcher", fontName="Helvetica-Bold", fontSize=7.5, fillColor=C_TEXT, textAnchor="middle"))

    procs = [
        (106, 10, "1.0 Clean & ML", "NFKC, v3 / R0-R3"),
        (106, 62, "2.0 Manip. Diff", "Grammar vs Factual"),
        (106, 114, "3.0 Audit & Runner", "DSU, R0-R3 Splits"),
        (242, 10, "4.0 5-Tier Verifier", "Claims, RSS, CrossRef"),
        (242, 62, "5.0 Verdict Synth", "TRUE/FALSE/MANIP/UNV"),
        (242, 114, "6.0 Web & Exports", "HTML, PDF, Word"),
    ]
    for px, py, ptitle, psub in procs:
        d.add(Rect(px, y_top(py, 32), 112, 32, rx=4, ry=4, fillColor=C_ROW_ALT, strokeColor=C_NAVY, strokeWidth=1.1))
        d.add(String(px + 56, y_top(py + 13), ptitle, fontName="Helvetica-Bold", fontSize=7.2, fillColor=C_DARK, textAnchor="middle"))
        d.add(String(px + 56, y_top(py + 25), psub, fontName="Helvetica", fontSize=6.3, fillColor=C_MUTED, textAnchor="middle"))

    stores = [
        (12, "D1 Cleaned & Live CSVs"),
        (48, "D2 Saved .joblib Models"),
        (84, "D3 Metrics & Audits JSON"),
        (120, "D4 Exec & History Logs"),
    ]
    for sy, slbl in stores:
        d.add(Line(386, y_top(sy), 492, y_top(sy), strokeColor=C_TEAL, strokeWidth=1.1))
        d.add(Line(386, y_top(sy + 20), 492, y_top(sy + 20), strokeColor=C_TEAL, strokeWidth=1.1))
        d.add(String(439, y_top(sy + 13), slbl, fontName="Helvetica-Bold", fontSize=6.6, fillColor=C_TEAL, textAnchor="middle"))

    lines = [
        (76, y_top(27), 106, y_top(27)),
        (218, y_top(27), 242, y_top(27)),
        (162, y_top(42), 162, y_top(62)),
        (218, y_top(78), 242, y_top(78)),
        (298, y_top(42), 298, y_top(62)),
        (76, y_top(127), 106, y_top(127)),
        (218, y_top(130), 242, y_top(130)),
        (354, y_top(22), 386, y_top(22)),
        (354, y_top(125), 386, y_top(94)),
        (354, y_top(135), 386, y_top(130)),
    ]
    for x1, y1, x2, y2 in lines:
        d.add(Line(x1, y1, x2, y2, strokeColor=C_MUTED, strokeWidth=0.9))
    return d


LPU_LOGO_WEB_URL = "https://upload.wikimedia.org/wikipedia/en/3/3a/Lovely_Professional_University_logo.png"


def _ensure_lpu_logo_file() -> Optional[Path]:
    """
    Obtains the authentic LPU logo image for Cover Page inclusion:
    1. Returns cached paper/screenshots/lpu_logo.png if present.
    2. Extracts the embedded raster logo from the reference PDF (Page 1) using fitz or pypdf.
    3. Downloads the official LPU logo PNG from Wikimedia Commons if online.
    """
    cached = PROJECT_ROOT / "paper" / "screenshots" / "lpu_logo.png"
    if cached.exists() and cached.stat().st_size > 100:
        return cached

    if REF_REPORT_PDF.exists():
        # Try PyMuPDF (fitz)
        try:
            import fitz  # type: ignore

            pdf_doc = fitz.open(str(REF_REPORT_PDF))
            imgs = pdf_doc[0].get_images(full=True)
            if imgs:
                info = pdf_doc.extract_image(imgs[0][0])
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(info["image"])
                return cached
        except Exception:
            pass

        # Try pypdf
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(REF_REPORT_PDF))
            page0_imgs = getattr(reader.pages[0], "images", None) or []
            for img_obj in page0_imgs:
                data = getattr(img_obj, "data", None)
                if data:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_bytes(data)
                    return cached
        except Exception:
            pass

    # Fallback: fetch official LPU logo PNG from web
    try:
        import urllib.request

        req = urllib.request.Request(
            LPU_LOGO_WEB_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; CapstoneReportGenerator/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read()
        if raw and len(raw) > 500:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(raw)
            return cached
    except Exception:
        pass

    return None


def _load_lpu_logo_flowable():
    """Returns extracted/fetched LPU raster logo flowable if available, else clean typographic LPU crest."""
    logo_path = _ensure_lpu_logo_file()
    if logo_path is not None:
        try:
            return Image(str(logo_path), width=265, height=105, kind="proportional")
        except Exception:
            pass

    c_orange = colors.HexColor("#F58634")
    c_ink = colors.HexColor("#231F20")
    fallback = Table(
        [[
            Paragraph(
                "<font color='#231F20'><b>LOVELY PROFESSIONAL UNIVERSITY</b></font><br/>"
                "<font size='9' color='#475569'><i>Transforming Education Transforming India</i></font>",
                ParagraphStyle("LPUFallback", fontName="Helvetica-Bold", fontSize=11.5, leading=15, alignment=TA_CENTER),
            )
        ]],
        colWidths=[290],
    )
    fallback.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 2.0, c_orange),
        ("LINEBELOW", (0, -1), (-1, -1), 1.5, c_ink),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return fallback


def generate_capstone_report_pdf(output_path: Optional[Path] = None) -> bytes:
    """
    Generates and returns bytes for Capstone_Project1_Report_Fake_News_Robustness.pdf
    following the exact Capstone Project-1 reference structure and anchored in the research paper.
    """
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else str(output_path),
        pagesize=A4,
        leftMargin=44,
        rightMargin=44,
        topMargin=44,
        bottomMargin=44,
    )

    base = getSampleStyleSheet()
    s_cover_title = ParagraphStyle("CapCovTitle", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=18, leading=24, alignment=TA_CENTER, textColor=C_DARK)
    s_cover_dept = ParagraphStyle("CapCovDept", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=12.5, leading=19, alignment=TA_CENTER, textColor=C_TEXT)
    s_cover_meta = ParagraphStyle("CapCovMeta", parent=base["Normal"], fontName="Times-Roman", fontSize=11, leading=16, alignment=TA_CENTER, textColor=C_TEXT)

    s_sec = ParagraphStyle("CapSec", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=14.5, leading=18, textColor=C_NAVY, spaceBefore=6, spaceAfter=4, keepWithNext=True)
    s_sub = ParagraphStyle("CapSub", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=C_DARK, spaceBefore=7, spaceAfter=4, keepWithNext=True)
    s_green = ParagraphStyle("CapGreen", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13.5, textColor=C_TEAL, spaceBefore=6, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("CapBody", parent=base["Normal"], fontName="Times-Roman", fontSize=10, leading=13.6, alignment=TA_JUSTIFY, textColor=C_TEXT, spaceAfter=5)
    s_bullet = ParagraphStyle("CapBullet", parent=s_body, alignment=0, leftIndent=14, firstLineIndent=-9, spaceAfter=3)
    s_abs = ParagraphStyle("CapAbs", parent=s_body, fontSize=9.5, leading=12.8, leftIndent=6, rightIndent=6, spaceAfter=2)
    s_eq = ParagraphStyle("CapEq", parent=base["Normal"], fontName="Times-Italic", fontSize=9.8, leading=13, alignment=TA_CENTER, textColor=C_DARK, spaceBefore=3, spaceAfter=5)
    s_cap = ParagraphStyle("CapCap", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.6, leading=11, alignment=TA_CENTER, textColor=C_MUTED, spaceBefore=4, spaceAfter=6)
    s_tbl_lbl = ParagraphStyle("CapTblLbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.8, leading=11, textColor=C_TEXT, spaceBefore=5, spaceAfter=2, keepWithNext=True)
    s_shot_cap = ParagraphStyle("CapShot", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, leading=10, textColor=C_MUTED, spaceAfter=3)

    s_th = ParagraphStyle("CapTH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.2, leading=10.2, textColor=colors.white)
    s_td = ParagraphStyle("CapTD", parent=base["Normal"], fontName="Helvetica", fontSize=8.1, leading=10.2, textColor=C_TEXT)
    s_td_r = ParagraphStyle("CapTDR", parent=s_td, alignment=TA_RIGHT)

    def make_ref_table(rows, col_widths):
        t = Table(rows, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_ROW_ALT]),
            ("GRID", (0, 0), (-1, -1), 0.45, C_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    elements = []

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    elements.append(Spacer(1, 55))
    elements.append(Paragraph(
        "A ROBUSTNESS EVALUATION AND EVIDENCE-BASED FOUR-CLASS VERIFICATION FRAMEWORK FOR FAKE NEWS DETECTION",
        s_cover_title,
    ))
    elements.append(Spacer(1, 40))
    elements.append(Paragraph("School of Computer Science and Engineering<br/>Lovely Professional University", s_cover_dept))
    elements.append(Spacer(1, 55))
    elements.append(Paragraph("<i>Submitted by</i>", s_cover_meta))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("<b>Ankureet Cheema</b><br/><i>Registration Number: [Registration Number]</i>", s_cover_meta))
    elements.append(Spacer(1, 32))
    elements.append(Paragraph("<i>Submitted to</i><br/><b>Parambir Singh</b>", s_cover_meta))
    elements.append(Spacer(1, 55))
    lpu_badge = Table([[_load_lpu_logo_flowable()]], colWidths=[507])
    lpu_badge.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    elements.append(lpu_badge)
    elements.append(PageBreak())

    # =========================================================================
    # INDEX PAGE (i)
    # =========================================================================
    elements.append(Paragraph("Index", ParagraphStyle("IdxTitle", parent=s_sec, fontSize=18, spaceAfter=4)))
    elements.append(HRFlowable(width=65, thickness=1.8, color=C_NAVY, hAlign="LEFT", spaceAfter=10))
    toc_entries = [
        ("<b>Section</b>", "<b>Page No.</b>"),
        ("<b>Acknowledgement</b>", "<b>ii</b>"),
        ("<b>1  Introduction</b>", "<b>2</b>"),
        ("     1.1  Objective of the Project", "2"),
        ("     1.2  Description of the Project", "3"),
        ("     1.3  Scope of the Project", "4"),
        ("          1.3.1  Use Case Model", "4"),
        ("<b>2  System Description</b>", "<b>6</b>"),
        ("     2.1  Customer/User Profiles", "6"),
        ("     2.2  Assumptions and Dependencies", "6"),
        ("     2.3  Functional Requirements", "7"),
        ("     2.4  Non-Functional Requirements", "8"),
        ("<b>3  Design</b>", "<b>9</b>"),
        ("     3.1  System Design &amp; Mathematical Formulation", "9"),
        ("          3.1.1  Empirical Validation &amp; Live Console Views", "10"),
        ("          3.1.2  E-R Diagram", "11"),
        ("          3.1.3  Data Flow Diagrams (DFDs)", "12"),
        ("     3.2  Database &amp; Artifact Schema Design", "13"),
        ("<b>4  Scheduling and Estimates</b>", "<b>14</b>"),
        ("     4.1  Development Methodology &amp; WBS Schedule", "14"),
        ("     4.2  Effort and Resource Estimation", "15"),
        ("     4.3  Risk Management and Conclusion", "16"),
    ]
    toc_rows = [
        [
            Paragraph(lhs, ParagraphStyle("TocL", parent=s_td, fontSize=9.5, leading=12.5, textColor=C_NAVY if i == 0 else C_DARK)),
            Paragraph(rhs, ParagraphStyle("TocR", parent=s_td_r, fontSize=9.5, leading=12.5, textColor=C_NAVY if i == 0 else C_DARK)),
        ]
        for i, (lhs, rhs) in enumerate(toc_entries)
    ]
    toc_tbl = Table(toc_rows, colWidths=[430, 77])
    toc_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, C_NAVY),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(toc_tbl)
    elements.append(PageBreak())

    # =========================================================================
    # ACKNOWLEDGEMENT PAGE (ii)
    # =========================================================================
    elements.append(Paragraph("Acknowledgement", ParagraphStyle("AckTitle", parent=s_sec, fontSize=18, spaceAfter=4)))
    elements.append(HRFlowable(width=155, thickness=1.8, color=C_NAVY, hAlign="LEFT", spaceAfter=14))
    elements.append(Paragraph(
        "I would like to express my sincere gratitude to my project supervisor, <b>Parambir Singh</b>, for valuable guidance, "
        "constant encouragement, and constructive feedback throughout the preparation of this Capstone Project-1 report on "
        "<b>A Robustness Evaluation and Evidence-Based Four-Class Verification Framework for Fake News Detection</b>. Their "
        "insights helped refine both the shift-ladder experimental design and the evidence-first architecture.",
        s_body,
    ))
    elements.append(Paragraph(
        "I am thankful to the <b>School of Computer Science and Engineering, Lovely Professional University</b>, for providing "
        "the academic environment, computing infrastructure, and research resources that made this project possible. I also "
        "extend gratitude to all faculty members whose instruction established the engineering foundation behind this work.",
        s_body,
    ))
    elements.append(Paragraph(
        "I am deeply grateful to my family and peers for their steady motivation, discussions, and patience during dataset "
        "preparation, audit tooling, verification logic development, and documentation.",
        s_body,
    ))
    elements.append(Paragraph("Finally, I thank everyone who directly or indirectly contributed toward completing this technical report.", s_body))
    elements.append(Spacer(1, 180))
    elements.append(HRFlowable(width="100%", thickness=0.6, color=C_BORDER, spaceAfter=10))
    elements.append(Paragraph(
        "<b>Submitted By</b><br/><b>Ankureet Cheema</b><br/>Registration Number: [Registration Number]<br/>Email: ankureetkaur@gmail.com",
        ParagraphStyle("AckSig", parent=s_td, fontSize=9.5, leading=14),
    ))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 1: TECHNICAL REPORT OVERVIEW
    # =========================================================================
    elements.append(HRFlowable(width="100%", thickness=2.6, color=C_NAVY, spaceAfter=6))
    elements.append(Paragraph("CAPSTONE PROJECT-1 TECHNICAL REPORT", ParagraphStyle("Kicker", parent=s_green, fontSize=8.8, spaceBefore=0, spaceAfter=2)))
    elements.append(Paragraph(
        "A Robustness Evaluation and Evidence-Based Four-Class Verification Framework for Fake News Detection",
        ParagraphStyle("MainT", parent=s_sec, fontSize=16, leading=20, textColor=C_DARK, spaceBefore=0, spaceAfter=3),
    ))
    elements.append(Paragraph(
        "Progressive Shift Protocols (R0&#8211;R3), Bias Diagnostics, Live Four-Class Verification, and System Design",
        ParagraphStyle("SubT", parent=s_body, fontSize=10, textColor=C_MUTED, spaceAfter=8),
    ))

    meta_rows = [
        [Paragraph("<b>Student Name</b>", s_td), Paragraph("Ankureet Cheema", s_td), Paragraph("<b>Registration / Roll No.</b>", s_td), Paragraph("[Registration Number]", s_td)],
        [Paragraph("<b>Program / Branch</b>", s_td), Paragraph("CSE / B.Tech", s_td), Paragraph("<b>Academic Term</b>", s_td), Paragraph("[Academic Term]", s_td)],
        [Paragraph("<b>Project Supervisor</b>", s_td), Paragraph("Parambir Singh", s_td), Paragraph("<b>Department / Institution</b>", s_td), Paragraph("CSE / Lovely Professional University", s_td)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[112, 138, 122, 135])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), C_ROW_ALT),
        ("BACKGROUND", (2, 0), (2, -1), C_ROW_ALT),
        ("GRID", (0, 0), (-1, -1), 0.45, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(meta_tbl)
    elements.append(Spacer(1, 10))

    abs_box = Table([[Paragraph(
        "<b>Abstract:</b> Fake news classifiers often appear strong when examples from one combined pool are split at random "
        "for testing, yet their reliability collapses once deployed on unfamiliar stories. Sharing speakers or breaking-news "
        "threads across training and evaluation lets text models lean on familiar names and topic clues instead of spotting "
        "false claims. This Capstone Project-1 report builds directly on our research paper's structured evaluation suite and "
        "companion Flask web application measuring how sharply accuracy falls once easy shortcuts are blocked across four "
        "data splits (<b>R0&#8211;R3</b>) on <b>LIAR</b> (12,836 short PolitiFact claims) and <b>PHEME</b> (1,705 annotated tweets spanning "
        "nine breaking incidents between August 2014 and March 2015). Unified preprocessing normalizes Unicode, expands short "
        "negatives, masks URLs/mentions, clusters duplicates via Disjoint Set Union, and audits source skew&#8212;uncovering nine "
        "identical LIAR statements crossing splits alongside speaker bias. Isolating speakers in LIAR (<b>R1</b>) leaves Macro-F1 "
        "nearly unchanged (0.6167 down to 0.6124), whereas PHEME event holdout (<b>R2</b>) and forward time ordering (<b>R3</b>) "
        "drop random-split performance from 0.8749 to 0.5051 and 0.4219, with fake recall falling to 0.1097. Because static "
        "word scores alone cannot verify current events or spot tampered facts, <b>/test-article</b> pairs Combined Robust v3 "
        "(0.7027 validation Macro-F1) with live publisher checks and side-by-side comparison to emit strictly one of four "
        "verdicts: <b>TRUE</b>, <b>FALSE</b>, <b>MANIPULATED</b>, or <b>UNVERIFIED</b>.",
        s_abs,
    )]], colWidths=[507])
    abs_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_ABS_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, C_TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    elements.append(abs_box)
    elements.append(Paragraph("Report Contents Overview", s_sub))
    ov_rows = [
        [Paragraph("Section", s_th), Paragraph("Title &amp; Coverage", s_th)],
        [Paragraph("<b>1</b>", s_td), Paragraph("<b>Introduction</b> &#8212; Research Motivation, Project Objectives (OBJ-01&#8211;OBJ-05), Scope, Use Case Model", s_td)],
        [Paragraph("<b>2</b>", s_td), Paragraph("<b>System Description</b> &#8212; User Profiles, Assumptions &amp; Dependencies, Functional (FR-01&#8211;FR-16) &amp; NFR Specs", s_td)],
        [Paragraph("<b>3</b>", s_td), Paragraph("<b>Design</b> &#8212; Architecture, Research Paper Validation &amp; Live GUI Screenshots, E-R, DFDs &amp; Schemas", s_td)],
        [Paragraph("<b>4</b>", s_td), Paragraph("<b>Scheduling &amp; Estimates</b> &#8212; 16-Week WBS, 480-Hour Effort Plan, Infrastructure Costs, Risk Matrix &amp; Conclusion", s_td)],
    ]
    elements.append(make_ref_table(ov_rows, [65, 442]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 2: SECTION 1.1 OBJECTIVES
    # =========================================================================
    elements.append(Paragraph("1. Introduction", s_sec))
    elements.append(HRFlowable(width="100%", thickness=1.2, color=C_NAVY, spaceAfter=6))
    elements.append(Paragraph("1.1 Objective of the Project", s_sub))
    elements.append(Paragraph(
        "Standard practice in automated fact checking gathers labeled posts into a single table, draws a random twenty-percent "
        "holdout, and treats the resulting accuracy as proof of deployment readiness. That shortcut relies on an unrealistic "
        "premise: that next month's newsroom copy and crisis rumors will reuse yesterday's phrasing. When both training and "
        "test sets share recurring speakers or posts from the same breaking story, linear models score high by memorizing names "
        "and incident words [4], [5].",
        s_body,
    ))
    elements.append(Paragraph(
        "Static archival classifiers also miss two practical needs during verification: inspecting live news wires to check "
        "whether a reported event happened today, and distinguishing an intact genuine report from a tampered copy where a "
        "rupee figure, year, quote, entity, or outcome was altered. This capstone system addresses both gaps.",
        s_body,
    ))
    elements.append(Paragraph("Primary Objectives", s_green))
    for b in [
        "<b>Unified Ingestion &amp; Cleanup:</b> Map LIAR (12,836 statements) and PHEME (1,705 tweets) into one 14-column schema (seed 42), fix Unicode, expand short negations, mask URLs/handles, and cluster duplicates via Disjoint Set Union.",
        "<b>Automated Bias &amp; Leakage Diagnostics:</b> Track duplicate crossover across splits, speaker concentration (entropy, HHI, Gini, Chi2, Cramer's V), topic JSD, and skewed PMI tokens.",
        "<b>Progressive Shift Protocols (R0&#8211;R3):</b> Enforce clustered random (R0), unseen speakers (R1), unseen crises (R2), and chronological ordering (R3) with zero-overlap checks.",
        "<b>Multi-Domain Ensemble &amp; Attribution:</b> Combine word (1&#8211;3) TF-IDF, character (3&#8211;5) TF-IDF, and 14 cues in Combined Robust v3 (0.7027 Val Macro-F1) with Top-8 token drivers.",
        "<b>Four-Class Forensic Console (/test-article):</b> Pair ML inference with live five-tier source lookup and original-article diffing to output TRUE, FALSE, MANIPULATED, or UNVERIFIED.",
    ]:
        elements.append(Paragraph("&#8226; " + b, s_bullet))

    elements.append(Paragraph("Secondary &amp; Engineering Objectives", s_green))
    for b in [
        "<b>Protect Verified Genuine News:</b> Ensure paraphrased stories corroborated by credible wires always resolve to TRUE.",
        "<b>Zero Guessing Under Uncertainty:</b> Return UNVERIFIED whenever credible proof is absent rather than guessing from style weights.",
        "<b>Reproducible Flask Dashboard:</b> Expose 11 interactive views powered by persisted artifacts and lock-guarded experiment jobs.",
    ]:
        elements.append(Paragraph("&#8226; " + b, s_bullet))

    obj_rows = [
        [Paragraph("ID", s_th), Paragraph("Focus Area", s_th), Paragraph("Target Capability", s_th), Paragraph("Verification Metric", s_th)],
        [Paragraph("<b>OBJ-01</b>", s_td), Paragraph("Leakage Isolation", s_td), Paragraph("DSU clustering &amp; zero overlap R1&#8211;R3", s_td), Paragraph("0 shared speakers/events; strict UTC order", s_td)],
        [Paragraph("<b>OBJ-02</b>", s_td), Paragraph("Bias Auditing", s_td), Paragraph("Leaks, speaker skew, JSD &amp; PMI words", s_td), Paragraph("Audits persisted across 12,836 + 1,705 rows", s_td)],
        [Paragraph("<b>OBJ-03</b>", s_td), Paragraph("Combined Model v3", s_td), Paragraph("Word+Char+14 cues soft-voting", s_td), Paragraph("0.7027 Val Macro-F1; 0.7077 accuracy", s_td)],
        [Paragraph("<b>OBJ-04</b>", s_td), Paragraph("Manipulation Diff", s_td), Paragraph("Factual edits vs. grammar rewrites", s_td), Paragraph("Edits -> MANIPULATED; rewrites -> TRUE", s_td)],
        [Paragraph("<b>OBJ-05</b>", s_td), Paragraph("Evidence Verdicts", s_td), Paragraph("Tier 1&#8211;5 live verification rules", s_td), Paragraph("Strict TRUE / FALSE / MANIPULATED / UNVERIFIED", s_td)],
    ]
    elements.append(Spacer(1, 3))
    elements.append(make_ref_table(obj_rows, [55, 100, 175, 177]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 3: 1.2 DESCRIPTION
    # =========================================================================
    elements.append(Paragraph("1.2 Description of the Project", s_sub))
    elements.append(Paragraph(
        "The proposed platform&#8212;rooted directly in our research paper&#8212;pairs a benchmark stress ladder with a Python/Flask web "
        "application (app.py). Rather than reporting a single inflated score, it quantifies how linear classifiers behave as "
        "familiarity cues are removed step by step, and bridges those failure modes online via live source verification.",
        s_body,
    ))
    elements.append(Paragraph(
        "Across experiments, both datasets share a 14-column schema (seed 42): <b>LIAR</b> contributes 12,836 political claims "
        "(binarized per Wang [1]), while <b>PHEME</b> contributes 1,705 timestamped crisis tweets across 9 breaking incidents "
        "spanning 229.85 days [2], [3]. Every baseline uses identical unigram+bigram TF-IDF (min_df = 2, L2 norm) and balanced "
        "Logistic Regression (src/models_lr.py), tuning C strictly on Validation Macro-F1 before touching Test once.",
        s_body,
    ))
    elements.append(Paragraph(
        "At /test-article and /api/predict, articles pass six checks: (1) Combined Robust v3 highlights Top-8 drivers; (2) text "
        "alignment compares against any pasted reference, store, or wire headline; (3) logic validators flag negations or broken "
        "timelines; (4) entity matchers compare names, years, monetary sums, and quotes; (5) five-tier search queries government "
        "portals, WHO/UN, wire desks (Reuters/BBC/AP/PTI), fact-checkers (Snopes/AltNews), and Wikipedia/CrossRef; and (6) "
        "evidence calibration emits TRUE, FALSE, MANIPULATED, or UNVERIFIED.",
        s_body,
    ))
    elements.append(Paragraph("Core Functional Pillars", s_green))
    for i, b in enumerate([
        "<b>Canonical Ingestion &amp; DSU Deduplication:</b> Expands short negations, masks links/handles, and clusters 12,808 LIAR and 1,641 PHEME groups.",
        "<b>Dataset Audit &amp; Bias Suite:</b> Quantifies cross-split leaks (17 within-train, 9 cross-split), speaker skew (Chi2 = 649.73, V = 0.3724), JSD (0.0125), and PMI words.",
        "<b>Progressive Evaluation Ladder (R0&#8211;R3):</b> Executes clustered random, speaker-disjoint, event-disjoint, and chronological protocols.",
        "<b>Combined Robust Ensemble (v3):</b> Soft-voting Logistic Regression, Calibrated Linear SVC, and Complement NB (0.7027 Val Macro-F1).",
        "<b>Original-Source Diff &amp; Manipulation Detector:</b> Detects altered sums, years, quotes, entities, and polarity flips while ignoring harmless grammar/voice edits.",
        "<b>Five-Tier Evidence Verifier &amp; Dashboard:</b> Queries live news wires, persists synced news, and exposes PDF, Word (.doc), and RTF exports.",
    ], 1):
        elements.append(Paragraph(f"{i}. {b}", s_bullet))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 4: 1.3 SCOPE & 1.3.1 ACTORS
    # =========================================================================
    elements.append(Paragraph("1.3 Scope of the Project", s_sub))
    elements.append(Paragraph("In-Scope Capabilities", s_green))
    for b in [
        "<b>Reproducible R0&#8211;R3 &amp; v3 Pipelines:</b> Deterministic training, C-grid sweeps, confusion counts, and overlap checks.",
        "<b>Interactive 4-Class Console (/test-article):</b> Accepts text or .txt files, reference text, Top-8 attribution, diff spans, URLs, and 10-item history.",
        "<b>Cross-Protocol Stress Comparison:</b> Evaluates an input across R0&#8211;R3 simultaneously from the UI.",
        "<b>Live RSS Sync &amp; Academic Exports:</b> Syncs Tier 1&#8211;4 feeds (/api/sync-live-news) and exports PDF/Word (.doc, .rtf) reports.",
    ]:
        elements.append(Paragraph("&#8226; " + b, s_bullet))

    elements.append(Paragraph("Out-of-Scope Boundaries", s_green))
    for b in [
        "<b>Multimedia Forensics:</b> Image, video, and audio deepfakes remain outside the text-first scope.",
        "<b>Mandatory Paid APIs:</b> Commercial search keys are optional; core retrieval operates zero-key via RSS, CrossRef, and Wikipedia.",
        "<b>Dense Transformer Fine-Tuning (Phase R4):</b> BERT/RoBERTa benchmarking and LIAR&#8596;PHEME transfer are scheduled extensions.",
    ]:
        elements.append(Paragraph("&#8226; " + b, s_bullet))

    elements.append(Paragraph("1.3.1 Use Case Model", s_sub))
    elements.append(Paragraph("Primary System Actors", s_green))
    act_rows = [
        [Paragraph("Actor", s_th), Paragraph("Type", s_th), Paragraph("Role and Primary Responsibilities", s_th)],
        [Paragraph("<b>News Analyst / User</b>", s_td), Paragraph("Primary Human", s_td), Paragraph("Submits articles/.txt, optional references; inspects 4-class verdicts, diffs, sources &amp; R0&#8211;R3 checks.", s_td)],
        [Paragraph("<b>ML Researcher</b>", s_td), Paragraph("Primary Human", s_td), Paragraph("Audits dataset bias/leakage, executes R0&#8211;R3 runs, analyzes drops, and exports papers/metrics.", s_td)],
        [Paragraph("<b>System Administrator</b>", s_td), Paragraph("Primary Human", s_td), Paragraph("Triggers RSS sync, retrains Combined Robust v3 safely, and inspects background run logs.", s_td)],
        [Paragraph("<b>ML &amp; Five-Tier Engine</b>", s_td), Paragraph("Secondary System", s_td), Paragraph("Runs clean_text_statement, v3 inference, diff detection, timeline checks, and Tier 1&#8211;5 retrieval.", s_td)],
    ]
    elements.append(make_ref_table(act_rows, [115, 92, 300]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 5: FIGURE 1.1 USE CASE DIAGRAM & SPECS
    # =========================================================================
    elements.append(_build_use_case_drawing())
    elements.append(Paragraph("Figure 1.1: High-Level Use Case Diagram for the Fake News Robustness &amp; Verification Framework", s_cap))
    elements.append(Paragraph("Detailed Use Case Specifications", s_green))
    uc_rows = [
        [Paragraph("ID", s_th), Paragraph("Name &amp; Actor", s_th), Paragraph("Main Success Scenario", s_th), Paragraph("Preconditions / Alternate", s_th)],
        [Paragraph("<b>UC-01</b>", s_td), Paragraph("Submit News / .txt (Analyst)", s_td), Paragraph("Clean text -> run v3 + 6-stage check -> emit TRUE/FALSE/MANIPULATED/UNVERIFIED.", s_td), Paragraph(">= 10 chars, >= 3 words; sparse evidence -> UNVERIFIED.", s_td)],
        [Paragraph("<b>UC-02</b>", s_td), Paragraph("Original-Source Diff (Analyst)", s_td), Paragraph("Align sentences &amp; compare number/date/quote/antonym slots vs. grammar.", s_td), Paragraph("Verified paraphrased news stays TRUE.", s_td)],
        [Paragraph("<b>UC-03</b>", s_td), Paragraph("Cross-Protocol Check (Analyst)", s_td), Paragraph("Query saved R0&#8211;R3 pipelines concurrently to compare regime stability.", s_td), Paragraph("Saved .joblib models in results/models/.", s_td)],
        [Paragraph("<b>UC-04</b>", s_td), Paragraph("Tier 1&#8211;5 Lookup (Engine)", s_td), Paragraph("Extract claims/entities/dates/quotes; query Gov/WHO/News/FactCheck/CrossRef.", s_td), Paragraph("Offline fallback returns UNVERIFIED.", s_td)],
        [Paragraph("<b>UC-05&#8211;08</b>", s_td), Paragraph("Audits, Jobs, Exports (Researcher/Admin)", s_td), Paragraph("View bias audits, run locked R0&#8211;R3 jobs, export PDF/Word, sync RSS feeds.", s_td), Paragraph("Whitelist r0&#8211;r3; HTTP 409 lock guard.", s_td)],
    ]
    elements.append(make_ref_table(uc_rows, [55, 108, 200, 144]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 6: 2. SYSTEM DESCRIPTION (2.1 & 2.2 ASSUMPTIONS)
    # =========================================================================
    elements.append(Paragraph("2. System Description", s_sec))
    elements.append(HRFlowable(width="100%", thickness=1.2, color=C_NAVY, spaceAfter=6))
    elements.append(Paragraph("2.1 Customer/User Profiles", s_sub))
    for t, desc in [
        ("1. General Readers &amp; Fact-Check Analysts", "Verify forwarded messages or edited articles with confidence scores, exact modified spans, and real source URLs."),
        ("2. ML &amp; NLP Researchers", "Evaluate distribution shift across speaker, event, and time splits using leak-free preprocessing and validation sweeps."),
        ("3. Editorial Reviewers &amp; Supervisors", "Audit Top-8 signed lexical/style explanations alongside persisted PDF and Word reports."),
        ("4. System Administrators", "Maintain live Tier 1&#8211;4 RSS synchronization, Combined Robust v3 updates, and locked background subprocess runs."),
    ]:
        elements.append(Paragraph(t, s_green))
        elements.append(Paragraph(desc, s_body))

    prof_rows = [
        [Paragraph("User Profile", s_th), Paragraph("Proficiency", s_th), Paragraph("Primary Goals", s_th), Paragraph("Key Pain Points Addressed", s_th)],
        [Paragraph("<b>News Analyst</b>", s_td), Paragraph("Low&#8211;Mod", s_td), Paragraph("Verify headlines &amp; altered copies", s_td), Paragraph("Opaque scores; missed edits; false alarms on rewrites", s_td)],
        [Paragraph("<b>ML Researcher</b>", s_td), Paragraph("High", s_td), Paragraph("Measure OOD drops &amp; shortcut bias", s_td), Paragraph("Train/test duplicate leakage; incomparable baselines", s_td)],
        [Paragraph("<b>Reviewer</b>", s_td), Paragraph("Moderate", s_td), Paragraph("Inspect URLs, diffs &amp; formal reports", s_td), Paragraph("Hardcoded dashboards; ungrounded citations", s_td)],
        [Paragraph("<b>System Admin</b>", s_td), Paragraph("High", s_td), Paragraph("Sync live news &amp; run jobs safely", s_td), Paragraph("Outdated news terms; concurrent run collisions", s_td)],
    ]
    elements.append(make_ref_table(prof_rows, [95, 68, 154, 190]))

    elements.append(Paragraph("2.2 Assumptions and Dependencies", s_sub))
    elements.append(Paragraph("Key Assumptions", s_green))
    for b in [
        "<b>Schema Consistency:</b> LIAR follows binary conversion [1] for R0/R1; v3 trains on clear-cut claims plus verified PHEME tweets.",
        "<b>Linguistic Signal:</b> Inputs supply plain English text with &ge; 10 characters and &ge; 3 alphabetic words.",
        "<b>Evidence Grounding:</b> Offline operation without reference text returns UNVERIFIED instead of guessing.",
        "<b>Test Isolation:</b> Official test.csv rows never enter v3 training or local reference lookup.",
    ]:
        elements.append(Paragraph("&#8226; " + b, s_bullet))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 7: 2.2 DEPENDENCIES & 2.3 FUNCTIONAL (PART 1)
    # =========================================================================
    elements.append(Paragraph("System Dependencies", s_green))
    dep_rows = [
        [Paragraph("Category", s_th), Paragraph("Component / Resource", s_th), Paragraph("Impact on System Operation", s_th)],
        [Paragraph("<b>ML Stack</b>", s_td), Paragraph("Python, pandas, numpy, scipy, scikit-learn, joblib", s_td), Paragraph("Cleaning, DSU clustering, TF-IDF ensembles, Chi2/JSD audits", s_td)],
        [Paragraph("<b>Web &amp; Export</b>", s_td), Paragraph("Flask (app.py), Jinja2, Chart.js, ReportLab", s_td), Paragraph("11 views, JSON APIs, PDF, MHTML Word (.doc) &amp; RTF generation", s_td)],
        [Paragraph("<b>Retrieval</b>", s_td), Paragraph("Google News RSS, Wire RSS, CrossRef, Wikipedia", s_td), Paragraph("Zero-key Tier 1&#8211;5 claim verification without fabricated links", s_td)],
        [Paragraph("<b>Artifact Store</b>", s_td), Paragraph("datasets/cleaned/, results/models/, metrics/, audit/", s_td), Paragraph("Stores canonical CSVs, live_verified_news.csv, pipelines, metrics JSONs", s_td)],
    ]
    elements.append(make_ref_table(dep_rows, [95, 192, 220]))

    elements.append(Paragraph("2.3 Functional Requirements", s_sub))
    elements.append(Paragraph("2.3.1 Data Preparation, Cleaning &amp; Bias Auditing", s_green))
    fr1_rows = [
        [Paragraph("ID", s_th), Paragraph("Priority", s_th), Paragraph("Requirement Specification", s_th)],
        [Paragraph("<b>FR-01</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Standardize LIAR (12,836) and PHEME (1,705) into 14 shared columns under seed 42.", s_td)],
        [Paragraph("<b>FR-02</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Apply Unicode NFKC, expand short negations (didn't -> did not), and mask [URL] / [USER].", s_td)],
        [Paragraph("<b>FR-03</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Apply DSU clustering (exact + Jaccard >= 0.80) so duplicates never cross splits.", s_td)],
        [Paragraph("<b>FR-04</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Audit duplicate leaks, speaker entropy/HHI/Gini, Chi2 dependence, JSD, and PMI tokens.", s_td)],
    ]
    elements.append(make_ref_table(fr1_rows, [55, 70, 382]))

    elements.append(Paragraph("2.3.2 Shift-Ladder Training (R0&#8211;R3) &amp; Multi-Domain Ensemble (v3)", s_green))
    fr2_rows = [
        [Paragraph("ID", s_th), Paragraph("Priority", s_th), Paragraph("Requirement Specification", s_th)],
        [Paragraph("<b>FR-05</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("R1, R2, and R3 assert zero shared speakers, zero shared events, and strict UTC time order.", s_td)],
        [Paragraph("<b>FR-06</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Select C in {0.01, 0.1, 1.0, 10.0, 100.0} on Validation Macro-F1; score Test once.", s_td)],
        [Paragraph("<b>FR-07</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Combined Robust v3 blends LR + Calibrated SVC + CNB on word/char TF-IDF + 14 cues.", s_td)],
        [Paragraph("<b>FR-08</b>", s_td), Paragraph("High", s_td), Paragraph("Background job API /api/experiments/run/&lt;id&gt; enforces mutex lock &amp; ID whitelist.", s_td)],
    ]
    elements.append(make_ref_table(fr2_rows, [55, 70, 382]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 8: 2.3 FUNCTIONAL (PART 2) & 2.4 NFR
    # =========================================================================
    elements.append(Paragraph("2.3.3 Live Verification, Manipulation Detection &amp; Console APIs", s_green))
    fr3_rows = [
        [Paragraph("ID", s_th), Paragraph("Priority", s_th), Paragraph("Requirement Specification", s_th)],
        [Paragraph("<b>FR-09</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("/test-article &amp; /api/predict accept text/.txt (>= 10 chars, >= 3 words) and return 4 strict labels.", s_td)],
        [Paragraph("<b>FR-10</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Extract headline, central claims, entities, dates, currencies/numbers, and quotes.", s_td)],
        [Paragraph("<b>FR-11</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Query Tier 1&#8211;5 sources and return only real verified URLs without fabricating citations.", s_td)],
        [Paragraph("<b>FR-12</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Compare against reference articles/wire headlines to detect altered numbers, dates, quotes, entities.", s_td)],
        [Paragraph("<b>FR-13</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Ignore harmless grammar, contractions, spelling variants, rearrangements, and voice edits.", s_td)],
        [Paragraph("<b>FR-14</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Corroborated genuine or paraphrased news always returns TRUE without diff override.", s_td)],
        [Paragraph("<b>FR-15</b>", s_td), Paragraph("Mandatory", s_td), Paragraph("Return UNVERIFIED with an uncertainty reason whenever reliable evidence is insufficient.", s_td)],
        [Paragraph("<b>FR-16</b>", s_td), Paragraph("High", s_td), Paragraph("Expose Top-8 feature weights, R0&#8211;R3 stress check, live RSS sync, PDF &amp; Word (.doc) exports.", s_td)],
    ]
    elements.append(make_ref_table(fr3_rows, [55, 70, 382]))

    elements.append(Paragraph("2.4 Non-Functional Requirements", s_sub))
    nfr_rows = [
        [Paragraph("Category", s_th), Paragraph("ID", s_th), Paragraph("Quality Attribute &amp; Measurable Acceptance Criterion", s_th)],
        [Paragraph("<b>Determinism</b>", s_td), Paragraph("NFR-01", s_td), Paragraph("Pin random_state = 42 across all splits, DSU clusters, and classifiers.", s_td)],
        [Paragraph("<b>Latency</b>", s_td), Paragraph("NFR-02", s_td), Paragraph("Enforce 4.0s HTTP timeouts within a bounded 12.0s external verification budget.", s_td)],
        [Paragraph("<b>Fidelity</b>", s_td), Paragraph("NFR-03", s_td), Paragraph("Render dashboard tables and reports strictly from persisted metrics JSON/CSV files.", s_td)],
        [Paragraph("<b>Concurrency</b>", s_td), Paragraph("NFR-04", s_td), Paragraph("Guard lazy model loading and background runs with threading locks.", s_td)],
        [Paragraph("<b>Explainability</b>", s_td), Paragraph("NFR-05", s_td), Paragraph("Expose confidence, explanation, original source, diffs, real URLs, and debug trace.", s_td)],
        [Paragraph("<b>Testability</b>", s_td), Paragraph("NFR-06", s_td), Paragraph("Verify TRUE, FALSE, MANIPULATED, UNVERIFIED &amp; paraphrase cases in automated tests.", s_td)],
    ]
    elements.append(make_ref_table(nfr_rows, [85, 55, 367]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 9: 3. DESIGN, ARCHITECTURE, FORMULAS & LIAR AUDIT
    # =========================================================================
    elements.append(Paragraph("3. Design", s_sec))
    elements.append(HRFlowable(width="100%", thickness=1.2, color=C_NAVY, spaceAfter=6))
    elements.append(Paragraph("3.1 System Design &amp; Mathematical Formulation", s_sub))
    for i, b in enumerate([
        "<b>Presentation &amp; Download Tier (app.py, gui/templates/):</b> Serves 11 web routes, JSON APIs, PDF, Word (.doc/.rtf), and PPTX exports.",
        "<b>Orchestration Tier (gui/predictor.py, data_loader.py, runner.py):</b> Enforces cleaning parity, caches models, and manages locked runs.",
        "<b>Verification &amp; Diff Tier (src/improved_detector.py, fact_verifier.py, manipulation_detector.py):</b> Runs SoftVotingEnsemble, 6-stage verification, 5-tier lookup, and text alignment.",
        "<b>Persistence Tier (datasets/cleaned/, results/):</b> Stores canonical CSVs, live synced feeds, serialized .joblib models, JSON metrics, and PNG plots.",
    ], 1):
        elements.append(Paragraph(f"{i}. {b}", s_bullet))

    elements.append(Paragraph("Mathematical Formulations", s_green))
    elements.append(Paragraph("Intra-dataset robustness drop relative to clustered random split R0 is measured as:", s_body))
    elements.append(Paragraph("Relative Drop = (R0 Score &#8722; Rk Score) / R0 Score     (1)", s_eq))
    elements.append(Paragraph(
        "Each token ti in cleaned input x contributes signed attribution weight wi = beta_i * TF-IDF(ti, x), ranking the Top-8 "
        "Fake-leaning (+) and Real-leaning (-) drivers.",
        s_body,
    ))
    elements.append(Paragraph("Table 3.0a: LIAR Corpus Audit &amp; Bias Diagnostics (N = 12,836)", s_tbl_lbl))
    liar_rows = [
        [Paragraph("Audit Dimension", s_th), Paragraph("Metric / Scope", s_th), Paragraph("Observed Result", s_th)],
        [Paragraph("Corpus Split &amp; Leakage", s_td), Paragraph("Train / Valid / Test | Within / Cross leaks", s_td), Paragraph("10,269 / 1,284 / 1,283 | 17 / 9 (5 val, 4 test)", s_td_r)],
        [Paragraph("Near-Duplicates &amp; Missing", s_td), Paragraph("5,000 sampled (J>=0.80) | Missing job / state", s_td), Paragraph("11 pairs (12,808 clusters) | 28.26% / 21.55%", s_td_r)],
        [Paragraph("Speaker Spread", s_td), Paragraph("2,916 speakers (Obama 493, Trump 274, Clinton 239)", s_td), Paragraph("Entropy 9.6502b / Gini 0.6407", s_td_r)],
        [Paragraph("Speaker Link &amp; Topics", s_td), Paragraph("Top 97 speakers (4,686 rows) | 142 topics JSD", s_td), Paragraph("Chi2 = 649.73 (V=0.3724) | JSD = 0.0125", s_td_r)],
        [Paragraph("Skewed Unigram PMI", s_td), Paragraph("1,317 frequent unigrams (Fake vs. Real)", s_td), Paragraph("Fake: ken 1.098, radical 0.985 | Real: twenty 0.831", s_td_r)],
    ]
    elements.append(make_ref_table(liar_rows, [130, 195, 182]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 10: 3.1.1 EMPIRICAL VALIDATION & LIVE SCREENSHOTS
    # =========================================================================
    elements.append(Paragraph("3.1.1 Empirical Validation &amp; Live Console Views", s_sub))
    elements.append(Paragraph(
        "Held-out results from our research paper (Table 3.0b) confirm why static bag-of-words baselines collapse across unseen "
        "incidents and future dates, motivating the live console verdicts shown in Figures 3.1a&#8211;3.1c.",
        s_body,
    ))
    elements.append(Paragraph("Table 3.0b: Held-Out Test Performance (R0&#8211;R3) &amp; Combined Robust v3 Validation", s_tbl_lbl))
    res_rows = [
        [Paragraph("Regime / Model", s_th), Paragraph("Notes", s_th), Paragraph("Macro-F1", s_th), Paragraph("Accuracy", s_th), Paragraph("Fake Recall / Rel. Drop", s_th)],
        [Paragraph("R0: Random (LIAR)", s_td), Paragraph("C=0.01", s_td_r), Paragraph("<b>0.6167</b>", s_td_r), Paragraph("0.6188", s_td_r), Paragraph("0.6256 Rec | Baseline", s_td_r)],
        [Paragraph("R1: Speaker-Disjoint (LIAR)", s_td), Paragraph("C=1.0", s_td_r), Paragraph("<b>0.6124</b>", s_td_r), Paragraph("0.6170", s_td_r), Paragraph("0.5585 Rec | -0.0070", s_td_r)],
        [Paragraph("R0: Random (PHEME)*", s_td), Paragraph("C=10.0", s_td_r), Paragraph("<b>0.8749</b>", s_td_r), Paragraph("0.8856", s_td_r), Paragraph("FPR 0.0980 | Baseline", s_td_r)],
        [Paragraph("R2: Event-Disjoint (PHEME)", s_td), Paragraph("C=10.0", s_td_r), Paragraph("<b>0.5051</b>", s_td_r), Paragraph("0.5933", s_td_r), Paragraph("0.2258 Rec | -0.4227", s_td_r)],
        [Paragraph("R3: Temporal (PHEME)", s_td), Paragraph("C=100.0", s_td_r), Paragraph("<b>0.4219</b>", s_td_r), Paragraph("0.5279", s_td_r), Paragraph("<b>0.1097</b> Rec | -0.5178", s_td_r)],
        [Paragraph("<b>Combined Robust v3 (Val)</b>", s_td), Paragraph("7,597/1,341", s_td_r), Paragraph("<b>0.7027</b>", s_td_r), Paragraph("<b>0.7077</b>", s_td_r), Paragraph("Rec 0.731 R / 0.676 F", s_td_r)],
    ]
    elements.append(make_ref_table(res_rows, [145, 65, 62, 62, 173]))
    elements.append(Spacer(1, 6))

    fig_ab = Table([
        [_safe_image("media_1796844527232_f5b24d3b.jpg", 242, 132), _safe_image("media_1796844527248_8c8fb3d2.jpg", 242, 132)],
        [
            Paragraph("<b>Fig. 3.1a (TRUE):</b> Diplomatic claim backed across 5 credible domains (75.6% confidence), overriding ML's 65.9% FAKE lean.", s_shot_cap),
            Paragraph("<b>Fig. 3.1b (MANIPULATED):</b> Election-year edits (2027 -> 2025/2023; 96.4% alignment) caught at 96.2% confidence.", s_shot_cap),
        ],
    ], colWidths=[252, 252])
    fig_ab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_ROW_ALT),
        ("BOX", (0, 0), (0, -1), 0.5, C_BORDER),
        ("BOX", (1, 0), (1, -1), 0.5, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(fig_ab)
    elements.append(Spacer(1, 6))

    fig_c = Table([
        [_safe_image("media_1796844527253_1037947a.jpg", 340, 176)],
        [Paragraph("<b>Fig. 3.1c (FALSE):</b> Fabricated Martian penguins claim classified FALSE under Combined Robust v3 alongside Top-8 token/style drivers.", s_shot_cap)],
    ], colWidths=[504])
    fig_c.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_ROW_ALT),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(fig_c)
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 11: 3.1.2 E-R DIAGRAM
    # =========================================================================
    elements.append(Paragraph("3.1.2 E-R Diagram", s_sub))
    elements.append(Paragraph(
        "Figure 3.2 illustrates the Entity-Relationship model uniting benchmark rows, DSU duplicate clusters, R0&#8211;R3/v3 "
        "experiment runs, trained pipelines, synced news records, verification requests, extracted claims, evidence citations, and diffs.",
        s_body,
    ))
    elements.append(Spacer(1, 16))
    elements.append(_build_er_drawing())
    elements.append(Paragraph("Figure 3.2: Conceptual Entity-Relationship (E-R) Diagram of Core Entities and Cardinalities", s_cap))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 12: 3.1.3 DATA FLOW DIAGRAMS
    # =========================================================================
    elements.append(Paragraph("3.1.3 Data Flow Diagrams (DFDs)", s_sub))
    elements.append(Paragraph("Level 0 DFD (Context Diagram)", s_green))
    elements.append(_build_dfd_level0_drawing())
    elements.append(Paragraph("Figure 3.3: Level 0 Data Flow Diagram (Context Diagram)", s_cap))

    elements.append(Paragraph("Level 1 DFD (Core Process Decomposition)", s_green))
    elements.append(_build_dfd_level1_drawing())
    elements.append(Paragraph("Figure 3.4: Level 1 Data Flow Diagram Showing Core Processes and Persisted Stores", s_cap))

    elements.append(Paragraph("Table 3.1: Level 2 Process Decomposition (Diffing &amp; Verdict Synthesis)", s_tbl_lbl))
    l2_rows = [
        [Paragraph("Sub-Process", s_th), Paragraph("Inputs", s_th), Paragraph("Transformation Logic", s_th), Paragraph("Outputs", s_th)],
        [Paragraph("<b>2.1 Align &amp; Diff</b>", s_td), Paragraph("Submitted, Original / Wire", s_td), Paragraph("Aligns sentences; compares sums, dates, quotes &amp; antonyms vs. grammar.", s_td), Paragraph("INTACT / MANIPULATED", s_td)],
        [Paragraph("<b>4.1 Verify Claims</b>", s_td), Paragraph("Claims, entities, sums, quotes", s_td), Paragraph("Queries Tier 1&#8211;5 feeds; assigns SUPPORTS / CONTRADICTS stance.", s_td), Paragraph("Verified claims &amp; URLs", s_td)],
        [Paragraph("<b>5.1 Synthesize</b>", s_td), Paragraph("ML, Fact check, Original diff", s_td), Paragraph("Enforces evidence-first precedence so verified rewrites stay TRUE.", s_td), Paragraph("TRUE/FALSE/MANIP/UNV", s_td)],
    ]
    elements.append(make_ref_table(l2_rows, [88, 115, 198, 106]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 13: 3.2 DATABASE & ARTIFACT SCHEMA DESIGN
    # =========================================================================
    elements.append(Paragraph("3.2 Database &amp; Artifact Schema Design", s_sub))
    elements.append(Paragraph("Persisted datasets, live feeds, serialized pipelines, and runtime responses adhere to structured schemas with strict test-split isolation.", s_body))
    schema_tables = [
        ("Table 1: canonical_dataset_records (datasets/cleaned/train.csv, valid.csv, test.csv, pheme_cleaned.csv)", [
            ("id / cluster_id", "VARCHAR / INT", "PRIMARY KEY / NOT NULL", "Unique claim/tweet identifier and DSU cluster grouping key."),
            ("statement / cleaned_statement", "TEXT", "NOT NULL", "Raw assertion alongside NFKC/contraction/[URL]/[USER] cleaned text."),
            ("label / original_label", "INT / VARCHAR", "CHECK (0, 1)", "Binary ground truth (0 = Real, 1 = Fake) and native multi-class tag."),
            ("speaker / event / timestamp", "VARCHAR / UTC", "NULLABLE", "Speaker identity (LIAR), crisis slug, and UTC timestamp (PHEME)."),
        ]),
        ("Table 2: live_verified_news (datasets/cleaned/live_verified_news.csv)", [
            ("cleaned_statement", "TEXT", "UNIQUE, NOT NULL", "Deduplicated cleaned headline and summary harvested from RSS feeds."),
            ("label / source_tier", "INT / INT", "0 or 1 / Tier 1&#8211;4", "0 for verified wire reports (Tiers 1&#8211;3); 1 strictly for fact-check debunks."),
            ("source_domain / source_url", "VARCHAR / TEXT", "NOT NULL", "Verified domain classification and canonical publisher link."),
        ]),
        ("Table 3: experiment_metrics &amp; combined_robust_v3_meta (results/metrics/*.json, models/*.json)", [
            ("exp_id / selected_c", "VARCHAR / FLOAT", "NOT NULL", "Protocol ID (r0&#8211;r3, v3) and validation-selected regularization C."),
            ("macro_f1 / accuracy / fpr", "NUMERIC(5,4)", "NOT NULL", "Held-out evaluation metrics and confusion matrix counts (tn, fp, fn, tp)."),
            ("zero_overlap_verified", "JSONB / BOOL", "NOT NULL", "Speaker, event, cluster, and chronological boundary checks."),
        ]),
        ("Table 4: verification_response_payload (/api/predict JSON &amp; Session History)", [
            ("final_classification", "ENUM", "4-Class Strict", "One of TRUE, FALSE, MANIPULATED, or UNVERIFIED."),
            ("confidence_score", "FLOAT", "0.0 to 99.0", "Evidence-calibrated confidence percentage (capped &lt;= 60% when UNVERIFIED)."),
            ("original_source / changes", "JSON / ARRAY", "NULLABLE", "Matched original article metadata and extracted numeric/date/quote diffs."),
            ("supporting_sources / reason", "ARRAY / TEXT", "NOT NULL", "Real Tier 1&#8211;5 citation URLs plus uncertainty reason when UNVERIFIED."),
        ]),
    ]
    for title, cols in schema_tables:
        elements.append(Paragraph(title, s_tbl_lbl))
        rows = [[Paragraph("Column / Field", s_th), Paragraph("Type", s_th), Paragraph("Constraints", s_th), Paragraph("Description", s_th)]]
        for c, t, k, desc in cols:
            rows.append([Paragraph(c, s_td), Paragraph(t, s_td), Paragraph(k, s_td), Paragraph(desc, s_td)])
        elements.append(make_ref_table(rows, [118, 72, 92, 225]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 14: 4.1 METHODOLOGY & 4.2 WBS
    # =========================================================================
    elements.append(Paragraph("4. Scheduling and Estimates", s_sec))
    elements.append(HRFlowable(width="100%", thickness=1.2, color=C_NAVY, spaceAfter=6))
    elements.append(Paragraph("4.1 Development Methodology", s_sub))
    elements.append(Paragraph(
        "Execution follows an <b>Iterative Agile-Hybrid Capstone Methodology</b> over 16 weeks: dataset normalization and bias "
        "audits in Weeks 1&#8211;3; shift-ladder pipelines (R0&#8211;R3) and Combined Robust v3 modeling in Weeks 4&#8211;8; six-layer "
        "external verification, manipulation diffing, and Flask integration in Weeks 9&#8211;12; and automated testing, paper "
        "synchronization, and report completion in Weeks 13&#8211;16.",
        s_body,
    ))
    elements.append(Paragraph("4.2 Work Breakdown Structure (WBS) and Schedule", s_sub))
    wbs_rows = [
        [Paragraph("WBS", s_th), Paragraph("Work Package", s_th), Paragraph("Timeline", s_th), Paragraph("Key Deliverables", s_th), Paragraph("Milestone", s_th)],
        [Paragraph("<b>1.0</b>", s_td), Paragraph("Ingestion &amp; Audits", s_td), Paragraph("Wks 1&#8211;3", s_td), Paragraph("14-col schema, clean_text_statement, DSU clusters, JSD/PMI audits.", s_td), Paragraph("M1: Audits Done", s_td)],
        [Paragraph("<b>2.0</b>", s_td), Paragraph("Shift Ladder (R0&#8211;R3)", s_td), Paragraph("Wks 4&#8211;6", s_td), Paragraph("Speaker/event/time splits, C tuning, .joblib &amp; metrics JSONs.", s_td), Paragraph("M2: R0&#8211;R3 Freeze", s_td)],
        [Paragraph("<b>3.0</b>", s_td), Paragraph("Combined Model v3", s_td), Paragraph("Wks 7&#8211;8", s_td), Paragraph("Word+Char TF-IDF + 14 cues ensemble (0.7027 Val Macro-F1).", s_td), Paragraph("M3: v3 Ready", s_td)],
        [Paragraph("<b>4.0</b>", s_td), Paragraph("Verification &amp; Diff", s_td), Paragraph("Wks 9&#8211;11", s_td), Paragraph("fact_verifier.py, manipulation_detector.py, 4-class rules.", s_td), Paragraph("M4: Verifier Live", s_td)],
        [Paragraph("<b>5.0</b>", s_td), Paragraph("Flask UI &amp; Testing", s_td), Paragraph("Wks 12&#8211;14", s_td), Paragraph("11 routes, /test-article console, offline verification tests.", s_td), Paragraph("M5: QA Sign-Off", s_td)],
        [Paragraph("<b>6.0</b>", s_td), Paragraph("Papers &amp; Report", s_td), Paragraph("Wks 15&#8211;16", s_td), Paragraph("6-page Paper (PDF/.doc), 8-slide deck, Capstone Project-1 PDF.", s_td), Paragraph("M6: Final Submit", s_td)],
    ]
    elements.append(make_ref_table(wbs_rows, [38, 102, 58, 224, 85]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 15: 4.3 EFFORT & INFRASTRUCTURE
    # =========================================================================
    elements.append(Paragraph("4.3 Effort and Resource Estimation", s_sub))
    elements.append(Paragraph("Bottom-up task estimation totals <b>480 person-hours</b> across the 16-week capstone schedule.", s_body))
    eff_rows = [
        [Paragraph("Engineering Activity", s_th), Paragraph("Hours", s_th), Paragraph("Share", s_th), Paragraph("Primary Focus", s_th)],
        [Paragraph("Preprocessing, DSU Clustering &amp; Bias Audits", s_td), Paragraph("72 hrs", s_td_r), Paragraph("15.0%", s_td_r), Paragraph("Data integrity, leak detection &amp; skew metrics", s_td)],
        [Paragraph("R0&#8211;R3 Protocols &amp; Combined Robust v3 Modeling", s_td), Paragraph("112 hrs", s_td_r), Paragraph("23.3%", s_td_r), Paragraph("Zero-overlap splits, C tuning &amp; ensemble calibration", s_td)],
        [Paragraph("Five-Tier Fact Verifier &amp; Manipulation Diff Engine", s_td), Paragraph("128 hrs", s_td_r), Paragraph("26.7%", s_td_r), Paragraph("Claim extraction, diff tolerance &amp; 4-class priority rules", s_td)],
        [Paragraph("Flask Dashboard, Live Sync &amp; Report Generators", s_td), Paragraph("96 hrs", s_td_r), Paragraph("20.0%", s_td_r), Paragraph("/test-article console, Chart.js &amp; PDF/Word exporters", s_td)],
        [Paragraph("Automated Testing &amp; Technical Documentation", s_td), Paragraph("72 hrs", s_td_r), Paragraph("15.0%", s_td_r), Paragraph("Regression suite, 6-page paper &amp; Capstone report", s_td)],
        [Paragraph("<b>Total Estimated Effort</b>", s_td), Paragraph("<b>480 hrs</b>", s_td_r), Paragraph("<b>100.0%</b>", s_td_r), Paragraph("<b>16-Week Capstone Schedule</b>", s_td)],
    ]
    elements.append(make_ref_table(eff_rows, [205, 58, 55, 189]))

    elements.append(Paragraph("Infrastructure and Tooling Cost Structure", s_green))
    cost_rows = [
        [Paragraph("Resource Category", s_th), Paragraph("Specification / Tier", s_th), Paragraph("Estimated Cost / Tier", s_th)],
        [Paragraph("<b>Compute Runtime</b>", s_td), Paragraph("Local Python 3.10+ CPU workstation (no mandatory GPU)", s_td), Paragraph("Zero / Institutional PC", s_td)],
        [Paragraph("<b>Fact Verification Feeds</b>", s_td), Paragraph("Google News RSS, Wire RSS, CrossRef API, Wikipedia API", s_td), Paragraph("Free / Zero-key tier", s_td)],
        [Paragraph("<b>Optional Search APIs</b>", s_td), Paragraph("Google Fact Check Tools, Serper, or Tavily API (env vars)", s_td), Paragraph("Optional quota tier", s_td)],
        [Paragraph("<b>Local Artifact Store</b>", s_td), Paragraph("CSV, JSON &amp; serialized .joblib pipelines (~150 MB)", s_td), Paragraph("Minimal local storage", s_td)],
    ]
    elements.append(make_ref_table(cost_rows, [125, 247, 135]))
    elements.append(PageBreak())

    # =========================================================================
    # PAGE 16: 4.4 RISK MANAGEMENT & 4.5 CONCLUSION
    # =========================================================================
    elements.append(Paragraph("4.4 Risk Management and Mitigation Plan", s_sub))
    risk_rows = [
        [Paragraph("ID", s_th), Paragraph("Risk Description", s_th), Paragraph("Prob.", s_th), Paragraph("Imp.", s_th), Paragraph("Mitigation &amp; Contingency Strategy", s_th)],
        [Paragraph("<b>R-01</b>", s_td), Paragraph("Unseen crisis words collapsing Fake recall (R3: 0.1097).", s_td), Paragraph("High", s_td), Paragraph("High", s_td), Paragraph("Pair ML scoring with live Tier 1&#8211;5 source retrieval.", s_td)],
        [Paragraph("<b>R-02</b>", s_td), Paragraph("Paraphrased true news mislabeled MANIPULATED/FALSE.", s_td), Paragraph("Med", s_td), Paragraph("High", s_td), Paragraph("Ignore grammar/voice rewrites; forbid auto-diff override on TRUE.", s_td)],
        [Paragraph("<b>R-03</b>", s_td), Paragraph("Duplicate leakage inflating benchmarks (9 LIAR leaks).", s_td), Paragraph("Med", s_td), Paragraph("High", s_td), Paragraph("Apply DSU clustering &amp; automated zero-overlap checks.", s_td)],
        [Paragraph("<b>R-04</b>", s_td), Paragraph("External RSS/APIs timing out or offline.", s_td), Paragraph("Med", s_td), Paragraph("Med", s_td), Paragraph("4.0s HTTP timeouts, caching &amp; safe fallback to UNVERIFIED.", s_td)],
        [Paragraph("<b>R-05</b>", s_td), Paragraph("Concurrent UI runs corrupting metrics JSONs.", s_td), Paragraph("Low", s_td), Paragraph("Med", s_td), Paragraph("Enforce threading.Lock() &amp; r0&#8211;r3 whitelisting.", s_td)],
    ]
    elements.append(make_ref_table(risk_rows, [40, 152, 42, 42, 231]))

    elements.append(Paragraph("4.5 Conclusion", s_sub))
    elements.append(Paragraph(
        "This Capstone Project-1 report builds directly upon our research paper's robustness evaluation and live verification "
        "engineering across <b>12,836</b> PolitiFact claims and <b>1,705</b> dated PHEME crisis tweets. Experimental evidence under "
        "R0&#8211;R3 proves that random splits obscure steep real-world degradation&#8212;most visibly on breaking news where "
        "Macro-F1 falls from 0.8749 (R0) to 0.5051 (R2) and 0.4219 (R3, catching 0.1097 of fake tweets).",
        s_body,
    ))
    elements.append(Paragraph(
        "By uniting leak-free evaluation partitions and the calibrated <b>0.7027</b> Macro-F1 Combined Robust v3 ensemble with "
        "live Tier 1&#8211;5 publisher checking and side-by-side manipulation diffing at <b>/test-article</b>, the platform delivers "
        "transparent, accountable verdicts across four distinct outcomes: <b>TRUE</b> for corroborated or harmlessly paraphrased "
        "news, <b>FALSE</b> for proven fabrications, <b>MANIPULATED</b> for altered genuine originals, and <b>UNVERIFIED</b> "
        "whenever reliable proof stops short.",
        s_body,
    ))

    doc.build(elements, onFirstPage=_draw_capstone_chrome, onLaterPages=_draw_capstone_chrome)
    if output_path is not None:
        return output_path.read_bytes()
    buffer.seek(0)
    return buffer.getvalue()
