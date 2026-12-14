"""
9-Slide Capstone & GUI PowerPoint (.pptx) Generator using Python Standard Library (OpenXML).

Builds a 9-slide 16:9 widescreen presentation uniting the 6-page Fake News Robustness
research paper, Capstone Project-1 Technical Report (supervised by Parambir Singh),
the LPU logo, empirical R0-R3/v3 results, and updated /test-article GUI screenshots.
"""

import io
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from gui.capstone_report_gen import _ensure_lpu_logo_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADED_MEDIA_DIR = Path(
    r"C:/Users/Hp/.gemini/antigravity/brain/41313f70-1862-4cca-aff1-8ba2c86553d7/.user_uploaded"
)
SCREENSHOT_SEARCH_DIRS = (
    PROJECT_ROOT / "paper" / "screenshots",
    UPLOADED_MEDIA_DIR,
)

# 16:9 Widescreen slide size in EMUs (13.333 in x 7.5 in; 1 in = 914400 EMUs)
SLIDE_W = 12192000
SLIDE_H = 6858000


def _parse_image_bytes(raw: bytes) -> Tuple[bytes, str, int, int]:
    """Extracts actual format ('png' or 'jpg') and pixel (width, height) from image bytes."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
        w = int.from_bytes(raw[16:20], "big")
        h = int.from_bytes(raw[20:24], "big")
        return (raw, "png", max(1, w), max(1, h))
    w, h = 1000, 540
    i, n = 2, len(raw)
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
            ph = int.from_bytes(raw[i + 3:i + 5], "big")
            pw = int.from_bytes(raw[i + 5:i + 7], "big")
            if pw > 0 and ph > 0:
                w, h = pw, ph
                break
        i += max(2, seg_len)
    return (raw, "jpg", w, h)


def _detect_image_info(filename: str) -> Optional[Tuple[bytes, str, int, int]]:
    """Loads screenshot bytes from search paths and returns (raw, ext, w, h)."""
    for base_dir in SCREENSHOT_SEARCH_DIRS:
        path = base_dir / filename
        if path.exists():
            return _parse_image_bytes(path.read_bytes())
    return None


def _fit_box(px_w: int, px_h: int, box_x: int, box_y: int, box_w: int, box_h: int) -> Tuple[int, int, int, int]:
    """Centers an image inside (box_x, box_y, box_w, box_h) while preserving aspect ratio."""
    scale = min(box_w / max(1, px_w), box_h / max(1, px_h))
    out_w = int(px_w * scale)
    out_h = int(px_h * scale)
    out_x = box_x + (box_w - out_w) // 2
    out_y = box_y + (box_h - out_h) // 2
    return (out_x, out_y, out_w, out_h)


def _rect_xml(
    sp_id: int,
    name: str,
    x: int,
    y: int,
    w: int,
    h: int,
    fill_hex: str,
    border_hex: Optional[str] = None,
) -> str:
    ln_xml = (
        f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:ln>'
        if border_hex
        else '<a:ln><a:noFill/></a:ln>'
    )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="{escape(name)}"/><p:cNvSpPr/>'
        f'<p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/>'
        f'<a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="roundRect">'
        f'<a:avLst><a:gd name="adj" fmla="val 3500"/></a:avLst></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>{ln_xml}</p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="60000" tIns="40000" rIns="60000" bIns="40000"/>'
        f'<a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'
    )


def _textbox_xml(
    sp_id: int,
    name: str,
    x: int,
    y: int,
    w: int,
    h: int,
    paragraphs: List[Tuple[str, int, bool, str, bool]],
    fill_hex: Optional[str] = None,
    border_hex: Optional[str] = None,
    align: str = "l",
    anchor: str = "t",
) -> str:
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>' if fill_hex else "<a:noFill/>"
    ln_xml = (
        f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:ln>'
        if border_hex
        else '<a:ln><a:noFill/></a:ln>'
    )
    p_xml_list = []
    for text, pt, bold, color, is_bullet in paragraphs:
        sz = int(pt * 100)
        b_attr = ' b="1"' if bold else ""
        if is_bullet:
            p_pr = f'<a:pPr algn="{align}" marL="228600" indent="-228600"><a:spcAft><a:spcPts val="500"/></a:spcAft><a:buChar char="&#8226;"/></a:pPr>'
        else:
            p_pr = f'<a:pPr algn="{align}"><a:spcAft><a:spcPts val="500"/></a:spcAft><a:buNone/></a:pPr>'
        p_xml_list.append(
            f'<a:p>{p_pr}<a:r><a:rPr lang="en-US" sz="{sz}"{b_attr} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="Calibri"/></a:rPr>'
            f'<a:t>{escape(text)}</a:t></a:r></a:p>'
        )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sp_id}" name="{escape(name)}"/><p:cNvSpPr txBox="1"/>'
        f'<p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/>'
        f'<a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="roundRect">'
        f'<a:avLst><a:gd name="adj" fmla="val 2500"/></a:avLst></a:prstGeom>'
        f'{fill_xml}{ln_xml}</p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" anchor="{anchor}" lIns="110000" tIns="85000" rIns="110000" bIns="85000"/>'
        f'<a:lstStyle/>{"".join(p_xml_list)}</p:txBody></p:sp>'
    )


def _pic_xml(sp_id: int, name: str, rel_id: str, x: int, y: int, w: int, h: int) -> str:
    return (
        f'<p:pic><p:nvPicPr><p:cNvPr id="{sp_id}" name="{escape(name)}"/>'
        f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'<a:ln w="12700"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:ln></p:spPr></p:pic>'
    )


def _wrap_slide(shapes_xml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="F8FAFC"/></a:solidFill><a:effectLst/></a:bgPr></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
        '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        f'{shapes_xml}'
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def _header_and_footer(slide_num: int, total_slides: int, title: str, tag: str) -> str:
    shapes = []
    shapes.append(_rect_xml(2, "TopBar", 0, 0, SLIDE_W, 95000, "0F766E"))
    shapes.append(_textbox_xml(
        3, "SlideTag", 450000, 180000, 3200000, 340000,
        [(tag, 10, True, "0F766E", False)],
        fill_hex="CCFBF1", border_hex="99F6E4", align="ctr", anchor="ctr",
    ))
    shapes.append(_textbox_xml(
        4, "SlideTitle", 450000, 540000, 11292000, 620000,
        [(title, 23, True, "0F172A", False)],
    ))
    shapes.append(_rect_xml(5, "FooterLine", 450000, 6370000, 11292000, 14000, "CBD5E1"))
    shapes.append(_textbox_xml(
        6, "FooterLeft", 450000, 6400000, 8600000, 340000,
        [("Ankureet Cheema (LPU CSE)  |  Supervisor: Parambir Singh  |  /test-article Console", 10, False, "475569", False)],
    ))
    shapes.append(_textbox_xml(
        7, "FooterRight", 9800000, 6400000, 1942000, 340000,
        [(f"Slide {slide_num} of {total_slides}", 10, True, "334155", False)],
        align="r",
    ))
    return "".join(shapes)


def generate_gui_presentation_pptx(output_path: Optional[Path] = None) -> bytes:
    """Generates a 9-slide widescreen (.pptx) Capstone & GUI deck with LPU logo and Parambir Singh."""
    total = 9
    media_files: Dict[str, bytes] = {}
    slide_rels: Dict[int, List[Tuple[str, str]]] = {i: [] for i in range(1, total + 1)}

    def register_img_bytes(slide_idx: int, raw_info: Optional[Tuple[bytes, str, int, int]], img_name_base: str) -> Optional[Tuple[str, int, int]]:
        if not raw_info:
            return None
        raw, ext, pw, ph = raw_info
        media_name = f"{img_name_base}.{ext}"
        media_files[media_name] = raw
        r_id = f"rId{len(slide_rels[slide_idx]) + 2}"
        slide_rels[slide_idx].append((r_id, f"../media/{media_name}"))
        return (r_id, pw, ph)

    def register_img(slide_idx: int, filename: str, img_name_base: str) -> Optional[Tuple[str, int, int]]:
        return register_img_bytes(slide_idx, _detect_image_info(filename), img_name_base)

    slides_xml: List[str] = []

    # -------------------------------------------------------------------------
    # SLIDE 1: Title Slide (Capstone Project + LPU Logo + Supervisor)
    # -------------------------------------------------------------------------
    lpu_info = None
    lpu_path = _ensure_lpu_logo_file()
    if lpu_path is not None and lpu_path.exists():
        lpu_info = _parse_image_bytes(lpu_path.read_bytes())
    lpu_pic = register_img_bytes(1, lpu_info, "lpu_logo")

    s1 = [
        _rect_xml(2, "HeroBg", 0, 0, SLIDE_W, SLIDE_H, "0F172A"),
        _rect_xml(3, "TopStripe", 0, 0, SLIDE_W, 130000, "0D9488"),
        _textbox_xml(
            4, "Badge", 700000, 620000, 4800000, 420000,
            [("CAPSTONE PROJECT-1  |  RESEARCH & GUI PRESENTATION", 11, True, "5EEAD4", False)],
            fill_hex="134E4A", border_hex="0D9488", align="ctr", anchor="ctr",
        ),
    ]
    if lpu_pic:
        r_lpu, lw, lh = lpu_pic
        s1.append(_rect_xml(10, "LogoBgCard", 8800000, 460000, 2750000, 1180000, "FFFFFF", "CBD5E1"))
        lx, ly, lwid, lhei = _fit_box(lw, lh, 8880000, 520000, 2590000, 1060000)
        s1.append(_pic_xml(11, "LPULogo", r_lpu, lx, ly, lwid, lhei))
    else:
        s1.append(_textbox_xml(
            10, "LPUBadge", 8600000, 500000, 2950000, 750000,
            [
                ("LOVELY PROFESSIONAL UNIVERSITY", 11, True, "0F172A", False),
                ("Transforming Education Transforming India", 9.5, False, "475569", False),
            ],
            fill_hex="FFFFFF", border_hex="F58634", align="ctr", anchor="ctr",
        ))

    s1.extend([
        _textbox_xml(
            5, "MainTitle", 700000, 1450000, 8100000, 2100000,
            [
                ("A Robustness Evaluation and Evidence-Based Four-Class Verification Framework for Fake News Detection", 30, True, "FFFFFF", False),
                ("Measuring Temporal & Event Shift (R0-R3) Alongside Real-Time Credible Fact Verification", 16, False, "CBD5E1", False),
            ],
        ),
        _textbox_xml(
            6, "Card1", 700000, 3920000, 3450000, 1220000,
            [
                ("R0-R3 Shift Ladder", 15, True, "5EEAD4", False),
                ("12,836 LIAR + 1,705 PHEME Tweets audited for leaks & shift failure", 12, False, "E2E8F0", False),
            ],
            fill_hex="1E293B", border_hex="334155",
        ),
        _textbox_xml(
            7, "Card2", 4370000, 3920000, 3450000, 1220000,
            [
                ("Combined Robust v3", 15, True, "5EEAD4", False),
                ("0.7027 Val Macro-F1 Voting Ensemble with Top-8 Signed Attribution", 12, False, "E2E8F0", False),
            ],
            fill_hex="1E293B", border_hex="334155",
        ),
        _textbox_xml(
            8, "Card3", 8040000, 3920000, 3450000, 1220000,
            [
                ("4-Class Live Console", 15, True, "5EEAD4", False),
                ("TRUE / FALSE / MANIPULATED / UNVERIFIED at /test-article", 12, False, "E2E8F0", False),
            ],
            fill_hex="1E293B", border_hex="334155",
        ),
        _textbox_xml(
            9, "Presenter", 700000, 5560000, 10800000, 900000,
            [
                ("Submitted by: Ankureet Cheema  |  School of CSE, Lovely Professional University", 14, True, "F8FAFC", False),
                ("Submitted to (Supervisor): Parambir Singh  |  Email: ankureetkaur@gmail.com", 13, True, "5EEAD4", False),
            ],
        ),
    ])
    slides_xml.append(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
        '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        + "".join(s1) +
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: Problem Motivation & R0-R3 Stress Ladder
    # -------------------------------------------------------------------------
    s2 = [_header_and_footer(2, total, "Why Standard Fake News Benchmarks Fail in Production", "PROBLEM & STRESS LADDER")]
    s2.append(_textbox_xml(
        10, "MotivationBox", 450000, 1280000, 5500000, 4800000,
        [
            ("Three Critical Real-World Blind Spots", 15, True, "0F766E", False),
            ("Shortcut Learning on Random Splits: Mixing speakers and crisis threads lets models memorize names and hashtags instead of checking veracity.", 12, False, "1E293B", True),
            ("No Live World Knowledge: Static bag-of-words models trained on old archives cannot check whether a breaking news event actually occurred today.", 12, False, "1E293B", True),
            ("Blind to Subtle Manipulation: Swapping a single election year, money figure, or quote keeps fluent style while reversing truth.", 12, False, "1E293B", True),
            ("Our Metric: Relative Drop = (R0 Score - Rk Score) / R0 Score measures degradation inside each corpus cleanly.", 12, True, "1E3A8A", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s2.append(_textbox_xml(
        11, "LadderBox", 6242000, 1280000, 5500000, 4800000,
        [
            ("Progressive Evaluation Protocols (seed = 42)", 15, True, "1E3A8A", False),
            ("R0 (Clustered Random): 70/10/20 split keeping DSU duplicate clusters isolated.", 12, False, "1E293B", True),
            ("R1 (Source-Disjoint, LIAR): Zero shared speakers across Train (2,293), Valid (193), and Test (626).", 12, False, "1E293B", True),
            ("R2 (Event-Disjoint, PHEME): Holds out whole breaking crises (charliehebdo + ferguson) for testing.", 12, False, "1E293B", True),
            ("R3 (Chronological, PHEME): All training tweets (Aug 2014-Jan 2015) predate validation and test tweets.", 12, False, "1E293B", True),
        ],
        fill_hex="EFF6FF", border_hex="BFDBFE",
    ))
    slides_xml.append(_wrap_slide("".join(s2)))

    # -------------------------------------------------------------------------
    # SLIDE 3: Datasets, Cleaning & Bias Audits (/audit)
    # -------------------------------------------------------------------------
    s3 = [_header_and_footer(3, total, "Dataset Audits (/audit): Hidden Leaks & Shortcut Bias", "DATA QUALITY & BIAS")]
    s3.append(_textbox_xml(
        10, "LiarAudit", 450000, 1280000, 5500000, 4800000,
        [
            ("LIAR Benchmark Audit (12,836 Claims)", 15, True, "0F172A", False),
            ("9 verbatim claims leaked across raw train/valid/test files (plus 17 inside train).", 12, False, "1E293B", True),
            ("11 near-duplicate pairs (Jaccard >= 0.80) grouped into 12,808 DSU clusters.", 12, False, "1E293B", True),
            ("2,916 unique speakers: Obama (493), Trump (274), and Clinton (239) make up ~10% of training rows.", 12, False, "1E293B", True),
            ("Strong speaker-label dependence: Chi2 = 649.73, p = 4.16e-83, Cramer's V = 0.3724.", 12, False, "1E293B", True),
            ("Topic divergence is minimal (JSD = 0.0125), while Fake PMI peaks on 'ken' (1.098) & 'radical' (0.985).", 12, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s3.append(_textbox_xml(
        11, "PhemeAudit", 6242000, 1280000, 5500000, 4800000,
        [
            ("PHEME Crisis Timeline (1,705 Tweets, 9 Events)", 15, True, "0F172A", False),
            ("Spans 229.85 UTC days (Aug 2014 to Mar 2015), grouped into 1,641 duplicate clusters.", 12, False, "1E293B", True),
            ("4 of 9 incidents are 100% one-sided: ebola-essien (14 Fake), prince-toronto (222 Fake), putinmissing (9 Fake), gurlitt (59 Real).", 12, False, "1E293B", True),
            ("Shared Cleaner (clean_text_statement): NFKC normalization, expands didn't -> did not, masks [URL] & [USER].", 12, False, "1E293B", True),
            ("Prevents incident hashtags and duplicate phrasing from inflating validation metrics.", 12, True, "0F766E", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    slides_xml.append(_wrap_slide("".join(s3)))

    # -------------------------------------------------------------------------
    # SLIDE 4: Empirical Shift Results & Combined Robust v3
    # -------------------------------------------------------------------------
    s4 = [_header_and_footer(4, total, "Empirical Results (/comparison): Collapse Under Real Shift", "BENCHMARK FINDINGS")]
    s4.append(_textbox_xml(
        10, "ShiftMetrics", 450000, 1280000, 6900000, 4800000,
        [
            ("Held-Out Test Scores (TF-IDF + LogisticRegression, seed = 42)", 15, True, "0F172A", False),
            ("R0 Random (LIAR, C=0.01): Macro-F1 = 0.6167 | Acc = 0.6188 | FPR = 0.3865", 12, False, "1E293B", True),
            ("R1 Source-Disjoint (LIAR, C=1.0): Macro-F1 = 0.6124 (-0.70% rel. drop; FPR = 0.3341)", 12, False, "047857", True),
            ("R0 Random (PHEME, C=10.0): Macro-F1 = 0.8749 | Acc = 0.8856 | FPR = 0.0980", 12, False, "1E293B", True),
            ("R2 Event-Disjoint (PHEME, C=10.0): Macro-F1 = 0.5051 (-42.27% rel. drop; Fake Recall = 0.2258)", 12, True, "B91C1C", True),
            ("R3 Chronological (PHEME, C=100.0): Macro-F1 = 0.4219 (-51.78% rel. drop; Fake Recall = 0.1097)", 12, True, "B91C1C", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s4.append(_textbox_xml(
        11, "EnsembleV3", 7650000, 1280000, 4092000, 4800000,
        [
            ("Combined Robust v3 Ensemble", 15, True, "1E3A8A", False),
            ("Trained leak-free on 7,597 clear-cut LIAR + PHEME rows (1,341 val).", 11.5, False, "1E293B", True),
            ("Features: Word (1-3) TF-IDF + Char (3-5) TF-IDF + 14 linguistic cues.", 11.5, False, "1E293B", True),
            ("Voting Trio (LR + CalibratedSVC + CNB) reaches 0.7027 Val Macro-F1 & 0.7077 Acc.", 11.5, True, "047857", True),
            ("Still needs external evidence checking for breaking stories & altered numbers.", 11.5, False, "0F766E", True),
        ],
        fill_hex="EFF6FF", border_hex="BFDBFE",
    ))
    slides_xml.append(_wrap_slide("".join(s4)))

    # -------------------------------------------------------------------------
    # SLIDE 5: ShiftObservatory GUI & System Architecture
    # -------------------------------------------------------------------------
    s5 = [_header_and_footer(5, total, "ShiftObservatory Architecture & GUI Workspace", "SYSTEM DESIGN & GUI")]
    s5.append(_textbox_xml(
        10, "Col1", 450000, 1280000, 3600000, 4800000,
        [
            ("Presentation & Console Pages", 15, True, "0F766E", False),
            ("Overview (/overview) & Audit (/audit): Dynamic cards from persisted JSON/CSV.", 11.5, False, "1E293B", True),
            ("Experiments (/experiment/<id>) & Comparison (/comparison): C tuning & confusion tables.", 11.5, False, "1E293B", True),
            ("Live Console (/test-article): Interactive article verification + Top-8 attribution.", 11.5, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s5.append(_textbox_xml(
        11, "Col2", 4296000, 1280000, 3600000, 4800000,
        [
            ("Verification & Diff Modules", 15, True, "1E3A8A", False),
            ("gui/predictor.py: Inference parity & model cache under threading lock.", 11.5, False, "1E293B", True),
            ("src/fact_verifier.py: Claim extraction + 5-tier live source checking.", 11.5, False, "1E293B", True),
            ("src/manipulation_detector.py: Word/entity/date/quote diffing vs. grammar.", 11.5, False, "1E293B", True),
            ("src/live_news_updater.py: Syncs Tier 1-4 trusted RSS wires.", 11.5, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s5.append(_textbox_xml(
        12, "Col3", 8142000, 1280000, 3600000, 4800000,
        [
            ("Safe Persistence & Runner", 15, True, "6D28D9", False),
            ("gui/runner.py: Mutex-locked background subprocesses for r0-r3.", 11.5, False, "1E293B", True),
            ("DSU Deduplication: Ensures test.csv never leaks into training or reference lookup.", 11.5, False, "1E293B", True),
            ("Reports Center (/reports): Exports 6p Paper, Capstone PDF/Word & 9-Slide PPTX.", 11.5, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    slides_xml.append(_wrap_slide("".join(s5)))

    # -------------------------------------------------------------------------
    # SLIDE 6: Six-Stage Verification & Four-Class Decision Logic
    # -------------------------------------------------------------------------
    s6 = [_header_and_footer(6, total, "Six-Stage Verification Pipeline & 4-Class Decision Rules", "EVIDENCE-FIRST LOGIC")]
    s6.append(_textbox_xml(
        10, "PipelineBox", 450000, 1280000, 5500000, 4800000,
        [
            ("Six Sequential Checks on /test-article", 15, True, "0F766E", False),
            ("1. Combined Robust v3 computes probability + Top-8 word/style weights.", 11.5, False, "1E293B", True),
            ("2. Side-by-side comparison checks optional reference text or cached trusted news.", 11.5, False, "1E293B", True),
            ("3. Logic validators scan for negated claims or impossible timeline dates.", 11.5, False, "1E293B", True),
            ("4. Entity matching checks actors, years, rupee/dollar figures & direct quotes.", 11.5, False, "1E293B", True),
            ("5. Five-tier retrieval queries Gov, WHO/UN, Reuters/BBC/AP/PTI, Snopes/AltNews & CrossRef/Wiki.", 11.5, False, "1E293B", True),
            ("6. Evidence calibration resolves one unambiguous verdict.", 11.5, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s6.append(_textbox_xml(
        11, "VerdictRules", 6242000, 1280000, 5500000, 4800000,
        [
            ("Strict 4-Class Output Rules", 15, True, "1E3A8A", False),
            ("TRUE: Credible sources confirm core facts (even when paraphrased cleanly; wording diffs never override verified TRUE news).", 11.5, True, "047857", True),
            ("FALSE: Fact-checkers or reliable records prove the claim false with no genuine original story.", 11.5, True, "B91C1C", True),
            ("MANIPULATED: Identifiable genuine original found whose numbers, dates, quotes, or meaning were distorted.", 11.5, True, "B45309", True),
            ("UNVERIFIED: Insufficient reliable proof (offline or unconfirmed) — never guessed from ML alone.", 11.5, True, "475569", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    slides_xml.append(_wrap_slide("".join(s6)))

    # -------------------------------------------------------------------------
    # SLIDE 7: Live GUI Screenshot 1 — TRUE Verdict Overrides ML Doubt
    # -------------------------------------------------------------------------
    s7 = [_header_and_footer(7, total, "Live Console Demo 1: Genuine News Classified as TRUE", "SCREENSHOT: VERIFIED TRUE")]
    pic1 = register_img(7, "media_1796844527232_f5b24d3b.jpg", "gui_true")
    if pic1:
        r_id, pw, ph = pic1
        px, py, pwid, phei = _fit_box(pw, ph, 450000, 1260000, 7600000, 4800000)
        s7.append(_pic_xml(10, "ScreenshotTrue", r_id, px, py, pwid, phei))
    s7.append(_textbox_xml(
        11, "NotesTrue", 8280000, 1260000, 3462000, 4800000,
        [
            ("What This Screen Demonstrates", 15, True, "047857", False),
            ("Input: Authentic diplomatic statement on India's MEA and Vikram Misri bilateral trade talks.", 11.5, False, "1E293B", True),
            ("ML Prediction Only: Combined Robust v3 leaned FAKE (65.9% Fake / 34.1% Real).", 11.5, False, "B91C1C", True),
            ("Source Check: Confirmed across 5 independent credible domains with INTACT manipulation status.", 11.5, False, "1E293B", True),
            ("Final Verdict: TRUE (75.6% Confidence) — credible evidence protects genuine news.", 11.5, True, "047857", True),
        ],
        fill_hex="ECFDF5", border_hex="A7F3D0",
    ))
    slides_xml.append(_wrap_slide("".join(s7)))

    # -------------------------------------------------------------------------
    # SLIDE 8: Live GUI Screenshots 2 & 3 — MANIPULATED & FALSE
    # -------------------------------------------------------------------------
    s8 = [_header_and_footer(8, total, "Live Console Demo 2: Edited (MANIPULATED) vs. Fabricated (FALSE)", "SCREENSHOTS: MANIPULATED & FALSE")]
    pic2 = register_img(8, "media_1796844527248_8c8fb3d2.jpg", "gui_manipulated")
    if pic2:
        r_id2, pw2, ph2 = pic2
        px2, py2, wid2, hei2 = _fit_box(pw2, ph2, 450000, 1240000, 5500000, 3400000)
        s8.append(_pic_xml(10, "ScreenshotManip", r_id2, px2, py2, wid2, hei2))
    pic3 = register_img(8, "media_1796844527253_1037947a.jpg", "gui_false")
    if pic3:
        r_id3, pw3, ph3 = pic3
        px3, py3, wid3, hei3 = _fit_box(pw3, ph3, 6242000, 1240000, 5500000, 3400000)
        s8.append(_pic_xml(11, "ScreenshotFalse", r_id3, px3, py3, wid3, hei3))
    s8.append(_textbox_xml(
        12, "CapManip", 450000, 4740000, 5500000, 1380000,
        [
            ("MANIPULATED (96.2% Confidence)", 13.5, True, "B45309", False),
            ("Caught altered election years ('2027' -> '2025' and '2023'; 96.4% alignment) while statistical ML predicted REAL (68.7%).", 11, False, "1E293B", True),
        ],
        fill_hex="FFFBEB", border_hex="FDE68A",
    ))
    s8.append(_textbox_xml(
        13, "CapFalse", 6242000, 4740000, 5500000, 1380000,
        [
            ("FALSE Verdict + Top-8 Attribution", 13.5, True, "B91C1C", False),
            ("Fabricated claim ('Martian penguins seceded') flagged FALSE under Combined Robust v3 with signed word/style drivers.", 11, False, "1E293B", True),
        ],
        fill_hex="FEF2F2", border_hex="FECACA",
    ))
    slides_xml.append(_wrap_slide("".join(s8)))

    # -------------------------------------------------------------------------
    # SLIDE 9: Deliverables, Conclusions & Future Roadmap
    # -------------------------------------------------------------------------
    s9 = [_header_and_footer(9, total, "Deliverables (/reports), Conclusions & Future Roadmap", "CONCLUSIONS & ROADMAP")]
    s9.append(_textbox_xml(
        10, "ExportsCard", 450000, 1280000, 5450000, 4800000,
        [
            ("Project Deliverables (/reports)", 15, True, "0F766E", False),
            ("6-Page Research Paper: PDF (/download/research-paper) & Word (.doc / .rtf).", 11.5, False, "1E293B", True),
            ("Capstone Project-1 Technical Report: PDF (/download/capstone-report) & Word (.doc) with Cover, Index, E-R, DFDs & LPU Crest.", 11.5, False, "1E293B", True),
            ("9-Slide Presentation (.pptx) & persisted R0-R3 metrics, CSV splits & PNG charts.", 11.5, False, "1E293B", True),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    s9.append(_textbox_xml(
        11, "ConclusionCard", 6292000, 1280000, 5450000, 4800000,
        [
            ("Conclusions & Future Extensions", 15, True, "1E3A8A", False),
            ("Random splits mask severe temporal decay (PHEME Macro-F1 plunges 51.78%: 0.8749 -> 0.4219).", 11.5, False, "1E293B", True),
            ("Coupling leak-free splits with live Tier 1-5 verification & diffing yields dependable 4-class verdicts.", 11.5, False, "1E293B", True),
            ("Future Work: R4 cross-corpus transfer (LIAR -> PHEME/FakeNewsNet), BERT/RoBERTa encoders & entity masking.", 11.5, False, "1E293B", True),
            ("Thank You! Questions & Live /test-article Demo Ready (Parambir Singh, Supervisor).", 12.5, True, "0F766E", False),
        ],
        fill_hex="FFFFFF", border_hex="CBD5E1",
    ))
    slides_xml.append(_wrap_slide("".join(s9)))

    # -------------------------------------------------------------------------
    # Assemble Valid OOXML .pptx ZIP Package
    # -------------------------------------------------------------------------
    slide_overrides = "\n  ".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, total + 1)
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Default Extension="jpg" ContentType="image/jpeg"/>\n'
        '  <Default Extension="png" ContentType="image/png"/>\n'
        '  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>\n'
        '  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>\n'
        '  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>\n'
        '  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>\n'
        '  <Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>\n'
        '  <Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>\n'
        '  <Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>\n'
        f'  {slide_overrides}\n'
        '</Types>'
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>\n'
        '</Relationships>'
    )
    sld_id_list = "\n    ".join(
        f'<p:sldId id="{256 + i}" r:id="rId{i + 1}"/>'
        for i in range(1, total + 1)
    )
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">\n'
        '  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>\n'
        f'  <p:sldIdLst>\n    {sld_id_list}\n  </p:sldIdLst>\n'
        f'  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>\n'
        '  <p:notesSz cx="6858000" cy="9144000"/>\n'
        '</p:presentation>'
    )
    pres_slide_rels = "\n  ".join(
        f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, total + 1)
    )
    presentation_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>\n'
        f'  {pres_slide_rels}\n'
        f'  <Relationship Id="rId{total + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>\n'
        f'  <Relationship Id="rId{total + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>\n'
        f'  <Relationship Id="rId{total + 4}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>\n'
        '</Relationships>'
    )
    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
        '  <p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>\n'
        '    <p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
        '    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree>\n'
        '  </p:cSld>\n'
        '  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>\n'
        '  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>\n'
        '  <p:txStyles>\n'
        '    <p:titleStyle><a:lvl1pPr algn="l"><a:defRPr sz="4400" kern="1200"/></a:lvl1pPr></p:titleStyle>\n'
        '    <p:bodyStyle><a:lvl1pPr marL="342900" indent="-342900"><a:defRPr sz="2000"/></a:lvl1pPr></p:bodyStyle>\n'
        '    <p:otherStyle><a:defPPr><a:defRPr sz="1800"/></a:defPPr></p:otherStyle>\n'
        '  </p:txStyles>\n'
        '</p:sldMaster>'
    )
    slide_master_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
        '  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>\n'
        '</Relationships>'
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">\n'
        '  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
        '  <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>\n'
        '  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n'
        '</p:sldLayout>'
    )
    slide_layout_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>\n'
        '</Relationships>'
    )
    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="ShiftObservatory">\n'
        '  <a:themeElements>\n'
        '    <a:clrScheme name="ShiftObservatory">\n'
        '      <a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>\n'
        '      <a:dk2><a:srgbClr val="1E293B"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>\n'
        '      <a:accent1><a:srgbClr val="0F766E"/></a:accent1><a:accent2><a:srgbClr val="1E3A8A"/></a:accent2>\n'
        '      <a:accent3><a:srgbClr val="6D28D9"/></a:accent3><a:accent4><a:srgbClr val="B45309"/></a:accent4>\n'
        '      <a:accent5><a:srgbClr val="B91C1C"/></a:accent5><a:accent6><a:srgbClr val="047857"/></a:accent6>\n'
        '      <a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>\n'
        '    </a:clrScheme>\n'
        '    <a:fontScheme name="Calibri"><a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>\n'
        '    <a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>\n'
        '  </a:themeElements>\n'
        '  <a:objectDefaults/>\n'
        '  <a:extraClrSchemeLst/>\n'
        '</a:theme>'
    )
    pres_props_xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<p:presPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
    view_props_xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<p:viewPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/></p:normalViewPr></p:viewPr>'
    table_styles_xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>'

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", presentation_rels_xml)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels_xml)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels_xml)
        zf.writestr("ppt/theme/theme1.xml", theme_xml)
        zf.writestr("ppt/presProps.xml", pres_props_xml)
        zf.writestr("ppt/viewProps.xml", view_props_xml)
        zf.writestr("ppt/tableStyles.xml", table_styles_xml)

        for idx, sxml in enumerate(slides_xml, start=1):
            zf.writestr(f"ppt/slides/slide{idx}.xml", sxml)
            extra_rels = "\n  ".join(
                f'<Relationship Id="{r_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
                for r_id, target in slide_rels[idx]
            )
            s_rel_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
                f'  {extra_rels}\n'
                '</Relationships>'
            )
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", s_rel_xml)

        for media_name, raw in media_files.items():
            zf.writestr(f"ppt/media/{media_name}", raw)

    data = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
    return data
