"""Reusable python-pptx helpers matching the ReMAP 9.3.pptx academic slide system."""

import os
from pathlib import Path
from lxml import etree as ET
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# Standard 16:9 canvas (inches)
SLIDE_W = 13.333
SLIDE_H = 7.500

# Unified ReMAP 9.3.pptx palette
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE_BAR = RGBColor(0x00, 0x5B, 0x9B)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)      # primary / structure / training
TEAL = RGBColor(0x0F, 0x76, 0x6E)      # secondary / branch 1 / validation
AMBER = RGBColor(0xB4, 0x53, 0x09)     # tertiary / caveat / blind-test boundary
ROSE = RGBColor(0xC8, 0x46, 0x7E)      # optional 4th role / final model accent
INK = RGBColor(0x11, 0x18, 0x27)       # titles & headings
SLATE = RGBColor(0x33, 0x41, 0x55)     # body & card conclusion base text
MUTED = RGBColor(0x5C, 0x66, 0x73)     # TOC subtitles & page numbers
BORDER = RGBColor(0xCB, 0xD5, 0xE1)    # card borders
DIVIDER = RGBColor(0xDF, 0xE4, 0xE9)   # subtle hairlines

NTINT = RGBColor(0xEE, 0xF2, 0xF7)
TTINT = RGBColor(0xE7, 0xF3, 0xF1)
ATINT = RGBColor(0xFC, 0xF2, 0xE6)
RTINT = RGBColor(0xFD, 0xF2, 0xF7)
EQ_BG = RGBColor(0xF8, 0xFA, 0xFC)    # soft neutral background for display equation strips

FONT_NAME = "Microsoft YaHei"
MATH_FONT_NAME = "Cambria Math"

# XML namespaces for Office DrawingML / OMML native equations
MML_NS = "http://www.w3.org/1998/Math/MathML"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A14_NS = "http://schemas.microsoft.com/office/drawing/2010/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"

MML2OMML_CANDIDATES = (
    r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office15\MML2OMML.XSL",
)
_OMML_XSLT = None


def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    return prs


def set_run_font(run, size_pt: float, color=SLATE, bold: bool = False, name: str = FONT_NAME):
    """Apply font family cleanly to Latin, East Asian, and Complex Script XML nodes."""
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", name)


def clear_shadow(shape):
    """Strip PowerPoint theme default drop shadows for crisp flat cards."""
    spPr = shape._element.spPr
    for old in spPr.findall(qn("a:effectLst")):
        spPr.remove(old)
    spPr.append(spPr.makeelement(qn("a:effectLst"), {}))


def add_rect(slide, x, y, w, h, fill=WHITE, line_color=None, line_pt=0.9, rounded=False, radius=0.05):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = radius
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    clear_shadow(sh)
    return sh


def add_textbox(slide, x, y, w, h, text, size=12.0, color=INK, bold=False,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
                margin=(0.0, 0.0, 0.0, 0.0), line_spacing=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margin]
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing is not None:
            p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        set_run_font(r, size, color=color, bold=bold)
    return tb


def add_rich_text(slide, x, y, w, h, segments, align=PP_ALIGN.LEFT,
                  valign=MSO_ANCHOR.MIDDLE, margin=(0.0, 0.0, 0.0, 0.0), line_spacing=1.18):
    """segments: list of (text, size_pt, color, bold) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margin]
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    for txt, sz, col, bld in segments:
        if txt.startswith("\n"):
            p = tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            txt = txt[1:]
        r = p.add_run()
        r.text = txt
        set_run_font(r, sz, color=col, bold=bld)
    return tb


def add_badge(slide, x, y, diameter, label, fill=NAVY, size=11.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(diameter), Inches(diameter))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    clear_shadow(sh)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(label)
    set_run_font(r, size, color=WHITE, bold=True)
    return sh


def add_card(slide, x, y, w, h, badge=None, title=None, role_color=NAVY,
             border_color=BORDER, radius=0.05):
    """Standard rounded white card with optional numbered badge and title."""
    add_rect(slide, x, y, w, h, fill=WHITE, line_color=border_color, line_pt=0.9,
             rounded=True, radius=radius)
    if badge is not None:
        add_badge(slide, x + 0.18, y + 0.15, 0.30, badge, fill=role_color, size=11.0)
    if title is not None:
        tx = x + (0.56 if badge is not None else 0.22)
        tw = w - (0.74 if badge is not None else 0.44)
        add_textbox(slide, tx, y + 0.11, tw, 0.36, title, size=14.0, color=INK, bold=True)


def add_image_fit(slide, img_path, box_x, box_y, box_w, box_h):
    """Insert an image centered inside box without distortion or cropping."""
    p = Path(img_path)
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = iw / ih
    if box_w / box_h > ratio:
        h = box_h
        w = h * ratio
    else:
        w = box_w
        h = w / ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    return slide.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w), Inches(h))


def add_page_number(slide, page_num: int):
    """Right-bottom 2-digit page number ONLY (no left-bottom deck name)."""
    add_textbox(slide, 12.15, 7.11, 0.52, 0.28, f"{page_num:02d}",
                size=12.0, color=MUTED, bold=False, align=PP_ALIGN.RIGHT)


def add_conclusion_strip(slide, segments, y=6.20, h=0.56):
    """Single rounded #EEF2F7 pill at bottom with one complete sentence (no prefix label)."""
    add_rect(slide, 0.67, y, 12.00, h, fill=NTINT, line_color=BORDER, line_pt=0.6,
             rounded=True, radius=0.16)
    add_rich_text(slide, 0.85, y, 11.64, h, segments, align=PP_ALIGN.CENTER,
                  valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)


def set_cell_border(cell, hex_color="CBD5E1", width_emu="6350"):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
        ln = tcPr.makeelement(qn(tag), {"w": width_emu, "cap": "flat", "cmpd": "sng", "algn": "ctr"})
        sf = ln.makeelement(qn("a:solidFill"), {})
        sf.append(sf.makeelement(qn("a:srgbClr"), {"val": hex_color}))
        ln.append(sf)
        tcPr.append(ln)


def set_notes(slide, text: str):
    if text:
        slide.notes_slide.notes_text_frame.text = text


def setup_cover_slide(prs: Presentation, title: str, subtitle: str):
    """Ultra-lean cover: top #005B9B bar + title + academic subtitle ONLY."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    add_rect(s, 0.00, 1.36, SLIDE_W, 0.11, fill=BLUE_BAR)
    add_textbox(s, 0.94, 2.55, 11.45, 1.05, title, size=44, color=INK, bold=True)
    add_textbox(s, 0.94, 3.82, 11.45, 0.72, subtitle, size=24, color=NAVY, bold=False)
    return s


def setup_toc_slide(prs: Presentation, items, page_num: int = 2):
    """Clean TOC matching Lead1 standard: NO bottom summary strip."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    add_textbox(s, 0.67, 0.29, 12.00, 0.67, "汇报目录", size=30, color=INK, bold=True)
    add_rect(s, 0.67, 1.10, 12.00, 0.06, fill=BLUE_BAR)
    add_page_number(s, page_num)
    start_y, step_y = 1.70, 1.30
    for idx, (num, sec, desc, pages) in enumerate(items):
        yy = start_y + idx * step_y
        add_textbox(s, 0.78, yy + 0.02, 0.90, 0.65, num, size=30, color=BLUE_BAR, bold=True)
        add_textbox(s, 2.00, yy, 8.60, 0.48, sec, size=23, color=INK, bold=True)
        add_textbox(s, 2.00, yy + 0.50, 8.60, 0.36, desc, size=15.5, color=MUTED, bold=False)
        add_textbox(s, 11.00, yy + 0.18, 1.66, 0.42, pages, size=15.0, color=MUTED,
                    bold=False, align=PP_ALIGN.RIGHT)
        if idx < len(items) - 1:
            add_rect(s, 2.00, yy + 1.04, 10.66, 0.015, fill=DIVIDER)
    return s


def setup_content_slide(prs: Presentation, title: str, page_num: int, conclusion_segments=None):
    """Neutral topic title + blue rule + optional bottom conclusion pill + right page number."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    add_textbox(s, 0.67, 0.29, 12.00, 0.67, title, size=30, color=INK, bold=True)
    add_rect(s, 0.67, 1.10, 12.00, 0.06, fill=BLUE_BAR)
    if conclusion_segments:
        add_conclusion_strip(s, conclusion_segments)
    add_page_number(s, page_num)
    return s


def setup_closing_slide(prs: Presentation):
    """Ultra-lean closing: top #005B9B bar + 感谢聆听 + 敬请各位专家批评指正 ONLY."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    add_rect(s, 0.00, 1.36, SLIDE_W, 0.11, fill=BLUE_BAR)
    add_textbox(s, 0.97, 2.75, 11.39, 1.15, "感谢聆听",
                size=48, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s, 0.97, 4.18, 11.39, 0.68, "敬请各位专家批评指正",
                size=24, color=NAVY, bold=False, align=PP_ALIGN.CENTER)
    return s


# =============================================================================
# Native PowerPoint OMML Equation Helpers (Office MML2OMML.XSL -> DrawingML)
# =============================================================================

def _get_omml_xslt():
    """Lazily load and cache Microsoft Office's official MML2OMML.XSL stylesheet."""
    global _OMML_XSLT
    if _OMML_XSLT is not None:
        return _OMML_XSLT
    env_path = os.environ.get("MML2OMML_XSL")
    candidates = ([env_path] if env_path else []) + list(MML2OMML_CANDIDATES)
    for cand in candidates:
        if cand and Path(cand).is_file():
            _OMML_XSLT = ET.XSLT(ET.parse(cand))
            return _OMML_XSLT
    raise FileNotFoundError(
        "Could not locate MML2OMML.XSL for native OMML conversion. "
        "Set the MML2OMML_XSL environment variable or install Microsoft Office. "
        f"Searched: {candidates}"
    )


def _rgb_hex(color) -> str:
    """Convert RGBColor or hex string to 6-char uppercase hex (no leading '#')."""
    if isinstance(color, str):
        return color.lstrip("#").upper()
    return f"{color[0]:02X}{color[1]:02X}{color[2]:02X}"


def mml_to_omath(mml_body: str, size_pt: float, color=NAVY, bold: bool = False):
    """Convert a MathML body fragment into a DrawingML-ready <m:oMath> element.

    Strips Word <w:rPr> emitted by MML2OMML.XSL and injects DrawingML <a:rPr>
    with Cambria Math, Microsoft YaHei East Asian fallback, explicit size, and color.
    """
    xslt = _get_omml_xslt()
    xml = f'<math xmlns="{MML_NS}">{mml_body}</math>'.encode("utf-8")
    omath = xslt(ET.fromstring(xml)).getroot()
    sz_str = str(int(round(size_pt * 100)))
    hex_c = _rgb_hex(color)
    b_str = "1" if bold else "0"

    for r in omath.xpath(".//m:r", namespaces={"m": M_NS}):
        for wr in list(r.findall(f"{{{W_NS}}}rPr")):
            r.remove(wr)
        # In DrawingML OMML, <a:rPr> must sit immediately after <m:rPr> (if any) and before <m:t>
        idx = 1 if (len(r) > 0 and r[0].tag == f"{{{M_NS}}}rPr") else 0
        arpr = ET.Element(
            f"{{{A_NS}}}rPr", lang="en-US", sz=sz_str, b=b_str, dirty="0"
        )
        sf = ET.SubElement(arpr, f"{{{A_NS}}}solidFill")
        ET.SubElement(sf, f"{{{A_NS}}}srgbClr", val=hex_c)
        ET.SubElement(arpr, f"{{{A_NS}}}latin", typeface=MATH_FONT_NAME)
        ET.SubElement(arpr, f"{{{A_NS}}}ea", typeface=FONT_NAME)
        ET.SubElement(arpr, f"{{{A_NS}}}cs", typeface=MATH_FONT_NAME)
        r.insert(idx, arpr)
    return omath


def append_omml(paragraph, mml_body: str, fallback: str, size_pt: float,
                color=NAVY, bold: bool = False, display: bool = False):
    """Append a native PowerPoint OMML equation wrapped in <mc:AlternateContent>."""
    omath = mml_to_omath(mml_body, size_pt, color=color, bold=bold)
    ac = ET.SubElement(paragraph._p, f"{{{MC_NS}}}AlternateContent")
    choice = ET.SubElement(
        ac, f"{{{MC_NS}}}Choice", nsmap={"a14": A14_NS}, Requires="a14"
    )
    a14m = ET.SubElement(choice, f"{{{A14_NS}}}m")
    if display:
        opara = ET.SubElement(a14m, f"{{{M_NS}}}oMathPara")
        opara.append(omath)
    else:
        a14m.append(omath)

    fb = ET.SubElement(ac, f"{{{MC_NS}}}Fallback")
    ar = ET.SubElement(fb, f"{{{A_NS}}}r")
    arpr = ET.SubElement(
        ar,
        f"{{{A_NS}}}rPr",
        lang="en-US",
        sz=str(int(round(max(size_pt, 10.0) * 100))),
        b="1" if bold else "0",
        dirty="0",
    )
    sf = ET.SubElement(arpr, f"{{{A_NS}}}solidFill")
    ET.SubElement(sf, f"{{{A_NS}}}srgbClr", val=_rgb_hex(color))
    ET.SubElement(arpr, f"{{{A_NS}}}latin", typeface=MATH_FONT_NAME)
    ET.SubElement(arpr, f"{{{A_NS}}}ea", typeface=FONT_NAME)
    ET.SubElement(arpr, f"{{{A_NS}}}cs", typeface=MATH_FONT_NAME)
    t = ET.SubElement(ar, f"{{{A_NS}}}t")
    t.text = fallback
    return ac


def T(text: str, size_pt: float, color=SLATE, bold: bool = False):
    """Shorthand plain-text segment for fill_mixed_paragraph / add_mixed_textbox."""
    return ("txt", text, size_pt, color, bold)


def M(mml_body: str, fallback: str, size_pt: float, color=NAVY, bold: bool = False):
    """Shorthand inline OMML math segment for fill_mixed_paragraph / add_mixed_textbox."""
    return ("MATH", mml_body, fallback, size_pt, color, bold)


def fill_mixed_paragraph(paragraph, segments, align=PP_ALIGN.LEFT, line_spacing=None):
    """Populate a textbox or table-cell paragraph with mixed text and inline OMML segments.

    Accepted segment tuples:
      - T(text, size_pt, color, bold)  or legacy (text, size_pt, color, bold)
      - M(mml_body, fallback, size_pt, color, bold)
    """
    paragraph.alignment = align
    if line_spacing is not None:
        paragraph.line_spacing = line_spacing
    for seg in segments:
        if seg[0] == "MATH":
            _, mml, fb, sz, col, bld = seg
            append_omml(paragraph, mml, fb, sz, color=col, bold=bld, display=False)
        else:
            if seg[0] == "txt":
                _, txt, sz, col, bld = seg
            else:
                txt, sz, col, bld = seg
            r = paragraph.add_run()
            r.text = txt
            set_run_font(r, sz, color=col, bold=bld)


def add_mixed_textbox(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT,
                      valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22,
                      margin_lr=0.0, margin_tb=0.0):
    """Create a multi-paragraph textbox supporting mixed Chinese/English text + inline OMML."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    for idx, segs in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        fill_mixed_paragraph(p, segs, align=align, line_spacing=line_spacing)
    return tb


def add_equation_strip(slide, x, y, w, h, mml_body: str, fallback: str,
                       size_pt: float = 11.2, color=NAVY, fill=EQ_BG,
                       border=BORDER, bold: bool = False, radius: float = 0.14):
    """Add a rounded tint box containing a centered display OMML equation."""
    add_rect(slide, x, y, w, h, fill=fill, line_color=border, line_pt=0.75,
             rounded=True, radius=radius)
    tb = slide.shapes.add_textbox(
        Inches(x + 0.06), Inches(y + 0.02), Inches(w - 0.12), Inches(h - 0.04)
    )
    tf = tb.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    append_omml(p, mml_body, fallback, size_pt, color=color, bold=bold, display=True)
    return tb


# =============================================================================
# Native Editable Diagram Helpers (shapes, arrows & boxes supporting OMML)
# =============================================================================

def add_arrow_shape(slide, x0, y0, x1, y1, color=NAVY, width_pt=1.4, tip_scale=1.0):
    """Draw a crisp horizontal or vertical flat arrow (rectangle body + triangle tip)."""
    if abs(y1 - y0) < 0.02:
        dx = x1 - x0
        h = max(width_pt / 72.0, 0.022)
        tip_w = 0.095 * tip_scale
        tip_h = 0.13 * tip_scale
        if dx >= 0:
            body_w = max(dx - tip_w + 0.015, 0.01)
            add_rect(slide, x0, y0 - h / 2.0, body_w, h, fill=color)
            tri = slide.shapes.add_shape(
                MSO_SHAPE.ISOSCELES_TRIANGLE,
                Inches(x1 - tip_w), Inches(y0 - tip_h / 2.0),
                Inches(tip_w), Inches(tip_h),
            )
            tri.rotation = 90
        else:
            body_w = max(-dx - tip_w + 0.015, 0.01)
            add_rect(slide, x1 + tip_w - 0.015, y0 - h / 2.0, body_w, h, fill=color)
            tri = slide.shapes.add_shape(
                MSO_SHAPE.ISOSCELES_TRIANGLE,
                Inches(x1), Inches(y0 - tip_h / 2.0),
                Inches(tip_w), Inches(tip_h),
            )
            tri.rotation = 270
    else:
        dy = y1 - y0
        w = max(width_pt / 72.0, 0.022)
        tip_h = 0.09 * tip_scale
        tip_w = 0.125 * tip_scale
        if dy >= 0:
            body_h = max(dy - tip_h + 0.015, 0.01)
            add_rect(slide, x0 - w / 2.0, y0, w, body_h, fill=color)
            tri = slide.shapes.add_shape(
                MSO_SHAPE.ISOSCELES_TRIANGLE,
                Inches(x0 - tip_w / 2.0), Inches(y1 - tip_h),
                Inches(tip_w), Inches(tip_h),
            )
            tri.rotation = 180
        else:
            body_h = max(-dy - tip_h + 0.015, 0.01)
            add_rect(slide, x0 - w / 2.0, y1 + tip_h - 0.015, w, body_h, fill=color)
            tri = slide.shapes.add_shape(
                MSO_SHAPE.ISOSCELES_TRIANGLE,
                Inches(x0 - tip_w / 2.0), Inches(y1),
                Inches(tip_w), Inches(tip_h),
            )
    tri.fill.solid()
    tri.fill.fore_color.rgb = color
    tri.line.fill.background()
    clear_shadow(tri)
    return tri


def add_dashed_line(slide, x0, y0, x1, y1, color=TEAL, width_pt=1.2, dash="dash"):
    """Draw a straight dashed (or solid) connector line using DrawingML prstDash."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    ln = conn.line._get_or_add_ln()
    for old in list(ln.findall(f"{{{A_NS}}}prstDash")):
        ln.remove(old)
    ET.SubElement(ln, f"{{{A_NS}}}prstDash", val=dash)
    clear_shadow(conn)
    return conn


def add_arrow_connector(slide, x0, y0, x1, y1, color=SLATE, width_pt=1.15, dashed=False):
    """Draw a diagonal or straight connector with a triangle arrowhead."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    ln = conn.line._get_or_add_ln()
    if dashed:
        for old in list(ln.findall(f"{{{A_NS}}}prstDash")):
            ln.remove(old)
        ET.SubElement(ln, f"{{{A_NS}}}prstDash", val="dash")
    for old in list(ln.findall(f"{{{A_NS}}}tailEnd")):
        ln.remove(old)
    ET.SubElement(ln, f"{{{A_NS}}}tailEnd", type="triangle", w="med", len="med")
    clear_shadow(conn)
    return conn


def add_mini_box_mixed(slide, x, y, w, h, title_segs, desc_lines=None,
                       fill=NTINT, border=NAVY, line_pt=0.9, radius=0.08,
                       title_ratio=0.40, line_spacing=1.16, pad_x=0.08):
    """Rounded diagram box supporting mixed text + inline OMML in title and body lines."""
    add_rect(slide, x, y, w, h, fill=fill, line_color=border, line_pt=line_pt,
             rounded=True, radius=radius)
    if desc_lines:
        add_mixed_textbox(
            slide, x + pad_x, y + 0.04, w - 2 * pad_x, h * title_ratio,
            [title_segs], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.BOTTOM,
            line_spacing=1.08,
        )
        add_mixed_textbox(
            slide, x + pad_x, y + h * (title_ratio + 0.05),
            w - 2 * pad_x, h * (0.93 - title_ratio - 0.05),
            desc_lines, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP,
            line_spacing=line_spacing,
        )
    else:
        add_mixed_textbox(
            slide, x + pad_x, y + 0.03, w - 2 * pad_x, h - 0.06,
            [title_segs], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
            line_spacing=1.10,
        )
