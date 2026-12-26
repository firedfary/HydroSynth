"""Reusable python-pptx helpers matching the ReMAP 9.3.pptx academic slide system."""

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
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

FONT_NAME = "Microsoft YaHei"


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
