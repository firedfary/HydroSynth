"""Automated hygiene audit + safe PowerPoint COM PNG exporter for academic PPTX decks.

Usage:
    D:\\venvs\\nc\\Scripts\\python.exe audit_and_export.py <deck.pptx> [output_png_dir]
"""

import re
import subprocess
import sys
import zipfile
from pathlib import Path
from lxml import etree as ET
from pptx import Presentation

BANNED_TERMS = [
    "Flagship", "Causal", "Confirmatory",
    "压缩之道", "极简之道", "少即是多", "完胜", "碾压", "炸裂", "劫持",
    "痛点", "陷阱", "跃升", "严格无泄漏", "精确 Jensen",
    "架构本质：", "优化准则：", "核心结论：", "空间结论：", "时间结论：",
    "边界原则：", "边界启示：", "图注：", "来源：", "注：",
]
INTERNAL_CODE_PAT = re.compile(r"\bexp\d+[a-z]?\b|\brun_\w+|\bckpt\b|\.json\b|\.py\b", re.I)

XML_NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "a14": "http://schemas.microsoft.com/office/drawing/2010/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
}
PSEUDO_FORMULA_PAT = re.compile(
    r"[μσγερτξη]_[A-Za-z0-9√]"
    r"|\^\([A-Za-z0-9]+\)"
    r"|√[A-Za-z(]"
    r"|∂[xy]"
    r"|∇[A-Z]"
    r"|[₀₁₂₃₄₅₆₇₈₉]"
    r"|\([A-Z]\s*[−-]\s*[A-Z]\)\s*/\s*\("
)


def _audit_omml_xml(pptx_path: Path):
    """Inspect slide XML inside the PPTX zip for native OMML counts, defects, and pseudo-formulas."""
    total_a14m = total_omath = total_omath_para = 0
    per_slide = {}
    omml_issues = []
    pseudo_formulas = []
    a_ns = XML_NS["a"]
    w_ns = XML_NS["w"]
    mc_fb_tag = f"{{{XML_NS['mc']}}}Fallback"

    with zipfile.ZipFile(str(pptx_path), "r") as zf:
        slide_names = [
            n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)
        ]
        slide_names.sort(key=lambda n: int(re.search(r"slide(\d+)\.xml$", n).group(1)))

        for name in slide_names:
            si = int(re.search(r"slide(\d+)\.xml$", name).group(1))
            root = ET.fromstring(zf.read(name))

            c_a14 = len(root.xpath(".//a14:m", namespaces=XML_NS))
            c_om = len(root.xpath(".//m:oMath", namespaces=XML_NS))
            c_op = len(root.xpath(".//m:oMathPara", namespaces=XML_NS))
            total_a14m += c_a14
            total_omath += c_om
            total_omath_para += c_op
            if c_a14 or c_om or c_op:
                per_slide[f"P{si:02d}"] = c_om

            # Validate every math run (<m:r>)
            for mr in root.xpath(".//m:r", namespaces=XML_NS):
                if mr.findall(f"{{{w_ns}}}rPr"):
                    omml_issues.append((si, "residual_w_rPr", "".join(mr.itertext())[:24]))
                arprs = mr.findall(f"{{{a_ns}}}rPr")
                if not arprs:
                    omml_issues.append((si, "missing_a_rPr", "".join(mr.itertext())[:24]))
                else:
                    sz = arprs[0].get("sz")
                    if sz is not None:
                        try:
                            if int(sz) < 1000:
                                omml_issues.append((si, f"math_font_sz={sz}", "".join(mr.itertext())[:24]))
                        except ValueError:
                            omml_issues.append((si, f"invalid_sz={sz}", "".join(mr.itertext())[:24]))

            # Scan non-fallback text nodes for plain-text pseudo-formulas
            for at in root.xpath(".//a:t", namespaces=XML_NS):
                if not at.text:
                    continue
                if any(anc.tag == mc_fb_tag for anc in at.iterancestors()):
                    continue
                m = PSEUDO_FORMULA_PAT.search(at.text)
                if m:
                    pseudo_formulas.append((si, m.group(0), at.text.strip()[:45]))

    return total_a14m, total_omath, total_omath_para, per_slide, omml_issues, pseudo_formulas


def audit_pptx(pptx_path: Path):
    prs = Presentation(str(pptx_path))
    sw, sh = prs.slide_width.inches, prs.slide_height.inches
    oob, small_fonts, left_footers, banned_hits, code_hits = [], [], [], [], []

    for si, slide in enumerate(prs.slides, 1):
        for obj in slide.shapes:
            l, t, w, h = obj.left.inches, obj.top.inches, obj.width.inches, obj.height.inches
            if l < -0.05 or t < -0.05 or l + w > sw + 0.05 or t + h > sh + 0.05:
                oob.append((si, round(l, 2), round(t, 2), round(w, 2), round(h, 2)))
            texts = []
            if obj.has_text_frame:
                txt = obj.text_frame.text.strip()
                if t > 6.9 and l < 3.5 and txt:
                    left_footers.append((si, txt))
                texts.append(txt)
                for para in obj.text_frame.paragraphs:
                    for run in para.runs:
                        if run.font.size and run.font.size.pt < 10.0:
                            small_fonts.append((si, round(run.font.size.pt, 1), run.text.strip()[:30]))
            if obj.has_table:
                for row in obj.table.rows:
                    for cell in row.cells:
                        texts.append(cell.text.strip())
            for txt in texts:
                for term in BANNED_TERMS:
                    if re.search(re.escape(term), txt, re.I):
                        banned_hits.append((si, term, txt[:40]))
                if INTERNAL_CODE_PAT.search(txt):
                    code_hits.append((si, txt[:50]))

    a14m, omath, omath_para, per_slide, omml_issues, pseudo_formulas = _audit_omml_xml(pptx_path)
    slide_summary = ", ".join(f"{k}:{v}" for k, v in per_slide.items()) or "none"

    print(f"=== AUDIT: {pptx_path.name} ({len(prs.slides)} slides, {sw:.3f}x{sh:.3f} in) ===")
    print(f"  out_of_bounds   : {len(oob)} {oob[:5]}")
    print(f"  small_fonts<10pt: {len(small_fonts)} {small_fonts[:5]}")
    print(f"  left_footers    : {len(left_footers)} {left_footers[:5]}")
    print(f"  banned_hits     : {len(banned_hits)} {banned_hits[:5]}")
    print(f"  internal_codes  : {len(code_hits)} {code_hits[:5]}")
    print(f"  omml_equations  : a14:m={a14m}, oMath={omath}, oMathPara={omath_para} (slides: {slide_summary})")
    print(f"  omml_issues     : {len(omml_issues)} {omml_issues[:5]}")
    print(f"  pseudo_formulas : {len(pseudo_formulas)} {pseudo_formulas[:5]}")
    return len(prs.slides)


def export_pngs(pptx_path: Path, out_dir: Path, slide_count: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    ps_script = f"""
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Open("{pptx_path}", $true, $false, $false)
for ($i = 1; $i -le $pres.Slides.Count; $i++) {{
    $name = "slide_{{'{{0:D2}}' -f $i}}.png"
    $pres.Slides.Item($i).Export("{out_dir}\\$name", "PNG", 1280, 720)
}}
$pres.Close()
$ppt.Quit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($pres) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
"""
    # Use clean PowerShell formatting without nested braces
    ps_clean = (
        "$ppt = New-Object -ComObject PowerPoint.Application\n"
        f"$pres = $ppt.Presentations.Open('{pptx_path}', $true, $false, $false)\n"
        "for ($i = 1; $i -le $pres.Slides.Count; $i++) {\n"
        "    $name = ('slide_{0:D2}.png' -f $i)\n"
        f"    $pres.Slides.Item($i).Export('{out_dir}\\' + $name, 'PNG', 1280, 720)\n"
        "}\n"
        "$pres.Close()\n"
        "$ppt.Quit()\n"
        "[System.Runtime.InteropServices.Marshal]::ReleaseComObject($pres) | Out-Null\n"
        "[System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null\n"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_clean], capture_output=True, text=True)
    if res.returncode != 0:
        print("PowerPoint COM export failed:", res.stderr)
        sys.exit(res.returncode)
    print(f"Exported {slide_count} PNG slides to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: audit_and_export.py <deck.pptx> [output_png_dir]")
        sys.exit(1)
    deck = Path(sys.argv[1]).resolve()
    n = audit_pptx(deck)
    if len(sys.argv) >= 3:
        export_pngs(deck, Path(sys.argv[2]).resolve(), n)
