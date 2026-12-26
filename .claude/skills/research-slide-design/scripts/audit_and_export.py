"""Automated hygiene audit + safe PowerPoint COM PNG exporter for academic PPTX decks.

Usage:
    D:\\venvs\\nc\\Scripts\\python.exe audit_and_export.py <deck.pptx> [output_png_dir]
"""

import re
import subprocess
import sys
from pathlib import Path
from pptx import Presentation

BANNED_TERMS = [
    "Flagship", "Causal", "Confirmatory",
    "压缩之道", "极简之道", "少即是多", "完胜", "碾压", "炸裂", "劫持",
    "痛点", "陷阱", "跃升", "严格无泄漏", "精确 Jensen",
    "架构本质：", "优化准则：", "核心结论：", "空间结论：", "时间结论：",
    "边界原则：", "边界启示：", "图注：", "来源：", "注：",
]
INTERNAL_CODE_PAT = re.compile(r"\bexp\d+[a-z]?\b|\brun_\w+|\bckpt\b|\.json\b|\.py\b", re.I)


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

    print(f"=== AUDIT: {pptx_path.name} ({len(prs.slides)} slides, {sw:.3f}x{sh:.3f} in) ===")
    print(f"  out_of_bounds   : {len(oob)} {oob[:5]}")
    print(f"  small_fonts<10pt: {len(small_fonts)} {small_fonts[:5]}")
    print(f"  left_footers    : {len(left_footers)} {left_footers[:5]}")
    print(f"  banned_hits     : {len(banned_hits)} {banned_hits[:5]}")
    print(f"  internal_codes  : {len(code_hits)} {code_hits[:5]}")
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
