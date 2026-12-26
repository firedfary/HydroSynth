"""Automated OOXML & content verifier for Desktop 工作汇报.docx (work-report skill)."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

DEFAULT_FORBIDDEN = (
    "diffusion1",
    "Lead1_Forecast",
    "UNet2DConditionModel",
    "NaN",
    "源码级",
    "注释停用",
    "Flagship",
    "Causal",
    "Confirmatory",
)

URL_RE = re.compile(r"https?://\S+")
DECIMAL_RE = re.compile(r"\d+\.\d+")
VERSION_RE = re.compile(r"\b[vV]\d+(?:\.\d+)?\b")
EXP_CODE_RE = re.compile(r"\bexp\d+[a-z]?\b", re.I)
ALIAS_PAREN_RE = re.compile(
    r"[\u4e00-\u9fff]+[（(]\s*(?:[A-Za-z][A-Za-z0-9_+.-]{0,24}|[α-ωΑ-Ω])\s*[）)]"
)
LONE_WO_RE = re.compile(r"(?<![自你他])我(?![们])")


def verify_docx(path: Path, extra_forbid: list[str], expected_img_cx: int) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"File not found: {path}"]
    if path.stat().st_size == 0:
        return [f"File is 0 bytes: {path}"]
    if not zipfile.is_zipfile(path):
        return [f"Not a valid .docx zip archive: {path}"]

    with zipfile.ZipFile(path, "r") as z:
        names = set(z.namelist())
        for required in ("word/document.xml", "word/styles.xml", "word/theme/theme1.xml", "word/_rels/document.xml.rels"):
            if required not in names:
                errors.append(f"Missing OOXML part: {required}")
        if errors:
            return errors

        doc_bytes = z.read("word/document.xml")
        styles_bytes = z.read("word/styles.xml")
        theme_bytes = z.read("word/theme/theme1.xml")
        rels_bytes = z.read("word/_rels/document.xml.rels")
        media_files = sorted(n for n in names if n.startswith("word/media/"))

    # 1. Theme font check (等线)
    troot = ET.fromstring(theme_bytes)
    minor_hans = [
        el.attrib.get("typeface")
        for el in troot.findall(".//a:minorFont/a:font", NS)
        if el.attrib.get("script") == "Hans"
    ]
    if "等线" not in minor_hans:
        errors.append(f"theme1.xml minorFont Hans expected ['等线'], got {minor_hans}")

    # 2. docDefaults check (11 pt, after=160, line=278)
    sroot = ET.fromstring(styles_bytes)
    sz_el = sroot.find(".//w:docDefaults//w:sz", NS)
    sp_el = sroot.find(".//w:docDefaults//w:spacing", NS)
    sz_val = sz_el.attrib.get(f"{{{NS['w']}}}val") if sz_el is not None else None
    sp_after = sp_el.attrib.get(f"{{{NS['w']}}}after") if sp_el is not None else None
    sp_line = sp_el.attrib.get(f"{{{NS['w']}}}line") if sp_el is not None else None
    sp_rule = sp_el.attrib.get(f"{{{NS['w']}}}lineRule") if sp_el is not None else None
    if sz_val != "22":
        errors.append(f"docDefaults w:sz expected '22' (11 pt), got {sz_val!r}")
    if (sp_after, sp_line, sp_rule) != ("160", "278", "auto"):
        errors.append(
            f"docDefaults w:spacing expected ('160', '278', 'auto'), got ({sp_after!r}, {sp_line!r}, {sp_rule!r})"
        )

    # 3. Document XML formatting & image checks
    doc_str = doc_bytes.decode("utf-8")
    for bad_font in ("Times New Roman", "宋体"):
        if bad_font in doc_str:
            errors.append(f"Paper-style font override found in word/document.xml: {bad_font}")

    droot = ET.fromstring(doc_bytes)
    for tag_name in ("w:b", "w:bCs", "w:i", "w:iCs", "w:color"):
        hits = droot.findall(f".//{tag_name}", NS)
        if hits:
            errors.append(f"Forbidden plain-text formatting tag {tag_name} found ({len(hits)}x)")

    anchors = droot.findall(".//wp:anchor", NS)
    if anchors:
        errors.append(f"Floating wp:anchor image(s) found ({len(anchors)}x); use wp:inline")

    inlines = droot.findall(".//wp:inline", NS)
    for idx, inl in enumerate(inlines, start=1):
        ext = inl.find("wp:extent", NS)
        cx = int(ext.attrib["cx"]) if ext is not None and "cx" in ext.attrib else None
        if expected_img_cx > 0 and cx != expected_img_cx:
            errors.append(f"Inline image #{idx} width cx={cx}, expected {expected_img_cx}")

    # Check image rels vs word/media/
    rroot = ET.fromstring(rels_bytes)
    rel_map: dict[str, str] = {}
    img_targets: set[str] = set()
    for rel in list(rroot):
        rid = rel.attrib.get("Id", "")
        rtype = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if rtype.endswith("/image"):
            norm = target.lstrip("/")
            if not norm.startswith("word/"):
                norm = f"word/{norm}"
            rel_map[rid] = norm
            img_targets.add(norm)
            if norm not in names:
                errors.append(f"Image relationship {rid} points to missing file: {norm}")

    used_rids = {
        blip.attrib.get(f"{{{NS['r']}}}embed", "")
        for blip in droot.findall(".//a:blip", NS)
    }
    orphan_media = sorted(set(media_files) - img_targets)
    if orphan_media:
        errors.append(f"Orphan unreferenced media files in archive: {orphan_media}")
    orphan_rels = sorted(set(rel_map) - used_rids)
    if orphan_rels:
        errors.append(f"Unreferenced image relationships in document.xml.rels: {orphan_rels}")

    # 4. Text content checks across all paragraphs and table cells
    blocks: list[str] = []
    for p in droot.findall(".//w:body/w:p", NS):
        blocks.append("".join(p.itertext()))
    for tc in droot.findall(".//w:tc", NS):
        blocks.append("".join(tc.itertext()))
    full_text = "\n".join(blocks)
    text_no_urls = URL_RE.sub("", full_text)

    bad_decimals = [d for d in DECIMAL_RE.findall(text_no_urls) if len(d.split(".")[1]) != 2]
    if bad_decimals:
        errors.append(f"Decimals not rounded to 2 decimal places: {bad_decimals}")

    if "我们" in text_no_urls:
        errors.append("First-person pronoun '我们' found")
    lone_wo = LONE_WO_RE.findall(text_no_urls)
    if lone_wo:
        errors.append(f"First-person pronoun '我' found ({len(lone_wo)}x)")

    ver_hits = VERSION_RE.findall(text_no_urls)
    if ver_hits:
        errors.append(f"Version tag(s) found: {ver_hits}")

    exp_hits = EXP_CODE_RE.findall(text_no_urls)
    if exp_hits:
        errors.append(f"Internal experiment code(s) found: {exp_hits}")

    for token in (*DEFAULT_FORBIDDEN, *extra_forbid):
        if token and token in text_no_urls:
            errors.append(f"Forbidden internal/banned token found: {token!r}")

    alias_hits = ALIAS_PAREN_RE.findall(text_no_urls)
    if alias_hits:
        errors.append(f"Alias-only parenthetical(s) found (remove parens, e.g. 均方误差MSE): {alias_hits}")

    # Summary stats
    n_p = len(droot.findall(".//w:body/w:p", NS))
    n_tbl = len(droot.findall(".//w:tbl", NS))
    print(
        f"Summary [{path.name}]: bytes={path.stat().st_size}, paragraphs={n_p}, "
        f"tables={n_tbl}, inline_images={len(inlines)}, media={media_files}, "
        f"decimals={len(DECIMAL_RE.findall(text_no_urls))}"
    )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Work Report .docx formatting and text rules.")
    parser.add_argument("docx_path", type=Path, help="Path to the Work Report .docx file.")
    parser.add_argument("--forbid", nargs="*", default=[], help="Extra forbidden internal tokens.")
    parser.add_argument(
        "--expected-img-cx",
        type=int,
        default=5274310,
        help="Expected wp:extent cx width in EMU (0 to disable exact match).",
    )
    args = parser.parse_args()

    errors = verify_docx(args.docx_path, args.forbid, args.expected_img_cx)
    if errors:
        print(f"FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("ALL WORK REPORT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
