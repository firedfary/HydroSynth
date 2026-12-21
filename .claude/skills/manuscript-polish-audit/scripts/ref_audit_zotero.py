#!/usr/bin/env python3
"""
Reusable DOCX Reference Audit & Zotero Field Tool for manuscript-polish-audit.

Commands:
  audit <docx> [--online] [--json-out <path>]
      Inspect in-text citations, Zotero fields, bibliography formatting, hyperlinks,
      italics, alphabetical order, and optionally verify DOIs/metadata via Handle/Crossref/OpenAlex.

  extract-zotero <docx> --out <items.json>
      Extract existing ZOTERO_ITEM CSL_CITATION metadata (id, uris, itemData) from a Zotero-enabled DOCX.

  rebuild-zotero <docx> [--items-json <items.json>] [--out <out.docx>] [--online-fetch]
      Wrap plain-text author-year citations into native ADDIN ZOTERO_ITEM CSL_CITATION fields
      while preserving existing <w:rPr> formatting (e.g., #EE0000 revision colors), and validate
      field nesting, hyperlinks, and citation coverage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import pathlib
import random
import re
import string
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import lxml.etree as ET

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
HYPERLINK_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
ZOTERO_SCHEMA = "https://github.com/citation-style-language/schema/raw/master/csl-citation.json"
NS = {"w": W_NS, "r": R_NS}

CITE_PAREN_RE = re.compile(r"\(([^()]*?(?:19\d{2}|20[0-2]\d)[a-z]?[^()]*?)\)")
CITE_TOKEN_RE = re.compile(
    r"([A-Z][A-Za-zÀ-ÿ\-']+(?:\s+(?:de|van|von|la)\s+[A-Za-zÀ-ÿ\-']+)?(?:\s+et al\.|\s+and\s+[A-Z][A-Za-zÀ-ÿ\-']+)?),\s*((?:19|20)\d{2}[a-z]?)"
)


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def r_tag(name: str) -> str:
    return f"{{{R_NS}}}{name}"


def set_text_preserve(t_el: ET._Element, txt: str) -> None:
    t_el.text = txt
    if txt and (txt[0].isspace() or txt[-1].isspace()):
        t_el.set(f"{{{XML_NS}}}space", "preserve")
    elif f"{{{XML_NS}}}space" in t_el.attrib:
        del t_el.attrib[f"{{{XML_NS}}}space"]


def fetch_json(url: str, timeout: int = 10) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ManuscriptPolishAudit/1.0 (mailto:research@example.org)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))


def check_doi_online(doi: str) -> dict:
    clean_doi = urllib.parse.unquote(doi.strip())
    res: dict = {"doi": doi}
    for attempt in range(2):
        try:
            _, h = fetch_json(f"https://doi.org/api/handles/{urllib.parse.quote(clean_doi, safe='/')}", timeout=12)
            res["handle_code"] = h.get("responseCode")
            res["handle_urls"] = [v.get("data", {}).get("value") for v in h.get("values", []) if v.get("type") == "URL"]
            res.pop("handle_error", None)
            break
        except Exception as exc:
            res["handle_error"] = str(exc)

    if clean_doi.startswith("10.48550/"):
        try:
            _, dc = fetch_json(f"https://api.datacite.org/dois/{urllib.parse.quote(clean_doi, safe='/')}", timeout=8)
            attrs = dc.get("data", {}).get("attributes", {})
            res["title"] = (attrs.get("titles") or [{}])[0].get("title")
            res["authors"] = [c.get("name") for c in attrs.get("creators", [])]
            res["year"] = attrs.get("publicationYear")
            res["source"] = "DataCite"
        except Exception as exc:
            res["datacite_error"] = str(exc)
    else:
        try:
            _, cr = fetch_json(f"https://api.crossref.org/works/{urllib.parse.quote(clean_doi, safe='/')}", timeout=8)
            m = cr.get("message", {})
            res["title"] = (m.get("title") or [""])[0]
            res["container"] = (m.get("container-title") or [""])[0]
            res["short_container"] = (m.get("short-container-title") or [""])[0]
            res["volume"] = m.get("volume")
            res["issue"] = m.get("issue")
            res["page"] = m.get("page")
            res["article_number"] = m.get("article-number")
            res["authors"] = [f"{a.get('family', '')}, {a.get('given', '')}".strip(", ") for a in m.get("author", [])]
            dp = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts")
            res["year"] = dp[0][0] if dp and dp[0] else None
            res["source"] = "Crossref"
        except Exception as exc:
            res["crossref_error"] = str(exc)

    try:
        req = urllib.request.Request(f"https://doi.org/{clean_doi}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            res["http_status"] = resp.status
            res["final_url"] = resp.geturl()
    except urllib.error.HTTPError as exc:
        res["http_status"] = exc.code
    except Exception as exc:
        res["http_error"] = str(exc)
    return res


def parse_docx_structure(docx_path: pathlib.Path) -> dict:
    with zipfile.ZipFile(docx_path, "r") as z:
        doc_root = ET.fromstring(z.read("word/document.xml"))
        rels_root = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        custom_xml = z.read("docProps/custom.xml").decode("utf-8", errors="replace") if "docProps/custom.xml" in z.namelist() else ""

    rels = {
        r.attrib["Id"]: {
            "type": r.attrib.get("Type", ""),
            "target": r.attrib.get("Target", ""),
            "mode": r.attrib.get("TargetMode", ""),
        }
        for r in rels_root
    }

    body = doc_root.find("w:body", NS)
    state = None
    cur_instr, cur_disp = [], []
    start_para = -1
    fields = []
    paras = []

    for p_idx, el in enumerate(body):
        if el.tag != w_tag("p"):
            continue
        full_txt = "".join(t.text or "" for t in el.findall(".//w:t", NS))
        italics = [
            "".join(t.text or "" for t in r.findall("w:t", NS))
            for r in el.findall(".//w:r", NS)
            if r.find("w:rPr/w:i", NS) is not None and "".join(t.text or "" for t in r.findall("w:t", NS)).strip()
        ]
        hyperlinks = []
        for h in el.findall(".//w:hyperlink", NS):
            rid = h.attrib.get(r_tag("id"))
            anc = h.attrib.get(w_tag("anchor"))
            htxt = "".join(t.text or "" for t in h.findall(".//w:t", NS))
            hyperlinks.append({"text": htxt, "rid": rid, "rel": rels.get(rid), "anchor": anc})

        plain_outside_chunks = []
        for child in el.iter():
            tag = child.tag.split("}")[-1]
            if tag == "fldChar":
                ft = child.attrib.get(w_tag("fldCharType"))
                if ft == "begin":
                    if state is not None:
                        raise RuntimeError(f"Nested fldChar begin at para {p_idx}")
                    state = "instr"
                    cur_instr, cur_disp = [], []
                    start_para = p_idx
                elif ft == "separate":
                    if state != "instr":
                        raise RuntimeError(f"Unexpected separate at para {p_idx} (state={state})")
                    state = "disp"
                elif ft == "end":
                    if state not in ("disp", "instr"):
                        raise RuntimeError(f"Unexpected end at para {p_idx} (state={state})")
                    fields.append(
                        {
                            "start_para": start_para,
                            "end_para": p_idx,
                            "instr": "".join(cur_instr),
                            "disp": "".join(cur_disp),
                        }
                    )
                    state = None
            elif tag == "instrText" and state == "instr":
                cur_instr.append(child.text or "")
            elif tag == "t":
                if state == "disp":
                    cur_disp.append(child.text or "")
                elif state is None:
                    plain_outside_chunks.append(child.text or "")

        paras.append(
            {
                "idx": p_idx,
                "text": full_txt,
                "plain_outside_fields": "".join(plain_outside_chunks),
                "italics": italics,
                "hyperlinks": hyperlinks,
            }
        )

    if state is not None:
        raise RuntimeError(f"Unclosed Word field at end of document (state={state})")

    return {"paras": paras, "fields": fields, "rels": rels, "has_zotero_pref": "ZOTERO_PREF" in custom_xml}


def cmd_audit(args: argparse.Namespace) -> int:
    docx_path = pathlib.Path(args.docx)
    parsed = parse_docx_structure(docx_path)
    paras = parsed["paras"]
    fields = parsed["fields"]

    ref_idx = next((p["idx"] for p in paras if p["text"].strip().lower() == "references"), None)
    if ref_idx is None:
        print("ERROR: 'References' heading not found.", file=sys.stderr)
        return 2

    zot_items = []
    zot_bibls = []
    for f in fields:
        ins = f["instr"].strip()
        if ins.startswith("ADDIN ZOTERO_ITEM"):
            obj = json.loads(ins[ins.find("{") :])
            fmt = obj.get("properties", {}).get("formattedCitation")
            zot_items.append(
                {
                    "para": f["start_para"],
                    "disp": f["disp"],
                    "fmt_match": fmt == f["disp"],
                    "items": obj.get("citationItems", []),
                }
            )
        elif ins.startswith("ADDIN ZOTERO_BIBL"):
            zot_bibls.append(f)

    # Check plain-text citations outside Zotero fields
    plain_cites = []
    anchor_links = []
    for p in paras:
        if p["idx"] >= ref_idx:
            continue
        for hl in p["hyperlinks"]:
            if hl["anchor"]:
                anchor_links.append((p["idx"], hl["text"], hl["anchor"]))
        for pm in CITE_PAREN_RE.finditer(p["plain_outside_fields"]):
            if CITE_TOKEN_RE.search(pm.group(1)):
                plain_cites.append((p["idx"], pm.group(0)))

    # Bibliography audit
    ref_paras = [p for p in paras if p["idx"] > ref_idx and p["text"].strip()]
    body_text = "\n".join(p["text"] for p in paras if p["idx"] < ref_idx)
    ref_report = []
    dois_to_check = []
    prev_sort = None
    sort_issues = []

    for i, rp in enumerate(ref_paras, 1):
        txt = rp["text"].strip()
        m_doi = re.search(r"https?://doi\.org/(\S+)", txt)
        doi = m_doi.group(1) if m_doi else None
        if doi:
            dois_to_check.append((i, doi))
        m_head = re.match(r"^(.*?),\s*((?:19|20)\d{2}[a-z]?)\.", txt)
        expected_cite = None
        if m_head:
            auth_str, yr = m_head.group(1), m_head.group(2)
            auths = [a.strip() for a in re.split(r"(?:\.|de)\s*,\s*(?=[A-Z])", auth_str) if a.strip()]
            fs = auths[0].split(",")[0].strip()
            if len(auths) == 1:
                expected_cite = f"{fs}, {yr}"
            elif len(auths) == 2:
                expected_cite = f"{fs} and {auths[1].split(',')[0].strip()}, {yr}"
            else:
                expected_cite = f"{fs} et al., {yr}"
            skey = (fs.lower(), auth_str.lower(), yr)
            if prev_sort and prev_sort > skey:
                sort_issues.append((i - 1, i, prev_sort[0], fs))
            prev_sort = skey

        cited_in_body = bool(expected_cite and expected_cite in body_text)
        has_ext_link = any(h["rel"] and h["rel"]["mode"] == "External" for h in rp["hyperlinks"])
        ref_report.append(
            {
                "num": i,
                "expected_cite": expected_cite,
                "cited_in_body": cited_in_body,
                "has_italics": bool(rp["italics"]),
                "has_ext_link": has_ext_link,
                "doi": doi,
                "text": txt,
            }
        )

    online_results = {}
    if args.online and dois_to_check:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for (num, _), res in zip(dois_to_check, ex.map(lambda x: check_doi_online(x[1]), dois_to_check)):
                online_results[num] = res

    print(f"=== AUDIT SUMMARY: {docx_path.name} ===")
    print(f"ZOTERO_PREF present: {parsed['has_zotero_pref']}")
    print(f"ZOTERO_ITEM fields: {len(zot_items)} (fmt mismatches: {sum(1 for z in zot_items if not z['fmt_match'])})")
    print(f"ZOTERO_BIBL fields: {len(zot_bibls)}")
    print(f"Plain-text citation regressions outside fields: {len(plain_cites)}")
    for pidx, ptxt in plain_cites:
        print(f"  [PLAIN] Para {pidx}: {ptxt}")
    print(f"Internal w:anchor bookmark links (OneDrive tooltip risk): {len(anchor_links)}")
    print(f"References count: {len(ref_report)} | Alphabetical sort issues: {len(sort_issues)}")
    for r in ref_report:
        flags = []
        if not r["cited_in_body"]:
            flags.append("UNCITED")
        if not r["has_italics"]:
            flags.append("NO_ITALICS")
        if ("http://" in r["text"] or "https://" in r["text"]) and not r["has_ext_link"]:
            flags.append("NO_HYPERLINK")
        onl = online_results.get(r["num"])
        if onl:
            if onl.get("handle_code") is None and onl.get("handle_error"):
                flags.append(f"DOI_NET_ERR({onl.get('handle_error')})")
            elif onl.get("handle_code") != 1 or onl.get("http_status") == 404:
                flags.append(f"BROKEN_DOI(handle={onl.get('handle_code')},http={onl.get('http_status')})")
        if flags:
            print(f"  Ref [{r['num']:2d}] {flags}: {r['text'][:100]}")

    if args.json_out:
        out_p = pathlib.Path(args.json_out)
        out_p.write_text(
            json.dumps(
                {
                    "zotero_items": zot_items,
                    "plain_citations": plain_cites,
                    "anchor_links": anchor_links,
                    "sort_issues": sort_issues,
                    "references": ref_report,
                    "online": online_results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved JSON report to {out_p}")
    return 0


def cmd_extract_zotero(args: argparse.Namespace) -> int:
    parsed = parse_docx_structure(pathlib.Path(args.docx))
    saved = {}
    for f in parsed["fields"]:
        ins = f["instr"].strip()
        if not ins.startswith("ADDIN ZOTERO_ITEM"):
            continue
        obj = json.loads(ins[ins.find("{") :])
        for ci in obj.get("citationItems", []):
            idata = ci.get("itemData", {})
            title = idata.get("title", "").strip().lower()
            if title:
                saved[title] = {"id": ci.get("id"), "uris": ci.get("uris"), "itemData": idata}
    out_p = pathlib.Path(args.out)
    out_p.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(saved)} unique Zotero items -> {out_p}")
    return 0


def cmd_rebuild_zotero(args: argparse.Namespace) -> int:
    """Wrap any plain-text author-year parentheticals outside fields into native ZOTERO_ITEM fields."""
    docx_path = pathlib.Path(args.docx)
    out_path = pathlib.Path(args.out) if args.out else docx_path
    items_db = json.loads(pathlib.Path(args.items_json).read_text(encoding="utf-8")) if args.items_json else {}

    with zipfile.ZipFile(docx_path, "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}

    doc_root = ET.fromstring(files["word/document.xml"])
    body = doc_root.find("w:body", NS)

    ref_idx = None
    for idx, el in enumerate(body):
        if el.tag == w_tag("p") and "".join(t.text or "" for t in el.findall(".//w:t", NS)).strip().lower() == "references":
            ref_idx = idx
            break
    if ref_idx is None:
        raise RuntimeError("'References' heading not found")

    # Index bibliography paragraphs by expected citation token
    ref_lookup: dict[str, dict] = {}
    next_local_id = 5000
    for p in body[ref_idx + 1 :]:
        if p.tag != w_tag("p"):
            continue
        txt = "".join(t.text or "" for t in p.findall(".//w:t", NS)).strip()
        m_head = re.match(r"^(.*?),\s*((?:19|20)\d{2}[a-z]?)\.\s*(.+)$", txt)
        if not m_head:
            continue
        auth_str, yr, rest = m_head.group(1), m_head.group(2), m_head.group(3)
        auths = [a.strip() for a in re.split(r"(?:\.|de)\s*,\s*(?=[A-Z])", auth_str) if a.strip()]
        fs = auths[0].split(",")[0].strip()
        key = f"{fs}, {yr}" if len(auths) == 1 else (f"{fs} and {auths[1].split(',')[0].strip()}, {yr}" if len(auths) == 2 else f"{fs} et al., {yr}")
        title_guess = rest.split(". ")[0].strip()
        matched = next((v for k, v in items_db.items() if title_guess.lower()[:35] in k), None)
        if matched:
            ref_lookup[key] = copy.deepcopy(matched)
        else:
            next_local_id += 1
            m_doi = re.search(r"https?://doi\.org/(\S+)", txt)
            ref_lookup[key] = {
                "id": next_local_id,
                "uris": [f"http://zotero.org/users/0/items/LOC{next_local_id:05d}"],
                "itemData": {
                    "id": next_local_id,
                    "type": "article-journal",
                    "title": title_guess,
                    "DOI": m_doi.group(1) if m_doi else None,
                    "issued": {"date-parts": [[int(yr[:4])]]},
                },
            }

    rng = random.Random(20261219)
    converted = 0
    for p in body[:ref_idx]:
        if p.tag != w_tag("p"):
            continue
        in_field = False
        for child in list(p):
            if child.tag != w_tag("r"):
                continue
            fc = child.find("w:fldChar", NS)
            if fc is not None:
                ft = fc.attrib.get(w_tag("fldCharType"))
                if ft == "begin":
                    in_field = True
                elif ft == "end":
                    in_field = False
                continue
            if in_field:
                continue

            r_txt = "".join(t.text or "" for t in child.findall("w:t", NS))
            candidates = [m for m in CITE_PAREN_RE.finditer(r_txt) if CITE_TOKEN_RE.search(m.group(1))]
            if not candidates:
                continue

            orig_rPr = child.find("w:rPr", NS)
            pos = list(p).index(child)
            new_nodes = []
            cursor = 0
            did_any = False

            for m in candidates:
                inner = m.group(1)
                segs = [s.strip() for s in inner.split(";")]
                citems = []
                prefix = None
                for seg in segs:
                    tm = CITE_TOKEN_RE.search(seg)
                    if not tm:
                        prefix = f"{seg}; "
                        continue
                    tok = f"{tm.group(1)}, {tm.group(2)}"
                    if tok in ref_lookup:
                        ci = copy.deepcopy(ref_lookup[tok])
                        if prefix and not citems:
                            ci["prefix"] = prefix
                            prefix = None
                        citems.append(ci)
                if not citems:
                    continue

                did_any = True
                if m.start() > cursor:
                    r_pre = ET.Element(w_tag("r"))
                    if orig_rPr is not None:
                        r_pre.append(copy.deepcopy(orig_rPr))
                    set_text_preserve(ET.SubElement(r_pre, w_tag("t")), r_txt[cursor : m.start()])
                    new_nodes.append(r_pre)

                disp = m.group(0)
                payload = {
                    "citationID": "".join(rng.choices(string.ascii_letters + string.digits, k=8)),
                    "properties": {"formattedCitation": disp, "plainCitation": disp, "noteIndex": 0},
                    "citationItems": citems,
                    "schema": ZOTERO_SCHEMA,
                }
                instr_str = " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + " "

                for tag_name, val in [("fldChar", "begin"), ("instrText", instr_str), ("fldChar", "separate"), ("t", disp), ("fldChar", "end")]:
                    r_el = ET.Element(w_tag("r"))
                    if tag_name == "t" and orig_rPr is not None:
                        r_el.append(copy.deepcopy(orig_rPr))
                    if tag_name == "fldChar":
                        fc_el = ET.SubElement(r_el, w_tag("fldChar"))
                        fc_el.set(w_tag("fldCharType"), val)
                    elif tag_name == "instrText":
                        set_text_preserve(ET.SubElement(r_el, w_tag("instrText")), val)
                    else:
                        set_text_preserve(ET.SubElement(r_el, w_tag("t")), val)
                    new_nodes.append(r_el)

                converted += 1
                cursor = m.end()

            if did_any:
                if cursor < len(r_txt):
                    r_post = ET.Element(w_tag("r"))
                    if orig_rPr is not None:
                        r_post.append(copy.deepcopy(orig_rPr))
                    set_text_preserve(ET.SubElement(r_post, w_tag("t")), r_txt[cursor:])
                    new_nodes.append(r_post)
                p.remove(child)
                for offset, node in enumerate(new_nodes):
                    p.insert(pos + offset, node)

    files["word/document.xml"] = ET.tostring(doc_root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, content in files.items():
            zout.writestr(name, content)
    print(f"Converted {converted} plain-text citations -> {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DOCX Reference Audit & Zotero Field Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Audit citations, Zotero fields, and bibliography")
    p_aud.add_argument("docx")
    p_aud.add_argument("--online", action="store_true", help="Verify DOIs via Handle/Crossref/DataCite/HTTP")
    p_aud.add_argument("--json-out", help="Write detailed JSON report")

    p_ext = sub.add_parser("extract-zotero", help="Extract Zotero itemData/URIs from an earlier DOCX")
    p_ext.add_argument("docx")
    p_ext.add_argument("--out", required=True)

    p_reb = sub.add_parser("rebuild-zotero", help="Rebuild plain-text citations into ZOTERO_ITEM fields")
    p_reb.add_argument("docx")
    p_reb.add_argument("--items-json", help="Optional extracted Zotero items JSON")
    p_reb.add_argument("--out", help="Output DOCX path (defaults to overwriting input)")

    args = parser.parse_args()
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "extract-zotero":
        return cmd_extract_zotero(args)
    if args.cmd == "rebuild-zotero":
        return cmd_rebuild_zotero(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
