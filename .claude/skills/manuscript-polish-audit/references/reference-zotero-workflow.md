# Reference Verification, Formatting & Zotero Field Workflow

Detailed runbook for auditing and repairing `.docx` citations, bibliography entries, external hyperlinks, and native Zotero Word fields under `manuscript-polish-audit` Rule 10.

## 1. Four-Pillar Reference Audit

Always inspect both the rendered text and the underlying OOXML (`word/document.xml`, `word/_rels/document.xml.rels`, `word/styles.xml`, `docProps/custom.xml`) using `scripts/ref_audit_zotero.py`:

1. **Misalignment (`错位`)**:
   - **1:1 Parity**: Every in-text `(Author, Year)` / `Author (Year)` citation must match an entry in `References`, and every `References` entry must be cited at least once.
   - **Author Name Inversion**: Watch for Chinese/East Asian author names accidentally swapped (`Bo, Z.` instead of `Zhang, B.`; `Zheng, C.` instead of `Chen, Z.`). Cross-check every author's family/given split against Crossref and publisher HTML meta tags (`citation_author`).
   - **Publication Year & Disambiguation**: Check that arXiv-submitted years match actual conference/journal publication years (e.g., NeurIPS 2019 vs. 2021) and disambiguate colliding first-author+year pairs (`2024a`, `2024b`) consistently in both text and bibliography.
   - **Semantic Alignment**: Compare OpenAlex/Crossref abstracts of cited papers against the exact claim in the manuscript sentence; flag and replace topically unrelated citations (e.g., chaotic Lorenz shadowing cited for U-Net SST overfitting, or coastal Ecuador ENSO cited for East Asian monsoon dynamics).
2. **Missing Data (`缺失`)**:
   - Verify volume, issue/article number (`e2023GL...`, `094003`, `3363`), page range, and DOI/URL on every entry.
   - Upgrade `arXiv` preprints (`10.48550/arXiv...`) to peer-reviewed conference/journal venues (NeurIPS, AAAI, KDD, PMLR/MIDL) when published.
3. **Link Accessibility (`打不开`)**:
   - Verify every DOI via `https://doi.org/api/handles/<doi>` (`responseCode == 1`), Crossref/DataCite, and HTTP resolution. Distinguish bot-protection `HTTP 403` (Wiley/PNAS/IWA) with valid Handle+Crossref records from genuine `404 Not Found` dead DOIs.
   - Ensure all DOI/URL links in `References` are real OOXML external hyperlinks (`<w:hyperlink r:id="..." w:history="1">` with `TargetMode="External"` in `document.xml.rels`).
   - **Never use `<w:hyperlink w:anchor="ref_XX">` internal bookmark links for in-text citations**: When a `.docx` resides in OneDrive/SharePoint, Word renders the hover tooltip as a local/OneDrive file path (`.../OneDrive/...#ref_01`).
4. **Formatting Consistency (`格式错误`)**:
   - Unify all journal names to a single style (Elsevier ISO-4 abbreviations with periods, e.g., `Mon. Wea. Rev.`, `J. Climate`, `Geophys. Res. Lett.`, `Clim. Dyn.`, `Atmos. Res.`, `Theor. Appl. Climatol.`, `J. Meteorol. Res.`).
   - Italicize (`<w:i/>`) every journal, book, and proceedings title.
   - Clean stray East-Asian font overrides (`宋体`, `等线`, `zh-CN`) on the `References` heading paragraph.
   - Unescape display `%3C`/`%3E` in AMS DOIs (`<...>` in display text; URL-encoded `%3C`/`%3E` in `Target` attribute is safe) and maintain chronological-then-alphabetical ordering inside multi-citation parentheses.

## 2. Native Zotero Word Field OOXML Specification

When `docProps/custom.xml` contains `ZOTERO_PREF_1` (or the user uses Zotero), maintain native Word Field Codes rather than plain text or bookmark links:

### 2.1 In-Text Citation Field (`ADDIN ZOTERO_ITEM CSL_CITATION`)
Each parenthetical citation group is a 5-part run sequence inside `<w:p>`:
1. `<w:r><w:fldChar w:fldCharType="begin"/></w:r>`
2. `<w:r><w:instrText xml:space="preserve"> ADDIN ZOTERO_ITEM CSL_CITATION {JSON} </w:instrText></w:r>`
3. `<w:r><w:fldChar w:fldCharType="separate"/></w:r>`
4. `<w:r><w:rPr>...</w:rPr><w:t>(Author, Year)</w:t></w:r>` *(preserve existing `<w:rPr>`, e.g., `#EE0000` revision highlight)*
5. `<w:r><w:fldChar w:fldCharType="end"/></w:r>`

Minimum valid `CSL_CITATION` JSON payload:
```json
{
  "citationID": "8CharRnd",
  "properties": {
    "formattedCitation": "(Author, 2024)",
    "plainCitation": "(Author, 2024)",
    "noteIndex": 0
  },
  "citationItems": [
    {
      "id": 1001,
      "uris": ["http://zotero.org/users/19106522/items/HYD01001"],
      "itemData": {
        "id": 1001,
        "type": "article-journal",
        "title": "...",
        "container-title": "...",
        "journalAbbreviation": "...",
        "volume": "...",
        "page": "...",
        "DOI": "10.xxxx/...",
        "author": [{"family": "Surname", "given": "Given"}],
        "issued": {"date-parts": [[2024]]}
      }
    }
  ],
  "schema": "https://github.com/citation-style-language/schema/raw/master/csl-citation.json"
}
```
* **Prefixes** (e.g., `(ECMWF SEAS5; Johnson et al., 2019)`): place `"prefix": "ECMWF SEAS5; "` on `citationItems[0]` and keep the full parenthetical inside `formattedCitation` and the display `<w:t>`.
* **Preserving Personal Library Links**: Whenever an earlier draft (e.g., `原稿.docx`) still contains intact `ZOTERO_ITEM` fields, extract its `id` and `uris` via `ref_audit_zotero.py extract-zotero` and reuse them while updating `itemData` with any repaired fields. Remind the user that clicking Zotero *Refresh* in Word will pull local library metadata for linked `uris` unless the desktop Zotero entries are also updated.

### 2.2 Bibliography Field (`ADDIN ZOTERO_BIBL`)
* First reference paragraph opens with `begin` → `<w:instrText> ADDIN ZOTERO_BIBL {"uncited":[],"omitted":[],"custom":[]} CSL_BIBLIOGRAPHY </w:instrText>` → `separate`.
* Last reference paragraph closes with `<w:r><w:fldChar w:fldCharType="end"/></w:r>`.
* Keep DOI/official URL hyperlinks (`TargetMode="External"`) inside their respective reference paragraphs.

## 3. Mandatory Verification Invariants

After any edit to `.docx`, verify all of the following before finishing:
1. All `.xml` and `.rels` zip entries parse cleanly (`lxml.etree`) and `python-docx` opens the file without error.
2. Field state machine is strictly balanced (`begin` → `separate` → `end`) across the entire document.
3. Zero plain-text author-year citations remain outside `ZOTERO_ITEM` fields (if using Zotero mode).
4. Every `ZOTERO_ITEM` JSON parses cleanly and `properties.formattedCitation == display_text`.
5. Zero `<w:hyperlink w:anchor=...>` internal links; every `<w:hyperlink r:id=...>` uses `TargetMode="External"` and starts with `https://`.
6. Every bibliography paragraph has `<w:i/>` on its journal/book/proceedings run, and any revision highlight color (e.g., `#EE0000`) on modified paragraphs is intact.
