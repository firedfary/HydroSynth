---
name: manuscript-polish-audit
description: Rigorous end-to-end academic manuscript and publication-figure polish & audit workflow. Use when revising a draft paper (Word .docx and matplotlib figures) to enforce: (1) qualitative, concise abstracts; (2) bolded/marked improvements in tables; (3) disciplined 2-decimal precision (4-decimal only when 2 decimals cannot distinguish values); (4) readable prose without parenthetical number dumps; (5) tight logical architecture and ML/baseline literature scaffolding in the Introduction; (6) 100% unified model/method naming across text, tables, and figures; (7) sentence-by-sentence logical closure (clear subject-referent and transition bridges before enumerations); (8) publication-scale figure font sizing (computed from target journal column width in mm/in); (9) objective, non-exaggerated academic tone with trackable color-marked edits; and (10) verified references, live DOIs/external links, uniform bibliography formatting, and native Zotero Word field integrity.
---

# Academic Manuscript & Figure Polish Audit

A systematic, repeatable protocol for auditing and revising scientific manuscripts (`.docx`) and companion matplotlib figures so that prose, tables, numbers, logic, naming, and visual typography satisfy peer-review and publisher standards.

## 1. Eight-Point Revision & Audit Rules

### Rule 1 — Concise, Qualitative Abstract
- **Goal**: State the scientific problem, modeling idea, and primary conclusions clearly and qualitatively rather than dumping implementation details or tables of numbers.
- **Checklist**:
  - Remove parameter counts, internal module names, and multi-line lists of sub-metrics/p-values from the Abstract unless a single headline number directly anchors a core takeaway.
  - Never cite figures or tables (e.g., `Fig. 5f`) inside the Abstract.
  - Keep structured abstract sections (`Study Region`, `Study Focus`, `New Hydrological Insights for the Region`) tight, balanced, and readable.
  - Disclose negative/neutral held-out findings qualitatively alongside positive findings (no selective reporting).

### Rule 2 — Table Improvement Highlighting
- **Goal**: Readers scanning a table must immediately see which method improves over the baseline and which model leads each metric.
- **Checklist**:
  - Bold the **best-performing value in each metric column** (e.g., lowest RMSE/MAE, highest MSESS/dACC/dTCC/HSS3/CSI), rather than blindly bolding an entire row of a proposed model when it ranks second on some columns.
  - In pairwise comparison tables, bold statistically significant improvements (e.g., `p < 0.05` and the corresponding positive skill gain / error reduction).
  - Document the bolding convention explicitly in every table caption (e.g., *"Bold entries denote the best value in each column"*).

### Rule 3 — Disciplined Decimal Precision (2 Decimals Default; 4 Decimals Only When Needed)
- **Goal**: Avoid unnecessary 3-decimal noise or false precision while preserving distinguishability where small differences matter.
- **Standard Rule**:
  - **2 decimal places**: `RMSE`, `MAE`, `MSESS (%)`, `dMSESS (%)`, `Win %`, `sig.+ area (%)`, `explained variance (%)`, large correlations (`|r| ≥ 0.15` when differences are `≥ 0.02`), `σ` shifts, amplitude ratios/multipliers (`1.90×`, `2.50×`, `3.92×`, `19.70×`), and non-significant `p`-values in prose (`p = 0.55`, `p = 0.90`) when reported individually.
  - **4 decimal places**: Only when 2 decimals collapse distinct models/p-values together—specifically `dACC`, `dTCC`, `ACC_abs`, `HSS3`, `CSI_eq` (where models cluster around `0.0773–0.0846`, all rounding to `0.08` at 2 decimals), and `p`-value table columns or small `p`-values (`p = 0.0066`, `p = 0.0167`).
  - Eliminate arbitrary 3-decimal or 1-decimal table styles (e.g., unify Table 3 to 4 decimals for `dACC`/`dTCC` and 2 decimals for `RMSE`).

### Rule 4 — De-Cluttered Prose & Strict Parenthetical Limits
- **Goal**: Tables carry exhaustive numerical records; prose carries physical interpretation, comparative direction, and crisp single-idea sentences.
- **Hard Quantitative Limits**:
  - **Max parenthetical length ≤ 5 words**: Outside author-year citations and brief unit/acronym pairs (e.g., `(April–September, AMJJAS)`), never place > 5 words inside parentheses. Promote longer parameter counts, architectural blocks, or model specs into standalone sentences.
  - **Max < 3 non-citation parentheticals per sentence**: If a sentence contains ≥ 3 non-citation parentheticals, split it into two sentences or weave values directly into prose without parentheses.
  - **No irrelevant abandoned-work details**: Omit exact parameter counts or dataset sizes when referring only to abandoned/baseline approaches whose specifics do not alter the paper's conclusions; retain quantitative bounds only when they directly explain findings of the current study (e.g., arid-zone outlier magnitudes).
- **Fix**:
  - State the comparative conclusion smoothly in the main clause, integrate key anchor values without parenthetical clutter, and direct the reader to `(Table X)` / `(Fig. Y)` for complete breakdowns.
  - Split sentences exceeding ~50–60 words into crisp, single-idea sentences.

### Rule 5 — Tight Macro-Architecture & Domain Literature Scaffolding
- **Goal**: Every section and paragraph forms an unbroken logical chain (`Motivation → Current Baseline Skill → ML Advances & Specific Bottleneck → Proposed Solution → Verification → Limits & Conclusions`).
- **Introduction Checklist**:
  - Establish the **overall baseline skill level** of current operational/dynamical monthly precipitation forecasting (why raw monthly ACC over monsoon land is modest and why magnitude/displacement errors limit usability).
  - Review **machine-learning-based monthly/subseasonal precipitation prediction** studies (time-series/index models, GCM transfer/post-processing, spatial CNNs/U-Nets) *before* diagnosing why high-capacity spatial U-Nets fail under limited historical sample sizes and arid-zone target scaling.
  - Ensure the Roadmap paragraph at the end of Section 1 matches actual section titles and contents 1:1.

### Rule 6 — Strict Single-Name Consistency Across Text, Tables, and Figures
- **Goal**: One model/method = one canonical name everywhere. Never write `Name A (labeled "Name B" in figures)`.
- **Audit Action**:
  - Build a canonical Model Name Registry before editing text or plotting scripts.
  - Search and replace every alias, internal code name (`PhysFiLMNetFinal`), marketing label (`Flagship`, `Flagship Hybrid`, `Hybrid (final)`), or inconsistent abbreviation (`PhysFiLM Deep`, `NoOcean Baseline`, `Analyt. PhysMOS`) in **both** `.docx` text/tables/captions **and** matplotlib plotting scripts/figure legends/titles.
  - Exception: External raster schematics (e.g., hand-made `.jpg` architecture figures) must be checked so that no conflicting alias appears in their captions or labels.

### Rule 7 — Sentence-Level Logical Closure (Critical Audit)
- **Goal**: Every sentence must explicitly bind its pronouns, numerical qualifiers, and enumerations (`First / Second / Third`) to their exact referent, leaving zero ambiguity for a skeptical reviewer.
- **Mandatory Checks**:
  1. **Enumeration Bridges**: Whenever a topic sentence introduces a framework (or two models such as `PhysFiLM` and `Deep–Phys Hybrid`) and is followed by `First, ... Second, ... Third, ...`, insert an explicit bridge sentence stating:
     - how the hybrid relates to the base model (e.g., `Deep–Phys Hybrid = PhysFiLM ensemble + Analytical PhysMOS`), and
     - exactly which component/model the `First / Second / Third` list decomposes.
  2. **Modifier & Parameter Attachment**: Attach parameter counts, fold/window scopes (`107m` vs `128m`), and seasonal regimes (`MJJAS` vs `AMJJAS`) directly to the exact model/dataset they describe—never leave a quantifier floating across two model names.
  3. **Direction Consistency**: Within multi-item comparisons, keep comparison order (`Model A vs. Model B`) identical across all clauses and match every Δ sign definition (`A − B`) in table headers and captions.
  4. **Honest Evidence Alignment**: Never describe non-significant (`p > 0.05`) differences as "degradation" or "proof"; pair neutral/negative evidence (e.g., all-season Zero-Ocean dACC or Fold 4 blind dACC) explicitly with positive findings and physical explanations.
  5. **Rigorous Academic Tone**: Remove marketing adjectives and over-claims (`Flagship`, `Causal`, `Confirmatory`, `ultra-compact`, `catastrophic`, `truly fair`, `strictly`, `verify/establish/confirm causality`, `operational`).

### Rule 8 — Publication-Width Figure Font Size Calibration
- **Goal**: Calculate final printed font size at the target journal's actual column width, rather than judging fonts at 100% on a large monitor.
- **Elsevier Reference Dimensions** (*Journal of Hydrology* / standard double-column):
  - Single column: `90 mm` (`3.54 in`)
  - 1.5 column: `140 mm` (`5.51 in`)
  - Double column (full width): `190 mm` (`7.48 in`)
  - Word manuscript text width (A4 with 1.25 in margins): `146.5 mm` (`5.77 in`, or `6.0 in` figure embed)
- **Target Printed Font Sizes at 190 mm (7.48 in)**:
  - Normal text (ticks, legends, stat boxes, bar labels): **7.0 pt** (acceptable range **6.0–8.0 pt**; subscripts/superscripts **≥ 6.0 pt**).
  - Axis & colorbar labels: **7.5–8.5 pt**.
  - Panel titles: **8.0–9.5 pt**.
- **Scaling Formula**:
  $$\text{Printed pt} = \text{Canvas pt} \times \frac{W_{\text{pub}}}{W_{\text{canvas}}}$$
  Example: If a multi-panel figure is drawn at `W_canvas = 11.5 in` and printed at `W_pub = 7.48 in` (`scale = 0.650`):
  - Annotations / bar labels (`10.5 pt` on canvas) → `6.8 pt` printed (≥ 6 pt)
  - Ticks / legends / stat boxes (`11.5 pt` on canvas) → `7.5 pt` printed
  - Axis labels (`12.5 pt` on canvas) → `8.1 pt` printed
  - Panel titles (`13.5 pt` on canvas) → `8.8 pt` printed
- **Visual Verification**: Re-render all modified figures at ≥ 300 DPI + SVG, visually inspect every PNG for overlaps/clipping/legibility, and embed updated PNGs into `.docx` (verifying `Fig. S1` vs `Fig. 4` are not swapped!).

### Rule 9 — Separation of Definitions, Concise Captions, and Sentence-Level Tracking
- **Separate definitions from results**:
  - Define spatial domains (e.g., hydroclimatic sub-region latitude/longitude bounds), seasonal windows, and custom metrics (`amp_ratio`, `dMSESS`, `Δ` direction) in the **Methods / Evaluation Criteria** sections—never inside Results descriptions or late Discussion paragraphs.
  - Define acronyms on their **true first appearance** in the text; never re-define a term late in Results/Discussion, and avoid unnecessary abbreviations for concise domain terms (e.g., write `precipitation`, not `tp`).
- **Concise Table & Figure Captions**:
  - Captions state **what** the table/figure displays and table-only visual conventions (e.g., *"Bold entries denote the best score in each metric column"*). Move coordinate thresholds, Δ sign conventions, unrounded-rounding notes, and season definitions into the main text.
  - When no supplementary appendix is planned, integrate former `Fig. S1` figures directly into the sequential main-text numbering (`Fig. 1`–`Fig. 10`) and update all citations.
- **Amplitude-Honest Precipitation Maps**:
  - Precipitation anomaly case maps use `BrBG` on an unnormalized shared physical scale (never per-map RMS normalization that hides weak forecast amplitude).
- **Sentence-Level Revision Highlighting**:
  - Mark edits in review color **strictly at the sentence level**: if any part of a sentence is modified, highlight that entire sentence; leave unmodified sentences in their original formatting/color (never highlight an entire paragraph when only 1–2 sentences changed).

### Rule 10 — Reference Verification, Formatting & Zotero Field Integrity
- **Goal**: Guarantee zero dead DOIs, zero citation–context or author-order errors, uniform journal formatting, and clean Zotero Word fields without local/OneDrive path links.
- **Verification & Repair Protocol** (see [reference-zotero-workflow.md](./references/reference-zotero-workflow.md) and [ref_audit_zotero.py](./scripts/ref_audit_zotero.py)):
  1. **Cross-Check & Online Metadata Audit**: Verify 1:1 parity between in-text citations and `References`; validate every DOI/URL via DOI Handle (`doi.org/api/handles/`), Crossref, DataCite (for arXiv DOIs), and OpenAlex to catch `404` DOIs, Chinese surname/given-name inversions, wrong publication years, missing volumes/article numbers/DOIs, arXiv preprints with published conference/journal versions, and topical mismatches between cited abstracts and manuscript claims.
  2. **Uniform Bibliography Formatting**: Enforce a single journal naming convention (e.g., Elsevier ISO-4 abbreviations with periods) across all entries, italicize journal/book/proceedings titles (`<w:i/>`), disambiguate same-author-year citations (`2024a`/`2024b`), keep `References` heading typography consistent (no stray `宋体`/`等线` font overrides), and maintain chronological-then-alphabetical ordering inside parenthetical citations.
  3. **Native Zotero Fields Instead of Bookmark Anchors**: Never add internal `<w:hyperlink w:anchor="...">` bookmark links to in-text citations (Word inside OneDrive folders renders their tooltips as local/OneDrive paths). Instead, wrap every in-text citation in native `ADDIN ZOTERO_ITEM CSL_CITATION` Word fields (reusing earlier-draft `uris` when available and preserving `<w:rPr>` revision colors such as `#EE0000`), wrap the bibliography in `ADDIN ZOTERO_BIBL`, and attach `<w:hyperlink r:id="..." TargetMode="External">` exclusively to `https://` DOI/official URLs.

## 2. Iterative Execution & QA Workflow

1. **Pre-Edit Inventory**:
   - Extract full text, tables, and embedded images from target `.docx`.
   - Run `D:\venvs\nc\Scripts\python.exe .claude\skills\manuscript-polish-audit\scripts\ref_audit_zotero.py audit <target.docx> --online` to inventory citations, Zotero fields, and online DOI/metadata health.
   - Verify all numerical claims against source experiment JSONs/NPZs.
   - Compute exact scaling factors `W_pub / W_canvas` for every figure.
   - Establish the Canonical Model Name Table and Precision Policy.
2. **Figure Regeneration First**:
   - Back up existing plotting scripts before editing.
   - Apply Canonical Model Names, scaled publication font sizes, and layout fixes into a **new** versioned figure folder (respecting ≤20-char folder/file naming rules).
   - Visually inspect every generated PNG to fix overlaps/clipping before touching `.docx`.
3. **Manuscript Revision (`.docx`)**:
   - Edit the target `.docx` directly (preserving native OMML `<m:oMath>` equations, inline centered figures with no `keepNext`, `w:tblHeader`/`w:cantSplit` table properties, and double-spaced Times New Roman 12 pt formatting).
   - Replace embedded images in `.docx` with the newly generated PNGs (checking image hashes and aspect ratios).
   - Mark newly modified/inserted text runs in the requested review color (e.g., yellow), while documenting any subtle formatting/color choices in a companion decision `.md` file alongside the `.docx`.
4. **Iterative Self-Audit Loop (Repeat Until Zero Defects)**:
   - Re-dump the revised `.docx` text, tables, formatting, and embedded image hashes.
   - Run automated checks for:
     - Zero banned names (`Flagship`, `PhysFiLM Deep`, `Hybrid (final)`, `NoOcean Baseline`, `Analyt. PhysMOS`, `Causal` over-claims, `strictly` overuse).
     - Abstract conciseness and absence of figure citations.
     - Table bolding on best-per-column / significant improvements.
     - Decimal precision consistency (2 decimals default, 4 only where needed).
     - Zero long (>5-word) non-citation parentheticals and < 3 non-citation parentheticals per sentence in body prose.
     - Zero late definitions or coordinate dumps inside Results/Discussion; no unnecessary `tp` shorthand.
     - Concise captions (definitions/sources in body text); sequential main-text figure numbering (`Fig. 1`–`Fig. 10` when no supplement).
     - Sentence-level color highlighting (no whole-paragraph highlighting when only 1–2 sentences changed).
     - Introduction scaffolding (baseline monthly skill + ML monthly precipitation literature + clear transition).
     - Paragraph-by-paragraph logical closure check.
     - Word formatting invariants (inline figures, no `keepNext` on image paragraphs, `Normal` style, `tblHeader`/`cantSplit`) and reference/Zotero invariants (zero plain-text citation regressions, balanced `begin/separate/end` fields, 100% live external `https://` DOI links, zero `w:anchor` links, italicized journals).
   - Only declare complete when all automated and visual checks pass with zero exceptions.
