---
name: response-letter-audit
description: Concise, pointer-driven academic peer-review response letter (.docx) drafting and audit workflow. Enforces extreme brevity, section/table/figure pointers instead of detail dumps, elimination of redundant/irrelevant/abandoned content, metric-question alignment, qualitative conclusions over number dumps, single-definition acronym discipline, uniform black Word typography, bilingual review structure, and iterative automated checking until zero violations remain.
---

# Academic Response Letter Drafting & Audit (`response-letter-audit`)

A repeatable protocol for drafting, polishing, and auditing peer-review response letters (`审稿回复信.docx` / `Response_to_Reviewers.docx`) so that every reply is concise, logically aligned with the reviewer's exact question, strictly consistent with the revised manuscript, and formatted uniformly in black Word typography.

---

## 1. Seven Core Rules

### Rule 1 — Extreme Brevity & Pointer-Driven Replies (精简原则与指向正文)
- **Action-first reply**: When a reviewer requests a concrete manuscript edit (e.g., restructuring the Abstract, adding limitations, clarifying preprocessing, or fixing figure labels), state clearly what was done in **1–3 concise, grammatically complete sentences** (with brief polite acknowledgment where appropriate).
- **No one-word sentences**: Never open or fill a reply with standalone one-word sentences (e.g., `Done.`, `Fixed.`, `Agreed.`, `Yes.`). Delete the one-word fragment when the following sentence already states the action completely, or integrate it into a complete sentence.
- **No redundant closing sign-off**: Do not append closing sign-off blocks (`Once again, we thank...`, `Sincerely,`, author lists) at the end of the response letter, as these duplicate the submission portal metadata.
- **Point, don't dump**: Offload implementation details, parameter counts, equations, and exhaustive numerical breakdowns to the revised manuscript using inline pointers with exact continuous line numbers such as `(Section 6.1, Lines 638–663)`, `(Sections 2.1.3 and 4.3, Lines 182–195 and 469–501)`, `(Tables 1–2)`, or `(Fig. 7, Lines 557–558)`. When extracting line numbers from a `.docx` manuscript, render a scratch copy via Microsoft Word COM with continuous line numbering (`RestartMode = 0`) to PDF and verify every cited line range directly against the rendered lines.
- **Paragraph cohesion**: Do not split a single reply into a multi-bullet list of sub-metrics; synthesize supplementary findings into **one cohesive paragraph** highlighting main conclusions.

### Rule 2 — Zero Redundancy, Irrelevance, Abandoned History, or Off-Target Metrics (去冗余、去无关、去废弃、不偏题)
- **Eliminate repetitive qualifiers**: Do not repeat established task descriptors (e.g., `1-month-lead (Lead-1)`) across sentences, and omit sample-count fillers (e.g., `128 months`) when the time span `(2014–2024.09)` or `out-of-sample (OOS)` scope is what matters.
- **Purge abandoned/superseded versions**: Remove every remnant of earlier or discarded drafts—including superseded training splits, obsolete accuracy numbers, abandoned parameter counts (e.g., `3.35M-parameter`), old figure/table indices, and leftover Chinese draft replies inside English response blocks. Every statement must match the latest revised `.docx` 1:1.
- **Strict question–metric alignment**:
  - If the reviewer asks about **absolute** improvement (e.g., `~0.03`), do **not** introduce **relative percentage** increases (e.g., `+62.57%`) that confuse the scale.
  - Keep the core logical chain anchored to the single relevant metric (e.g., `dACC`); do **not** mix secondary metrics (e.g., `ACC_abs`) into the setup sentences when only `dACC` is used to substantiate the ~0.03 gain.

### Rule 3 — Qualitative Conclusions Over Number Dumps (结论先行，删除多余数字)
- Replace dense chains of statistical or metric numbers (`p = 0.0066`, `78/128`, `60.94%`, `[+0.0019, +0.0619]`, `19.70×`, `34.71 → 22.76`, `-108.14% → +2.45%`) with **crisp qualitative conclusions** (e.g., statistically significant across paired non-parametric tests and year-block bootstrap 95% confidence intervals, high multi-seed reproducibility, substantial physical RMSE/MAE reductions, positive climatology-referenced skill, improved temporal correlation, and higher categorical/extreme skill), pointing directly to `(Table 1)`, `(Table 2)`, and `(Fig. 2)`.
- Retain exact numbers **only** when directly answering a numerical question from the reviewer (e.g., `~0.03` gain, `85-character` highlight limit, `12 El Niño / 3 La Niña / 6 Neutral` month counts, or `10` variables).

### Rule 4 — Single-Definition Rule for Acronyms (缩略语全局仅首次定义一次)
- Expand each technical acronym (e.g., `out-of-sample (OOS)`, `leave-one-variable-out (LOVO)`, `gridwise temporal correlation (dTCC)`, `mean squared error skill score (MSESS)`) **once at its first occurrence** in the letter.
- Never repeat the full expansion in later comments (e.g., use `LOVO` in later comments after defining `leave-one-variable-out (LOVO)` once).
- Audit adjacent comments for accidental copy-paste duplication (e.g., pasting Major Comment 5's reply under Major Comment 6).

### Rule 5 — No Exhaustive Variable/Parameter Enumerations in Parentheses (禁止细节堆砌与括号列举)
- Never dump raw variable lists, parameter counts, or multi-number specs inside parentheses (e.g., replace `(precipitation, h200, h500, slp, t850, u200, u850, v850; dACC = 0.0800)` with `our parsimonious 8-variable backbone (Clean-8)` and point to `(Section 2.2)` / `(Fig. 7)`).
- Keep parentheticals to brief manuscript pointers `(Section X; Table Y; Fig. Z)` or 1–3 word clarifiers.

### Rule 6 — Uniform Word Typography, Black Color & Bilingual Review Template (Word 格式、全黑字体与双语结构)
- **Preserve template typography**: Match the target `.docx` template fonts (`Times New Roman` ASCII/hAnsi, `宋体` EastAsia), size (`11 pt`), line spacing (`1.15×`), and paragraph spacing (`10 pt` after). Use **justified alignment (`JUSTIFY`)** across all paragraphs in the final submission version.
- **Visual hierarchy via bolding**: In the final submission version, apply **bold** formatting to all section headers (`Response to the Editor-in-Chief...`, `Response to Reviewer #1`, `Response to Reviewer #2`), all comment headers (`Editor-in-Chief Comment X:`, `Associate Editor Comment:`, `Reviewer #X — Major/Minor/Comment Y:`), and all quoted original comment paragraphs, while keeping `Response:` and all reply body paragraphs unbolded.
- **Strict black text**: Force **all** runs across the entire `.docx` to black (`#000000` / default black)—zero red (`#DA291C`), zero dark yellow (`#E6B800`), and zero highlight shading; replace non-breaking spaces (`\xa0`) with normal spaces.
- **Standard bilingual layout**:
  1. Opening cover letter to the Editor-in-Chief and Associate Editor (concise, high-level summary without detail dumps).
  2. `对主编（Editor-in-Chief, EiC）意见的回复` & `副主编总体意见与指导方向：`.
  3. `对审稿人 X 意见的回复`, where every comment uses the uniform 5-part block:
     - `审稿人 X - 意见 Y（超简短概括）：`
     - `[Full Original English Comment]`
     - `（[中文翻译]）`
     - `回复：`
     - `[Concise English Reply]`
- **Two-version workflow**: Maintain the working bilingual revision `.docx` first (`审稿回复信.docx`) until all content passes final user review, then generate the final submission version (`审稿回复信_最终版.docx`) by stripping all Chinese comment translations and short parenthetical topic summaries `(…)`, translating structural headers (`对主编…` / `对审稿人 X 意见的回复` / `审稿人 X - 意见 Y：` / `回复：`) into clean English (`Response to Reviewer #X` / `Reviewer #X — Comment Y:` / `Response:`), and verifying zero Chinese characters remain anywhere in the final `.docx`. Do not retain redundant standalone Markdown files once migrated to `.docx`.

### Rule 7 — Iterative Automated + Semantic Audit Loop (迭代审计闭环)
Before declaring the response letter ready, run an automated check and semantic pass over every paragraph of the `.docx`, repeating edits until **0 violations** remain:

1. **Formatting & Color Check**:
   - Every text run uses `Times New Roman` / `宋体`, `11 pt` (or template default `sz=22`), and black color (`#000000` or `None`, zero `#DA291C` / `#E6B800`).
   - In the final submission version, every paragraph uses `JUSTIFY` alignment, all section headers, comment headers, and original comment texts are bolded, and `Response:` + reply body paragraphs remain unbolded.
   - Zero `\xa0` non-breaking space artifacts.
2. **Abandoned, Banned & Structural-Hygiene Scan**:
   - Zero occurrences of superseded metrics/terms (`128 months`, `1-month-lead (Lead-1)`, `3.35M`, `0.35 vs. 0.32`, `0.2941`, `5,243`, `0.2989`, `1994.01–2017.12`, `Table 5`, `6-panel`, `ACC_abs`, `+62.57%`).
   - Zero standalone one-word sentences (e.g., `Done.`, `Fixed.`, `Agreed.`) in any reply paragraph.
   - Zero redundant closing sign-offs (`Once again,`, `Sincerely,`, `(On behalf of all co-authors)`) at the end of the document.
   - Zero Chinese characters inside any `回复：` body paragraph.
3. **Structural Completeness & Non-Duplication Check**:
   - Every EiC, AE, Reviewer #1 (Major 1–6, Minor 1–6), and Reviewer #2 (1–6) item has: header -> complete English comment (no truncated `...`) -> Chinese translation -> `回复：` -> complete English reply.
   - No truncated replies and no duplicated reply bodies across distinct comments.
4. **Acronym Single-Expansion & Parenthetical Check**:
   - Each full-form + `(ACRONYM)` pattern occurs at most once across all reply paragraphs.
   - No parenthetical > 6 words or ≥ 4 comma-separated technical tokens outside section/table/figure citations.
5. **Conciseness & Qualitative-Conclusion Check**:
   - Flag any single reply paragraph exceeding ~120 words or containing ≥ 4 standalone decimal numbers/percentages in prose for trimming into high-level conclusions + `(Section/Table/Fig.)` pointers.
