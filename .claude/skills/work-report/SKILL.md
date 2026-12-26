---
name: work-report
description: Draft, update, format, and audit the desktop periodic research Work Report (工作汇报.docx) strictly matching the bundled native 等线 11 pt Word template (assets/template_work_report.docx) rather than academic paper manuscript formatting. Use whenever writing, revising, summarizing progress into, or checking a Work Report (工作汇报). Do not use for journal manuscripts (use manuscript-polish-audit) or peer-review response letters (use response-letter-audit).
---

# Periodic Work Report (`work-report`)

Standardized workflow, native Word template, and automated QA checker for the desktop periodic Work Report (`工作汇报.docx`). **Work Reports are strictly isolated from academic paper formatting rules** (`Times New Roman` / `宋体`, `12 pt`, double-spaced).

## Bundled Assets & Scripts

- **Blank native template:** `.claude/skills/work-report/assets/template_work_report.docx` (body paragraphs, tables, `word/media/*`, and image relationships stripped; preserves `theme1.xml`, `styles.xml`, A4 page setup, and `docGrid`).
- **Automated verifier:** `.claude/skills/work-report/scripts/verify_work_report.py` (run with the workspace `nc` Python venv or active Python environment).

## 1. Mandatory Plan-First Workflow

1. **Draft & preview first:** Always present the proposed plain-text draft (and any rendered schematic/figure preview inspected via `read_file`) to the user **before** modifying desktop `工作汇报.docx`.
2. **Wait for explicit approval:** Only write to `工作汇报.docx` after the user explicitly confirms the draft and figure(s).
3. **Never assume Desktop `工作汇报.docx` is a valid zip:** If it is a `0`-byte blank file (or needs a clean rebuild), load `.claude/skills/work-report/assets/template_work_report.docx` with `python-docx` rather than opening the `0`-byte file directly.

## 2. Native Word Formatting (`template_work_report.docx` Standard)

- **Inherit template defaults untouched:** Theme font **`等线`** (`minorFont`), **`11 pt`** (`w:sz="22"`, `w:szCs="24"`), line spacing **`1.16×`** (`w:line="278"`, `w:lineRule="auto"`), after-paragraph spacing **`8 pt`** (`w:after="160"`), A4 (`11906×16838` twips), margins `top/bottom=1440`, `left/right=1800`, `docGrid linePitch="312"`.
- **Zero manual paper-style overrides:** Never set `Times New Roman`, `宋体`, `12 pt`, or `w:line="480"` (`2.0×`) in `word/document.xml`.
- **100% plain text:** Zero bold (`<w:b>`), italics (`<w:i>`), or custom colors (`<w:color>`) in headings, body paragraphs, captions, or tables. Paragraph `<w:pPr>` and run `<w:rPr>` carry only `<w:rFonts w:hint="eastAsia"/>` (plus `<w:ind>` for body paragraphs and `<w:noProof/>` on image runs).
- **Indentation:**
  - Unindented: date line (`时间：YYYY年M月D日`), section headings (`一、...`, `二、...`), image paragraphs, and figure/table captions (`图1 ...`, `表1 ...`).
  - Indented body paragraphs: `<w:ind w:firstLineChars="200" w:firstLine="440"/>` (2-character indent at `11 pt`).
- **Figures & tables:**
  - Prefer concise prose + 1 simple pure-vector schematic (`图1`, rendered to high-DPI PNG via headless Edge and checked via `read_file`) when illustrating architecture changes; omit tables unless genuinely required.
  - Inline pictures (`wp:inline`, zero `wp:anchor`) sized to exact printable width `Emu(5274310)` (matching `template_work_report.docx`).
  - If tables are needed, use standard Word `Table Grid` style with plain text.

## 3. Content, Reader Scope & Terminology (Prose AND Figures)

- **Academic, objective, third-person prose:** Never use first-person pronouns (`我们`, `我`) or marketing/exaggeration terms (`Flagship`, `Causal`, `Confirmatory`, `完胜`, `碾压`, `突破` 等泛化修辞).
- **Zero developer-only / internal information:** Do **not** include anything only developers should know:
  - No repo/branch/folder/version names (`diffusion1`, `Lead1_Forecast`, `V3`, `v3`, `v2`, `exp*`, `.py`, `.json`);
  - No code class names, literal tokens, or debugging phrases (`UNet2DConditionModel`, `NaN`, `源码级`, `注释停用`);
  - No internal experiment counts, run indices, or fold-split recipes (`5次独立重训`, `4折128个月`, 哪一次实验得出的某结论). Refer cleanly to concepts such as “原扩散模型”, “通用二维条件U-Net网络”, “无效缺失区域”, “不同随机种子重训”.
- **No alias-only parentheses & single-definition abbreviation rule:**
  - Never wrap an acronym, English name, or symbol alias in parentheses after its Chinese term:
    - Wrong: `均方误差（MSE）`、`特征线性调制（FiLM）`、`预测噪声 (ε)`、`低秩正交基 (EOF)`
    - Right (first mention): `均方误差MSE`、`特征线性调制FiLM`、`预测噪声 ε`、`低秩正交基 EOF`
    - Right (subsequent mentions in the same report): `MSE`、`FiLM`、`EOF`
  - Reserve parentheses strictly for non-alias parameters, ranges, or statistical supplements (e.g., `（截断阈值5.00）`, `（配对检验p=0.01）`, `（缩减逾500.00倍）`).
- **Two-decimal precision:** Every decimal number in text, tables, and figure annotations must keep **2 decimal places** (e.g., `388.36`, `0.00`, `1.00`, `134.66`, `0.01`, `0.08`, `-6.51%`, `+2.45%`); discrete counts/shapes remain integers (`32×32`, `15` 步, `3` 簇, `50` 个成员).
- **Concise focus:** Keep the report lean, high-signal, and aligned with the requested perspective (e.g., deep-learning focus when requested, avoiding sprawling domain enumerations).

## 4. Build & Mandatory Verification Loop

1. Load `.claude/skills/work-report/assets/template_work_report.docx` via `python-docx`, clear the placeholder empty `<w:p>` while keeping `<w:sectPr>`, and append unindented / indented / `Emu(5274310)` picture paragraphs using `<w:rFonts w:hint="eastAsia"/>`:

   ```python
   from docx import Document
   from docx.oxml import parse_xml
   from docx.oxml.ns import nsdecls, qn
   from docx.shared import Emu

   doc = Document(r".claude/skills/work-report/assets/template_work_report.docx")
   body = doc.element.body
   for child in list(body):
       if child.tag != qn("w:sectPr"):
           body.remove(child)
   ```

2. Save to desktop `工作汇报.docx`.
3. Run the automated verifier (repeat fixes until exit code `0`):

   ```powershell
   & "D:\venvs\nc\Scripts\python.exe" ".claude/skills/work-report/scripts/verify_work_report.py" "<path_to_desktop>\工作汇报.docx"
   ```

   Optional extra blacklisted internal tokens can be passed via `--forbid token1 token2`.
4. Report output path, paragraph/image count, file size, and verification summary concisely.
