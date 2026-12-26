---
name: research-slide-design
description: Design, build, polish, and audit lean academic research presentations (PPTX) using native editable python-pptx shapes, tables, and 300-DPI matplotlib figures following the ReMAP 9.3.pptx visual system. Use when creating, redesigning, auditing, or polishing group-meeting talks, defense decks, or scientific report slides. Do not use for paper data figures/China maps (use research-visual-design) or pure-vector SVG model architecture diagrams (use paper-arch-diagram).
---

# Research Slide Design (`research-slide-design`)

Reusable design system, template, helper module, and QA pipeline distilled from `ReMAP汇报演进9/9.3.pptx`, `Lead1参数分析演进3.pptx`, and `特征工程分析演进3.pptx`. Project rules in `AGENTS.md` take precedence over anything here.

## Bundled Assets & Scripts

- **Blank reusable template (7 layouts, Git-tracked):** `.claude/skills/research-slide-design/assets/template_remap.pptx`
  1. 封面（极简顶部蓝条 + 主标题 + 学术副标题）
  2. 汇报目录（`30/23/15.5/15 pt`，无底部摘要条）
  3. 双图对比页（2 张等高圆角卡 + 底部完整总结条）
  4. 三卡图文页（3 张等高圆角卡 + 底部完整总结条）
  5. 2×2 图文页（问题诊断 / 四面板对照 + 底部完整总结条）
  6. 双视角结论矩阵表（深蓝/青绿表头 + 深板岩灰正文与单处高亮）
  7. 封底（极简顶部蓝条 + 感谢聆听 + 敬请各位专家批评指正）
- **Native `python-pptx` builder helpers:** `.claude/skills/research-slide-design/scripts/slide_helpers.py`
- **Automated audit + PowerPoint COM export:** `.claude/skills/research-slide-design/scripts/audit_and_export.py`
- **Template regenerator:** `.claude/skills/research-slide-design/scripts/build_template.py`

## 1. Core Engineering Principle

- **Build natively with `python-pptx` + 300-DPI `matplotlib` figures.** Never rely on SVG-to-PPTX compilers for Chinese decks—PowerPoint font metrics differ from SVG estimates and cause severe text wrapping, clipping, and overlap.
- **Keep diagrams, tables, and chrome editable.** Use native PowerPoint shapes (`ROUNDED_RECTANGLE`, arrows, badges), tables, and text frames; use high-DPI `matplotlib` (`axes.unicode_minus=False`, `Microsoft YaHei`) for statistical charts and compact concept schematics.
- **Always save finished report decks into a new versioned file on the Desktop** (`C:\Users\fired\OneDrive\Desktop\文献与汇报\02_自研课题与论文\<课题>\`, BaseName `≤ 20` chars), never overwriting old versions and never saving finished report `.pptx` deliverables inside the code repo.

## 2. Layout & Visual System (`9.3.pptx` Standard)

- **Canvas:** 16:9 (`13.333 × 7.500 in`), pure white `#FFFFFF` background.
- **Top header bar (content slides & TOC):**
  - Title at `(0.67, 0.29, 12.00 × 0.67 in)`, `30 pt` bold `#111827`.
  - Rule bar at `(0.67, 1.10, 12.00 × 0.06 in)`, `#005B9B`.
  - **No top-right KPI pills/chips** unless explicitly requested by the user.
- **Footer:** **Right-bottom 2-digit page number ONLY** (`12 pt` `#5C6673` at `(12.15, 7.11, 0.52 × 0.28 in)`). **Do NOT place deck name or footnotes at bottom-left.**
- **Color roles (consistent across the entire deck):**
  - Primary / structure / training: Navy `#1F3A5F` (tint `#EEF2F7`)
  - Secondary / branch 1 / validation: Teal `#0F766E` (tint `#E7F3F1`)
  - Tertiary / caveat / blind-test boundary / risk: Amber `#B45309` (tint `#FCF2E6`)
  - Optional 4th accent (when comparing 4 equal items): Rose `#C8467E` (tint `#FDF2F7`)
  - Neutral ink `#111827`, body slate `#334155`, muted `#5C6673`, card border `#CBD5E1`, divider `#DFE4E9`, top rule `#005B9B`.
- **Card formula (every visual slide):**
  - White rounded rectangle (`border #CBD5E1`, `0.9 pt`, no heavy theme drop shadow).
  - Top row inside card: **numbered badge** (`0.30–0.34 in` circle) + **short neutral image title** (`13.5–15 pt` bold `#111827`).
  - Center: **ONE crisp image / chart / table**, tightly cropped with balanced aspect ratio (zero dead side margins).
  - Bottom of card: optional thin divider + **ONE concise conclusion sentence**.
- **Bottom conclusion strip:** `(0.67, 6.20–6.42, 12.00 × 0.52–0.56 in)`, `#EEF2F7` fill, rounded corners, `13–14 pt` dark text. **One complete academic sentence, NO prefix label** (`架构本质：` / `核心结论：` / `优化准则：` / `边界原则：`).
- **Cover (S1) & Closing (final slide):** Ultra-lean—top `#005B9B` solid bar (`y=1.36, h=0.11, w=13.333`) + **main title & academic subtitle ONLY** on cover; **`感谢聆听` & `敬请各位专家批评指正` ONLY** on closing.
- **TOC (S2):** Title `汇报目录` + 4 clean numbered rows (`01`–`04`, `30 pt` `#005B9B` number, `23 pt` bold title, `15.5 pt` `#5C6673` subtitle, `15 pt` page range right-aligned, `1.30 in` step, thin `#DFE4E9` divider). **NO bottom summary strip.**

## 3. Typography, Highlighting & Academic Language

- **Font synchronization:** Always set `Microsoft YaHei` on `run.font.name` **AND** XML `<a:latin>`, `<a:ea>`, `<a:cs>` (handled automatically by `slide_helpers.set_run_font`). Minimum readable font size: **`10 pt`** anywhere on the slide.
- **Dense text & image-conclusion highlight rule:**
  - Base color: **deep slate `#334155`** (clearer than muted `#5C6673` on projectors, softer and more structured than uniform `#111827`).
  - Highlight **at most ONE core noun phrase, method, or numeric key** per sentence/cell: **bold `#1F3A5F`** for core methods/positive findings, **bold `#B45309`** for risks/blind-test caveats/negative shifts.
  - Highlight the *substance*, never empty filler (e.g., bold **`物理对齐特征工程`**, NOT **`关键基础`**).
- **Neutral topic-based slide titles (`9.3.pptx` style):** Title tells the audience *what section/content it shows* (e.g., `模型总体流程`, `空间相关系数分布`, `主要输入问题诊断`), NOT a slogan, conclusion, or metric dump.
- **Concise, audience-facing academic prose:**
  - Strip lead-in filler clauses (keep the core conclusion directly).
  - **No marketing/clickbait phrasing** (`压缩之道`, `极简之道`, `少即是多`, `完胜`, `碾压`, `炸裂`, `痛点`, `陷阱`, `跃升`, `突破`).
  - **No banned model labels** (`Flagship`, `Causal`, `Confirmatory`, `严格无泄漏`, `精确 Jensen 无偏反演`).
  - **No internal developer jargon** (`exp03`, `exp05a`, `run_*`, `.json`, `.py`, checkpoint names) in slide text **OR** inside generated `matplotlib` figures.
  - **No uncontextualized esoteric metrics** (e.g., `HSS3c=0.0515, CSI=0.1028` inside a qualitative comparison row)—replace with plain, accurate academic wording unless the metric scale and baseline are explicitly shown.
  - **No on-slide provenance/disclaimers** (`注：…`, `图注：…`, `来源：…`)—move those to **speaker notes** (`slide.notes_slide.notes_text_frame.text`).
- **Split crowded visuals:** Whenever a multi-panel figure shrinks fonts below comfortable projector legibility or leaves large dead margins, **crop/split it cleanly across 2 cards or 2 slides** and update the TOC page ranges.

## 4. Mandatory Build & QA Workflow

1. Plan slide outline with neutral topic titles and verify numbers against code/manuscript (never copy stale numbers from old slides).
2. Generate 300-DPI `matplotlib` figures with clean titles (no `exp*` codes, `Microsoft YaHei`, matching role palette `#1F3A5F` / `#0F766E` / `#B45309`).
3. Build the PPTX using `scripts/slide_helpers.py` (or by cloning layouts from `assets/template_remap.pptx`).
4. Run `scripts/audit_and_export.py <deck.pptx> <out_png_dir>` using `D:\venvs\nc\Scripts\python.exe` with `PYTHONUTF8=1`.
   - Verifies `0` out-of-bounds shapes, `0` fonts `< 10 pt`, `0` bottom-left deck-name footers, `0` `exp*` internal codes, `0` banned/marketing terms or prefix labels.
   - Exports all slides safely via PowerPoint COM (`ReadOnly`, `WithWindow=0`).
5. **Visually inspect EVERY exported PNG** with `read_file`. Fix any clipping, orphan 1-char wraps, tight margins, misaligned cards, or figure overlap; re-export and re-inspect changed slides until clean.
6. Report output path, slide count, file size, visual QA fixes, and any historical raster labels still inside reused publication figures.
