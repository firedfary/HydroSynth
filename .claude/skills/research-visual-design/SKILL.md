---
name: research-visual-design
description: Diagnose and redesign research slides (PPTX) and manuscript figures (bar charts, line charts, China maps). Use when the user asks why a slide or figure looks plain or ugly, asks which palette or version looks better, or asks to redesign or polish a slide, a figure, or a set of paper figures. Covers the review workflow, a catalogue of common problems with the proposed fix for each, a slide design system, a figure palette and colormap system, China-map conventions, honest data display, and QA checklists. Guidance only; contains no scripts.
---

# Research Slide & Figure Design

Distilled from redesigning ReMAP report slides (model pipeline slide, data-period slide) and the FiLM-UNet Lead-1 manuscript figures (benchmark bars, spatial case maps, TCC maps, ablation and attribution maps). Project rules in `AGENTS.md` (PPT rules, Figure Style Rules, academic wording rules) take precedence over anything here.

## 1. Workflow

1. **Look before judging.** Render the actual slide or figure and view it. Read the slide's text and speaker notes too; notes often name the source figure and the code it came from.
   - Slides: export through PowerPoint (COM) when LibreOffice is unavailable; it is also the most faithful render of fonts.
   - Figures: when comparing two versions, place them side by side at the same scale in one preview image.
2. **Diagnose in a table.** List each problem with *where it shows* on the slide or figure. Concrete locations ("the label 上年同期降水 is clipped by the box edge") convince; adjectives ("looks cluttered") do not.
3. **Propose before building.** Give a layout sketch (ASCII wireframe), the colour roles, and what text changes. Offer an alternative when the content may not fit one page (e.g. split into overview + detail slides). Ask before rebuilding.
4. **Check facts while redesigning.** A redesign rewrites labels and numbers; verify them against code and the manuscript, not against the old slide (see §6).
5. **Build into a new version, never over the original.** New deck version (`…演进N+1.pptx`), new figure folder (`figures_<style>修订`), new experiment dir (`<exp>_v2`). Insert the new slide next to the old one for comparison; delete the old one only when the user agrees.
6. **QA by eye, then fix and re-render.** The first render almost always has 2–4 real defects (wrapped chip text, overlapping axis labels, default chart markers, crowded panels). Fix, re-render only what changed, stop when clean. Run the file validator for PPTX.
7. **Report honestly.** Say what changed, what was not verified (numbers copied from an old figure), what still needs the user (caption sentence, talk-script numbers, embedded figures in the docx).

## 2. Slides: problem → design catalogue

| Problem seen | Why it hurts | Proposed design |
|---|---|---|
| Whole diagram is a cropped raster image with text boxes laid on top | Fonts, radii, line weights don't match the deck; text clips at box edges; nothing editable | Rebuild the diagram as native shapes (rounded cards, connectors, chips). Keep only genuinely pictorial pieces (maps) as small framed images |
| Vertical one-character-per-line text (距/平/转/换) | Hardest thing on the slide to read | Horizontal labels inside short pills; shorten wording rather than stacking characters |
| Colours used decoratively (grey-green, light blue, yellow, pink with no meaning) | Viewer can't tell what a block *is* | Give colour a role: navy = structure/titles, one hue per engine/branch, diverging red–blue reserved for data maps only |
| Mini-diagrams under the main chart, in English, different sizes and backgrounds, not linked to the flow | Viewer can't tell which step each explains | Equal method cards, each with a numbered badge (❶❷❸) that also appears on the matching step in the flow; Chinese titles; one diagram + two short points per card |
| Flow reads ambiguously | Audience loses the order | Numbered stage headers (① 输入 → ② 处理 → ③ 订正 → ④ 输出) above columns; parallel branches as stacked lanes merging at a ⊕ node |
| Conclusion sentence floats at the bottom, red highlights | No visual anchor; red reads as error | Light-tinted rounded conclusion strip, key phrases bold in the deck's navy; same style on every slide |
| No headline numbers | Nothing to remember | 2–3 KPI chips in the title band (e.g. 双引擎订正 · 6 个提前期 · 四季分别组合; 1994—2010 气候基准 · 105 个月滚动验证 · 21 个月独立检验) |
| Timeline bars not to scale (21-month test as wide as 105-month validation; baseline period missing) | Misrepresents the experiment design | Draw periods on a true year axis, one row per role (baseline / training / validation & test); label narrow segments with a callout and leader arrow |
| Method slide repeats the previous slide's pipeline and leaks results (ACC 0.10→0.20, p=99.6%) | Redundant; results out of context; numbers may be stale | One message per slide: remove the repeated strip, move results to results slides |
| English jargon on a Chinese talk (Governance, OOF, 455-Simplex, τ_L) | Audience barrier | Translate or explain; keep only standard model names (ECMWF, NCEP) in English |
| Small static chart images with English legends and wasted white space | Unreadable at projector distance | Native editable PowerPoint charts (XY smooth lines, no markers, axes crossing at the minimum, muted gridlines), plus one large KPI figure per card (偏度 2.14 → 0.42; 20°N 0.94 · 50°N 0.64) |

### Slide design system

- 16:9, white background, card-based. Cards: white fill, thin light border (`CBD5E1`), soft shadow; lanes and pills: ~6% tints of their role colour.
- Palette used successfully: navy `1F3A5F` (structure), teal `0F766E` (branch 1 / validation), amber `B45309` (branch 2 / independent test), tints `EEF2F7` / `E7F3F1` / `FCF2E6`, ink `111827`, muted `5C6673`. Keep one colour per concept *across slides* (training always navy, validation teal, test amber).
- Keep the deck's existing title position, size and title rule so titles don't drift between slides, even if the rule isn't your favourite.
- Type: Chinese headings and body in the deck's font (Microsoft YaHei here); title ~30 pt, card titles 15 pt, body 12–14 pt, captions ≥ 10 pt. Nothing below 10 pt — drop tiny axis captions rather than shrink them.
- Budget: Chinese body text 250–350 characters per slide, bullets ≤ 25 characters. If it doesn't fit, shorten wording (季节变化信息 → 季节变化) or split the slide.
- Every slide gets a visual anchor: flow, chart, KPI chips or a large number.
- Put sources and caveats in speaker notes, not on the slide.

### Slide QA checklist

- [ ] No text wraps inside chips/pills (widen the chip or shorten the text)
- [ ] No text clipped by box edges; no label sitting on a line or curve
- [ ] Chart: no default markers, axis labels don't collide at the origin, number format sensible (0 vs 0.0)
- [ ] Badges on the flow match the card numbers below
- [ ] Title, footer, page number consistent with neighbouring slides
- [ ] Every number on the slide traced to code/manuscript (see §6)
- [ ] Validator passes; old slide removed only after approval

## 3. Figures: palette problems → design

Comparing a saturated tab10/Okabe-Ito set with a pastel "冰蓝绮霞" set:

| | Saturated set | Pastel set as-is | Recommended |
|---|---|---|---|
| Overall look | Busy, unrelated hues | Calm, coherent | Keep the pastel family, deepened 20–30% |
| Separating models | Easy | Neighbouring blue/purple pastels merge | Assign by role, not evenly |
| Own model stands out | Partly | No — as pale as baselines | Strongest colour reserved for the final model |
| Hatched second-metric bars | Visible | Hatching disappears | Light tint fill + dark same-hue hatch lines |
| Greyscale / colour-blind | Fair | Poor | Check contrast in greyscale |

Design rules:
- **Roles:** baselines grey (`#7C8798`, `#B3BDCC`); comparison models blue–purple (`#3F63C9`, `#4FA3C8`, `#8A78C8`, `#8CC7E6`); final model deep rose `#C8467E`, optionally also colouring its column title. Same model, same colour in every figure.
- Raw pastels (`#A8D8F0`, `#D8B5E9`, `#F8D4E5`) only for background bands, second-metric fills, colormap middles.
- Never fade a bar with alpha to make it "secondary"; use a tint fill with a darker hatch.
- Reference lines dark grey dashed; permutation-null thresholds dark (`#1A1D24` dashed, `#8E1F55` dotted). No pure `"r:"` red.
- Significance categories in importance bars: rose = p < 0.05, blue = positive n.s., grey = neutral/negative; overlay markers as white diamonds with dark edges.

### Colormaps

- Precipitation anomalies: keep **BrBG** (brown dry, green wet) — field convention, colour-blind safe. Don't force the palette onto it.
- Skill / correlation / difference fields (TCC, ΔTCC, correlation heatmaps, teleconnection maps, PCA scatter coloured by an index): one shared diverging map `#1F3F9E → #4F74D4 → #A8D8F0 → #FFFFFF → #F2A9C3 → #D9578E → #8E1F55`. Ends must be dark; white centred on zero. A pastel-only diverging map is too weak.
- Non-negative quantities (attribution, importance): white → rose sequential.
- 10–12 levels. ~20 levels looks banded and makes noisy observation fields look worse.
- One shared colorbar per group of panels sharing a quantity, labelled with the panels it covers ("Gridwise TCC, panels (a)–(d)").

## 4. Maps (China domain): problem → design

| Problem seen | Proposed design |
|---|---|
| Forecast panels look blank: observation/raw model fill ±1σ while regression forecasts are ~±0.2σ, so the eye goes to the noisy panels | **Preferred:** keep one shared physical colour scale and make the lower levels non-linear (symmetric-log or quantile-based), so weak forecast patterns stay readable while colour depth still shows the amplitude gap; annotate each panel's RMS. **Fallback** when the gap is extreme (here 4–11×): per-map pattern normalization, but print the real RMS in every panel, state it on the colorbar and in the caption. Pattern normalization makes a weak forecast look as strong as the observation, so it must never be the only cue to amplitude — flag it for the caption and reviewers |
| Province lines as dark as the national border, competing with data | National border (`china0.shp`) dark ~0.8 pt; province/nine-dash segments light grey ~0.3 pt |
| Grey-beige land and tinted ocean around China | Land outside China very light grey `#F1F2F4`, ocean white |
| Large white gaps between rows; ticks on every panel | Crop to ~73–136°E, 16–54.5°N; tighten hspace/wspace (~0.04–0.16); ticks only on outer panels; shrink figure height until gaps vanish |
| South China Sea inset tiny and empty-looking | Keep it (required); tidy light-grey frame, darker boundary lines inside, consistent bottom-right position |
| Title promises significance testing but no stippling visible | Stipple p < 0.05 with a sparse grid (every 2nd–3rd point), dark dots with alpha ~0.75, size readable at 100% zoom |
| Long statistics in titles (`mean=… | sig+ area=…`) | Title = panel letter + object name, left-aligned bold; stats in a small white rounded label inside the map corner |
| Panel with its own colorbar shrinks and misaligns with its row | Put that colorbar in an inset axis below the map (horizontal) so the map keeps the row's size |
| Ablation panel entirely blank (input zeroed) | Write the reason inside the panel ("Atmospheric input zeroed: attribution is identically 0") |
| Neighbouring bar panel's y-label crowds the map | Shorten the label (Regional dACC) and widen wspace |

## 5. Wording in figures and slides

- No suptitle on journal figures; the caption carries it.
- Display names follow the academic-tone rules: no `Flagship`, `Causal`, `Confirmatory`, `truly`, `strictly`. Use `Hybrid (final)`, `shuffled-ocean permutation control`. Change display labels only; keep data keys.
- Slides: Chinese conclusion-first phrasing; translate English diagram labels ("Compact, low-rank latent subspace" → 低秩子空间).

## 6. Fact checks that a redesign must trigger

Redesigns re-type numbers; old slides carry stale ones. Lessons:
- An old slide said "training 1994–2020, 320 months" with cross-validation drawn as a separate later period. The code (`TimeSeriesSplit(n_splits=5, test_size=21)`) and manuscript showed training 1994.1–2022.12 with the 105 validation months as the *last part* of training. Draw what the code does, and tell the user which talk scripts still carry the old figure.
- Numbers under audit (a commit titled "trace the original 0.20 figure") must not be promoted into KPI badges. Flag them and keep them off method slides.
- Numbers copied from an old figure (skewness 2.14 → 0.42) are marked "not recomputed" in the report.
- When unsure of a period or count, leave the number out rather than guess.
- Any visual choice that flatters the model's amplitude — per-map normalization, a truncated or nonlinear scale, a per-panel colorbar — must be disclosed on the figure itself and in the caption, and named in the final report.

## 7. File handling

- Decks: new version folder and file within the 20-character name limit, under `02_自研课题与论文/<课题>/`.
- Figures: new desktop subfolder (e.g. `figures_冰蓝修订`) and new experiment dir (`<exp>_v2`); never overwrite submitted figures. Note that a `.docx` still embeds the old images until replaced.
- Back up an uncommitted plotting script before editing it.
- Don't regenerate figures that are maintained separately (e.g. a hand-made architecture figure); mention their leftover old styling instead.

## 8. Final report template

1. Where the new files are.
2. What changed, grouped (palette, maps, layout, wording).
3. Corrections to facts, with the source that settled them.
4. Not done / not verified / needs the user (caption sentence, scripts, docx images, other branches).
