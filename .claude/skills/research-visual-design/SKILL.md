---
name: research-visual-design
description: Diagnose and redesign manuscript figures (bar charts, line charts, China maps). Use when the user asks why a paper figure looks plain or ugly, asks which palette or version looks better, or asks to redesign or polish a figure or set of paper figures. For research slides (PPTX), use research-slide-design; for pure-vector model architecture SVGs, use paper-arch-diagram. Guidance only; contains no scripts.
---

# Research Figure Design

Distilled from redesigning the FiLM-UNet Lead-1 manuscript figures (benchmark bars, spatial case maps, TCC maps, ablation and attribution maps). Project rules in `AGENTS.md` (Figure Style Rules, academic wording rules) take precedence over anything here. For PPT presentations, switch to `.claude/skills/research-slide-design/SKILL.md`.

## 1. Workflow

1. **Look before judging.** Render the actual figure and view it. When comparing two versions, place them side by side at the same scale in one preview image.
2. **Diagnose in a table.** List each problem with *where it shows* on the figure. Concrete locations convince; adjectives ("looks cluttered") do not.
3. **Propose before building.** Give the colour roles, layout changes, and what label changes are needed. Ask before rebuilding.
4. **Check facts while redesigning.** Verify labels and numbers against code and the manuscript, not against the old figure (see §5).
5. **Build into a new version, never over the original.** New figure folder (`figures_<style>修订`), new experiment dir (`<exp>_v2`).
6. **QA by eye, then fix and re-render.** The first render almost always has 2–4 real defects (overlapping axis labels, default chart markers, crowded panels). Fix, re-render only what changed, stop when clean.
7. **Report honestly.** Say what changed, what was not verified (numbers copied from an old figure), what still needs the user (caption sentence, embedded figures in the docx).

## 2. Figures: palette problems → design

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

## 3. Maps (China domain): problem → design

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

## 4. Wording in figures

- No suptitle on journal figures; the caption carries it.
- Display names follow the academic-tone rules: no `Flagship`, `Causal`, `Confirmatory`, `truly`, `strictly`. Use `Hybrid (final)`, `shuffled-ocean permutation control`. Change display labels only; keep data keys.

## 5. Fact checks that a redesign must trigger

Redesigns re-type numbers; old figures carry stale ones. Lessons:
- Numbers copied from an old figure (skewness 2.14 → 0.42) are marked "not recomputed" in the report.
- When unsure of a period or count, leave the number out rather than guess.
- Any visual choice that flatters the model's amplitude — per-map normalization, a truncated or nonlinear scale, a per-panel colorbar — must be disclosed on the figure itself and in the caption, and named in the final report.

## 6. File handling

- Figures: new desktop subfolder (e.g. `figures_冰蓝修订`) and new experiment dir (`<exp>_v2`); never overwrite submitted figures. Note that a `.docx` still embeds the old images until replaced.
- Back up an uncommitted plotting script before editing it.
- Don't regenerate figures that are maintained separately (e.g. a hand-made architecture figure); mention their leftover old styling instead.

## 7. Final report template

1. Where the new files are.
2. What changed, grouped (palette, maps, layout, wording).
3. Corrections to facts, with the source that settled them.
4. Not done / not verified / needs the user (caption sentence, scripts, docx images, other branches).
