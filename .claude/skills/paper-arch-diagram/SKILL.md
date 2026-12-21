---
name: paper-arch-diagram
description: >-
  Design and generate publication-grade ICML/NeurIPS/Elsevier/Nature-style neural
  and physics-guided model architecture figures (Fig. 1 / Fig. 2) via an
  SVG-first two-track workflow (direct pure-vector SVG by default, or optional
  image-generator icebreaker followed by pure-SVG redraw), symbol-first visual
  grammar, orthogonal rounded-corner semantic routing, journal print-scale
  font/stroke calibration, and real vector maps. Use when the user asks to draw,
  redesign, vectorize, or beautify a paper's model architecture diagram or
  method overview schematic. Do not use for statistical data charts (use
  scipilot-figure-skill) or software UML/cloud diagrams (use
  fireworks-tech-graph).
---

# Paper Architecture Diagram (`paper-arch-diagram`)

A repeatable workflow for creating top-tier AI/scientific journal model architecture figures (`16:9` / `1.63:1` composite schematics) that are 100% pure-vector, faithful to source code, and legible at actual double-column print width.

## Core Principles

1. **Two-Track Workflow (SVG-First):**
   - **Track 1 — Default (Direct Pure SVG):** Author a 100% pure-vector SVG programmatically in Python (zero `<image>` or `base64` embeds) directly from `forward()` and a rough layout sketch. Topology is exact, typography is calibrated by formula, and edits are lossless.
   - **Track 2 — Visual Icebreaker (`image-generator` → Pure SVG Redraw):** Only when zero layout/composition inspiration exists, generate `1–2` concept mockups with `image-generator` **strictly to borrow composition, palette mood, and card grouping**. Never trust its lines, arrows, formulas, labels, or maps; immediately redraw as pure SVG verified against source code. (Reserve embedded raster only for text-free physical concept illustrations.)
2. **Symbol-First Grammar:** Never put prose or bullet lists inside architecture figures. Translate every concept into visual primitives (2.5D translucent slabs, channel bars, real shapefile map thumbnails, operator glyphs) plus ultra-short `1–4` word labels or symbols (`h`, `o_h`, `K=16`).
3. **Two-Tier Zoom Topology (ECMRNet pattern):**
   - **Top strip (~48–50% height):** End-to-end left-to-right data flow on pure `#FFFFFF` using 2.5D isometric translucent pastel slabs and real domain thumbnails.
   - **Bottom strip (~38–40% height):** `2–4` side-by-side dashed-border detail panels `(A)`, `(B)`, `(C)` with soft pastel backgrounds, linked upward to their exact top-strip modules via orthogonal dashed callout brackets.
   - **Bottom legend bar (~5–7% height):** Single-row horizontal bar mapping each primitive and operator glyph to a `1–2` word label.

---

## Routing, Junctions & Vector Hygiene Rules

- **Orthogonal Straight Routing + Rounded Corners:** Replace large swooping Bezier arcs with horizontal/vertical straight segments connected by crisp quadratic rounded fillets (`Q`, radius `r = 12–16` on main rails, `r = 6–10` inside cards).
- **Separate Semantic Input Streams:** Match `forward()` honestly—do **not** merge heterogeneous inputs through one misleading shared cross-bus into unrelated downstream blocks. Color-code each stream to match its target module role (e.g., sage green `#5C8566` local → smooth MOS, steel blue `#4D739B` wide atm → CNN, muted rose `#B85A62` ocean/season → conditioning encoder & combined deep flow, purple `#7C5B94` analytical branch → blend `⊕`).
- **Nested Parallel Rails & Bridge Halos:** Route parallel skip rails strictly non-crossing (outer rail turns further outside and terminates higher/earlier). Where two orthogonal streams must cross once, draw a subtle white bridge halo (`stroke="#FFFFFF" stroke-width="6.0–6.5"`) so the upper line breaks cleanly behind the continuous line.
- **Clean Junction Geometry:**
  - Never butt a curved elbow bend directly into a sharp T/`+` junction dot (creates an asymmetric, broken-looking cross). Keep straight lines meeting at `90°` with a consistent solid dot (`r = 3.5–4.0`).
  - For `1→N` forks (e.g., dual-target outputs), never curve one branch away while starting the sibling straight from the same coordinate (leaves a disconnection gap). Use either a **centered solid dot `•` with strictly symmetric rounded branches** (preferred) or a **symmetric perpendicular T-bar**.
- **Clean Card Header Borders:** When tinting a header band inside a dashed rounded card, clip the header fill with a `<clipPath>` matching the card's `rx` and draw **only one** outer dashed `<rect>` stroke (avoids double-dashed corner artifacts).
- **Real Vector Maps & Vector Math Glyphs:**
  - Project geographic outlines from real shapefiles (e.g., `utils/china0.shp`, Natural Earth `ne_110m_land.shp` / `ne_110m_coastline.shp`) with Douglas-Peucker simplification inside `<clipPath>`. Add subtle white backing pills (`fill-opacity="0.82–0.86"`) behind map corner labels (`L₀`, `L₁`, `L₂`, `L_P`).
  - Draw circumflexes (`P̂`), square-root radical bars (`√P_std`, `√P_anom`), and small math plots (e.g., Jensen secant parabola `ŷ² + Var`) as pure `<path>` elements rather than Unicode combining marks (`U+0302`), which shift horizontally on Windows fonts.

---

## Journal Publication-Scale Font & Stroke Calibration

Never judge readability at 100% on a desktop monitor. Compute actual printed size from the target journal width:

$$\text{Printed pt} = \text{SVG font-size} \times \frac{W_{\text{pub}}\text{ (in)} \times 72}{W_{\text{viewBox}}}$$

Reference conversion for **`viewBox="0 0 1600 980"`** (`1.63:1`, prints `190 × 116 mm` double-column):
- **Elsevier double-column (`190 mm` / `7.48 in`, e.g. *Journal of Hydrology*, *EJRH*):** `1 SVG unit = 0.3366 pt` (target normal text `6–8 pt`, min `6 pt`, subscripts `≥ 5 pt`).
- **Nature double-column (`183 mm` / `7.20 in`):** `1 SVG unit = 0.3242 pt` (target `5–7 pt`, never `< 5 pt`).
- **Word A4 text width (`146.5 mm` / `5.77 in`):** `1 SVG unit = 0.2596 pt` (~23% smaller than `190 mm`; judge final print legibility at full journal width).

| Hierarchy Tier | SVG `font-size` (`W=1600`) | @ `190 mm` (Elsevier) | @ `183 mm` (Nature) |
| :--- | ---: | ---: | ---: |
| Card titles `(A)/(B)/(C)` | `27` | `9.1 pt` | `8.8 pt` |
| Main pipeline & legend labels | `21–23` | `7.1–7.7 pt` | `6.8–7.5 pt` |
| Card body & math variables (`W_mos`, `h_mod`, `Warm`) | `19–21` | `6.4–7.1 pt` | `6.2–6.8 pt` |
| Small annotations (`0.20`, `8×10`, `Dropout`, `32-d`) | `17.5–18.5` | `5.9–6.2 pt` | `5.7–6.0 pt` |
| Subscripts / superscripts (`enc`, `mos`, `1…16`, `P`) | `14.0–15.5` | `4.7–5.2 pt` | `4.5–5.0 pt` |

Calibrated stroke widths (`W=1600` → `190 mm`):
- Main flow arrows: **`2.4–2.5 px`** (`~0.84 pt`)
- Secondary / internal arrows: **`1.45–1.55 px`** (`~0.50 pt`)
- Dashed card borders: **`1.6 px`** (`~0.54 pt`); zoom callout brackets: **`1.4 px`**
- Map outer borders: **`1.05 px`** (`~0.35 pt`)

---

## Step-by-Step Workflow

### Step 1: Verify Ground-Truth Code on the Exact Target Branch
Before drawing, inspect the **exact model branch** (use read-only `git show <branch>:<path>` if the current working tree is on another branch) to lock:
- Exact inputs, domains, tensor shapes, lag weights (e.g., `0.20 / 0.55 / 0.25`), and blend ratios (e.g., `0.55 + 0.45`).
- True input-to-module routing in `forward()`, skip connections, control/ablation paths (dashed), and dual-target splits.
- Any long auxiliary edges intentionally omitted to prevent clutter (e.g., `oc → PhysMOS`, `θ → EOF Head`) so they can be disclosed in the figure caption.

### Step 2: Translate to Symbol-First Primitives
| Concept | Visual Primitive | Label Budget |
| :--- | :--- | :--- |
| Spatial feature map / Conv block | 2.5D isometric translucent tilted slab | Module name + shape (`8×10`) |
| Input / output fields | Framed real-shapefile map thumbnails | `1–2` words + lag tag (`L0`) |
| Latent vector / EOF coeffs | Vertical or horizontal segmented color bar | Symbol (`h`, `o_h`, `c_k`) |
| Layer op (Conv / Linear / Bilinear) | Colored tilted slab or trapezoid | Defined in bottom Legend only |
| Fusion / modulation | Circled glyphs: `©` Concat, `⊙` Scale, `⊕` Add | Inline symbol (`1+γ`, `+β`) |
| Nonlinearity / physical transform | Mini curve icon inside box (`tanh`, parabola) | Formula ≤ 8 chars |
| Regime / mode split | Two-tone gradient + vector icon (sun/snowflake) | `Warm` / `Cold` |
| Control / ablation path | Dashed box border + dashed orthogonal arrow | `Control` / short name |

### Step 3: Build Pure-Vector SVG (Track 1) — or Icebreaker First (Track 2)
- Write a reproducible Python generator script in `<appDataDir>/brain/<conversation-id>/scratch/` (keeping the code repo pure) outputting `Fig1_<name>.svg`.
- **Do not** embed raster images (`<image>` / `base64`); verify zero hits via regex scan.
- *(Only if Track 2 is requested: run `1` `image-generator` pass strictly for layout inspiration, then immediately transition to Track 1.)*

### Step 4: Render Preview & Run Visual + Scientific QA
- **Rendering on Windows:** Use headless Microsoft Edge via a scratch HTML wrapper (`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 --window-size=1600,980 --screenshot=<out.png>`) for browser-exact verification of `<tspan font-size>`, `feDropShadow`, `feGaussianBlur`, and fonts. *(Note: `fireworks.py export-png` rejects `font-size` on `<tspan>`.)*
- Inspect the rendered PNG with `read_file` and verify every item:
  - [ ] Zero invented/flipped edges; every input stream connects to its true `forward()` module.
  - [ ] Zero clipped or overlapping labels (check stack tags `L₀/L₁/L₂/L_P`, sibling labels like `Wide CNN`/`Wide EOF`, card top margins, and `PhysMOS` / `Smooth MOS` slab clearances).
  - [ ] Zero asymmetric bent-elbow-into-T-dot crosses or disconnected `1→N` fork gaps.
  - [ ] Zero double-dashed rounded card borders and zero dangling arrowheads.
  - [ ] Printed font sizes at `190 mm` meet target journal minimums.
  - [ ] Pure-vector check confirms `0` occurrences of `<image` or `base64`.
- Fix any defect in the generator script, re-render to a new version (`_v2`, `_v3`), and re-inspect until clean.

### Step 5: Versioned Archival & Cleanup List
- Save each revision as a new file without overwriting submitted figures (e.g., `Fig1_arch_vector_v3.svg` / `.png`), keeping BaseName `≤ 20` chars when required by workspace `AGENTS.md`.
- Note any omitted auxiliary edges for the manuscript caption and list `scratch/` intermediates for optional manual cleanup instead of running terminal delete commands.
