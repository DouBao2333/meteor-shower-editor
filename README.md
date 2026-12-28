# meteor-shower-editor

English | [简体中文](./README.zh-CN.md)

An AI-agent **Skill** (compatible with Antigravity / Claude Code / Codex skill formats) and standalone Python + Siril toolkit for end-to-end post-processing of **untracked meteor shower RAW sequences** (Sony `.ARW` and other Siril-supported RAW formats).

It takes you all the way from **thousands of raw night-sky exposures** to **clean 16-bit layered TIFFs, pixel-exact ready-to-stack Photoshop layers, optical sky polish (flat-fielding, corner star rounding, zero-black-dot star reduction), high-detail denoised & decontaminated night foregrounds, and EXIF-complete gallery-framed exports**.

## Highlights

- **Ultra-fast RAW meteor screening** (~0.05–0.08 s/frame using embedded JPEG previews — scans ~3,000 RAWs in a few minutes).
- **Accurate Airplane / Satellite vs. Meteor classification**:
  - Real un-dilated dark-gap strobe detection + autocorrelation periodicity
  - Red-green **oscillation** check (never drops smoothly pinkish/magenta fireballs!)
  - Parallel twin wingtip track detection & multi-frame collinearity
  - Keeps frames where a meteor and an airplane co-occur (masks out the airplane later)
- **Visual verification contact sheets**: stretched RGB + residual side-by-side crops + `--rescue-green` radiant rescue.
- **Exact 3D Celestial-Pole `SO(3)` + Brown-Conrady `(k1, k2, k3)` distortion alignment** (~0.16 px median star accuracy on ultra-wide lenses like Samyang 14mm T3.1).
- **Full-resolution 16-bit linear layered output via Siril 1.4 CLI**:
  - Memory-safe row-band Sigma-clipped sky background stack
  - Unbroken pure meteors (`warped_frame - background_stack`, **zero star holes**) with core-anchored soft plasma halo masks (**zero purple box noise**)
  - Undistorted static foreground stack + feathered mask
- **Optical Sky Polish (`scripts/polish_sky.py`)**:
  - Quadratic + Gaussian-RBF multiplicative optical **flat-fielding** (fixes severe ultra-wide corner vignetting while protecting the Milky Way core)
  - Overlapping-tile empirical-PSF flux-conserving **Moffat corner star rounding** (fixes untracked 25s celestial-equator star trails & coma)
  - **Zero-black-dot dual-scale astro star reduction** (iterative sigma-clipped local sky mean + strict star-only mask — makes Milky Way dust lanes & meteors pop with zero dark pockmarks)
  - Localized top-corner **magenta/amp-glow color-cast neutralizer** for finished JPEGs/TIFFs
- **High-Detail Night Foreground & Pixel-Exact PS Layers (`scripts/polish_foreground.py` + `scripts/export_ps_layers.py`)**:
  - Signed RAW black subtraction, 3×3 + 5×5 Bayer hot-pixel rejection, white-preserving highlight recovery (zero magenta flashlights)
  - 3-scale luminance-guided chroma denoising + multi-threaded signed `arcsinh`-Anscombe multi-regime NLM in `float32`
  - **Treeline foreground color decontamination** (eliminates bright original-sky white fringes on outer leaves & canopy gaps)
  - Pixel-exact stretched Photoshop layers (`PS_01 + PS_02` under **Linear Dodge (Add)** matches the composite within `< 0.6/65535`) + 16-bit RGBA transparent foreground cutout PNG
- **Publication Finishing (`scripts/finish_export.py`)**:
  - **Bit-exact lossless JPEG APP1 EXIF injection** (0% re-compression, MD5 pixel-verified!) with full manual Cine/astro lens metadata support
  - Fine-art **gallery framing** (crisp pure-black inner keyline + customizable pure-white outer mat)
  - Transparent PNG **watermark compositing** (pure ink black on white mat, 3-layer tactile embossed shadow on white mat, or shadowed white signature directly on borderless night photos)

## Prerequisites

- Python 3.10+ with `numpy`, `opencv-python`, `Pillow`:
  ```bash
  pip install -r requirements.txt
  ```
- [Siril](https://siril.org/) 1.2+ / 1.4 (`siril-cli` on `PATH`, or pass `--siril "C:/Program Files/Siril/bin/siril-cli.exe"`)

## Quick Start

```bash
# 1. Screen a sequence (reads embedded JPEG previews, never modifies RAWs)
python scripts/detect_meteors.py \
  --base "/path/to/dataset" --seq "night2/milkyway" --camera "A7R4" --out "work/scan_A7R4.json"

# 2. Generate zoomed RGB + residual review contact sheets
python scripts/make_review_sheets.py \
  --base "/path/to/dataset" --scan "work/scan_A7R4.json" --camera "A7R4" --out "work/sheets"

# 3. Measure camera/horizon stability across sequences with confirmed meteors
python scripts/measure_drift.py \
  --base "/path/to/dataset" --confirmed "/path/to/confirmed_meteors" --seq "night2/milkyway" "night1/sky"

# 4. Solve exact SO(3) celestial-pole + lens distortion model
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" --out "work/solve_milkyway" \
  --focal-mm 14 --sensor-width-mm 36 --has-horizon

# 5. Render full-resolution 16-bit linear layered TIFFs
python scripts/render_16bit_layers.py \
  --seq-dir "/path/to/dataset/night2/milkyway" --confirmed-dir "/path/to/confirmed_meteors" \
  --solve-dir "work/solve_milkyway" --scan "work/scan_A7R4.json" --seq-key "night2/milkyway" \
  --out-dir "output/milkyway_layered" --siril "siril-cli" --bg-frames 24

# 6. Polish sky: RBF flat-field vignetting + Moffat corner rounding (+ optional --star-reduce)
python scripts/polish_sky.py \
  --input "output/milkyway_layered/01_background_sky_16bit_linear.tif" \
  --output "output/milkyway_layered/01_background_sky_polished.tif" \
  --mask "output/milkyway_layered/04_foreground_mask.png" \
  --flat-field --round-corners --mw-x-top 5150 --mw-slope -0.30

# 7. High-detail night foreground denoise + treeline decontamination + pixel-exact PS layers
python scripts/polish_foreground.py \
  --raw "/path/to/foreground.ARW" --siril "siril-cli" \
  --mask "output/milkyway_layered/04_foreground_mask.png" --preset crisp \
  --out-stretched "output/milkyway_layered/PS_ready/PS_03_foreground_stretched.tif" \
  --out-rgba "output/milkyway_layered/PS_ready/PS_03_foreground_cutout_16bit.png"

python scripts/export_ps_layers.py \
  --sky "output/milkyway_layered/01_background_sky_polished.tif" \
  --meteors "output/milkyway_layered/02_meteors_only_16bit_linear.tif" \
  --fg "output/milkyway_layered/PS_ready/PS_03_foreground_stretched.tif" --fg-is-stretched \
  --mask "output/milkyway_layered/04_foreground_mask.png" \
  --out-dir "output/milkyway_layered/PS_ready"

# 8. Final JPEG corner-cast cleanup, lossless EXIF restoration, gallery border & watermark
python scripts/polish_sky.py \
  --input "final/graded.jpg" --output "final/graded_clean.jpg" --fix-corner-cast

python scripts/finish_export.py \
  --input "final/graded_clean.jpg" --output "final/graded_gallery_watermarked.jpg" \
  --border-black 69 --border-white-lr 500 --border-white-tb 860 \
  --watermark "assets/signature.png" --wm-mode black --wm-height 224 \
  --source-raw "/path/to/sky_ref.ARW" \
  --lens-make "Samyang" --lens-model "Samyang 14mm T3.1 Cine" --focal-mm 14 --fnumber 3.1 --artist "YOUR_NAME"
```

## Using as an AI Agent Skill

- **Antigravity**: Copy this folder into `<workspace>/.agents/skills/meteor-shower-editor/` or `~/.gemini/config/skills/meteor-shower-editor/`.
- **Other Skill-compatible agents**: Keep `SKILL.md`, `scripts/`, and `references/` together at the skill root.

## Repository Structure

```text
meteor-shower-editor/
├── SKILL.md                          # Agent skill definition & 8-stage runbook
├── README.md                         # English guide
├── README.zh-CN.md                   # Chinese guide
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
├── .gitignore                        # Keeps RAWs/TIFFs/JPGs out of git
├── scripts/
│   ├── arw_utils.py                  # Shared TIFF/EXIF/preview & Unicode I/O helpers
│   ├── detect_meteors.py             # Stage 1: Fast screening & plane/sat scoring
│   ├── make_review_sheets.py         # Stage 2: Visual verification contact sheets
│   ├── measure_drift.py              # Stage 3: Drift, rotation & stability ranking
│   ├── solve_sky_model.py            # Stage 4: SO(3) + (k1,k2,k3) distortion solver
│   ├── render_16bit_layers.py        # Stage 5: Siril + 16-bit layered TIFF renderer
│   ├── polish_sky.py                 # Stage 6: Flat-field, Moffat corner rounding, star reduction & corner cast fix
│   ├── polish_foreground.py          # Stage 7a: Signed RAW NLM denoise & treeline decontamination
│   ├── export_ps_layers.py           # Stage 7b: Pixel-exact PS stretched layers & 16-bit RGBA cutout
│   └── finish_export.py              # Stage 8: Lossless EXIF injection, gallery borders & watermarking
└── references/
    ├── troubleshooting.md            # Hard-won pitfalls & fixes (14 field-tested lessons)
    └── photoshop_workflow.md         # PS/LR blending & finishing guide
```

## Credits & License

Detection heuristics are inspired by [shin3tky/detect_meteors](https://github.com/shin3tky/detect_meteors) (frame-to-frame difference + Hough transform + aircraft trail analysis), extended with real un-dilated strobe gap verification, red-green oscillation scoring, radiant rescue checks, SO(3) celestial-pole distortion modeling, halo-free 16-bit layered extraction, optical flat-fielding, empirical-PSF corner star rounding, zero-black-dot star reduction, high-detail foreground denoising & decontamination, and lossless EXIF/gallery finishing.

Released under the **MIT License**.
