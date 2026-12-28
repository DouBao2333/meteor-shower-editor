---
name: meteor-shower-editor
description: >-
  End-to-end post-processing workflow for untracked astrophotography meteor
  shower RAW sequences (Sony ARW and other Siril-supported RAW formats):
  fast meteor screening with airplane/satellite rejection, contact-sheet
  visual verification, camera drift and Earth-rotation assessment, 3D
  celestial-pole SO(3) + wide-angle radial distortion alignment, full-res
  16-bit layered TIFF export, optical sky polishing (RBF flat-fielding,
  empirical-PSF corner star rounding, zero-black-dot star reduction, corner
  color-cast neutralization), high-detail night foreground denoising with
  treeline color decontamination, pixel-exact ready-to-stack Photoshop
  layers, and publication finishing (lossless EXIF injection, gallery
  framing, watermarking). Use when the user asks to screen meteor shower
  RAW files, separate meteors from airplanes/satellites, align untracked
  night-sky frames, fix sky vignetting/corner star trails/star reduction
  artifacts, denoise high-ISO night foregrounds, or finish exhibition JPEGs.
---

# Meteor Shower Post-Processing (`meteor-shower-editor`)

Turn thousands of untracked meteor shower RAW exposures into clean, full-resolution 16-bit layered TIFFs, ready-to-stack Photoshop layers, and publication-ready framed/EXIF-complete exports.

## Prerequisites

- **Python 3.10+** with `numpy`, `opencv-python`, `Pillow` (see [requirements.txt](./requirements.txt))
- **Siril 1.2+ / 1.4 CLI** (`siril-cli`) for fast multi-threaded 16-bit linear RAW demosaicing
- Optional: **Lightroom / Photoshop** for final creative color grading

## Workflow Overview

```text
RAW sequences (.ARW / .DNG)
  ├── Stage 1: scripts/detect_meteors.py      → Fast screening & plane/sat scoring (JSON)
  ├── Stage 2: scripts/make_review_sheets.py  → Zoomed RGB+residual contact sheets for verification
  ├── Stage 3: scripts/measure_drift.py       → Rank sequences by horizon shift, sky drift & rotation
  ├── Stage 4: scripts/solve_sky_model.py     → Exact SO(3) pole + radial distortion (k1,k2,k3) fit
  ├── Stage 5: scripts/render_16bit_layers.py → Siril decode → 16-bit sky stack, pure meteors & foreground
  ├── Stage 6: scripts/polish_sky.py          → Optical flat-field, Moffat corner rounding, zero-black-dot star reduction & corner cast fix
  ├── Stage 7: scripts/polish_foreground.py   → Signed RAW NLM denoise, treeline color decontamination
  │            scripts/export_ps_layers.py    → Pixel-exact PS stretched layers + 16-bit RGBA cutout
  └── Stage 8: scripts/finish_export.py       → Lossless EXIF injection, gallery framing & watermarking
```

Never skip Stage 2 visual verification — real faint meteors can co-occur with airplanes in the same frame, and dense Perseid peaks near the radiant can occasionally cause multi-frame collinearity coincidences.

## Step-by-Step Procedure

### Stage 1 — Fast Meteor Screening & Classification
Run [detect_meteors.py](./scripts/detect_meteors.py) on each sky sequence folder (reads embedded JPEG previews via TIFF IFD offsets — ~0.05–0.08 s/frame, no RAW decode needed):

```bash
python scripts/detect_meteors.py --base "<dataset_root>" --seq "<rel_seq_path>" --out "<work_dir>/scan.json" --camera "A7R4"
```

Key physics rules baked in:
- Green-weighted high-pass (`0.25R + 0.60G + 0.15B`) preserves both faint green Perseids and bright white/orange/pink fireballs.
- Subtracting `dilate(neighbor, 5x5)` removes stars, stationary mountain silhouettes, power lines, and slow clouds.
- Distinguishes **meteors** from **airplanes/satellites** using real un-dilated dark gaps, autocorrelation periodicity, **red-green color oscillation** (never rejects smoothly pink/magenta fireballs!), twin parallel wingtip tracks, and multi-frame collinearity.
- Classifies **each streak independently** so a frame containing both a meteor and an airplane is kept (and the airplane is masked out in Stage 5).

### Stage 2 — Visual Verification Contact Sheets
Generate side-by-side stretched-RGB + residual contact sheets using [make_review_sheets.py](./scripts/make_review_sheets.py):

```bash
python scripts/make_review_sheets.py --base "<dataset_root>" --scan "<work_dir>/scan.json" --out "<work_dir>/sheets" --camera "A7R4"
```

- Run a **rescue check** (`--rescue-green`) for continuous green streaks caught by multi-frame coincidence near a shower radiant.
- Copy verified RAWs into separate camera folders (`confirmed/` and optional `review/`). Never modify or delete originals.

### Stage 3 — Drift & Rotation Assessment
When multiple sequences exist, rank them with [measure_drift.py](./scripts/measure_drift.py):

```bash
python scripts/measure_drift.py --base "<dataset_root>" --confirmed "<confirmed_dir>" --seq "<seq1>" "<seq2>"
```

Prioritize sequences with small horizon shift (`FG_max`), high overlap %, and many confirmed meteors.

### Stage 4 — Solve Untracked Sky Model (SO(3) + Radial Distortion)
Run [solve_sky_model.py](./scripts/solve_sky_model.py) on the chosen sequence:

```bash
python scripts/solve_sky_model.py --seq-dir "<abs_seq_dir>" --out "<work_dir>/solve" --focal-mm 14 --sensor-width-mm 36 --has-horizon
```

Validation gate:
- Check `median_err_px < 0.4 px` and `rms_px < 0.8 px` on the preview grid before running the full-resolution render.
- Visually inspect `<work_dir>/solve/sky_mask_preview.png` to verify the mountain/treeline silhouette is clean and top vignetting corners are NOT falsely masked as mountain.
- Run `--check-raw-tif` once per camera body to record exact preview-to-RAW readout border offsets (`sx, sy, ox, oy`).

### Stage 5 — Full-Resolution 16-bit Linear Layered Export
Run [render_16bit_layers.py](./scripts/render_16bit_layers.py) to produce clean 16-bit linear TIFFs:

```bash
python scripts/render_16bit_layers.py \
  --seq-dir "<abs_seq_dir>" \
  --confirmed-dir "<abs_confirmed_dir>" \
  --solve-dir "<work_dir>/solve" \
  --scan "<work_dir>/scan.json" \
  --seq-key "<rel_seq_path>" \
  --out-dir "<output_dir>" \
  --siril "siril-cli" \
  --bg-frames 24
```

**Important projection note for ultra-wide lenses (`≤ 16mm`)**:
- For multi-hour stacks, pure rectilinear pinhole undistortion stretches outer corners radially by `2–3×`, and long 40–50 min sky-background spans amplify tiny distortion residuals into corner streaks.
- When stacking a background sky specifically for a wide-angle Milky Way portrait, keep the background stack span tight (`16–20` consecutive frames around the center timestamp, `< 8 min` total span) in the lens's **native optical projection** with sub-pixel 2D cubic star-lock alignment, then polish corners in Stage 6.

### Stage 6 — Sky Optical Polish (`scripts/polish_sky.py`)
Apply composable optical corrections to the 16-bit linear sky stack or finished stretched exports:

```bash
# 6a. Fix ultra-wide corner vignetting (RBF flat-field) + round untracked 25s corner star trails (Moffat)
python scripts/polish_sky.py \
  --input "<output_dir>/01_background_sky_16bit_linear.tif" \
  --output "<output_dir>/01_background_sky_polished.tif" \
  --mask "<output_dir>/04_foreground_mask.png" \
  --flat-field --round-corners --mw-x-top 5150 --mw-slope -0.30

# 6b. Optional separate Star-Reduced (缩星) edition — zero black dots/pockmarks!
python scripts/polish_sky.py \
  --input "<output_dir>/PS_ready/PS_01_sky_stretched.tif" \
  --output "<output_dir>_star_reduced/PS_ready/PS_01_sky_stretched.tif" \
  --star-reduce --star-strength 0.78

# 6c. Localized top-left & top-right magenta/amp-glow color-cast cleanup on a finished PS JPEG
python scripts/polish_sky.py \
  --input "<final>/graded.jpg" \
  --output "<final>/graded_clean_corners.jpg" \
  --fix-corner-cast
```

Key design rules baked in:
- **Never** use morphological minimum (`MORPH_OPEN`) as the star-reduction sky floor on noisy night skies — it expands single dark noise pixels into visible black dots. Use `polish_sky.py`'s iterative sigma-clipped local mean + strict star-only mask.
- **Check real airglow before removing**: Low-elevation greenish glow above a dark horizon is often genuine **557.7 nm atomic oxygen airglow**; verify in a single untouched source RAW before deciding whether to keep or neutralize it.

### Stage 7 — High-Detail Foreground & Pixel-Exact PS Layers
When blending a separate single-frame high-ISO night foreground RAW (e.g., lit road / hiker / treeline) with the stacked sky, use [polish_foreground.py](./scripts/polish_foreground.py) + [export_ps_layers.py](./scripts/export_ps_layers.py):

```bash
# 7a. Signed RAW NLM denoise + white-preserving highlight recovery + treeline color decontamination
python scripts/polish_foreground.py \
  --raw "<fg_dir>/DSC06712.ARW" \
  --siril "siril-cli" \
  --mask "<output_dir>/04_foreground_mask.png" \
  --preset crisp \
  --out-linear "<output_dir>/03_foreground_linear.tif" \
  --out-stretched "<output_dir>/PS_ready/PS_03_foreground_stretched.tif" \
  --out-rgba "<output_dir>/PS_ready/PS_03_foreground_cutout_16bit.png"

# 7b. Export pixel-exact stretched PS layers (PS_01 + PS_02 via Linear Dodge == exact composite!)
python scripts/export_ps_layers.py \
  --sky "<output_dir>/01_background_sky_polished.tif" \
  --meteors "<output_dir>/02_meteors_only_16bit_linear.tif" \
  --fg "<output_dir>/PS_ready/PS_03_foreground_stretched.tif" --fg-is-stretched \
  --mask "<output_dir>/04_foreground_mask.png" \
  --out-dir "<output_dir>/PS_ready" \
  --write-composite "<output_dir>/05_composite_stretched_16bit.tif" \
  --write-preview "<output_dir>/06_composite_preview.jpg"
```

Key foreground rules baked in:
- Subtract black level **signed** (do not clip at 0 before denoising) + remove 3×3/5×5 Bayer hot-pixel clusters.
- Avoid single-scale bilateral filters on crushed shadows and avoid intermediate `uint16` shadow quantization — process in `float32` using 3-scale luminance-guided chroma denoising + signed `arcsinh`-Anscombe multi-regime NLM.
- Always run **treeline color decontamination** (`--mask`) to remove bright original-sky white fringes on outer semi-transparent leaves, and avoid stacking additive gray shadow floors/veils (which wash out dark night forests into milky gray).

### Stage 8 — Publication Finishing (`scripts/finish_export.py`)
After final creative grading in Photoshop/Lightroom, restore missing EXIF losslessly (especially for manual Cine/astro lenses without electronic contacts) and optionally add gallery framing & transparent PNG watermarks:

```bash
# 8a. Lossless in-place EXIF injection (0% re-compression, bit-exact pixel MD5 verified!)
python scripts/finish_export.py \
  --input "<final>/graded_clean_corners.jpg" \
  --source-raw "<seq_dir>/DSC00001.ARW" \
  --lens-make "Samyang" --lens-model "Samyang 14mm T3.1 Cine" \
  --focal-mm 14 --fnumber 3.1 --artist "YOUR_NAME"

# 8b. Gallery black keyline + widened white mat + pure-black bottom watermark (EXIF preserved!)
python scripts/finish_export.py \
  --input "<final>/graded_clean_corners.jpg" \
  --output "<final>/graded_gallery_watermarked.jpg" \
  --border-black 69 --border-white-lr 500 --border-white-tb 860 \
  --watermark "<assets>/signature.png" --wm-mode black --wm-height 224 --wm-y-ratio 0.62 \
  --source-raw "<seq_dir>/DSC00001.ARW" \
  --lens-make "Samyang" --lens-model "Samyang 14mm T3.1 Cine" \
  --focal-mm 14 --fnumber 3.1 --artist "YOUR_NAME"

# 8c. Borderless bottom-center white watermark with subtle drop shadow
python scripts/finish_export.py \
  --input "<final>/graded_clean_corners.jpg" \
  --output "<final>/graded_watermarked.jpg" \
  --watermark "<assets>/signature.png" --wm-mode white-direct --wm-height 200 \
  --source-raw "<seq_dir>/DSC00001.ARW" \
  --lens-make "Samyang" --lens-model "Samyang 14mm T3.1 Cine" \
  --focal-mm 14 --fnumber 3.1 --artist "YOUR_NAME"
```

### Mandatory 1:1 Visual Audit Gates
Before signing off on any deliverable, always inspect **1:1 full-resolution crops** of:
1. **Top-left & top-right sky corners**: zero dark vignetting drop-off, zero magenta/purple corner cast, round pinpoint stars (no 30–50 px radial streaks).
2. **Dark sky & Milky Way core** (especially after star reduction): zero dark pockmarks/black dots, intact golden dust lanes.
3. **Faint meteors & bright fireballs**: zero purple capsule halos, zero dashed double-rotation artifacts, intact soft optical glow.
4. **Treeline & foreground shadows**: zero white fringe along outer leaves, deep non-milky shadows, crisp leaf/road detail, pure white unclipped light sources.

## References & Troubleshooting

- Known pitfalls and fixes (Windows Unicode paths, Siril `.ssf` syntax, corner star stretching, black-dot star-reduction bugs, foreground NLM vs. bilateral, treeline color decontamination, lossless EXIF injection): [references/troubleshooting.md](./references/troubleshooting.md)
- Photoshop / Lightroom layer stacking & grading guide: [references/photoshop_workflow.md](./references/photoshop_workflow.md)
