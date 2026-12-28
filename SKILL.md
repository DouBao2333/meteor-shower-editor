---
name: meteor-shower-editor
description: >-
  End-to-end post-processing workflow for untracked astrophotography meteor
  shower RAW sequences (Sony ARW and other Siril-supported RAW formats):
  fast meteor screening with airplane/satellite rejection, contact-sheet
  visual verification, camera drift and Earth-rotation assessment, 3D
  celestial-pole SO(3) + wide-angle radial distortion alignment, and
  full-resolution 16-bit linear layered TIFF export (clean sky stack,
  halo-free pure meteors, static foreground mask) ready for Photoshop and
  Lightroom. Use when the user asks to screen meteor shower RAW files,
  separate meteors from airplanes/satellites, align untracked night-sky
  frames across Earth's rotation, or produce layered meteor shower TIFFs.
---

# Meteor Shower Post-Processing (`meteor-shower-editor`)

Turn thousands of untracked meteor shower RAW exposures into clean, full-resolution 16-bit linear layered TIFFs for final grading in Photoshop / Lightroom.

## Prerequisites

- **Python 3.10+** with `numpy`, `opencv-python`, `Pillow` (see [requirements.txt](./requirements.txt))
- **Siril 1.2+ / 1.4 CLI** (`siril-cli`) for fast multi-threaded 16-bit linear RAW demosaicing
- Optional: **Lightroom / Photoshop** for final color grading (or **PTGui** for ultra-wide manual multi-hour stitching when >120° FOV is needed)

## Workflow Overview

```text
RAW sequences (.ARW)
  ├── Stage 1: scripts/detect_meteors.py       → Fast screening & plane/sat scoring (JSON)
  ├── Stage 2: scripts/make_review_sheets.py   → Zoomed RGB+residual contact sheets for verification
  ├── Stage 3: scripts/measure_drift.py        → Rank sequences by horizon shift, sky drift & rotation
  ├── Stage 4: scripts/solve_sky_model.py      → Exact SO(3) pole + radial distortion (k1,k2,k3) fit
  └── Stage 5: scripts/render_16bit_layers.py  → Siril decode → 16-bit sky stack, pure meteors & foreground
```

Never skip Stage 2 visual verification — real faint meteors can co-occur with airplanes in the same frame, and dense Perseid peaks near the radiant can occasionally cause multi-frame collinearity coincidences.

## Step-by-Step Procedure

### Stage 1 — Fast Meteor Screening & Classification
Run [detect_meteors.py](./scripts/detect_meteors.py) on each sky sequence folder (it reads embedded JPEG previews via TIFF IFD offsets — ~0.05–0.08 s/frame, no RAW decode needed):

```bash
python scripts/detect_meteors.py --base "<dataset_root>" --seq "<rel_seq_path>" --out "<work_dir>/scan.json" --camera "A7R4"
```

Pass multiple `--seq` flags to scan all sequences for one camera together. Key physics rules baked in:
- Green-weighted high-pass (`0.25R + 0.60G + 0.15B`) preserves both faint green Perseids and bright white/orange/pink fireballs.
- Subtracting `dilate(neighbor, 5x5)` removes stars, stationary mountain silhouettes, power lines, and slow clouds.
- Distinguishes **meteors** from **airplanes/satellites** using real un-dilated dark gaps, autocorrelation periodicity, **red-green color oscillation** (never rejects smoothly pink/magenta fireballs!), twin parallel wingtip tracks, and multi-frame collinearity.
- Classifies **each streak independently** so a frame containing both a meteor and an airplane is kept (and the airplane is masked out in Stage 5).

### Stage 2 — Visual Verification Contact Sheets
Generate side-by-side stretched-RGB + residual contact sheets using [make_review_sheets.py](./scripts/make_review_sheets.py):

```bash
python scripts/make_review_sheets.py --base "<dataset_root>" --scan "<work_dir>/scan.json" --out "<work_dir>/sheets" --camera "A7R4"
```

Review every sheet before copying confirmed RAWs:
- Exclude periodic red/white strobe planes, twin-track planes, uniform edge-to-edge satellites, clouds, wind-blown illuminated trees, and camera bumps.
- Run a **rescue check** (`--rescue-green`) for continuous green streaks caught by multi-frame coincidence near a shower radiant.
- Copy verified RAWs into separate camera folders (`confirmed/` and optional `review/`). Never modify or delete originals.

### Stage 3 — Drift & Rotation Assessment
When multiple sequences exist (especially untracked tripods), rank them with [measure_drift.py](./scripts/measure_drift.py):

```bash
python scripts/measure_drift.py --base "<dataset_root>" --confirmed "<confirmed_dir>" --seq "<seq1>" "<seq2>"
```

Prioritize sequences with small horizon shift (`FG_max`), high overlap %, and many confirmed meteors. For ultra-wide lenses (`≤ 20mm`) looking north near Polaris, even 2–3 hour sequences often keep >90% overlap.

### Stage 4 — Solve Untracked Sky Model (SO(3) + Radial Distortion)
Run [solve_sky_model.py](./scripts/solve_sky_model.py) on the chosen sequence:

```bash
python scripts/solve_sky_model.py --seq-dir "<abs_seq_dir>" --out "<work_dir>/solve" --focal-mm 14 --sensor-width-mm 36 --has-horizon
```

Validation gate:
- Check `median_err_px < 0.4 px` and `rms_px < 0.8 px` on the preview grid before running the full-resolution render.
- Visually inspect `<work_dir>/solve/sky_mask_preview.png` (and `ridge_mask_check.jpg`) to verify the mountain/treeline silhouette is clean and top vignetting corners are NOT falsely masked as mountain.
- If using a lens with a non-zero JPEG-preview vs. RAW readout border offset (e.g., Sony A7R4 `9568x6376` vs. `1616x1080`), run the built-in `--check-raw-tif` verification to record exact `sx, sy, ox, oy` before Stage 5.

### Stage 5 — Full-Resolution 16-bit Linear Layered Export
Run [render_16bit_layers.py](./scripts/render_16bit_layers.py) to produce clean Photoshop/Lightroom layers:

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

Output layers (same exact pixel grid & linear white balance):
1. `01_background_sky_16bit_linear.tif` — Row-band Sigma-clipped average (`median ± 2.3 × MAD`). Zero airplanes, satellites, or meteors.
2. `02_meteors_only_16bit_linear.tif` — Pure meteors extracted via `warped_frame - background_stack` (no star holes!), core-anchored soft plasma halo mask (no purple box halos!), auto-masked co-occurring airplanes/satellites, twilight gradient removed.
3. `03_foreground_ridge_16bit_linear.tif` + `04_foreground_mask.png` — Static undistorted median foreground stack and feathered alpha mask (when `--has-horizon`).
4. `05_composite_stretched_16bit.tif` + `06_composite_preview.jpg` — Quick `arcsinh`-stretched composite for verification.
5. `README_PS.txt` — Fit metrics, WB gains, and Photoshop layer blend modes.

### Stage 5 Verification (Mandatory)
1. Visually inspect `06_composite_preview.jpg` and a stretched meteors-only view.
2. Zoom to 1:1 on at least 2 faint meteors and 2 bright fireballs to confirm:
   - **No** noisy rectangular/capsule halos around faint meteors.
   - **No** hard-clipped edges stripping soft green/gold/violet plasma glow off bright fireballs.
   - **No** residual dashed airplane or satellite trails.

## References & Troubleshooting

- Known pitfalls and fixes (Windows Unicode paths, Siril `-out=out` syntax, Read-Only `.ARW` deletion, A7R4 readout border offset, purple halo noise capsules, PTGui CLI notes): [references/troubleshooting.md](./references/troubleshooting.md)
- Photoshop / Lightroom finishing guide: [references/photoshop_workflow.md](./references/photoshop_workflow.md)
