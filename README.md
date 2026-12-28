# meteor-shower-editor

English | [简体中文](./README.zh-CN.md)

An AI-agent **Skill** (compatible with Antigravity / Claude Code / Codex skill formats) and standalone Python + Siril toolkit for post-processing **untracked meteor shower RAW sequences** (e.g., Sony `.ARW` and other Siril-supported RAW files).

It turns thousands of raw night-sky exposures into **clean, full-resolution 16-bit linear layered TIFFs** (noise-reduced sky stack, halo-free pure meteors, static foreground mask) ready for final grading in **Photoshop / Lightroom**.

## Highlights

- **Ultra-fast RAW meteor screening** (~0.05–0.08 s/frame using embedded JPEG previews — scans ~3,000 RAWs in a few minutes).
- **Accurate Airplane / Satellite vs. Meteor classification**:
  - Real un-dilated dark-gap strobe detection + autocorrelation periodicity
  - Red-green **oscillation** check (never drops smoothly pinkish/magenta fireballs!)
  - Parallel twin wingtip track detection & multi-frame collinearity
  - Keeps frames where a meteor and an airplane co-occur (masks out the airplane later)
- **Visual verification contact sheets**: stretched RGB + residual side-by-side crops for human or multimodal-AI review.
- **Quantitative camera drift & Earth-rotation ranking**: measures horizon shift, sky drift, field rotation, and overlap % before rendering.
- **Exact 3D Celestial-Pole `SO(3)` + Brown-Conrady `(k1, k2, k3)` distortion alignment**: handles strong ultra-wide mustache distortion (e.g., Samyang 14mm T3.1) across 2–3+ hours of untracked shooting to **sub-pixel precision (~0.16 px median error)**.
- **Full-resolution 16-bit linear layered output via Siril 1.4 CLI**:
  - Memory-safe row-band Sigma-clipped sky background stack (zero planes/satellites/meteors)
  - Unbroken pure meteors (`warped_frame - background_stack`, **zero star holes!**)
  - Core-anchored soft plasma halo mask (eliminates purple box noise while keeping 100% of natural fireball glow!)
  - Undistorted static mountain/horizon foreground stack + feathered mask
  - Full Unicode/Chinese path safety on Windows

## Prerequisites

- Python 3.10+
- `numpy`, `opencv-python`, `Pillow`
  ```bash
  pip install -r requirements.txt
  ```
- [Siril](https://siril.org/) 1.2+ / 1.4 (`siril-cli` on `PATH`, or pass `--siril "C:/Program Files/Siril/bin/siril-cli.exe"`)

## Quick Start

```bash
# 1. Screen a sequence (reads embedded JPEG previews, never modifies RAWs)
python scripts/detect_meteors.py \
  --base "/path/to/dataset" \
  --seq "night2/milkyway" \
  --camera "A7R4" \
  --out "work/scan_A7R4.json"

# 2. Generate zoomed RGB + residual review contact sheets
python scripts/make_review_sheets.py \
  --base "/path/to/dataset" \
  --scan "work/scan_A7R4.json" \
  --camera "A7R4" \
  --out "work/sheets"

# 3. Measure camera/horizon stability across sequences with confirmed meteors
python scripts/measure_drift.py \
  --base "/path/to/dataset" \
  --confirmed "/path/to/confirmed_meteors" \
  --seq "night2/milkyway" "night1/sky"

# 4. Solve exact SO(3) celestial-pole + lens distortion model
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --out "work/solve_milkyway" \
  --focal-mm 14 --sensor-width-mm 36 --has-horizon

# 4b. (Recommended once per camera body) Check preview -> full RAW readout offset
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --out "work/solve_milkyway" \
  --check-raw-tif "/path/to/sample_siril_decoded.tif" \
  --sample-raw "DSC00001.ARW"

# 5. Render full-resolution 16-bit linear layered TIFFs
python scripts/render_16bit_layers.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --confirmed-dir "/path/to/confirmed_meteors" \
  --solve-dir "work/solve_milkyway" \
  --scan "work/scan_A7R4.json" \
  --seq-key "night2/milkyway" \
  --out-dir "output/milkyway_layered" \
  --siril "C:/Program Files/Siril/bin/siril-cli.exe" \
  --bg-frames 24
```

## Using as an AI Agent Skill

- **Antigravity**: Copy this folder into `<workspace>/.agents/skills/meteor-shower-editor/` or `~/.gemini/config/skills/meteor-shower-editor/`.
- **Other Skill-compatible agents**: Keep `SKILL.md`, `scripts/`, and `references/` together at the skill root.

## Repository Structure

```text
meteor-shower-editor/
├── SKILL.md                          # Agent skill definition & runbook
├── README.md                         # Human-readable guide
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
├── .gitignore                        # Keeps RAWs/TIFFs out of git
├── scripts/
│   ├── arw_utils.py                  # Shared TIFF/EXIF/preview & Unicode I/O helpers
│   ├── detect_meteors.py             # Stage 1: Fast screening & plane/sat scoring
│   ├── make_review_sheets.py         # Stage 2: Visual verification contact sheets
│   ├── measure_drift.py              # Stage 3: Drift, rotation & stability ranking
│   ├── solve_sky_model.py            # Stage 4: SO(3) + (k1,k2,k3) distortion solver
│   └── render_16bit_layers.py        # Stage 5: Siril + 16-bit layered TIFF renderer
└── references/
    ├── troubleshooting.md            # Hard-won pitfalls & fixes
    └── photoshop_workflow.md         # PS/LR blending & finishing guide
```

## Credits & License

Detection heuristics are inspired by [shin3tky/detect_meteors](https://github.com/shin3tky/detect_meteors) (frame-to-frame difference + Hough transform + aircraft trail analysis), extended with real un-dilated strobe gap verification, red-green oscillation scoring, radiant rescue checks, SO(3) celestial-pole distortion modeling, and halo-free 16-bit layered extraction.

Released under the **MIT License**.
