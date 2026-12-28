# Troubleshooting & Engineering Lessons

Hard-won pitfalls encountered while processing multi-hour untracked full-frame (61MP + 14mm T3.1) and APS-C (26MP + 35/55mm) meteor shower RAW sets through to gallery-ready prints.

## 1. Windows Non-ASCII / Chinese Paths in OpenCV
- `cv2.imread()` and `cv2.imwrite()` fail silently on Windows when paths contain Chinese or non-ASCII characters.
- **Fix**: Always use `np.fromfile(path, np.uint8)` + `cv2.imdecode(...)` for reading, and `cv2.imencode(ext, img, params)` + `buf.tofile(path)` for writing. This supports 16-bit 3-channel RGB TIFFs natively.

## 2. Siril 1.4 CLI Script Pitfalls
- **Quoted `-out="..."` fails**: In `.ssf` scripts, `convert seq -debayer -out="D:/path/out"` treats quotes literally inside the folder name.
  - **Fix**: Use `cd "<forward_slash_dir>"` and unquoted relative `convert seq -debayer -out=../out`.
- **Read-Only SD card `.ARW` attributes**: `shutil.copy2` copies the Read-Only bit on Windows, causing `WinError 5` when cleaning up temp folders.
  - **Fix**: Copy with `shutil.copyfile`, and delete temp trees with an `onexc` handler that runs `os.chmod(p, 0o666)`.
- **Black level & orientation**: Sony A7R4 raw linear TIFF from Siril `convert -debayer` has black level `512` (subtract before white-balance multiplication!) and is already upright (`top = sky`, `bot = horizon`).

## 3. Embedded JPEG Preview vs. Full-Resolution RAW Sensor Border Offset
- Cameras often crop slightly when producing embedded JPEG previews inside `.ARW`.
- Example measured on **Sony A7R4**:
  - Embedded preview: `1616 × 1080`
  - Siril full RAW linear TIFF: `9568 × 6376`
  - Actual transform: `sx = 5.88325, sy = 5.86627, ox = +31.01 px, oy = +20.44 px` (not naive `9568/1616` with `(0,0)`!).
- **Fix**: Always run `solve_sky_model.py --check-raw-tif` once per camera body to measure exact `sx, sy, ox, oy` using ORB star matching.

## 4. Purple Rectangular "Capsule" Noise Halos on Faint Meteors
- **Symptom**: Dim meteors show a visible grainy purple/magenta capsule surrounding the streak when stretched.
- **Root cause**: A wide corridor mask (e.g., 60–90 px at 61MP) combined with neutral night-sky white balance multipliers (e.g., `B×2.18, R×2.67`) amplifies tiny residual sky-noise fluctuations into visible purple speckles whenever the threshold is set too low (`3.0 × MAD` on green-weighted luminance).
- **Fix** (built into `render_16bit_layers.py`):
  1. Raise luminance gate to `max(120, 4.5 × MAD)` for 16-bit linear ADU data.
  2. Anchor a **core mask** (`area >= 30` or `max(w, h) >= 18` at high threshold) so isolated noise dots never trigger a halo.
  3. Dilate the core smoothly with a Gaussian-feathered elliptical zone (`~33 px` diameter at 61MP) — kills **all** boxy noise while preserving **100%** of natural soft green/gold/violet fireball plasma glow!
  4. Apply a gentle chromatic guard **only** at very low luminance (`lum < 320` and `min(R, B) - G > 25`), never touching bright fireball cores or plasma tails.

## 5. Never Hard-Clip Bright Fireballs During Cleanup
- Aggressive `HoughLinesP` line masking with narrow fixed width strips authentic ionized plasma glow off bright fireballs, turning them into artificial hard-edged white sticks.
- **Fix**: Always distinguish dim noisy capsules from bright fireballs using brightness percentiles (`p90`) and anchor soft feathered masks to the bright core. Always inspect 1:1 `BEFORE/AFTER` crops of both dim meteors and bright fireballs.

## 6. Screening False Negatives & False Positives
- **Continuous pink/magenta fireballs**: Do NOT classify a streak as an airplane simply because `R - G > 20`. Check whether `R - G` *oscillates* with real dark gaps or multi-frame continuity.
- **Ultra-faint green Perseids**: In unstretched 8-bit embedded JPEGs, faint Perseids can be only 2–6 intensity units above the sky. Use green-weighted luminance (`0.25R + 0.60G + 0.15B`) and threshold ~`2.0` with generous `maxLineGap` during Stage 1, then filter visually in Stage 2.
- **Multi-frame coincidence near radiant**: During peak outburst hours with narrow lenses (e.g., 55mm on M45), two genuine Perseids can fall near the same line within ±2 frames and trigger `mf_hit >= 1`. Always run a green continuous-streak rescue check!
- **Airplane + meteor in the same frame**: Classify every streak independently and keep the frame if *any* streak is a meteor. Mask out the airplane trail in Stage 5.

## 7. Ultra-Wide Lens Distortion & PTGui Notes
- Wide rectilinear primes like Samyang 14mm T3.1 exhibit strong mustache distortion (`k1 ≈ -0.127, k2 ≈ +0.063, k3 ≈ -0.011`). Simple affine/homography registration leaves doubled stars in corners over 1–3 hours.
- Using exact 3D celestial-pole rotation (`SO(3)`) + `(k1, k2, k3)` radial distortion achieves `< 0.2 px` median star alignment without manual control points.
- Some older/beta PTGui builds (e.g. PTGui 12 beta 3) hang silently on `-createproject` CLI calls. When stitching >120° multi-hour panoramas manually in PTGui GUI, export consistent 16-bit TIFFs, choose **Stereographic** or **Rectilinear** projection to keep meteor lines straight, and output **Individual layers only** (disable blending) before Sigma-clipping in Python/Siril.

## 8. Corner Star Stretching & Untracked 25s Star Trails
- **Symptom**: Top-left and top-right corners show 30–60 px radial streaks even when center Milky Way stars are sharp.
- **Root causes**:
  1. Warping an ultra-wide lens into pure rectilinear pinhole projection stretches corner stars radially by `sec²(θ) ≈ 2–3×`.
  2. Stacking sky frames across a wide time span (e.g., 45–50 minutes) sweeps stars across extreme corners where tiny radial distortion errors accumulate into long streaks.
  3. On high-resolution sensors (e.g., 61MP A7R4 at 14mm), single 25-second untracked exposures already bake ~20–25 px Earth-rotation trails + coma into celestial-equator corners.
- **Fixes**:
  1. Keep sky-background stacks tight (`16–20` consecutive frames, `< 8 min` span) in the lens's **native optical projection** using 2D cubic polynomial star-locking (`< 1 px` at 61MP even in extreme corners).
  2. For unavoidable single-frame 25s trails/coma in corners, run `scripts/polish_sky.py --round-corners` (overlapping-tile empirical-PSF flux-conserving Moffat star rounding, keeping the Milky Way core 100% raw-untouched).

## 9. Black Dots / Pockmarks After Star Reduction
- **Symptom**: Tiny 5×5 dark circular pits appear scattered across empty dark sky after star reduction.
- **Root cause**: Estimating the starless sky floor with morphological opening (`cv2.MORPH_OPEN`, which begins with a minimum filter) tracks the *minimum* noise pixel rather than the true sky mean. Subsequent erosion spreads single dark noise pixels into visible circular black holes.
- **Fix** (`scripts/polish_sky.py --star-reduce`): Estimate the starless sky/Milky Way surface with **iterative sigma-clipped local mean** (using negative residuals to estimate local noise σ) and gate star shrinking with a **strict star-only mask** so empty sky pixels remain 100% untouched and reduced stars never drop below the true local sky floor.

## 10. High-ISO Night Foreground: Detail Mush, Blown Shadow Noise & Magenta Clipping
- **Symptoms**: Smeared watercolor leaves/road texture, giant purple/red shadow blotches, isolated 2×2 blue hot pixels, and magenta cores on saturated flashlights/lanterns.
- **Root causes**:
  1. Clipping `max(raw - black_level, 0)` before denoising rectifies zero-mean read noise into a huge positive colored pedestal.
  2. Applying a single-scale `bilateralFilter` in crushed low-luminance Lab space destroys fine leaf/asphalt texture while missing medium-scale `15–40 px` chroma blotches.
  3. Saving intermediate linear shadows into `uint16` (only `0..30` integer levels in dark woods) and then stretching `8×+` blows up quantization noise.
  4. Applying WB multipliers (`B×2.1, R×2.5`) directly to saturated 14-bit raw highlights turns white light sources pink/magenta.
- **Fix** (`scripts/polish_foreground.py`): Keep `raw - black_level` **signed**, apply 3×3 + 5×5 cosmetic hot-pixel cluster removal, reconstruct saturated highlights toward neutral white before WB, run 3-scale luminance-guided opponent chroma denoising + multi-threaded signed `arcsinh`-Anscombe multi-regime NLM, and render stretched 16-bit outputs directly in `float32`.

## 11. White Fringe Along Treelines & Milky Washed-Out Foreground Shadows
- **Symptoms**: Bright ghostly gray/white edges along outer tree leaves and washed-out milky gray dark forests (`25–35/255`) sitting brighter than the night sky.
- **Root causes**:
  1. Semi-transparent leaf pixels in the foreground RAW contain leaked light from the foreground photo's original brighter sky (`I = α·Tree + (1-α)·OrigSky`). Compositing without color decontamination leaves a white fringe.
  2. Adding artificial brightness floors (`ambient_floor`), additive `starlight_fill`, or heavy canopy mist veils washes out dark silhouettes.
- **Fix** (`scripts/polish_foreground.py --mask`): Extrapolate pure solid interior canopy color (eroded inward ~110 px from the treeline) outward across the fringe and internal canopy gaps, clamping sky-leak pixels down to pure dark foliage (`decontaminate_treeline_fringe`). Harmonize unlit forest color temperature to the cool night sky via **pure multiplicative WB** with zero additive gray veil.

## 12. Top-Corner Magenta Cast vs. Real 557.7 nm Green Airglow
- **Top-corner magenta/purple cast**: After strong optical flat-fielding of ultra-wide lenses, slight amp glow or uneven R/B shadow pedestals in extreme corners can show up as a magenta corner tint. Fix cleanly with `scripts/polish_sky.py --fix-corner-cast` (fine `BORDER_REPLICATE` local sky surface + highlight-protected glow removal + dark-sky chromaticity alignment).
- **Low-horizon green glow**: Before trying to remove a soft greenish band above a dark horizon, check a single untouched source RAW — it is often authentic **557.7 nm atomic oxygen atmospheric airglow**, a sign of exceptionally dark, transparent skies.

## 13. Non-Linear Stretch Mismatch in Photoshop Layer Stacks
- Because `arcsinh(sky + meteors) ≠ arcsinh(sky) + arcsinh(meteors)`, stretching sky and meteors independently and adding them in Photoshop will NOT match a single-pass stretched composite (bright meteors over bright Milky Way cores will over-brighten or clip).
- **Fix** (`scripts/export_ps_layers.py`): Compute `PS_02_meteors_stretched = clip(stretch(sky + met) - stretch(sky), 0, 65535)`. Under Photoshop **Linear Dodge (Add)**, `PS_01 + PS_02` reproduces the composite within `< 0.6 / 65535`.

## 14. Missing EXIF & Manual Lens Metadata on Final JPEGs
- Siril, OpenCV, and Photoshop "Export As" often strip EXIF or record `0mm / f/0 / ----` for fully manual Cine/astro lenses.
- **Fix** (`scripts/finish_export.py`): Inject a standards-compliant TIFF/EXIF `APP1` segment directly into the JPEG marker stream without touching the entropy-coded image bitstream (**0% re-compression**, verified by pixel MD5), copying camera/exposure/date from a source RAW and filling exact manual lens specs (`LensMake`, `LensModel`, `FocalLength`, `FNumber`, `Artist`).
