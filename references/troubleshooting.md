# Troubleshooting & Engineering Lessons

Hard-won pitfalls encountered while processing multi-hour untracked Sony A7R4 (61MP + Samyang 14mm T3.1) and ZV-E10 II (26MP + FE 35/55mm) meteor shower RAW sets.

## 1. Windows Non-ASCII / Chinese Paths in OpenCV
- `cv2.imread()` and `cv2.imwrite()` fail silently on Windows when paths contain Chinese or non-ASCII characters.
- **Fix**: Always use `np.fromfile(path, np.uint8)` + `cv2.imdecode(...)` for reading, and `cv2.imencode(ext, img, params)` + `buf.tofile(path)` for writing. This supports 16-bit 3-channel RGB TIFFs natively.

## 2. Siril 1.4 CLI Script Pitfalls
- **Quoted `-out="..."` fails**: In `.ssf` scripts, `convert seq -debayer -out="D:/path/out"` treats quotes literally inside the folder name.
  - **Fix**: Use `cd "<forward_slash_dir>"` and unquoted relative `convert seq -debayer -out=out`.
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
