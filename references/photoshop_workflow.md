# Photoshop & Lightroom Finishing Guide

Once `render_16bit_layers.py` finishes, open the layered 16-bit linear TIFFs in **Photoshop** (or pre-balance in **Lightroom / Camera Raw**).

## Recommended Layer Stack (Bottom → Top)

1. **`01_background_sky_16bit_linear.tif`** (Normal, 100%)
   - Convert to a Smart Object and apply **Camera Raw Filter**.
   - Stretch exposure, highlights/whites, blacks, and clarity gently to bring out the Milky Way dust lanes, Andromeda (M31), or Pleiades (M45) reflection nebulosity.
   - Apply subtle background gradient removal or color-cast cleanup if light pollution/airglow is present.

2. **`02_meteors_only_16bit_linear.tif`** (**Linear Dodge (Add)** or **Screen** / **Lighten**)
   - Pure linear meteors on pure black — zero background noise added!
   - Add a clipped **Curves** or **Exposure** adjustment layer to tune overall meteor brightness.
   - Add a clipped **Vibrance / Saturation** adjustment layer to bring out authentic emerald-green, gold, and magenta ionization colors.
   - Attach a layer mask if you want to selectively hide a faint overlapping track or stray short glint with a soft black brush.

3. **`03_foreground_ridge_16bit_linear.tif`** (Normal, 100%, with **`04_foreground_mask.png`** loaded as Layer Mask)
   - Keep as a silhouette for classic dark-sky drama, or lift shadows gently and apply denoise if foreground detail was exposed.
   - If you observe a tiny 1 px halo along the ridge, contract or feather the layer mask slightly (1–2 px).

## Tips for Printing & Web Export
- Keep the working master in **16-bit PSD/PSB** (`sRGB` or `ProPhoto RGB`).
- For web/social sharing, downscale cleanly (e.g., 2400–3840 px wide) with slight output sharpening and convert profile to **sRGB** before saving JPEG/PNG.
- For faint meteors across bright Milky Way cores, **Linear Dodge (Add)** preserves smooth luminous falloff better than hard **Lighten**.
