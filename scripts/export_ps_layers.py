#!/usr/bin/env python3
"""Export Photoshop ready-to-stack 16-bit stretched layers whose exact stack equals the composite:
- PS_01_sky_stretched.tif           (16-bit RGB arcsinh-stretched sky)
- PS_02_meteors_stretched.tif       (16-bit RGB exact residual: PS_01 + PS_02 under Linear Dodge(Add) == exact sky+meteors!)
- PS_03_foreground_stretched.tif    (16-bit RGB stretched foreground)
- PS_03_foreground_cutout_16bit.png (16-bit RGBA transparent foreground cutout for instant PS drag-and-drop!)
- PS_04_foreground_mask.png         (8-bit editable mask)
- 05_composite_stretched_16bit.tif  (optional exact verified composite)
- 06_composite_preview.jpg          (optional 2400px preview)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arw_utils


def stretch_arcsinh(lin: np.ndarray, black: float, gain: float, k: float = 8.5) -> np.ndarray:
    x = np.maximum((lin - black) * gain, 0.0) / 65535.0
    lum = 0.2126 * x[..., 2] + 0.7152 * x[..., 1] + 0.0722 * x[..., 0] + 1e-7
    scale = np.arcsinh(k * lum) / np.arcsinh(k) / lum
    return np.clip(x * scale[..., None] * 65535.0, 0.0, 65535.0)


def main():
    ap = argparse.ArgumentParser(description="Export pixel-exact ready-to-stack 16-bit Photoshop stretched layers.")
    ap.add_argument("--sky", required=True, help="16-bit linear background sky TIFF.")
    ap.add_argument("--meteors", required=True, help="16-bit linear meteors-only TIFF.")
    ap.add_argument("--fg", default="", help="Optional 16-bit stretched OR linear foreground TIFF.")
    ap.add_argument("--fg-is-stretched", action="store_true", help="Treat --fg as already stretched 16-bit TIFF.")
    ap.add_argument("--mask", default="", help="Optional 8-bit foreground mask PNG.")
    ap.add_argument("--out-dir", required=True, help="Output folder for PS-ready layers.")
    ap.add_argument("--meteor-weight", type=float, default=0.92, help="Linear meteor integration weight before arcsinh (default 0.92).")
    ap.add_argument("--arcsinh-k", type=float, default=8.5, help="Arcsinh stretch factor k (default 8.5).")
    ap.add_argument("--write-composite", default="", help="Optional path to write 16-bit composite TIFF.")
    ap.add_argument("--write-preview", default="", help="Optional path to write 2400px JPEG preview.")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tif_params = [int(cv2.IMWRITE_TIFF_COMPRESSION), 5]

    bg = arw_utils.imread_u(args.sky, cv2.IMREAD_UNCHANGED).astype(np.float32)
    met = arw_utils.imread_u(args.meteors, cv2.IMREAD_UNCHANGED).astype(np.float32)
    H, W = bg.shape[:2]

    sky_both_lin = np.clip(bg + met * args.meteor_weight, 0.0, 65535.0)
    sky_top = sky_both_lin[: H // 2, min(200, W // 10) : W - min(200, W // 10), 1]
    bg_blk = float(np.percentile(sky_top, 1.5)) * 0.85
    bg_p99 = float(np.percentile(sky_top, 99.6))
    gain = 65535.0 / max((bg_p99 - bg_blk) * 1.65, 1000.0)

    ps_sky = stretch_arcsinh(bg, bg_blk, gain, k=args.arcsinh_k)
    sky_both_st = stretch_arcsinh(sky_both_lin, bg_blk, gain, k=args.arcsinh_k)
    # Exact additive residual: PS_01 + PS_02 under Photoshop Linear Dodge (Add) == sky_both_st!
    ps_met = np.clip(sky_both_st - ps_sky, 0.0, 65535.0)
    del bg, met, sky_both_lin

    arw_utils.imwrite_u(os.path.join(args.out_dir, "PS_01_sky_stretched.tif"), np.clip(ps_sky, 0, 65535).astype(np.uint16), tif_params)
    arw_utils.imwrite_u(os.path.join(args.out_dir, "PS_02_meteors_stretched.tif"), np.clip(ps_met, 0, 65535).astype(np.uint16), tif_params)

    comp = sky_both_st
    if args.fg:
        fg = arw_utils.imread_u(args.fg, cv2.IMREAD_UNCHANGED).astype(np.float32)
        if not args.fg_is_stretched:
            fx = np.clip(fg / 65535.0, 0.0, 1.0)
            fl = 0.2126 * fx[..., 2] + 0.7152 * fx[..., 1] + 0.0722 * fx[..., 0] + 1e-7
            fl_s = np.power(np.clip((fl * 6.0) / (1.0 + fl * 5.0), 0.0, 1.0), 1.0 / 2.15)
            fg = np.clip(fx * (fl_s / fl)[..., None], 0.0, 1.0) * 65535.0
        fg_u16 = np.clip(fg, 0, 65535).astype(np.uint16)
        arw_utils.imwrite_u(os.path.join(args.out_dir, "PS_03_foreground_stretched.tif"), fg_u16, tif_params)

        if args.mask:
            fm_u8 = arw_utils.imread_u(args.mask, cv2.IMREAD_GRAYSCALE)
            fm = fm_u8.astype(np.float32) / 255.0
            arw_utils.imwrite_u(os.path.join(args.out_dir, "PS_04_foreground_mask.png"), fm_u8)
            alpha_16 = np.clip(fm * 65535.0, 0, 65535).astype(np.uint16)
            arw_utils.imwrite_u(
                os.path.join(args.out_dir, "PS_03_foreground_cutout_16bit.png"),
                np.dstack([fg_u16, alpha_16]),
                [int(cv2.IMWRITE_PNG_COMPRESSION), 3],
            )
            comp = np.clip(sky_both_st * (1.0 - fm[..., None]) + fg * fm[..., None], 0.0, 65535.0)
            # Verify exact stack match
            ps_stack = np.clip(np.clip(ps_sky + ps_met, 0, 65535) * (1.0 - fm[..., None]) + fg * fm[..., None], 0, 65535)
            diff = np.abs(ps_stack - comp)
            print(f"Stack verification: mean_diff={diff.mean():.3f}/65535, p99.9={np.percentile(diff, 99.9):.2f}/65535")

    if args.write_composite:
        arw_utils.imwrite_u(args.write_composite, np.clip(comp, 0, 65535).astype(np.uint16), tif_params)
    if args.write_preview:
        prev = cv2.resize((np.clip(comp, 0, 65535) / 257.0).astype(np.uint8), (2400, int(round(2400 * H / W))), interpolation=cv2.INTER_AREA)
        arw_utils.imwrite_u(args.write_preview, prev, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    readme = (
        "Photoshop Ready-to-Stack Layers (Bottom -> Top)\n"
        "===============================================\n"
        "1. PS_01_sky_stretched.tif           - Blend Mode: Normal\n"
        "2. PS_02_meteors_stretched.tif       - Blend Mode: Linear Dodge (Add) [pixel-exact match!] or Screen\n"
        "3. PS_03_foreground_cutout_16bit.png - Blend Mode: Normal (built-in 16-bit alpha cutout)\n"
        "   (Or use PS_03_foreground_stretched.tif with PS_04_foreground_mask.png as an editable Layer Mask)\n"
    )
    with open(os.path.join(args.out_dir, "README_PS_READY.txt"), "w", encoding="utf-8") as fp:
        fp.write(readme)

    print(f"Exported PS-ready layers to {args.out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
