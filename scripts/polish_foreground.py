#!/usr/bin/env python3
"""High-detail single-frame night foreground RAW processor & treeline color decontaminator:
- Signed black-level subtraction (no zero-clipping noise bias before denoising!)
- 3x3 + 5x5 cosmetic hot/cold pixel cluster rejection (eliminates demosaiced 2x2 Bayer hot pixels!)
- White-preserving RAW highlight reconstruction (zero magenta core on saturated flashlights/lanterns!)
- 3-scale luminance-guided opponent chroma denoising (wipes out high-ISO purple/green shadow blotches!)
- Multi-threaded signed arcsinh-Anscombe multi-regime NLM (preserves crisp leaf/bark/road micro-detail!)
- Treeline foreground color decontamination (removes bright original-sky white fringe on outer leaves!)
- Direct float32 -> 16-bit stretched rendering (zero intermediate uint16 shadow quantization!)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arw_utils


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k)


def decode_single_raw_siril(raw_path: str, siril_bin: str) -> np.ndarray:
    tmp = tempfile.mkdtemp(prefix="mse_fg_")
    try:
        in_d = os.path.join(tmp, "in")
        out_d = os.path.join(tmp, "out")
        os.makedirs(in_d, exist_ok=True)
        os.makedirs(out_d, exist_ok=True)
        ext = os.path.splitext(raw_path)[1]
        shutil.copyfile(raw_path, os.path.join(in_d, "fg" + ext))
        ssf = os.path.join(tmp, "dec.ssf")
        with open(ssf, "w", encoding="utf-8") as fp:
            fp.write("requires 1.2.0\nset16bits\n")
            fp.write(f'cd "{arw_utils.ssf_path(in_d)}"\n')
            fp.write("convert seq -debayer -out=../out\n")
            fp.write(f'cd "{arw_utils.ssf_path(out_d)}"\n')
            fp.write("load seq_00001\nsavetif fg\n")
        proc = subprocess.run([siril_bin, "-s", ssf], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Siril decode failed: {proc.stderr[-500:]}")
        raw = arw_utils.imread_u(os.path.join(out_d, "fg.tif"), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError("Failed to load Siril decoded fg.tif")
        return raw.astype(np.float32)
    finally:
        arw_utils.safe_rmtree(tmp)


def denoise_night_foreground_raw(
    raw_f: np.ndarray,
    black_level: float = 512.0,
    wb_bgr: tuple[float, float, float] = (2.05, 1.00, 2.38),
    sat_level: float = 14800.0,
    preset: str = "crisp",
) -> np.ndarray:
    """High-detail signed linear RAW denoiser returning clean float32 linear BGR (WB ADU scale)."""
    rs = raw_f - float(black_level)
    H, W = rs.shape[:2]

    # 1. Cosmetic 3x3 + 5x5 hot/cold pixel rejection (protects bright light cores!)
    for c in range(3):
        ch = rs[..., c]
        m3 = cv2.medianBlur(ch, 3)
        ch = np.where((np.abs(ch - m3) > 70.0) & (m3 < 2500.0), m3, ch)
        m5 = cv2.medianBlur(ch, 5)
        rs[..., c] = np.where(((ch - m5) > 95.0) & (m5 < 1500.0), m5, ch)

    # 2. White-preserving RAW highlight reconstruction + WB
    wb_arr = np.array(wb_bgr, dtype=np.float32)
    wb = rs * wb_arr[None, None, :]
    raw_max = np.maximum(rs, 0.0).max(axis=2)
    clip_w = np.clip((raw_max - 0.62 * sat_level) / max(0.28 * sat_level, 1.0), 0.0, 1.0)
    wb = wb * (1.0 - clip_w[..., None]) + wb.max(axis=2, keepdims=True) * clip_w[..., None]
    del rs, raw_max, clip_w

    # 3. Signed Opponent Decomposition + 3-scale luminance-guided chroma denoising
    B, G, R = wb[..., 0], wb[..., 1], wb[..., 2]
    Y = (0.2126 * R + 0.7152 * G + 0.0722 * B).astype(np.float32)
    Cb = (B - Y).astype(np.float32)
    Cr = (R - Y).astype(np.float32)
    del wb, B, G, R

    guide = np.arcsinh(np.maximum(Y, 0.0) / 80.0).astype(np.float32)
    Cb_d = guided_filter_gray(guide, Cb, r=4, eps=0.015)
    Cr_d = guided_filter_gray(guide, Cr, r=4, eps=0.015)
    Cb_m = guided_filter_gray(guide, Cb_d, r=14, eps=0.025)
    Cr_m = guided_filter_gray(guide, Cr_d, r=14, eps=0.025)
    g_h = cv2.resize(guide, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    Cb_l = cv2.resize(guided_filter_gray(g_h, cv2.resize(Cb_m, (W // 2, H // 2), interpolation=cv2.INTER_AREA), r=20, eps=0.04), (W, H), interpolation=cv2.INTER_LINEAR)
    Cr_l = cv2.resize(guided_filter_gray(g_h, cv2.resize(Cr_m, (W // 2, H // 2), interpolation=cv2.INTER_AREA), r=20, eps=0.04), (W, H), interpolation=cv2.INTER_LINEAR)
    del Cb, Cr, guide, g_h

    Y_s = cv2.GaussianBlur(Y, (0, 0), 3.0)
    w_mid = np.clip(1.0 - (Y_s - 90.0) / 220.0, 0.35, 1.0)
    w_deep = np.clip(1.0 - (Y_s - 20.0) / 70.0, 0.0, 1.0)
    Cb_clean = Cb_d * (1.0 - w_mid) + (Cb_m * (1.0 - w_deep) + Cb_l * w_deep) * w_mid
    Cr_clean = Cr_d * (1.0 - w_mid) + (Cr_m * (1.0 - w_deep) + Cr_l * w_deep) * w_mid
    del Cb_d, Cr_d, Cb_m, Cr_m, Cb_l, Cr_l, w_mid, w_deep

    sat_keep = np.clip((Y_s - 5.0) / 30.0, 0.18, 1.0)
    Cb_clean *= sat_keep
    Cr_clean *= sat_keep
    del sat_keep

    # 4. Multi-threaded signed arcsinh-Anscombe NLM (preserves crisp leaf/bark/road micro-detail!)
    h_crisp, h_med, h_dark = (3.2, 6.0, 10.0) if preset == "crisp" else (6.5, 11.0, 17.0)
    z = np.arcsinh(Y / 65.0).astype(np.float32)
    z_min, z_max = -1.0, 4.2
    z_u8 = np.clip((z - z_min) / (z_max - z_min) * 255.0, 0.0, 255.0).astype(np.uint8)

    strips = []
    y0 = 0
    while y0 < H:
        y1 = min(H, y0 + 512)
        strips.append((y0, y1, max(0, y0 - 32), min(H, y1 + 32)))
        y0 = y1

    nlm_c = np.empty((H, W), dtype=np.float32)
    nlm_m = np.empty((H, W), dtype=np.float32)
    nlm_d = np.empty((H, W), dtype=np.float32)

    def _run(args):
        a0, a1, p0, p1 = args
        patch = z_u8[p0:p1, :]
        oy0 = a0 - p0
        oy1 = oy0 + (a1 - a0)
        nlm_c[a0:a1, :] = cv2.fastNlMeansDenoising(patch, None, h=h_crisp, templateWindowSize=7, searchWindowSize=21)[oy0:oy1, :]
        nlm_m[a0:a1, :] = cv2.fastNlMeansDenoising(patch, None, h=h_med, templateWindowSize=7, searchWindowSize=21)[oy0:oy1, :]
        nlm_d[a0:a1, :] = cv2.fastNlMeansDenoising(patch, None, h=h_dark, templateWindowSize=7, searchWindowSize=21)[oy0:oy1, :]

    with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 8, len(strips))) as ex:
        list(ex.map(_run, strips))
    del z_u8

    w_dark = np.clip(1.0 - (Y_s - 12.0) / 30.0, 0.0, 1.0)
    w_med = np.clip(1.0 - (Y_s - 55.0) / 100.0, 0.0, 1.0)
    w_hl = np.clip((Y_s - 1200.0) / 800.0, 0.0, 1.0)
    z_den = nlm_c * (1.0 - w_med) + (nlm_m * (1.0 - w_dark) + nlm_d * w_dark) * w_med
    del nlm_c, nlm_m, nlm_d, w_dark, w_med, Y_s

    z_clean = (z_den * ((z_max - z_min) / 255.0) + z_min) * (1.0 - w_hl) + z * w_hl
    Y_clean = np.maximum(65.0 * np.sinh(z_clean), 0.0).astype(np.float32)
    del z_den, z, z_clean, Y

    # Gentle edge-aware micro-contrast ONLY on lit details (zero dark-shadow noise boost)
    Y_b1 = cv2.GaussianBlur(Y_clean, (0, 0), 1.0)
    Y_b2 = cv2.GaussianBlur(Y_clean, (0, 0), 2.8)
    det_w = np.clip((Y_clean - 28.0) / 85.0, 0.0, 1.0) * (1.0 - w_hl)
    Y_clean = np.maximum(Y_clean + det_w * (0.28 * (Y_clean - Y_b1) + 0.14 * (Y_clean - Y_b2)), 0.0)

    R_c = Y_clean + Cr_clean
    B_c = Y_clean + Cb_clean
    G_c = (Y_clean - 0.2126 * R_c - 0.0722 * B_c) / 0.7152
    return np.maximum(np.stack([B_c, G_c, R_c], axis=-1), 0.0).astype(np.float32)


def decontaminate_treeline_fringe(fg_lin: np.ndarray, fm: np.ndarray, erode_radius_px: int = 110) -> np.ndarray:
    """Eliminate bright original-sky white/gray fringe along semi-transparent treeline edges & upper canopy holes."""
    H, W = fm.shape
    k = erode_radius_px * 2 + 1
    sure_in = cv2.erode((fm > 0.96).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    sw, sh = max(32, W // 4), max(32, H // 4)
    si_s = cv2.resize(sure_in, (sw, sh), interpolation=cv2.INTER_AREA)
    fg_s = cv2.resize(fg_lin * sure_in[..., None], (sw, sh), interpolation=cv2.INTER_AREA)
    for sig in (6.0, 14.0, 26.0):
        fg_s = cv2.GaussianBlur(fg_s, (0, 0), sig)
        si_s = cv2.GaussianBlur(si_s, (0, 0), sig)
    fg_ref = cv2.resize(fg_s / np.maximum(si_s[..., None], 1e-4), (W, H), interpolation=cv2.INTER_LINEAR)
    fringe_w = 1.0 - cv2.GaussianBlur(sure_in, (0, 0), 12.0)
    fg_clamped = np.minimum(fg_lin, fg_ref * 1.06)
    return fg_lin * (1.0 - fringe_w[..., None]) + fg_clamped * fringe_w[..., None]


def render_crisp_night_foreground(
    fg_lin: np.ndarray,
    exposure_div: float = 13725.0,
    cool_unlit: bool = True,
) -> np.ndarray:
    """Direct float32 -> 16-bit stretched night foreground with deep non-milky shadows & optional cool-night WB."""
    H, W = fg_lin.shape[:2]
    x = fg_lin / float(exposure_div)
    lum = 0.2126 * x[..., 2] + 0.7152 * x[..., 1] + 0.0722 * x[..., 0] + 1e-7
    lum_m = (lum * 1.28) / (1.0 + lum * 0.92)
    lum_s = np.power(np.clip(lum_m, 0.0, 1.0), 1.0 / 2.10)
    toe = np.clip(lum_s / 0.18, 0.0, 1.0)
    toe = toe * toe * (3.0 - 2.0 * toe)
    lum_crisp = lum_s * (0.52 + 0.48 * toe)
    fg_st = np.clip(x * (lum_crisp / lum)[..., None], 0.0, 1.0)

    if cool_unlit:
        fg_l = 0.2126 * fg_st[..., 2] + 0.7152 * fg_st[..., 1] + 0.0722 * fg_st[..., 0]
        fg_l_env = cv2.resize(
            cv2.GaussianBlur(cv2.resize(fg_l, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 12.0),
            (W, H),
            interpolation=cv2.INTER_LINEAR,
        )
        w_lit = np.clip((fg_l_env - 0.065) / 0.10, 0.0, 1.0).astype(np.float32)
        w_unlit = 1.0 - w_lit
        cool_g = np.array([1.14, 1.00, 0.88], dtype=np.float32)
        lit_g = np.array([1.03, 1.00, 0.98], dtype=np.float32)
        fg_st = np.clip(fg_st * (cool_g[None, None, :] * w_unlit[..., None] + lit_g[None, None, :] * w_lit[..., None]), 0.0, 1.0)
    return np.clip(fg_st * 65535.0, 0.0, 65535.0)


def main():
    ap = argparse.ArgumentParser(description="High-detail night foreground RAW denoiser & treeline fringe decontaminator.")
    ap.add_argument("--raw", default="", help="Input foreground RAW (.ARW/.DNG) decoded via Siril.")
    ap.add_argument("--linear-tif", default="", help="Alternative: already-denoised 16-bit linear foreground TIFF.")
    ap.add_argument("--siril", default="siril-cli", help="Path to siril-cli executable.")
    ap.add_argument("--mask", default="", help="Optional 8-bit foreground mask PNG for treeline decontamination & RGBA cutout.")
    ap.add_argument("--shift-down", type=int, default=0, help="Optional vertical downward shift in px before saving.")
    ap.add_argument("--black-level", type=float, default=512.0, help="RAW sensor black level (default 512 for Sony ARW).")
    ap.add_argument("--wb-bgr", type=float, nargs=3, default=[2.05, 1.00, 2.38], help="Linear WB multipliers (B G R).")
    ap.add_argument("--preset", choices=["crisp", "balanced"], default="crisp", help="Denoise preset: crisp (keeps fine grain/detail) or balanced.")
    ap.add_argument("--decontam-radius", type=int, default=110, help="Inward erosion radius (px) for treeline color decontamination.")
    ap.add_argument("--exposure-div", type=float, default=3050.0, help="Raw ADU divisor for stretched night tone curve (lower = brighter).")
    ap.add_argument("--no-cool-unlit", action="store_true", help="Disable pure-multiplicative cool-night harmonization on unlit shadows.")
    ap.add_argument("--out-linear", default="", help="Optional output path for 16-bit linear denoised foreground TIFF.")
    ap.add_argument("--out-stretched", default="", help="Optional output path for 16-bit stretched foreground TIFF.")
    ap.add_argument("--out-rgba", default="", help="Optional output path for 16-bit RGBA transparent cutout PNG (requires --mask).")
    args = ap.parse_args()

    t0 = time.time()
    tif_params = [int(cv2.IMWRITE_TIFF_COMPRESSION), 5]

    if args.raw:
        print(f"Decoding {args.raw} via Siril...")
        raw_f = decode_single_raw_siril(args.raw, args.siril)
        print(f"Denoising foreground (preset={args.preset})...")
        fg_lin = denoise_night_foreground_raw(raw_f, args.black_level, tuple(args.wb_bgr), preset=args.preset)
        lin_scale = 4.5
        if args.shift_down > 0:
            H, W = fg_lin.shape[:2]
            shifted = np.zeros_like(fg_lin)
            shifted[args.shift_down :] = fg_lin[: H - args.shift_down]
            fg_lin = shifted
        fg_lin_16 = fg_lin * lin_scale
    elif args.linear_tif:
        fg_lin_16 = arw_utils.imread_u(args.linear_tif, cv2.IMREAD_UNCHANGED).astype(np.float32)
        lin_scale = 4.5
    else:
        raise ValueError("Specify either --raw or --linear-tif")

    fm = None
    if args.mask:
        fm_u8 = arw_utils.imread_u(args.mask, cv2.IMREAD_GRAYSCALE)
        if fm_u8 is not None:
            fm = fm_u8.astype(np.float32) / 255.0
            print(f"Decontaminating treeline fringe (radius={args.decontam_radius}px)...")
            fg_lin_16 = decontaminate_treeline_fringe(fg_lin_16, fm, erode_radius_px=args.decontam_radius)

    if args.out_linear:
        arw_utils.imwrite_u(args.out_linear, np.clip(fg_lin_16, 0, 65535).astype(np.uint16), tif_params)
        print(f"Saved linear TIFF: {args.out_linear}")

    if args.out_stretched or args.out_rgba:
        fg_st = render_crisp_night_foreground(
            fg_lin_16,
            exposure_div=lin_scale * args.exposure_div,
            cool_unlit=not args.no_cool_unlit,
        )
        fg_u16 = np.clip(fg_st, 0, 65535).astype(np.uint16)
        if args.out_stretched:
            arw_utils.imwrite_u(args.out_stretched, fg_u16, tif_params)
            print(f"Saved stretched TIFF: {args.out_stretched}")
        if args.out_rgba:
            if fm is None:
                raise ValueError("--out-rgba requires --mask")
            alpha_16 = np.clip(fm * 65535.0, 0, 65535).astype(np.uint16)
            arw_utils.imwrite_u(args.out_rgba, np.dstack([fg_u16, alpha_16]), [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            print(f"Saved 16-bit RGBA PNG: {args.out_rgba}")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
