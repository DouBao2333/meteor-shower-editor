#!/usr/bin/env python3
"""Optical sky polish toolkit for astrophotography & meteor shower skies:
1. --flat-field       Quadratic + Gaussian-RBF multiplicative optical flat-fielding (fixes ultra-wide corner vignetting)
2. --round-corners    Spatially-varying empirical-PSF flux-conserving Moffat star rounding (fixes untracked 20-30s corner trails/coma)
3. --star-reduce      Zero-black-dot dual-scale astro star reduction (sigma-clipped local mean + strict star mask; zero pockmarks!)
4. --fix-corner-cast  Localized top-left & top-right magenta/amp-glow color-cast neutralizer (works on 8-bit JPG or 16-bit TIFF!)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arw_utils


def apply_rbf_flat_field(
    bg_lin: np.ndarray,
    fg_mask: np.ndarray | None = None,
    mw_x_top: float | None = None,
    mw_slope: float = -0.30,
    mw_half_width: float = 1650.0,
    strength: float = 0.92,
    max_gain: float = 2.85,
    surf_floor: float = 22.0,
) -> np.ndarray:
    """Fit 2D quadratic + Gaussian-RBF residual optical flat-field on off-Milky-Way sky tiles."""
    H, W = bg_lin.shape[:2]
    step = max(80, W // 60)
    cell = int(step * 1.5)
    sw_f, sh_f = max(32, W // 16), max(32, H // 16)

    samples_xy, samples_rgb = [], []
    for y0 in range(0, H - cell + 1, step):
        yc = y0 + cell * 0.5
        for x0 in range(0, W - cell + 1, step):
            xc = x0 + cell * 0.5
            if fg_mask is not None and fg_mask[y0 : y0 + cell, x0 : x0 + cell].max() > 0.04:
                continue
            if mw_x_top is not None:
                x_mw = mw_x_top + mw_slope * yc
                if abs(xc - x_mw) < mw_half_width:
                    continue
            sub = bg_lin[y0 : y0 + cell, x0 : x0 + cell]
            if (sub.max(axis=2) < 8.0).mean() > 0.05:
                continue
            samples_xy.append((xc, yc))
            samples_rgb.append([float(np.percentile(sub[..., c], 20)) for c in range(3)])

    if len(samples_xy) < 20:
        raise RuntimeError(f"Too few pure sky tiles ({len(samples_xy)}) for flat-field fitting.")

    pts = np.array(samples_xy, dtype=np.float64)
    vals = np.array(samples_rgb, dtype=np.float64)
    cx0, cy0 = W * 0.5, H * 0.5
    rad_norm = float(np.hypot(cx0, cy0))
    xn = (pts[:, 0] - cx0) / rad_norm
    yn = (pts[:, 1] - cy0) / rad_norm
    A = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])

    gy, gx = np.mgrid[0:sh_f, 0:sw_f].astype(np.float64)
    gxn = ((gx + 0.5) * (W / sw_f) - cx0) / rad_norm
    gyn = ((gy + 0.5) * (H / sh_f) - cy0) / rad_norm
    flat_small = np.zeros((sh_f, sw_f, 3), dtype=np.float32)

    sig_g = max(8.0, sw_f / 18.0)
    for c in range(3):
        coef, _, _, _ = np.linalg.lstsq(A, vals[:, c], rcond=None)
        resid = vals[:, c] - A @ coef
        num_g = np.zeros((sh_f, sw_f), dtype=np.float32)
        den_g = np.zeros((sh_f, sw_f), dtype=np.float32)
        for (xc, yc), rv in zip(pts, resid):
            ix = int(np.clip(xc / W * sw_f, 0, sw_f - 1))
            iy = int(np.clip(yc / H * sh_f, 0, sh_f - 1))
            num_g[iy, ix] += float(rv)
            den_g[iy, ix] += 1.0
        num_s = cv2.GaussianBlur(num_g, (0, 0), sig_g, borderType=cv2.BORDER_REPLICATE)
        den_s = cv2.GaussianBlur(den_g, (0, 0), sig_g, borderType=cv2.BORDER_REPLICATE)
        conf = np.clip(den_s / (den_s.max() * 0.15 + 1e-6), 0.0, 1.0)
        res_surf = (num_s / np.maximum(den_s, 1e-6)) * conf
        base_surf = (
            coef[0] + coef[1] * gxn + coef[2] * gyn
            + coef[3] * gxn * gxn + coef[4] * gxn * gyn + coef[5] * gyn * gyn
        )
        surf = np.maximum(base_surf + res_surf, surf_floor)
        ref_lvl = float(np.percentile(vals[:, c], 70))
        gain_c = 1.0 + strength * (ref_lvl / surf - 1.0)
        gain_c = cv2.GaussianBlur(
            np.clip(gain_c, 0.85, max_gain).astype(np.float32),
            (0, 0),
            6.0,
            borderType=cv2.BORDER_REPLICATE,
        )
        flat_small[..., c] = gain_c
        print(f"  flat ch{c}: ref={ref_lvl:.1f} | TL={gain_c[1,1]:.2f}x | TR={gain_c[1,-2]:.2f}x")

    flat_gain = cv2.resize(flat_small, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.clip(bg_lin * flat_gain, 0.0, 65535.0)

    # Star-protected chroma smoothing ONLY in heavily boosted extreme corners (gain > 1.4x)
    g_boost = flat_gain.mean(axis=2)
    corner_w = np.clip((g_boost - 1.40) / 0.95, 0.0, 1.0).astype(np.float32)
    if corner_w.max() > 0.01:
        Y_b = 0.2126 * out[..., 2] + 0.7152 * out[..., 1] + 0.0722 * out[..., 0]
        med_y = float(np.median(Y_b[: H // 2]))
        star_prot = np.clip(1.0 - (Y_b - med_y * 2.0) / max(med_y * 1.5, 80.0), 0.0, 1.0)
        cw = (corner_w * star_prot * 0.72).astype(np.float32)
        Cb = out[..., 0] - Y_b
        Cr = out[..., 2] - Y_b
        Cb_f = Cb * (1.0 - cw) + cv2.GaussianBlur(Cb, (0, 0), 3.5) * cw
        Cr_f = Cr * (1.0 - cw) + cv2.GaussianBlur(Cr, (0, 0), 3.5) * cw
        R_f = Y_b + Cr_f
        B_f = Y_b + Cb_f
        G_f = (Y_b - 0.2126 * R_f - 0.0722 * B_f) / 0.7152
        out = np.clip(np.stack([B_f, G_f, R_f], axis=-1), 0.0, 65535.0)
    return out


def _measure_psf_tile(lum_pos: np.ndarray, lum_mad: float, ksize: int = 51):
    h, w = lum_pos.shape
    r = ksize // 2
    sm = cv2.GaussianBlur(lum_pos, (0, 0), 2.0)
    dil = cv2.dilate(sm, np.ones((25, 25), np.uint8))
    ys, xs = np.where((sm == dil) & (sm > max(55.0, 6.0 * lum_mad)))
    order = np.argsort(-sm[ys, xs])
    patches = []
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if y < r + 4 or x < r + 4 or y >= h - r - 4 or x >= w - r - 4:
            continue
        p = lum_pos[y - r : y + r + 1, x - r : x + r + 1].copy()
        if p.max() < 85.0 or p.max() > 45000.0:
            continue
        p = np.maximum(p - float(np.percentile(p, 25)), 0.0)
        s = float(p.sum())
        if s <= 0:
            continue
        yy, xx = np.mgrid[0:ksize, 0:ksize]
        cx = float((p * xx).sum() / s)
        cy = float((p * yy).sum() / s)
        M = np.array([[1.0, 0.0, r - cx], [0.0, 1.0, r - cy]], dtype=np.float32)
        pa = cv2.warpAffine(p, M, (ksize, ksize), flags=cv2.INTER_LINEAR)
        patches.append(pa / (pa.sum() + 1e-6))
        if len(patches) >= 28:
            break
    if len(patches) < 5:
        return None, 1.0
    psf = np.median(np.stack(patches, axis=0), axis=0).astype(np.float32)
    psf = np.maximum(psf - float(np.percentile(psf, 65)), 0.0)
    bw = (psf > psf.max() * 0.03).astype(np.uint8)
    _, lbl, _, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    cl = int(lbl[r, r])
    if cl > 0:
        psf *= cv2.GaussianBlur((lbl == cl).astype(np.float32), (5, 5), 1.2)
    psf /= float(psf.sum()) + 1e-12
    yy, xx = np.mgrid[0:ksize, 0:ksize]
    dx = xx - r
    dy = yy - r
    eig = np.linalg.eigvalsh(
        np.array([[(psf * dx * dx).sum(), (psf * dx * dy).sum()], [(psf * dx * dy).sum(), (psf * dy * dy).sum()]])
    )
    elong = math.sqrt(max(eig[1], 1e-4) / max(eig[0], 1e-4))
    return psf, elong


def round_corner_stars_moffat(
    bg_lin: np.ndarray,
    fg_mask: np.ndarray | None = None,
    mw_x_top: float | None = None,
    mw_slope: float = -0.30,
    mw_half_width: float = 1450.0,
    elong_lo: float = 1.36,
    elong_hi: float = 1.72,
    tile_size: int = 960,
    beta: float = 2.25,
) -> np.ndarray:
    """Spatially-varying overlapping-tile flux-conserving Moffat star rounding on 16-bit linear sky."""
    H, W = bg_lin.shape[:2]
    step = tile_size // 2
    y_limit = int(H * 0.65) if fg_mask is not None else H

    # Smooth starless sky background estimate
    s4 = cv2.resize(bg_lin, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    op4 = np.empty_like(s4)
    for c in range(3):
        op4[..., c] = cv2.morphologyEx(s4[..., c], cv2.MORPH_OPEN, ker)
    sky_bg = cv2.resize(cv2.GaussianBlur(op4, (0, 0), 9.0), (W, H), interpolation=cv2.INTER_LINEAR)
    for c in range(3):
        diff_c = bg_lin[: min(H, 3000), : min(W, 3000), c] - sky_bg[: min(H, 3000), : min(W, 3000), c]
        sky_bg[..., c] += float(np.percentile(diff_c, 26))
    del s4, op4

    resid_full = bg_lin - sky_bg
    lum_full = (0.2126 * resid_full[..., 2] + 0.7152 * resid_full[..., 1] + 0.0722 * resid_full[..., 0]).astype(np.float32)

    round_accum = np.zeros((H, W, 3), dtype=np.float32)
    weight_accum = np.zeros((H, W), dtype=np.float32)
    rng = np.random.default_rng(2026)

    def tile_win(x0, y0, x1, y1):
        th, tw = y1 - y0, x1 - x0
        wy = np.ones(th, dtype=np.float32)
        wx = np.ones(tw, dtype=np.float32)
        ramp = step // 2
        if y0 > 0:
            wy[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        if y1 < y_limit:
            wy[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        if x0 > 0:
            wx[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        if x1 < W:
            wx[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        wy = 0.5 - 0.5 * np.cos(np.pi * wy)
        wx = 0.5 - 0.5 * np.cos(np.pi * wx)
        return np.outer(wy, wx)

    n_fixed = 0
    for y0 in range(0, y_limit - tile_size + step, step):
        y1 = min(H, y0 + tile_size)
        yc = 0.5 * (y0 + y1)
        for x0 in range(0, W - tile_size + step, step):
            x1 = min(W, x0 + tile_size)
            xc = 0.5 * (x0 + x1)
            if fg_mask is not None and fg_mask[y0:y1, x0:x1].mean() > 0.65:
                continue
            w_mw = 1.0
            if mw_x_top is not None:
                mw_dist = abs(xc - (mw_x_top + mw_slope * yc))
                if mw_dist < mw_half_width:
                    continue
                w_mw = float(np.clip((mw_dist - mw_half_width) / 700.0, 0.0, 1.0))

            sub_lum = lum_full[y0:y1, x0:x1]
            sub_pos_l = np.maximum(sub_lum, 0.0)
            p65 = float(np.percentile(sub_lum, 65))
            lum_mad = float(np.median(np.abs(sub_lum[sub_lum < p65]))) * 1.4826 + 1.0
            psf, elong = _measure_psf_tile(sub_pos_l, lum_mad, ksize=51)
            if psf is None:
                continue
            w_el = float(np.clip((elong - elong_lo) / max(elong_hi - elong_lo, 0.05), 0.0, 1.0))
            w_act = w_el * w_mw
            if w_act < 0.05:
                continue

            n_fixed += 1
            th, tw = y1 - y0, x1 - x0
            sub_roi = bg_lin[y0:y1, x0:x1]
            sub_bg = sky_bg[y0:y1, x0:x1]
            sub_res = resid_full[y0:y1, x0:x1]
            sub_pos = np.maximum(sub_res, 0.0)
            sky_px = sub_res[sub_lum < float(np.percentile(sub_lum, 60))]
            noise_std = np.array(
                [float(np.median(np.abs(sky_px[:, c] - np.median(sky_px[:, c])))) * 1.4826 for c in range(3)],
                dtype=np.float32,
            )

            mf = cv2.filter2D(sub_pos_l, cv2.CV_32F, psf[::-1, ::-1], borderType=cv2.BORDER_REFLECT)
            mf_mad = float(np.median(np.abs(mf - np.median(mf)))) * 1.4826 + 0.5
            dil = cv2.dilate(mf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            ys_s, xs_s = np.where((mf == dil) & (mf > max(6.0, 2.4 * mf_mad)))
            order = np.argsort(-mf[ys_s, xs_s])

            star_sig = cv2.filter2D(sub_pos_l, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT)
            star_fp = (star_sig > max(8.0, 2.0 * mf_mad)) | (cv2.GaussianBlur(sub_pos_l, (0, 0), 1.5) > 2.6 * lum_mad)
            star_fp = cv2.dilate(star_fp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

            peaks = []
            used = np.zeros((th, tw), dtype=np.uint8)
            for idx in order:
                py, px = int(ys_s[idx]), int(xs_s[idx])
                if used[py, px]:
                    continue
                py0, py1 = max(0, py - 2), min(th, py + 3)
                px0, px1 = max(0, px - 2), min(tw, px + 3)
                ptc = np.maximum(mf[py0:py1, px0:px1], 0.0)
                ps = float(ptc.sum())
                if ps <= 0:
                    continue
                yy, xx = np.mgrid[py0:py1, px0:px1]
                peaks.append((float((ptc * xx).sum() / ps), float((ptc * yy).sum() / ps), float(mf[py, px])))
                cv2.circle(used, (px, py), 5, 1, -1)

            r_k = psf.shape[0] // 2
            psf_norm = psf / (psf.max() + 1e-12)
            w_sum = np.full((th, tw), 1e-6, dtype=np.float32)
            for cx, cy, amp in peaks:
                ix, iy = int(round(cx)), int(round(cy))
                ax0, ax1 = max(0, ix - r_k), min(tw, ix + r_k + 1)
                ay0, ay1 = max(0, iy - r_k), min(th, iy + r_k + 1)
                w_sum[ay0:ay1, ax0:ax1] += psf_norm[ay0 - (iy - r_k) : ay1 - (iy - r_k), ax0 - (ix - r_k) : ax1 - (ix - r_k)] * amp

            round_st = np.zeros((th, tw, 3), dtype=np.float32)
            for cx, cy, amp in peaks:
                ix, iy = int(round(cx)), int(round(cy))
                ax0, ax1 = max(0, ix - r_k), min(tw, ix + r_k + 1)
                ay0, ay1 = max(0, iy - r_k), min(th, iy + r_k + 1)
                w_this = (psf_norm[ay0 - (iy - r_k) : ay1 - (iy - r_k), ax0 - (ix - r_k) : ax1 - (ix - r_k)] * amp) / w_sum[ay0:ay1, ax0:ax1]
                w_eff = w_this * (star_fp[ay0:ay1, ax0:ax1] > 0).astype(np.float32)
                flux = np.array([float((sub_pos[ay0:ay1, ax0:ax1, c] * w_eff).sum()) for c in range(3)], dtype=np.float32)
                flux_l = 0.2126 * flux[2] + 0.7152 * flux[1] + 0.0722 * flux[0]
                if flux_l < 55.0:
                    continue
                mag_s = float(np.clip(math.log10(max(flux_l, 140.0) / 140.0), 0.0, 3.0))
                alpha = 1.95 + 0.45 * mag_s
                rad = int(math.ceil(alpha * 6.5))
                rx0, rx1 = max(0, ix - rad), min(tw, ix + rad + 1)
                ry0, ry1 = max(0, iy - rad), min(th, iy + rad + 1)
                yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
                prof = np.power(1.0 + ((xx - cx) ** 2 + (yy - cy) ** 2) / (alpha * alpha), -beta)
                prof /= float(prof.sum()) + 1e-9
                round_st[ry0:ry1, rx0:rx1] += prof[..., None] * (flux[None, None, :] * 0.88)

            sn = np.stack(
                [cv2.GaussianBlur(rng.normal(0.0, noise_std[c] * 1.45, size=(th, tw)).astype(np.float32), (0, 0), 0.85) for c in range(3)],
                axis=-1,
            )
            fp_soft = cv2.GaussianBlur(star_fp.astype(np.float32), (0, 0), 2.5)[..., None]
            tile_fixed = np.clip(sub_roi * (1.0 - fp_soft) + (sub_bg + sn) * fp_soft + round_st, 0.0, 65535.0)
            win = tile_win(x0, y0, x1, y1) * w_act
            round_accum[y0:y1, x0:x1] += tile_fixed * win[..., None]
            weight_accum[y0:y1, x0:x1] += win

    print(f"  Rounded corner stars across {n_fixed} elongated tiles")
    if n_fixed == 0:
        return bg_lin
    blend_w = cv2.GaussianBlur(np.clip(weight_accum, 0.0, 1.0), (0, 0), 24.0)
    rounded = round_accum / np.maximum(weight_accum[..., None], 1e-5)
    return np.clip(np.where(weight_accum[..., None] > 1e-4, bg_lin * (1.0 - blend_w[..., None]) + rounded * blend_w[..., None], bg_lin), 0.0, 65535.0)


def star_reduce_zero_black_dots(img_f: np.ndarray, strength: float = 0.78, linear_mode: bool = False) -> np.ndarray:
    """Zero-black-dot dual-scale astro star reduction using iterative sigma-clipped local sky mean + strict star mask."""
    if linear_mode:
        L_lin = (0.2126 * img_f[..., 2] + 0.7152 * img_f[..., 1] + 0.0722 * img_f[..., 0]).astype(np.float32)
        base_off = float(np.percentile(L_lin[: L_lin.shape[0] // 2], 10))
        P = np.arcsinh(np.maximum(L_lin - base_off, 0.0) / 80.0).astype(np.float32)
        P_max = float(np.percentile(P, 99.95)) + 1e-4
        L = np.clip(P / P_max, 0.0, 1.0)
    else:
        L = (0.2126 * img_f[..., 2] + 0.7152 * img_f[..., 1] + 0.0722 * img_f[..., 0]).astype(np.float32)

    bg = cv2.GaussianBlur(L, (0, 0), 10.0)
    for sig_clip, blur_r in [(1.8, 9.0), (1.3, 8.0), (1.1, 7.0)]:
        diff = L - bg
        loc_sig = cv2.GaussianBlur(np.where(diff < 0.0, -diff, 0.0), (0, 0), 24.0) * 2.506 + 0.008
        bg = cv2.GaussianBlur(np.minimum(L, bg + sig_clip * loc_sig), (0, 0), blur_r)

    diff = L - bg
    loc_sig = cv2.GaussianBlur(np.where(diff < 0.0, -diff, 0.0), (0, 0), 24.0) * 2.506 + 0.008

    E = np.maximum(L - bg, 0.0)
    star_core = np.clip((cv2.GaussianBlur(E, (0, 0), 0.9) - 1.45 * loc_sig) / np.maximum(1.65 * loc_sig, 0.01), 0.0, 1.0)
    star_mask = cv2.GaussianBlur(cv2.dilate(star_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), (0, 0), 1.0)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    E_er3 = cv2.erode(E, k3)
    E_shrink = cv2.GaussianBlur(0.55 * E_er3 + 0.45 * cv2.erode(E, k5), (0, 0), 0.75)
    E_tight = np.power(np.clip(E_shrink, 0.0, 1.0), 1.24) * 0.90
    core_keep = np.clip((E - 0.55) / 0.35, 0.0, 1.0)
    E_red = E_tight * (1.0 - 0.25 * core_keep) + E_er3 * (0.25 * core_keep)

    w_eff = strength * star_mask
    L_new = np.where(L > bg, np.maximum(bg + E * (1.0 - w_eff) + E_red * w_eff, bg), L)

    if linear_mode:
        L_out = base_off + 80.0 * np.sinh(L_new * P_max)
        ratio = np.minimum(L_out / np.maximum(L_lin, 1e-3), 1.0)
        return np.clip(img_f * ratio[..., None], 0.0, 65535.0)
    ratio = L_new / np.maximum(L, 1e-5)
    return np.clip(img_f * ratio[..., None], 0.0, 1.0)


def fix_top_corner_color_cast(img_f: np.ndarray, max_val: float = 255.0) -> np.ndarray:
    """Localized top-left & top-right magenta/amp-glow color-cast neutralizer (preserves stars, meteors & grading!)."""
    scale = max_val / 255.0
    im = img_f / scale  # normalize to [0, 255] working space
    H, W = im.shape[:2]
    H_top = min(H, int(H * 0.54))

    step = max(24, W // 240)
    cell = int(step * 2.4)
    gy_n = (H_top // step) + 1
    gx_n = (W // step) + 1
    bg_grid = np.zeros((gy_n, gx_n, 3), dtype=np.float32)
    for iy in range(gy_n):
        y0 = min(H - cell, max(0, iy * step - cell // 2))
        for ix in range(gx_n):
            x0 = min(W - cell, max(0, ix * step - cell // 2))
            sub = im[y0 : y0 + cell, x0 : x0 + cell]
            for c in range(3):
                bg_grid[iy, ix, c] = float(np.percentile(sub[..., c], 25))

    bg_top = cv2.resize(
        cv2.GaussianBlur(bg_grid, (0, 0), 1.4, borderType=cv2.BORDER_REPLICATE),
        (W, H_top),
        interpolation=cv2.INTER_CUBIC,
    )
    ref_L = np.array([float(np.median(bg_top[int(H * 0.02) : int(H * 0.17), int(W * 0.12) : int(W * 0.26), c])) for c in range(3)], dtype=np.float32)
    ref_R = np.array([float(np.median(bg_top[int(H * 0.02) : int(H * 0.19), int(W * 0.73) : int(W * 0.87), c])) for c in range(3)], dtype=np.float32)

    yy, xx = np.mgrid[0:H_top, 0:W].astype(np.float32)
    m_tl = np.clip(1.0 - np.hypot(xx / (W * 0.18), yy / (H * 0.22)), 0.0, 1.0)
    m_tl = m_tl * m_tl * (3.0 - 2.0 * m_tl)

    m_tr1 = np.clip(1.0 - np.hypot((W - 1 - xx) / (W * 0.20), yy / (H * 0.27)), 0.0, 1.0)
    m_tr1 = m_tr1 * m_tr1 * (3.0 - 2.0 * m_tr1)
    r_re = np.clip(1.0 - (W - 1 - xx) / (W * 0.09), 0.0, 1.0)
    y_re = np.clip((H * 0.47 - yy) / (H * 0.13), 0.0, 1.0)
    m_tr = np.maximum(m_tr1, (r_re * r_re * (3.0 - 2.0 * r_re)) * (y_re * y_re * (3.0 - 2.0 * y_re)))

    delta = (
        np.clip(bg_top - ref_L[None, None, :], -3.0, 35.0) * m_tl[..., None]
        + np.clip(bg_top - ref_R[None, None, :], -4.5, 35.0) * m_tr[..., None]
    )
    sub_im = im[:H_top].copy()
    lum = 0.2126 * sub_im[..., 2] + 0.7152 * sub_im[..., 1] + 0.0722 * sub_im[..., 0]
    hl_prot = np.clip((165.0 - lum) / 100.0, 0.0, 1.0)
    hl_prot = hl_prot * hl_prot * (3.0 - 2.0 * hl_prot)
    sub_fixed = np.clip(sub_im - delta * hl_prot[..., None], 0.0, 255.0)

    # Dark-sky corner chromaticity cleanup (eliminates residual red/magenta corner grain, 0% effect on stars!)
    m_ext = np.clip((np.maximum(m_tl, m_tr) - 0.25) / 0.55, 0.0, 1.0)
    m_ext = m_ext * m_ext * (3.0 - 2.0 * m_ext)
    lum2 = 0.2126 * sub_fixed[..., 2] + 0.7152 * sub_fixed[..., 1] + 0.0722 * sub_fixed[..., 0]
    sky_w = np.clip((62.0 - lum2) / 28.0, 0.0, 1.0)
    sky_w = sky_w * sky_w * (3.0 - 2.0 * sky_w) * m_ext
    ref_avg = 0.5 * (ref_L + ref_R)
    tgt_off = ref_avg - float(0.2126 * ref_avg[2] + 0.7152 * ref_avg[1] + 0.0722 * ref_avg[0])
    chroma = (sub_fixed - lum2[..., None]) * (1.0 - 0.65 * sky_w[..., None]) + tgt_off[None, None, :] * (0.65 * sky_w[..., None])
    sub_fixed = np.clip(lum2[..., None] + chroma, 0.0, 255.0)

    out = im.copy()
    out[:H_top] = sub_fixed
    return np.clip(out * scale, 0.0, max_val)


def main():
    ap = argparse.ArgumentParser(description="Optical sky polish: RBF flat-field, Moffat corner rounding, zero-black-dot star reduction, and corner color-cast fix.")
    ap.add_argument("--input", required=True, help="Input 16-bit TIFF or 8-bit JPG/PNG sky image.")
    ap.add_argument("--output", required=True, help="Output image path (TIFF or JPG).")
    ap.add_argument("--mask", default="", help="Optional foreground mask PNG (white=foreground, black=sky).")
    ap.add_argument("--flat-field", action="store_true", help="Apply quadratic + Gaussian-RBF optical flat-fielding (16-bit linear).")
    ap.add_argument("--round-corners", action="store_true", help="Apply empirical-PSF Moffat star rounding on elongated corners (16-bit linear).")
    ap.add_argument("--star-reduce", action="store_true", help="Apply zero-black-dot dual-scale astro star reduction.")
    ap.add_argument("--star-strength", type=float, default=0.78, help="Star reduction strength (0.0-1.0, default 0.78).")
    ap.add_argument("--linear", action="store_true", help="Treat input as 16-bit linear (required for --star-reduce on linear TIFFs).")
    ap.add_argument("--fix-corner-cast", action="store_true", help="Neutralize top-left & top-right magenta/amp-glow color cast (stretched JPG/TIFF).")
    ap.add_argument("--mw-x-top", type=float, default=None, help="Optional Milky Way core x-coordinate at top of image (px) to protect during flat-field/rounding.")
    ap.add_argument("--mw-slope", type=float, default=-0.30, help="Milky Way dx/dy slope (default -0.30).")
    ap.add_argument("--mw-half-width", type=float, default=1600.0, help="Milky Way exclusion half-width in px.")
    ap.add_argument("--jpg-quality", type=int, default=98, help="JPEG quality when output is .jpg (default 98, 4:4:4).")
    args = ap.parse_args()

    t0 = time.time()
    raw = arw_utils.imread_u(args.input, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read {args.input}")
    is_u16 = raw.dtype == np.uint16
    max_val = 65535.0 if is_u16 else 255.0
    img = raw.astype(np.float32)

    fg_mask = None
    if args.mask:
        fm = arw_utils.imread_u(args.mask, cv2.IMREAD_GRAYSCALE)
        if fm is not None:
            fg_mask = fm.astype(np.float32) / 255.0

    if args.flat_field:
        print("[1] Applying quadratic + Gaussian-RBF optical flat-field...")
        img = apply_rbf_flat_field(img, fg_mask, args.mw_x_top, args.mw_slope, args.mw_half_width)
    if args.round_corners:
        print("[2] Applying empirical-PSF Moffat corner star rounding...")
        img = round_corner_stars_moffat(img, fg_mask, args.mw_x_top, args.mw_slope, args.mw_half_width)
    if args.star_reduce:
        print(f"[3] Applying zero-black-dot star reduction (strength={args.star_strength}, linear={args.linear})...")
        if args.linear:
            img = star_reduce_zero_black_dots(img, strength=args.star_strength, linear_mode=True)
        else:
            img = star_reduce_zero_black_dots(img / max_val, strength=args.star_strength, linear_mode=False) * max_val
    if args.fix_corner_cast:
        print("[4] Neutralizing top-left & top-right corner color cast...")
        img = fix_top_corner_color_cast(img, max_val=max_val)

    ext = os.path.splitext(args.output)[1].lower()
    if ext in (".tif", ".tiff"):
        out_arr = np.clip(np.round(img), 0, 65535).astype(np.uint16) if is_u16 else np.clip(np.round(img), 0, 255).astype(np.uint8)
        arw_utils.imwrite_u(args.output, out_arr, [int(cv2.IMWRITE_TIFF_COMPRESSION), 5])
    elif ext in (".jpg", ".jpeg"):
        out_u8 = np.clip(np.round(img / (257.0 if is_u16 else 1.0)), 0, 255).astype(np.uint8)
        arw_utils.imwrite_u(
            args.output,
            out_u8,
            [
                int(cv2.IMWRITE_JPEG_QUALITY),
                args.jpg_quality,
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
            ],
        )
    else:
        out_arr = np.clip(np.round(img), 0, 65535).astype(np.uint16) if is_u16 else np.clip(np.round(img), 0, 255).astype(np.uint8)
        arw_utils.imwrite_u(args.output, out_arr)
    print(f"Saved {args.output} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
