"""Stage 5: Render full-resolution 16-bit linear layered TIFFs via Siril CLI + exact SO(3) warping.

Bakes in all production fixes:
- Unquoted relative `-out=out` in Siril .ssf scripts + forward slashes
- `shutil.copyfile` + chmod-safe cleanup for Read-Only SD card RAW files
- Unicode-safe OpenCV I/O for non-ASCII / Chinese Windows paths
- Row-band Sigma-clipped sky background stack (low peak RAM even at 61MP+)
- Zero-star-hole meteor extraction (`warped_frame - background_stack`)
- Core-anchored soft halo mask (no purple rectangular noise capsules, full fireball plasma glow!)
- Automatic co-occurring airplane / satellite trail masking
- Low-frequency sky gradient removal for twilight meteors
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

from arw_utils import imread_u, imwrite_u, list_raw_files, read_arw_preview_bgr, read_exif_timestamp, rodrigues_mat, safe_rmtree, ssf_path


def decode_batch_siril(siril_exe: str, seq_dir: str, file_list: list[str], batch_dir: str) -> dict[str, str]:
    safe_rmtree(batch_dir)
    in_dir = os.path.join(batch_dir, 'in')
    out_dir = os.path.join(in_dir, 'out')
    os.makedirs(out_dir, exist_ok=True)
    for k, fn in enumerate(file_list):
        ext = os.path.splitext(fn)[1]
        shutil.copyfile(os.path.join(seq_dir, fn), os.path.join(in_dir, f'f_{k:04d}{ext}'))
    lines = ['requires 1.2.0', f'cd "{ssf_path(in_dir)}"', 'convert seq -debayer -out=out']
    for k in range(len(file_list)):
        lines.append(f'load out/seq_{k + 1:05d}.fit')
        lines.append(f'savetif out/img_{k:04d}')
    ssf = os.path.join(batch_dir, 'run.ssf')
    with open(ssf, 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(lines) + '\n')
    r = subprocess.run([siril_exe, '-s', ssf], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f'Siril failed (rc={r.returncode}): {r.stderr[-800:]}\n{r.stdout[-800:]}')
    for fn in os.listdir(in_dir):
        p = os.path.join(in_dir, fn)
        if os.path.isfile(p):
            os.remove(p)
    for fn in os.listdir(out_dir):
        if fn.endswith('.fit') or fn.endswith('.seq'):
            os.remove(os.path.join(out_dir, fn))
    return {file_list[k]: os.path.join(out_dir, f'img_{k:04d}.tif') for k in range(len(file_list))}


def build_kill_mask_preview(fn: str, res_p: np.ndarray, scan_map: dict) -> np.ndarray:
    h, w = res_p.shape[:2]
    km = np.zeros((h, w), dtype=np.uint8)
    d = scan_map.get(fn)
    if d:
        for s in d['streaks']:
            if s['cls'] in ('airplane', 'likely_airplane', 'sat_or_plane_mf', 'likely_satellite'):
                x1, y1, x2, y2 = s['x1'], s['y1'], s['x2'], s['y2']
                L = max(1.0, math.hypot(x2 - x1, y2 - y1))
                ux, uy = (x2 - x1) / L, (y2 - y1) / L
                cv2.line(km, (int(x1 - ux * 45), int(y1 - uy * 45)), (int(x2 + ux * 45), int(y2 + uy * 45)), 255, thickness=20)
    # Catch chains of isolated red anti-collision strobe dots
    r_dom = (res_p[:, :, 2] - res_p[:, :, 1]) > 14.0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(r_dom.astype(np.uint8), 8)
    rd = np.zeros((h, w), dtype=np.uint8)
    for c in range(1, num):
        if 2 <= stats[c, cv2.CC_STAT_AREA] <= 20:
            rd[labels == c] = 255
    lines = cv2.HoughLinesP(rd, 1.0, np.pi / 180.0, threshold=4, minLineLength=40, maxLineGap=45)
    if lines is not None:
        for l in lines[:, 0]:
            x1, y1, x2, y2 = l
            L = max(1.0, math.hypot(x2 - x1, y2 - y1))
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            cv2.line(km, (int(x1 - ux * 35), int(y1 - uy * 35)), (int(x2 + ux * 35), int(y2 + uy * 35)), 255, thickness=18)
    return km


def main():
    ap = argparse.ArgumentParser(description='Render full-resolution 16-bit linear layered meteor shower TIFFs.')
    ap.add_argument('--seq-dir', required=True, help='Absolute path to full sequence RAW folder')
    ap.add_argument('--confirmed-dir', required=True, help='Absolute path to confirmed meteor RAW folder')
    ap.add_argument('--solve-dir', required=True, help='Directory containing sky_model.json & masks from Stage 4')
    ap.add_argument('--scan', required=True, help='Stage 1 scan JSON path')
    ap.add_argument('--seq-key', required=True, help='Sequence key matching `seq` field inside scan JSON')
    ap.add_argument('--out-dir', required=True, help='Output directory for layered TIFFs')
    ap.add_argument('--siril', default='siril-cli', help='Path to siril-cli executable')
    ap.add_argument('--bg-frames', type=int, default=24, help='Number of evenly spaced dark frames for sky stack')
    ap.add_argument('--dark-end-idx', type=int, default=-1, help='Last pure-dark frame index (-1 = all)')
    ap.add_argument('--twilight-start-idx', type=int, default=10**9, help='First twilight frame index (extra sky-gradient removal)')
    ap.add_argument('--black-level', type=float, default=512.0, help='Sensor raw black level (Sony A7R4 = 512)')
    ap.add_argument('--tmp-dir', default='', help='Temporary staging dir (defaults to <out-dir>/_tmp_render)')
    ap.add_argument('--batch-size', type=int, default=8, help='Siril decode batch size for BG frames')
    ap.add_argument('--band-rows', type=int, default=512, help='Row band height for low-RAM Sigma-clipped stacking')
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tmp_root = args.tmp_dir or os.path.join(args.out_dir, '_tmp_render')
    os.makedirs(tmp_root, exist_ok=True)

    model = json.load(open(os.path.join(args.solve_dir, 'sky_model.json'), encoding='utf-8'))
    files = list_raw_files(args.seq_dir)
    conf_set = set(list_raw_files(args.confirmed_dir))
    m_idxs = [i for i, fn in enumerate(files) if fn in conf_set]
    if not m_idxs:
        raise RuntimeError('No confirmed meteor files matched in --seq-dir.')

    dark_end = (len(files) - 1) if args.dark_end_idx < 0 else min(args.dark_end_idx, len(files) - 1)
    sky_mask_p = imread_u(os.path.join(args.solve_dir, 'sky_mask_preview.png'), cv2.IMREAD_GRAYSCALE)
    mtn_mask_p = imread_u(os.path.join(args.solve_dir, 'mtn_mask_preview.png'), cv2.IMREAD_GRAYSCALE)
    scan_all = json.load(open(args.scan, encoding='utf-8'))
    scan_map = {d['file']: d for d in scan_all if d['seq'] == args.seq_key}

    # Probe full RAW dimensions from 1st frame via Siril if raw_transform not already saved
    PW, PH = model['w_ref'], model['h_ref']
    if 'raw_transform' in model:
        rt = model['raw_transform']
        FULL_W, FULL_H = rt['full_w'], rt['full_h']
        SX, SY, OX, OY = rt['sx'], rt['sy'], rt['ox'], rt['oy']
    else:
        probe_dir = os.path.join(tmp_root, 'probe')
        tifs = decode_batch_siril(args.siril, args.seq_dir, [files[0]], probe_dir)
        sample_im = imread_u(tifs[files[0]], cv2.IMREAD_UNCHANGED)
        FULL_H, FULL_W = sample_im.shape[:2]
        SX, SY, OX, OY = FULL_W / PW, FULL_H / PH, 0.0, 0.0
        safe_rmtree(probe_dir)
        print(f'NOTE: No raw_transform in sky_model.json; using naive scale ({SX:.4f},{SY:.4f}). Run --check-raw-tif for sub-pixel border offset.')

    F_FULL = model['f'] * 0.5 * (SX + SY)
    CX_FULL = model['cx'] * SX + OX
    CY_FULL = model['cy'] * SY + OY
    K1, K2, K3 = model['k1'], model['k2'], model['k3']
    POLE = np.array(model['pole'], dtype=np.float64)
    OMEGA = model['omega_rad_s']
    REF_TS = model['ref_ts']
    has_horizon = bool(model.get('has_horizon', True)) and (mtn_mask_p.max() > 0)

    def prev_mask_to_full(m_prev: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
        M = np.array([[SX, 0.0, OX], [0.0, SY, OY]], dtype=np.float32)
        return cv2.warpAffine(m_prev, M, (FULL_W, FULL_H), flags=interp, borderMode=cv2.BORDER_REPLICATE)

    sky_mask_full = prev_mask_to_full(sky_mask_p, cv2.INTER_LINEAR)
    mtn_mask_full = prev_mask_to_full(mtn_mask_p, cv2.INTER_LINEAR)
    sky_mask_erode = cv2.erode((sky_mask_full > 128).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))

    xs_ref = (np.arange(FULL_W, dtype=np.float32) - CX_FULL) / F_FULL
    ys_ref = (np.arange(FULL_H, dtype=np.float32) - CY_FULL) / F_FULL

    def build_remap(dt_sec: float):
        R = rodrigues_mat(POLE, OMEGA * dt_sec).astype(np.float32)
        mx = np.empty((FULL_H, FULL_W), dtype=np.float32)
        my = np.empty((FULL_H, FULL_W), dtype=np.float32)
        for y0 in range(0, FULL_H, 512):
            y1 = min(FULL_H, y0 + 512)
            gx, gy = np.meshgrid(xs_ref, ys_ref[y0:y1])
            rx = gx * R[0, 0] + gy * R[0, 1] + R[0, 2]
            ry = gx * R[1, 0] + gy * R[1, 1] + R[1, 2]
            rz = gx * R[2, 0] + gy * R[2, 1] + R[2, 2]
            valid = rz > 0.05
            inv = np.where(valid, 1.0 / np.where(valid, rz, 1.0), 0.0)
            xu, yu = rx * inv, ry * inv
            r2 = xu * xu + yu * yu
            d = 1.0 + K1 * r2 + K2 * r2 * r2 + K3 * r2 * r2 * r2
            mx[y0:y1] = np.where(valid, xu * d * F_FULL + CX_FULL, -10.0)
            my[y0:y1] = np.where(valid, yu * d * F_FULL + CY_FULL, -10.0)
        return mx, my

    # STEP 1: Warped dark frames -> row-band Sigma-clipped sky background
    bg_idxs = np.linspace(0, dark_end, min(args.bg_frames, dark_end + 1)).astype(int).tolist()
    bg_files = [files[i] for i in bg_idxs]
    fg_subset = set(bg_files[:: max(1, len(bg_files) // 8)])
    wbg_dir = os.path.join(tmp_root, 'wbg')
    fg_dir = os.path.join(tmp_root, 'fg')
    os.makedirs(wbg_dir, exist_ok=True)
    os.makedirs(fg_dir, exist_ok=True)

    print(f'[STEP 1/3] Decoding & warping {len(bg_files)} dark frames ({FULL_W}x{FULL_H})...', flush=True)
    wbg_paths, fg_paths, wb_samples = [], [], []
    for s0 in range(0, len(bg_files), args.batch_size):
        chunk = bg_files[s0 : s0 + args.batch_size]
        bdir = os.path.join(tmp_root, 'bbg')
        tifs = decode_batch_siril(args.siril, args.seq_dir, chunk, bdir)
        for fn in chunk:
            im = imread_u(tifs[fn], cv2.IMREAD_UNCHANGED)
            if len(wb_samples) < 3:
                roi = im[: FULL_H // 2 : 8, ::8, :].astype(np.float32) - args.black_level
                wb_samples.append([max(1.0, float(np.median(roi[:, :, c]))) for c in (0, 1, 2)])
            if has_horizon and fn in fg_subset:
                fp_out = os.path.join(fg_dir, f'{os.path.splitext(fn)[0]}.tif')
                imwrite_u(fp_out, im[int(FULL_H * 0.60) :, :, :])
                fg_paths.append(fp_out)
            dt = read_exif_timestamp(os.path.join(args.seq_dir, fn)) - REF_TS
            mx, my = build_remap(dt)
            w_im = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            w_mk = cv2.remap(sky_mask_erode, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            w_im[w_mk == 0] = 0
            out_p = os.path.join(wbg_dir, f'{os.path.splitext(fn)[0]}.tif')
            imwrite_u(out_p, w_im)
            wbg_paths.append(out_p)
            print(f'  Warped {fn} (dt={dt / 60:+.1f}m)', flush=True)
        safe_rmtree(bdir)

    med_bgr = np.median(np.array(wb_samples), axis=0)
    wb_b = float(np.clip(med_bgr[1] / med_bgr[0], 1.0, 2.5))
    wb_r = float(np.clip(med_bgr[1] / med_bgr[2], 1.0, 3.0))
    wb_vec = np.array([wb_b, 1.0, wb_r], dtype=np.float32)
    print(f'  Night-sky WB gains (B,G,R)=({wb_b:.3f}, 1.000, {wb_r:.3f})', flush=True)

    bg_final = np.zeros((FULL_H, FULL_W, 3), dtype=np.float32)
    for y0 in range(0, FULL_H, args.band_rows):
        y1 = min(FULL_H, y0 + args.band_rows)
        arr = np.empty((len(wbg_paths), y1 - y0, FULL_W, 3), dtype=np.float32)
        valid = np.empty((len(wbg_paths), y1 - y0, FULL_W), dtype=bool)
        for k, p in enumerate(wbg_paths):
            sub = imread_u(p, cv2.IMREAD_UNCHANGED)[y0:y1, :, :]
            valid[k] = sub[:, :, 1] > 0
            arr[k] = np.maximum(sub.astype(np.float32) - args.black_level, 0.0)
        arr_n = np.where(valid[:, :, :, None], arr, np.nan)
        with np.errstate(all='ignore'):
            med = np.nanmedian(arr_n, axis=0)
            mad = np.maximum(np.nanmedian(np.abs(arr_n - med[None, :, :, :]), axis=0) * 1.4826, 8.0)
            keep = valid[:, :, :, None] & (np.abs(arr - med[None, :, :, :]) <= 2.3 * mad[None, :, :, :])
            cnt = keep.sum(axis=0).astype(np.float32)
            res = np.where(cnt > 0, np.where(keep, arr, 0.0).sum(axis=0) / np.maximum(cnt, 1.0), np.nan_to_num(med, nan=0.0))
        bg_final[y0:y1] = res * wb_vec[None, None, :]
        print(f'  Sigma-clipped band {y0}..{y1}', flush=True)
    safe_rmtree(wbg_dir)
    imwrite_u(os.path.join(args.out_dir, '01_background_sky_16bit_linear.tif'), np.clip(np.round(bg_final), 0, 65535).astype(np.uint16))

    fg_u16 = np.zeros((FULL_H, FULL_W, 3), dtype=np.uint16)
    fg_m_feather = np.zeros((FULL_H, FULL_W), dtype=np.uint8)
    if has_horizon and fg_paths:
        fg_arr = np.stack([np.maximum(imread_u(p, cv2.IMREAD_UNCHANGED).astype(np.float32) - args.black_level, 0.0) for p in fg_paths], axis=0)
        fg_full = np.zeros((FULL_H, FULL_W, 3), dtype=np.float32)
        fg_full[int(FULL_H * 0.60) :, :, :] = np.median(fg_arr, axis=0) * wb_vec[None, None, :]
        mx0, my0 = build_remap(0.0)
        fg_u16 = cv2.remap(np.clip(np.round(fg_full), 0, 65535).astype(np.uint16), mx0, my0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        fg_m_u8 = cv2.remap((mtn_mask_full > 128).astype(np.uint8) * 255, mx0, my0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fg_m_feather = cv2.GaussianBlur(fg_m_u8, (15, 15), 3.0)
        imwrite_u(os.path.join(args.out_dir, '03_foreground_ridge_16bit_linear.tif'), fg_u16)
        imwrite_u(os.path.join(args.out_dir, '04_foreground_mask.png'), fg_m_feather)
    safe_rmtree(fg_dir)

    # STEP 2: Halo-free meteor extraction via (warped_frame - bg_stack) + core-anchored soft plasma mask
    print(f'\n[STEP 2/3] Extracting {len(m_idxs)} confirmed meteors (zero star holes, halo-free)...', flush=True)
    meteors_final = np.zeros((FULL_H, FULL_W, 3), dtype=np.float32)
    kern_p7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    prev_cache = {}

    def get_prev(idx: int):
        if not (0 <= idx < len(files)):
            return None
        if idx not in prev_cache:
            if len(prev_cache) > 8:
                prev_cache.clear()
            prev_cache[idx] = read_arw_preview_bgr(os.path.join(args.seq_dir, files[idx])).astype(np.float32)
        return prev_cache[idx]

    for s0 in range(0, len(m_idxs), 12):
        chunk_idxs = m_idxs[s0 : s0 + 12]
        chunk_files = [files[i] for i in chunk_idxs]
        bdir = os.path.join(tmp_root, 'bmet')
        tifs = decode_batch_siril(args.siril, args.seq_dir, chunk_files, bdir)
        for i in chunk_idxs:
            fn = files[i]
            cur_p = get_prev(i)
            nb_max = np.zeros_like(cur_p)
            for d_off in (-1, 1):
                nb = get_prev(i + d_off)
                if nb is not None:
                    nb_max = np.maximum(nb_max, cv2.dilate(nb, kern_p7))
            res_p = np.maximum(cur_p - nb_max, 0.0)
            kill_p = build_kill_mask_preview(fn, res_p, scan_map)

            lum_p = 0.25 * res_p[:, :, 2] + 0.60 * res_p[:, :, 1] + 0.15 * res_p[:, :, 0]
            cm_p = (lum_p > 4.2).astype(np.uint8)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(cm_p, 8)
            rk = np.zeros_like(cm_p)
            for c in range(1, num):
                a = stats[c, cv2.CC_STAT_AREA]
                if a >= 4 and (max(stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]) >= 11 or a >= 24):
                    rk[labels == c] = 255
            corridor_p = cv2.dilate(rk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            d_info = scan_map.get(fn)
            if d_info:
                for s in d_info['streaks']:
                    if s['cls'] == 'meteor_candidate':
                        cv2.line(corridor_p, (int(s['x1']), int(s['y1'])), (int(s['x2']), int(s['y2'])), 255, thickness=10)
            corridor_p = np.where((kill_p == 0) & (sky_mask_p > 128), corridor_p, 0).astype(np.uint8)
            if corridor_p.max() == 0:
                continue

            im = imread_u(tifs[fn], cv2.IMREAD_UNCHANGED)
            im_f = np.maximum(im.astype(np.float32) - args.black_level, 0.0) * wb_vec[None, None, :]
            dt = read_exif_timestamp(os.path.join(args.seq_dir, fn)) - REF_TS
            mx, my = build_remap(dt)
            w_im = cv2.remap(im_f, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            w_corr = cv2.remap(prev_mask_to_full(corridor_p, cv2.INTER_LINEAR), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            ys, xs = np.where(w_corr > 16)
            if len(xs) == 0:
                continue
            pad = 100
            ya, yb = max(0, int(ys.min()) - pad), min(FULL_H, int(ys.max()) + pad)
            xa, xb = max(0, int(xs.min()) - pad), min(FULL_W, int(xs.max()) + pad)
            sub_c = w_corr[ya:yb, xa:xb] > 64
            diff = w_im[ya:yb, xa:xb] - bg_final[ya:yb, xa:xb]
            off = np.median(diff[sub_c], axis=0) if sub_c.sum() > 100 else np.zeros(3, np.float32)
            diff = np.maximum(diff - off[None, None, :], 0.0)
            if i >= args.twilight_start_idx:
                diff = np.maximum(diff - cv2.GaussianBlur(diff, (0, 0), 35.0), 0.0)

            # Core-anchored soft halo mask (prevents purple rectangular noise boxes while keeping full fireball glow!)
            lum_d = 0.15 * diff[:, :, 0] + 0.60 * diff[:, :, 1] + 0.25 * diff[:, :, 2]
            vals = lum_d[sub_c]
            mad = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826 if len(vals) > 50 else 25.0
            thr_lo = max(120.0, mad * 4.5)
            core_m = ((lum_d > max(230.0, thr_lo * 1.35)) & sub_c).astype(np.uint8)
            nc, lbc, stc, _ = cv2.connectedComponentsWithStats(core_m, 8)
            keep_core = np.zeros_like(core_m)
            for c in range(1, nc):
                if stc[c, cv2.CC_STAT_AREA] >= 22 or max(stc[c, cv2.CC_STAT_WIDTH], stc[c, cv2.CC_STAT_HEIGHT]) >= 14:
                    keep_core[lbc == c] = 255
            if keep_core.max() == 0:
                continue
            halo_zone = cv2.GaussianBlur(
                cv2.dilate(keep_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))).astype(np.float32) / 255.0,
                (17, 17),
                4.0,
            )
            alpha = np.clip((lum_d - thr_lo) / max(thr_lo * 1.1, 70.0), 0.0, 1.0) * halo_zone * (w_corr[ya:yb, xa:xb].astype(np.float32) / 255.0)
            pe = np.minimum(diff[:, :, 0], diff[:, :, 2]) - diff[:, :, 1]
            purple_kill = np.where((lum_d < 300.0) & (pe > 25.0), 0.0, 1.0).astype(np.float32)
            meteors_final[ya:yb, xa:xb] = np.maximum(meteors_final[ya:yb, xa:xb], diff * (alpha * purple_kill)[:, :, None])
        print(f'  Processed meteors {s0 + 1}..{s0 + len(chunk_idxs)} / {len(m_idxs)} ({time.time() - t_start:.0f}s)', flush=True)
        safe_rmtree(bdir)

    safe_rmtree(tmp_root)
    met_u16 = np.clip(np.round(meteors_final), 0, 65535).astype(np.uint16)
    imwrite_u(os.path.join(args.out_dir, '02_meteors_only_16bit_linear.tif'), met_u16)

    # STEP 3: Stretched preview + README
    print('\n[STEP 3/3] Generating stretched composite preview...', flush=True)
    fg_mf = fg_m_feather.astype(np.float32) / 255.0
    samp = bg_final[fg_mf < 0.5][::100]
    lo = float(np.percentile(samp, 1.5))
    hi = float(np.percentile(samp, 99.85))
    s_bg = np.arcsinh(np.clip((bg_final - lo) / max(hi - lo, 200.0), 0.0, 1.0) * 8.0) / math.asinh(8.0)
    s_met = np.arcsinh(np.clip(met_u16.astype(np.float32) / max((hi - lo) * 0.9, 200.0), 0.0, 1.0) * 10.0) / math.asinh(10.0)
    comp = 1.0 - (1.0 - s_bg) * (1.0 - s_met)
    if has_horizon:
        s_fg = np.power(np.clip((fg_u16.astype(np.float32) - lo * 0.5) / max(hi - lo, 200.0), 0.0, 1.0), 0.55) * 0.45
        comp = comp * (1.0 - fg_mf[:, :, None]) + s_fg * fg_mf[:, :, None]
    imwrite_u(os.path.join(args.out_dir, '05_composite_stretched_16bit.tif'), np.clip(np.round(comp * 65535.0), 0, 65535).astype(np.uint16))
    prev_j = cv2.resize(np.clip(comp * 255.0, 0, 255).astype(np.uint8), (2400, int(2400 * FULL_H / FULL_W)), interpolation=cv2.INTER_AREA)
    imwrite_u(os.path.join(args.out_dir, '06_composite_preview.jpg'), prev_j, [cv2.IMWRITE_JPEG_QUALITY, 93])

    with open(os.path.join(args.out_dir, 'README_PS.txt'), 'w', encoding='utf-8') as fp:
        fp.write(
            f"Resolution: {FULL_W}x{FULL_H} (16-bit linear RGB TIFF)\n"
            f"Reference: {model['ref_file']} (idx {model['ref_idx']})\n"
            f"Fit error (preview grid): median={model['median_err_px']:.3f}px, RMS={model['rms_px']:.3f}px\n"
            f"Distortion: k1={K1:.6f}, k2={K2:.6f}, k3={K3:.6f}, f_full={F_FULL:.2f}px\n"
            f"Night-sky WB gains (B,G,R): ({wb_b:.3f}, 1.000, {wb_r:.3f}) | black_level={args.black_level}\n"
            f"Photoshop blend order (bottom -> top):\n"
            f"  1. 01_background_sky_16bit_linear.tif (Normal - stretch via Camera Raw / Curves)\n"
            f"  2. 02_meteors_only_16bit_linear.tif   (Linear Dodge Add / Screen / Lighten)\n"
            f"  3. 03_foreground_ridge_16bit_linear.tif + mask 04_foreground_mask.png (if present)\n"
        )
    print(f'=== COMPLETE in {(time.time() - t_start) / 60:.2f} min -> {args.out_dir} ===', flush=True)


if __name__ == '__main__':
    main()
