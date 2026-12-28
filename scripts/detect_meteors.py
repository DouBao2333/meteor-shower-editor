"""Stage 1: Fast meteor screening and airplane/satellite classification on RAW sequences.

Reads embedded JPEG previews from TIFF-based RAW files (e.g. Sony .ARW), subtracts
dilated adjacent frames on a green-weighted high-pass image, detects straight streaks
via HoughLinesP + elongated connected components, merges collinear dashed segments,
and scores each streak independently for airplane strobes, red-green oscillation,
parallel wingtip tracks, and multi-frame collinearity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from arw_utils import list_raw_files, read_arw_preview_bgr


def make_hp(bgr: np.ndarray, sigma: float = 7.0) -> np.ndarray:
    """Green-weighted high-pass luminance (catches faint green Perseids & bright fireballs)."""
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    lum = 0.25 * r + 0.60 * g + 0.15 * b
    bg = cv2.GaussianBlur(lum, (0, 0), sigma)
    return np.maximum(lum - bg, 0.0)


def compute_line_geom(x1: float, y1: float, x2: float, y2: float):
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) % 180.0
    return L, ang, (x1 + x2) / 2.0, (y1 + y2) / 2.0


def ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def dist_point_to_line(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / L


def merge_collinear_segments(segs, max_ang_diff=4.0, max_perp_dist=5.5, max_gap=180.0):
    """Merge collinear segments including dashed airplane strobe tracks."""
    if not segs:
        return []
    items = [list(s) for s in segs]
    used = [False] * len(items)
    merged = []

    def project_interval(pts, ux, uy, ox, oy):
        ts = [(px - ox) * ux + (py - oy) * uy for px, py in pts]
        return min(ts), max(ts)

    order = sorted(
        range(len(items)),
        key=lambda i: math.hypot(items[i][2] - items[i][0], items[i][3] - items[i][1]),
        reverse=True,
    )
    for idx in order:
        if used[idx]:
            continue
        used[idx] = True
        pts = [(items[idx][0], items[idx][1]), (items[idx][2], items[idx][3])]
        changed = True
        while changed:
            changed = False
            arr = np.array(pts, dtype=np.float64)
            mean = arr.mean(axis=0)
            _, _, vt = np.linalg.svd(arr - mean)
            ux, uy = vt[0]
            ang_g = math.degrees(math.atan2(uy, ux)) % 180.0
            tmin, tmax = project_interval(pts, ux, uy, mean[0], mean[1])
            for j in order:
                if used[j]:
                    continue
                x1, y1, x2, y2 = items[j]
                _, ang_j, _, _ = compute_line_geom(x1, y1, x2, y2)
                if ang_diff(ang_g, ang_j) > max_ang_diff:
                    continue
                d1 = abs(-(x1 - mean[0]) * uy + (y1 - mean[1]) * ux)
                d2 = abs(-(x2 - mean[0]) * uy + (y2 - mean[1]) * ux)
                if max(d1, d2) > max_perp_dist:
                    continue
                jt1, jt2 = project_interval([(x1, y1), (x2, y2)], ux, uy, mean[0], mean[1])
                gap = max(0.0, max(jt1 - tmax, tmin - jt2))
                if gap <= max_gap:
                    used[j] = True
                    pts.extend([(x1, y1), (x2, y2)])
                    changed = True
                    tmin, tmax = min(tmin, jt1), max(tmax, jt2)
        arr = np.array(pts, dtype=np.float64)
        mean = arr.mean(axis=0)
        _, _, vt = np.linalg.svd(arr - mean)
        ux, uy = vt[0]
        ts = [(px - mean[0]) * ux + (py - mean[1]) * uy for px, py in pts]
        merged.append((
            float(mean[0] + ux * min(ts)),
            float(mean[1] + uy * min(ts)),
            float(mean[0] + ux * max(ts)),
            float(mean[1] + uy * max(ts)),
        ))
    return merged


def analyze_streak(x1, y1, x2, y2, res, hp_cur, bgr, img_w, img_h):
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 14:
        return None
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    n_samples = max(int(L), 16)
    ts = np.linspace(0, L, n_samples)
    xs = x1 + ux * ts
    ys = y1 + uy * ts

    res_prof = np.zeros(n_samples, dtype=np.float32)
    cur_prof = np.zeros(n_samples, dtype=np.float32)
    col_b = np.zeros(n_samples, dtype=np.float32)
    col_g = np.zeros(n_samples, dtype=np.float32)
    col_r = np.zeros(n_samples, dtype=np.float32)
    side_max = np.zeros(n_samples, dtype=np.float32)
    bg_prof = np.zeros(n_samples, dtype=np.float32)

    for k in range(n_samples):
        cx, cy = xs[k], ys[k]
        best_r, best_c = -1.0, 0.0
        best_bx, best_by = int(round(cx)), int(round(cy))
        for off in (-2, -1, 0, 1, 2):
            px = int(round(cx + nx * off))
            py = int(round(cy + ny * off))
            if 0 <= px < img_w and 0 <= py < img_h:
                rv = float(res[py, px])
                cv = float(hp_cur[py, px])
                if rv > best_r:
                    best_r, best_bx, best_by = rv, px, py
                if cv > best_c:
                    best_c = cv
        res_prof[k] = max(best_r, 0.0)
        cur_prof[k] = best_c
        if 0 <= best_bx < img_w and 0 <= best_by < img_h:
            b, g, r = bgr[best_by, best_bx]
            col_b[k], col_g[k], col_r[k] = b, g, r
        sm = 0.0
        for off in (-14, -11, -8, 8, 11, 14):
            px = int(round(cx + nx * off))
            py = int(round(cy + ny * off))
            if 0 <= px < img_w and 0 <= py < img_h:
                v = float(res[py, px])
                if v > sm:
                    sm = v
        side_max[k] = sm
        vals = []
        for off in (-6, -5, -4, 4, 5, 6):
            px = int(round(cx + nx * off))
            py = int(round(cy + ny * off))
            if 0 <= px < img_w and 0 <= py < img_h:
                vals.append(float(res[py, px]))
        bg_prof[k] = float(np.median(vals)) if vals else 0.0

    peak = float(res_prof.max())
    if peak < 4.0:
        return None
    active = res_prof > 2.0
    lit_px = int(active.sum())
    if lit_px < 10:
        return None
    fill_ratio = float(active.mean())
    mean_active = float(res_prof[active].mean())
    mean_bg = float(bg_prof.mean())
    contrast = mean_active - mean_bg
    if contrast < 1.8:
        return None
    line_snr_px = int(((res_prof - bg_prof) > 2.0).sum())
    if line_snr_px < 10:
        return None
    if mean_bg > mean_active * 0.45 and peak < 45:
        return None

    # Check genuine dark gaps on the un-dilated hp_cur profile (avoids star cutouts!)
    thr_pulse = max(3.5, peak * 0.22)
    on_mask = res_prof > thr_pulse
    runs, gaps = [], []
    state, start = False, 0
    for k, v in enumerate(on_mask):
        if v and not state:
            if runs:
                gaps.append(k - start)
            state, start = True, k
        elif not v and state:
            runs.append(k - start)
            state, start = False, k
    if state:
        runs.append(n_samples - start)

    real_gaps = 0
    if len(runs) >= 2:
        pos = 0
        for r_idx, r_len in enumerate(runs[:-1]):
            pos += r_len
            g_len = gaps[r_idx]
            if g_len >= 3 and float(np.median(cur_prof[pos : pos + g_len])) < max(3.0, peak * 0.14):
                real_gaps += 1
            pos += g_len
    n_runs = len([r for r in runs if r >= 2])

    # Autocorrelation periodicity
    p = res_prof - res_prof.mean()
    ac_peak = 0.0
    if n_samples >= 45 and float(np.std(p)) > 1.5:
        ac = np.correlate(p, p, mode='full')[n_samples - 1 :]
        ac = ac / (ac[0] + 1e-6)
        hi_lag = min(80, n_samples // 2)
        neg_idx = np.where(ac[:hi_lag] < 0.15)[0]
        if len(neg_idx) > 0 and neg_idx[0] + 3 < hi_lag:
            ac_peak = float(np.max(ac[neg_idx[0] + 2 : hi_lag]))

    # Red-green oscillation distinguishes strobe planes from smoothly pink fireballs
    rg = col_r - col_g
    rg_bright = rg[on_mask] if on_mask.sum() >= 5 else rg
    rg_std = float(np.std(rg_bright))
    red_on = (rg > 18.0) & (res_prof > 6.0)
    red_transitions = int(np.sum(np.abs(np.diff(red_on.astype(int)))))
    red_oscillating = (red_transitions >= 4) and (rg_std > 12.0)

    nz_idx = np.where(active)[0]
    sub = res_prof[nz_idx[0] : nz_idx[-1] + 1]
    cv_sub = float(np.std(sub) / (np.mean(sub) + 1e-5))
    edge_min = min(float(sub[: max(1, len(sub) // 8)].mean()), float(sub[-max(1, len(sub) // 8) :].mean()))
    edge_ratio = edge_min / (float(np.percentile(sub, 95)) + 1e-5)

    margin = 14
    touches_edge = int(
        (x1 < margin or x1 > img_w - margin or y1 < margin or y1 > img_h - margin)
        + (x2 < margin or x2 > img_w - margin or y2 < margin or y2 > img_h - margin)
    )
    twin_frac = float((side_max > max(5.0, peak * 0.25)).mean())

    bx1, bx2 = max(0, int(min(x1, x2) - 20)), min(img_w, int(max(x1, x2) + 20))
    by1, by2 = max(0, int(min(y1, y2) - 20)), min(img_h, int(max(y1, y2) + 20))
    clutter = float((res[by1:by2, bx1:bx2] > 2.5).sum()) / max(1.0, float(lit_px))

    bm = res_prof > max(2.5, peak * 0.35)
    rgb = [round(float(col_r[bm].mean()), 1), round(float(col_g[bm].mean()), 1), round(float(col_b[bm].mean()), 1)] if bm.any() else [0, 0, 0]
    _, ang, _, _ = compute_line_geom(x1, y1, x2, y2)
    score = float(np.sum(np.maximum(res_prof - bg_prof, 0.0)))

    return {
        'x1': round(x1, 1), 'y1': round(y1, 1), 'x2': round(x2, 1), 'y2': round(y2, 1),
        'len': round(L, 1), 'lit_px': lit_px, 'line_snr_px': line_snr_px, 'ang': round(ang, 1),
        'peak': round(peak, 1), 'mean_active': round(mean_active, 2),
        'contrast': round(contrast, 2), 'score': round(score, 1),
        'fill': round(fill_ratio, 3), 'n_runs': n_runs, 'real_gaps': real_gaps,
        'ac_peak': round(ac_peak, 3), 'rg_std': round(rg_std, 1),
        'red_trans': red_transitions, 'red_osc': bool(red_oscillating),
        'cv': round(cv_sub, 3), 'edge_ratio': round(edge_ratio, 3),
        'touches_edge': touches_edge, 'twin_frac': round(twin_frac, 3),
        'clutter': round(clutter, 2), 'rgb': rgb,
    }


def detect_in_frame(res: np.ndarray, hp_cur: np.ndarray, bgr: np.ndarray):
    h, w = res.shape
    nz_frac = float((res > 2.5).mean())
    thr = 2.0 if nz_frac <= 0.015 else max(3.5, float(np.percentile(res, 99.2)))
    mask = (res > thr).astype(np.uint8) * 255
    if nz_frac > 0.008:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for c in range(1, num):
            if stats[c, cv2.CC_STAT_AREA] > 1200:
                mask[labels == c] = 0

    segs = []
    lines = cv2.HoughLinesP(mask, rho=1.0, theta=np.pi / 180.0, threshold=9, minLineLength=15, maxLineGap=14)
    if lines is not None and len(lines) > 250:
        mask2 = (res > max(thr + 2.0, 5.0)).astype(np.uint8) * 255
        lines = cv2.HoughLinesP(mask2, rho=1.0, theta=np.pi / 180.0, threshold=12, minLineLength=18, maxLineGap=12)
    if lines is not None:
        for l in lines[:, 0]:
            segs.append((float(l[0]), float(l[1]), float(l[2]), float(l[3])))

    num2, labels2, stats2, _ = cv2.connectedComponentsWithStats((res > max(thr, 3.0)).astype(np.uint8), 8)
    if num2 < 800:
        for c in range(1, num2):
            area = stats2[c, cv2.CC_STAT_AREA]
            if area < 6 or area > 1500:
                continue
            if max(stats2[c, cv2.CC_STAT_WIDTH], stats2[c, cv2.CC_STAT_HEIGHT]) < 11:
                continue
            ys, xs = np.where(labels2 == c)
            pts = np.column_stack([xs, ys]).astype(np.float64)
            mean = pts.mean(axis=0)
            _, S, vt = np.linalg.svd(pts - mean, full_matrices=False)
            if len(S) >= 2 and (S[0] / (S[1] + 0.5)) >= 3.2:
                ux, uy = vt[0]
                ts = (pts[:, 0] - mean[0]) * ux + (pts[:, 1] - mean[1]) * uy
                segs.append((
                    float(mean[0] + ux * ts.min()), float(mean[1] + uy * ts.min()),
                    float(mean[0] + ux * ts.max()), float(mean[1] + uy * ts.max()),
                ))

    merged = merge_collinear_segments(segs)
    results = []
    for x1, y1, x2, y2 in merged:
        info = analyze_streak(x1, y1, x2, y2, res, hp_cur, bgr, w, h)
        if info is None:
            continue
        if info['clutter'] > 9.0 and info['peak'] < 50:
            continue
        if info['score'] < 35.0 and info['peak'] < 10.0:
            continue
        results.append(info)
    results.sort(key=lambda d: d['score'], reverse=True)
    return results[:5], round(nz_frac, 4)


def mark_multiframe(frame_dets: list[dict]) -> None:
    n = len(frame_dets)
    for i in range(n):
        for s in frame_dets[i]['streaks']:
            s['mf_hit'] = 0
            s['mf_frames'] = []
            for d in (-2, -1, 1, 2):
                j = i + d
                if not (0 <= j < n):
                    continue
                for o in frame_dets[j]['streaks']:
                    if ang_diff(s['ang'], o['ang']) <= 6.0:
                        pd1 = dist_point_to_line((o['x1'] + o['x2']) / 2, (o['y1'] + o['y2']) / 2, s['x1'], s['y1'], s['x2'], s['y2'])
                        pd2 = dist_point_to_line((s['x1'] + s['x2']) / 2, (s['y1'] + s['y2']) / 2, o['x1'], o['y1'], o['x2'], o['y2'])
                        if min(pd1, pd2) <= 22.0:
                            s['mf_hit'] += 1
                            s['mf_frames'].append(frame_dets[j]['file'])


def classify_streak(s: dict):
    reasons = []
    is_mf = s['mf_hit'] >= 1
    is_strobe = (s['real_gaps'] >= 3 and s['ac_peak'] >= 0.35) or (s['real_gaps'] >= 5 and s['fill'] < 0.68)
    is_red_osc = s['red_osc'] and (s['real_gaps'] >= 2 or is_mf or s['ac_peak'] >= 0.30)
    is_twin = s['twin_frac'] >= 0.32 and s['peak'] > 15.0

    if is_twin:
        reasons.append('twin')
    if is_strobe:
        reasons.append('strobe')
    if is_red_osc:
        reasons.append('red_osc')
    if is_mf:
        reasons.append(f"mf{s['mf_hit']}")

    if is_red_osc or is_twin or (is_strobe and is_mf):
        return 'airplane', reasons
    if is_mf:
        return 'sat_or_plane_mf', reasons
    if is_strobe:
        return 'likely_airplane', reasons
    if s['touches_edge'] >= 2 and s['cv'] < 0.35 and s['edge_ratio'] > 0.45:
        reasons.append('edge2edge_flat')
        return 'likely_satellite', reasons
    return 'meteor_candidate', reasons


def scan_sequence(base_dir: str, rel_seq: str, camera: str, dilate_px: int = 5) -> list[dict]:
    seq_dir = os.path.join(base_dir, rel_seq)
    files = list_raw_files(seq_dir)
    print(f'\n=== [{camera}] {rel_seq} ({len(files)} frames) ===', flush=True)
    t0 = time.time()
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))

    def load_idx(idx: int):
        if 0 <= idx < len(files):
            bgr = read_arw_preview_bgr(os.path.join(seq_dir, files[idx]))
            if bgr is None:
                return None, None, None
            hp = make_hp(bgr)
            return bgr, hp, cv2.dilate(hp, kern)
        return None, None, None

    buf = [None, load_idx(0) if files else (None, None, None), load_idx(1) if len(files) >= 2 else (None, None, None)]
    dets = []
    for i in range(len(files)):
        bgr, hp, _ = buf[1]
        streaks, nz_frac = [], 0.0
        if hp is not None:
            nb = np.zeros_like(hp)
            if buf[0] is not None and buf[0][2] is not None:
                nb = np.maximum(nb, buf[0][2])
            if buf[2] is not None and buf[2][2] is not None:
                nb = np.maximum(nb, buf[2][2])
            res = np.maximum(hp - nb, 0.0)
            streaks, nz_frac = detect_in_frame(res, hp, bgr)
        dets.append({'camera': camera, 'seq': rel_seq, 'file': files[i], 'idx': i, 'nz_frac': nz_frac, 'streaks': streaks})
        if (i + 1) % 100 == 0 or i == len(files) - 1:
            print(f'  [{i+1}/{len(files)}] hits={sum(1 for d in dets if d["streaks"])} ({time.time()-t0:.1f}s)', flush=True)
        buf[0], buf[1] = buf[1], buf[2]
        buf[2] = load_idx(i + 2)

    mark_multiframe(dets)
    for fd in dets:
        cls_list = []
        for s in fd['streaks']:
            cls, rsn = classify_streak(s)
            s['cls'], s['reasons'] = cls, rsn
            cls_list.append(cls)
        if 'meteor_candidate' in cls_list:
            fd['frame_cls'] = 'meteor_candidate'
        elif 'likely_satellite' in cls_list:
            fd['frame_cls'] = 'likely_satellite'
        elif cls_list:
            fd['frame_cls'] = 'airplane_or_sat'
        else:
            fd['frame_cls'] = 'empty'
    return dets


def main():
    ap = argparse.ArgumentParser(description='Fast meteor screening & plane/sat classification on RAW sequences.')
    ap.add_argument('--base', required=True, help='Dataset root directory')
    ap.add_argument('--seq', nargs='+', required=True, help='One or more sequence paths relative to --base')
    ap.add_argument('--camera', default='CAM', help='Camera label saved into JSON')
    ap.add_argument('--out', required=True, help='Output JSON path')
    ap.add_argument('--dilate', type=int, default=5, help='Star-drift dilation kernel size (px at preview res)')
    args = ap.parse_args()

    all_dets = []
    for rel in args.seq:
        all_dets.extend(scan_sequence(args.base, rel, args.camera, dilate_px=args.dilate))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(all_dets, f, ensure_ascii=False)

    print('\n=== SUMMARY ===')
    for rel in args.seq:
        sub = [d for d in all_dets if d['seq'] == rel]
        nm = sum(1 for d in sub if d['frame_cls'] == 'meteor_candidate')
        ns = sum(1 for d in sub if d['frame_cls'] == 'likely_satellite')
        na = sum(1 for d in sub if d['frame_cls'] == 'airplane_or_sat')
        print(f'  {rel:32s} | total={len(sub):4d} | meteor_cand={nm:3d} | likely_sat={ns:2d} | air/sat={na:3d}')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
