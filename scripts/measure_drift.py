"""Stage 3: Measure horizon shift, sky drift, field rotation, and overlap per meteor sequence."""
from __future__ import annotations

import argparse
import math
import os

import cv2
import numpy as np

from arw_utils import list_raw_files, read_arw_preview_bgr, read_exif_timestamp


def fg_shift(bgr_ref: np.ndarray, bgr_cur: np.ndarray):
    h, w = bgr_ref.shape[:2]
    g1 = cv2.cvtColor(bgr_ref[int(h * 0.55) :, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(bgr_cur[int(h * 0.55) :, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    e1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3))
    e2 = cv2.magnitude(cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3))
    win = cv2.createHanningWindow((w, e1.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(e1 * win, e2 * win)
    return math.hypot(dx, dy), resp


def star_match_drift(bgr_a: np.ndarray, bgr_b: np.ndarray):
    def get_kps(bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = np.maximum(g - cv2.GaussianBlur(g, (0, 0), 5), 0)
        u8 = np.clip(hp * 4, 0, 255).astype(np.uint8)
        return cv2.ORB_create(nfeatures=600).detectAndCompute(u8, None)

    kp1, d1 = get_kps(bgr_a)
    kp2, d2 = get_kps(bgr_b)
    if d1 is None or d2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)[:120]
    if len(matches) < 8:
        return None
    p1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    p2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inl is None or inl.sum() < 6:
        return None
    ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    h, w = bgr_a.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    cd = math.hypot((M[0, 0] * cx + M[0, 1] * cy + M[0, 2]) - cx, (M[1, 0] * cx + M[1, 1] * cy + M[1, 2]) - cy)
    return cd, ang, int(inl.sum())


def main():
    ap = argparse.ArgumentParser(description='Rank meteor sequences by tripod stability and overlap.')
    ap.add_argument('--base', required=True, help='Dataset root directory')
    ap.add_argument('--confirmed', required=True, help='Directory containing confirmed meteor RAW files')
    ap.add_argument('--seq', nargs='+', required=True, help='Sequence paths relative to --base')
    ap.add_argument('--no-horizon', action='store_true', help='Skip foreground shift check (pure-sky telephoto)')
    args = ap.parse_args()

    conf_set = set(list_raw_files(args.confirmed))
    print(f"{'Sequence':30s} {'#M':>3s} {'Span(m)':>7s} {'Rot':>6s} {'FG_max':>7s} {'Drift%':>7s} {'SkyRot':>7s} {'Overlap':>8s}")
    print('-' * 88)
    for rel in args.seq:
        sd = os.path.join(args.base, rel)
        mfiles = [f for f in list_raw_files(sd) if f in conf_set]
        if len(mfiles) < 2:
            print(f'{rel:30s} {len(mfiles):3d}  (need >=2 confirmed meteors)')
            continue
        t0 = read_exif_timestamp(os.path.join(sd, mfiles[0]))
        t1 = read_exif_timestamp(os.path.join(sd, mfiles[-1]))
        span_min = (t1 - t0) / 60.0 if t1 > t0 else 0.0
        rot_deg = span_min * 0.25

        sample_idx = np.unique(np.linspace(0, len(mfiles) - 1, min(8, len(mfiles))).astype(int))
        b_ref = read_arw_preview_bgr(os.path.join(sd, mfiles[sample_idx[len(sample_idx) // 2]]))
        if args.no_horizon:
            fg_str = '    N/A'
        else:
            fg_max = 0.0
            for k in sample_idx:
                d, resp = fg_shift(b_ref, read_arw_preview_bgr(os.path.join(sd, mfiles[k])))
                if resp > 0.08:
                    fg_max = max(fg_max, d)
            fg_str = f'{fg_max:6.1f}p'

        b0 = read_arw_preview_bgr(os.path.join(sd, mfiles[0]))
        b1 = read_arw_preview_bgr(os.path.join(sd, mfiles[-1]))
        w = b0.shape[1]
        r1 = star_match_drift(b0, b_ref)
        r2 = star_match_drift(b_ref, b1)
        if r1 and r2:
            td = (r1[0] + r2[0]) / w * 100.0
            tr = abs(r1[1]) + abs(r2[1])
            ov = max(0.0, 100.0 - td * 0.6)
            sd_str, sr_str, ov_str = f'{td:6.1f}%', f'{tr:6.1f}°', f'~{ov:5.0f}%'
        else:
            sd_str, sr_str, ov_str = '  fail ', '  fail ', '   part'
        print(f'{rel:30s} {len(mfiles):3d} {span_min:7.1f} {rot_deg:5.1f}° {fg_str} {sd_str} {sr_str} {ov_str}')


if __name__ == '__main__':
    main()
