"""Stage 4: Solve exact 3D celestial-pole SO(3) + Brown-Conrady (k1,k2,k3) distortion model.

Handles strong wide-angle mustache distortion (e.g. Samyang 14mm T3.1) across multi-hour
untracked sequences to sub-pixel precision using pure NumPy Levenberg-Marquardt.
Also provides --check-raw-tif to measure the exact embedded-JPEG -> full-RAW readout offset.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

from arw_utils import imread_u, imwrite_u, list_raw_files, read_arw_preview_bgr, read_exif_timestamp, rodrigues_mat

SIDEREAL_OMEGA = 2.0 * math.pi / 86164.0905  # rad/s


def ray_to_pix(rays: np.ndarray, f: float, cx: float, cy: float, k1: float, k2: float, k3: float) -> np.ndarray:
    xu = rays[:, 0] / rays[:, 2]
    yu = rays[:, 1] / rays[:, 2]
    r2 = xu * xu + yu * yu
    d = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    return np.column_stack([xu * d * f + cx, yu * d * f + cy])


def pix_to_ray(pts: np.ndarray, f: float, cx: float, cy: float, k1: float, k2: float, k3: float) -> np.ndarray:
    xd = (pts[:, 0] - cx) / f
    yd = (pts[:, 1] - cy) / f
    xu, yu = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = xu * xu + yu * yu
        d = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xu, yu = xd / d, yd / d
    rays = np.column_stack([xu, yu, np.ones_like(xu)])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


def refine_centroid(hp: np.ndarray, x: float, y: float) -> tuple[float, float]:
    h, w = hp.shape
    xi, yi = int(round(x)), int(round(y))
    if xi < 3 or xi >= w - 3 or yi < 3 or yi >= h - 3:
        return x, y
    patch = hp[yi - 2 : yi + 3, xi - 2 : xi + 3]
    s = float(patch.sum())
    if s <= 1e-3:
        return x, y
    gx, gy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
    return float(xi + (patch * gx).sum() / s), float(yi + (patch * gy).sum() / s)


def build_horizon_masks(seq_dir: str, files: list[str], out_dir: str, dark_end_idx: int, has_horizon: bool):
    sample_idxs = np.linspace(0, max(1, dark_end_idx), min(12, len(files))).astype(int)
    med = np.median(
        np.stack([cv2.cvtColor(read_arw_preview_bgr(os.path.join(seq_dir, files[i])), cv2.COLOR_BGR2GRAY) for i in sample_idxs], axis=0),
        axis=0,
    )
    H, W = med.shape
    if not has_horizon:
        sky_mask = np.full((H, W), 255, dtype=np.uint8)
        mtn_mask = np.zeros((H, W), dtype=np.uint8)
    else:
        thr = max(3.0, float(np.percentile(med[: H // 2, :], 25)) * 0.55)
        dark = (med <= thr).astype(np.uint8)
        _, labels, _, _ = cv2.connectedComponentsWithStats(dark, 8)
        # Only label connected components attached to the bottom edge (ignores corner vignetting!)
        bot_labels = set(np.unique(labels[H - 1, :])) - {0}
        mtn_mask = np.isin(labels, list(bot_labels)).astype(np.uint8) * 255
        mtn_dil = cv2.dilate(mtn_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        sky_mask = (255 - mtn_dil).astype(np.uint8)

    imwrite_u(os.path.join(out_dir, 'sky_mask_preview.png'), sky_mask)
    imwrite_u(os.path.join(out_dir, 'mtn_mask_preview.png'), mtn_mask)
    vis = cv2.cvtColor(np.clip(med.astype(np.float32) * 5.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    vis[cv2.Canny(sky_mask, 50, 150) > 0] = (0, 255, 0)
    imwrite_u(os.path.join(out_dir, 'ridge_mask_check.jpg'), vis)
    return sky_mask, mtn_mask, W, H


def check_raw_offset(seq_dir: str, sample_raw: str, raw_tif_path: str, out_dir: str, black_level: float = 512.0):
    prev = read_arw_preview_bgr(os.path.join(seq_dir, sample_raw))
    tif = imread_u(raw_tif_path, cv2.IMREAD_UNCHANGED)
    if prev is None or tif is None:
        raise RuntimeError('Failed reading sample RAW preview or decoded TIFF.')
    ph, pw = prev.shape[:2]
    th, tw = tif.shape[:2]
    tif_s = np.clip((tif[:, :, 1].astype(np.float32) - black_level) / 15.0, 0, 255).astype(np.uint8)
    tif_d = cv2.resize(tif_s, (pw, ph), interpolation=cv2.INTER_AREA)

    def hp(g):
        gf = g.astype(np.float32)
        return np.clip((gf - cv2.GaussianBlur(gf, (0, 0), 4)) * 5.0, 0, 255).astype(np.uint8)

    orb = cv2.ORB_create(1000)
    kp1, d1 = orb.detectAndCompute(hp(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)), None)
    kp2, d2 = orb.detectAndCompute(hp(tif_d), None)
    ms = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)[:200]
    p1 = np.float32([kp1[m.queryIdx].pt for m in ms])
    p2 = np.float32([kp2[m.trainIdx].pt for m in ms])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    sx, sy = float(M[0, 0] * (tw / pw)), float(M[1, 1] * (th / ph))
    ox, oy = float(M[0, 2] * (tw / pw)), float(M[1, 2] * (th / ph))
    info = {'full_w': tw, 'full_h': th, 'sx': sx, 'sy': sy, 'ox': ox, 'oy': oy, 'inliers': int(inl.sum()), 'matches': len(ms)}
    print(f'RAW offset verified ({info["inliers"]}/{info["matches"]} inliers):')
    print(f'  full={tw}x{th}  sx={sx:.5f}  sy={sy:.5f}  ox={ox:.2f}  oy={oy:.2f}')
    model_path = os.path.join(out_dir, 'sky_model.json')
    if os.path.exists(model_path):
        m = json.load(open(model_path, encoding='utf-8'))
        m['raw_transform'] = info
        with open(model_path, 'w', encoding='utf-8') as f:
            json.dump(m, f, indent=2)
        print(f'Updated raw_transform inside {model_path}')


def main():
    ap = argparse.ArgumentParser(description='Solve exact SO(3) celestial-pole + radial distortion model.')
    ap.add_argument('--seq-dir', required=True, help='Absolute path to sequence RAW folder')
    ap.add_argument('--out', required=True, help='Output directory for sky_model.json & masks')
    ap.add_argument('--focal-mm', type=float, default=14.0, help='Nominal focal length (mm)')
    ap.add_argument('--sensor-width-mm', type=float, default=36.0, help='Sensor width (36=FF, 23.5=APS-C)')
    ap.add_argument('--dark-end-idx', type=int, default=-1, help='Last dark-sky frame index (-1 = auto/all)')
    ap.add_argument('--ref-idx', type=int, default=-1, help='Reference frame index (-1 = middle of dark window)')
    ap.add_argument('--has-horizon', action='store_true', help='Mask fixed mountain/tree horizon attached to bottom edge')
    ap.add_argument('--init-k1', type=float, default=-0.04, help='Initial radial distortion guess')
    ap.add_argument('--check-raw-tif', default='', help='Optional decoded full-res TIFF to calibrate preview->RAW border offset')
    ap.add_argument('--sample-raw', default='', help='Filename matching --check-raw-tif')
    ap.add_argument('--black-level', type=float, default=512.0, help='Sensor raw black level for offset check')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.check_raw_tif:
        if not args.sample_raw:
            raise ValueError('--sample-raw is required with --check-raw-tif')
        check_raw_offset(args.seq_dir, args.sample_raw, args.check_raw_tif, args.out, args.black_level)
        return

    files = list_raw_files(args.seq_dir)
    dark_end = (len(files) - 1) if args.dark_end_idx < 0 else min(args.dark_end_idx, len(files) - 1)
    ref_idx = (dark_end // 2) if args.ref_idx < 0 else args.ref_idx

    sky_mask, _, W, H = build_horizon_masks(args.seq_dir, files, args.out, dark_end, args.has_horizon)
    star_mask = sky_mask.copy()
    star_mask[:25, :] = 0
    star_mask[H - 25 :, :] = 0
    star_mask[:, :25] = 0
    star_mask[:, W - 25 :] = 0

    f0 = args.focal_mm / args.sensor_width_mm * W
    cx0, cy0 = W / 2.0, H / 2.0

    # Pick up to 8 evenly spaced calibration frames across the dark window
    cal_idxs = sorted(set(np.linspace(0, dark_end, min(7, len(files))).astype(int).tolist()))
    pairs = [(cal_idxs[i], cal_idxs[j]) for i in range(len(cal_idxs)) for j in range(i + 1, len(cal_idxs)) if j - i in (2, 3, 4)]
    if not pairs:
        pairs = [(cal_idxs[0], cal_idxs[-1])]

    def load_feats(idx: int):
        b = read_arw_preview_bgr(os.path.join(args.seq_dir, files[idx]))
        g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = np.maximum(g - cv2.GaussianBlur(g, (0, 0), 4.0), 0.0)
        u8 = np.clip(hp * 5.5, 0, 255).astype(np.uint8)
        kp, des = cv2.ORB_create(nfeatures=2200).detectAndCompute(u8, star_mask)
        return hp, kp, des, read_exif_timestamp(os.path.join(args.seq_dir, files[idx]))

    needed = sorted({i for a, b in pairs for i in (a, b)})
    print(f'Loading {len(needed)} calibration frames across {len(pairs)} pairs (f0={f0:.1f}px)...')
    cache = {i: load_feats(i) for i in needed}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    obs, pole_vecs = [], []

    for a, b in pairs:
        hpa, kpa, da, ta = cache[a]
        hpb, kpb, db, tb = cache[b]
        if da is None or db is None:
            continue
        ms = sorted(bf.match(da, db), key=lambda m: m.distance)[:450]
        if len(ms) < 20:
            continue
        p1 = np.array([refine_centroid(hpa, *kpa[m.queryIdx].pt) for m in ms])
        p2 = np.array([refine_centroid(hpb, *kpb[m.trainIdx].pt) for m in ms])
        v1 = pix_to_ray(p1, f0, cx0, cy0, args.init_k1, 0.0, 0.0)
        v2 = pix_to_ray(p2, f0, cx0, cy0, args.init_k1, 0.0, 0.0)
        best_inl, best_R = None, np.eye(3)
        rng = np.random.default_rng(a * 1000 + b)
        for _ in range(250):
            idx = rng.choice(len(p1), 3, replace=False)
            U, _, Vt = np.linalg.svd(v1[idx].T @ v2[idx])
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1] *= -1
                R = Vt.T @ U.T
            err = np.linalg.norm(ray_to_pix(v1 @ R.T, f0, cx0, cy0, args.init_k1, 0.0, 0.0) - p2, axis=1)
            inl = err < 3.5
            if best_inl is None or inl.sum() > best_inl.sum():
                best_inl, best_R = inl, R
        if best_inl is None or best_inl.sum() < 12:
            continue
        U, _, Vt = np.linalg.svd(v1[best_inl].T @ v2[best_inl])
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        rvec, _ = cv2.Rodrigues(R)
        ang = float(np.linalg.norm(rvec))
        axis = (rvec / max(ang, 1e-9)).ravel()
        if axis[2] < 0:
            axis = -axis
        pole_vecs.append(axis)
        obs.append((tb - ta, p1[best_inl], p2[best_inl]))
        print(f'  pair ({a:3d},{b:3d}) dt={(tb-ta)/60:5.1f}m | inliers={int(best_inl.sum()):3d}/{len(p1)} | rot={math.degrees(ang):.2f}°')

    if not pole_vecs:
        raise RuntimeError('Failed to match enough stars across calibration pairs.')

    pole0 = np.mean(pole_vecs, axis=0)
    pole0 /= np.linalg.norm(pole0)
    if pole0[2] < 0:
        pole0 = -pole0

    def eval_sign(sgn: float) -> float:
        dt0, p10, p20 = obs[0]
        R = rodrigues_mat(pole0, sgn * SIDEREAL_OMEGA * dt0)
        pred = ray_to_pix(pix_to_ray(p10, f0, cx0, cy0, args.init_k1, 0, 0) @ R.T, f0, cx0, cy0, args.init_k1, 0, 0)
        return float(np.median(np.linalg.norm(pred - p20, axis=1)))

    omega_sign = 1.0 if eval_sign(1.0) < eval_sign(-1.0) else -1.0
    p = np.array([f0, cx0, cy0, args.init_k1, 0.0, 0.0, pole0[0], pole0[1]], dtype=np.float64)
    scales = np.array([10.0, 5.0, 5.0, 0.01, 0.01, 0.01, 0.002, 0.002])

    def residuals(params):
        f, cx, cy, k1, k2, k3, px, py = params
        pz = math.sqrt(max(1e-6, 1.0 - px * px - py * py))
        pole = np.array([px, py, pz])
        return np.concatenate([
            (ray_to_pix(pix_to_ray(p1, f, cx, cy, k1, k2, k3) @ rodrigues_mat(pole, omega_sign * SIDEREAL_OMEGA * dt).T, f, cx, cy, k1, k2, k3) - p2).ravel()
            for dt, p1, p2 in obs
        ])

    for it in range(25):
        if it == 3:
            f, cx, cy, k1, k2, k3, px, py = p
            pz = math.sqrt(max(1e-6, 1.0 - px * px - py * py))
            pole = np.array([px, py, pz])
            obs = [
                (dt, p1[err < 2.5], p2[err < 2.5])
                for dt, p1, p2 in obs
                for err in [np.linalg.norm(ray_to_pix(pix_to_ray(p1, f, cx, cy, k1, k2, k3) @ rodrigues_mat(pole, omega_sign * SIDEREAL_OMEGA * dt).T, f, cx, cy, k1, k2, k3) - p2, axis=1)]
            ]
        r0 = residuals(p)
        J = np.zeros((len(r0), len(p)), dtype=np.float64)
        for j in range(len(p)):
            eps = scales[j] * 1e-3
            pj = p.copy()
            pj[j] += eps
            J[:, j] = (residuals(pj) - r0) / eps
        JTJ = J.T @ J + 1e-3 * np.diag(np.maximum(np.diag(J.T @ J), 1.0))
        step = -np.linalg.solve(JTJ, J.T @ r0)
        c0 = float(np.mean(r0 ** 2))
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            p_try = p + alpha * step
            if float(np.mean(residuals(p_try) ** 2)) < c0:
                p, accepted = p_try, True
                break
        if not accepted or np.linalg.norm(step) < 1e-5:
            break

    f, cx, cy, k1, k2, k3, px, py = p
    pz = math.sqrt(max(1e-6, 1.0 - px * px - py * py))
    pole = np.array([px, py, pz])
    errs = np.linalg.norm(residuals(p).reshape(-1, 2), axis=1)
    pole_px = ray_to_pix(pole[None, :], f, cx, cy, k1, k2, k3)[0]

    model = {
        'w_ref': W, 'h_ref': H,
        'f': float(f), 'cx': float(cx), 'cy': float(cy),
        'k1': float(k1), 'k2': float(k2), 'k3': float(k3),
        'pole': pole.tolist(), 'pole_px': pole_px.tolist(),
        'omega_rad_s': float(SIDEREAL_OMEGA * omega_sign),
        'ref_idx': ref_idx, 'ref_file': files[ref_idx],
        'ref_ts': read_exif_timestamp(os.path.join(args.seq_dir, files[ref_idx])),
        'has_horizon': bool(args.has_horizon),
        'median_err_px': float(np.median(errs)),
        'p90_err_px': float(np.percentile(errs, 90)),
        'rms_px': float(np.sqrt(np.mean(errs ** 2))),
        'n_matches': int(len(errs)),
    }
    out_json = os.path.join(args.out, 'sky_model.json')
    with open(out_json, 'w', encoding='utf-8') as fp:
        json.dump(model, fp, indent=2)
    print(f'\nSOLVED ({len(errs)} star pairs):')
    print(f'  f={f:.2f}px (~{f / W * args.sensor_width_mm:.2f}mm) c=({cx:.1f},{cy:.1f}) k=({k1:.5f},{k2:.5f},{k3:.5f})')
    print(f'  median_err={model["median_err_px"]:.3f}px  p90={model["p90_err_px"]:.3f}px  RMS={model["rms_px"]:.3f}px')
    print(f'  Saved {out_json}')


if __name__ == '__main__':
    main()
