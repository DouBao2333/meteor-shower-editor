"""Stage 2: Generate stretched RGB + residual zoomed contact sheets for visual verification."""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from arw_utils import imwrite_u, list_raw_files, read_arw_preview_bgr
from detect_meteors import make_hp


def stretch_bgr(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float32)
    lo = float(np.percentile(f, 3))
    hi = max(float(np.percentile(f, 99.65)), lo + 25.0)
    return (np.power(np.clip((f - lo) / (hi - lo), 0.0, 1.0), 0.72) * 255.0).astype(np.uint8)


def default_candidate_filter(d: dict, s: dict, dense_starfield: bool) -> bool:
    if s['cls'] != 'meteor_candidate':
        return False
    if d['nz_frac'] > 0.03 and s['fill'] < 0.75:
        return False
    if not dense_starfield:
        return (
            (s['clutter'] <= 4.5 and s['lit_px'] >= 13 and s['score'] >= 75)
            or (s['clutter'] <= 2.5 and s['lit_px'] >= 12 and s['score'] >= 45 and s['fill'] >= 0.30)
            or (s['fill'] >= 0.68 and s['score'] >= 200 and s['clutter'] <= 7.0)
        )
    return (
        (s['clutter'] <= 6.5 and s['lit_px'] >= 20 and s['score'] >= 180 and s['len'] >= 30)
        or (s['clutter'] <= 4.0 and s['lit_px'] >= 15 and s['score'] >= 90 and s['len'] >= 22 and s['fill'] >= 0.35)
        or (s['fill'] >= 0.70 and s['score'] >= 300 and s['clutter'] <= 9.0)
    )


def main():
    ap = argparse.ArgumentParser(description='Generate visual verification contact sheets from Stage 1 JSON.')
    ap.add_argument('--base', required=True, help='Dataset root directory')
    ap.add_argument('--scan', required=True, help='Stage 1 scan JSON path')
    ap.add_argument('--out', required=True, help='Output directory for sheets + manifest')
    ap.add_argument('--camera', default='CAM', help='Prefix label for output sheets')
    ap.add_argument('--per-sheet', type=int, default=20, help='Candidates per contact sheet')
    ap.add_argument('--dense-starfield', action='store_true', help='Relax clutter threshold for narrow/telephoto lenses (e.g. 50mm+)')
    ap.add_argument('--rescue-green', action='store_true', help='Instead list continuous green streaks flagged as multi-frame')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = json.load(open(args.scan, encoding='utf-8'))

    seq_files = {}
    for d in data:
        seq = d['seq']
        if seq not in seq_files:
            seq_files[seq] = list_raw_files(os.path.join(args.base, seq))

    items = []
    for d in data:
        if args.rescue_green:
            if d['frame_cls'] != 'airplane_or_sat':
                continue
            for s in d['streaks']:
                r, g, b = s['rgb']
                if s['real_gaps'] == 0 and s['len'] >= 30 and not s['red_osc'] and g > max(r, b) + 2.5 and s['fill'] >= 0.45:
                    items.append((d, s))
                    break
        else:
            good = [s for s in d['streaks'] if default_candidate_filter(d, s, args.dense_starfield)]
            if good:
                good.sort(key=lambda s: s['score'], reverse=True)
                items.append((d, good[0]))

    tag = 'rescue_green' if args.rescue_green else 'review'
    print(f'[{args.camera}] {tag}: {len(items)} frames -> {math.ceil(len(items) / args.per_sheet) if items else 0} sheet(s)')
    if not items:
        return

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hp_cache = {}

    def get_hp_d(seq: str, idx: int):
        fl = seq_files[seq]
        if not (0 <= idx < len(fl)):
            return None
        key = (seq, idx)
        if key not in hp_cache:
            if len(hp_cache) > 10:
                hp_cache.clear()
            bgr = read_arw_preview_bgr(os.path.join(args.base, seq, fl[idx]))
            hp_cache[key] = cv2.dilate(make_hp(bgr), kern) if bgr is not None else None
        return hp_cache[key]

    cols, rows = 4, math.ceil(args.per_sheet / 4)
    tw, th = 480, 260
    pw, ph = (tw - 6) // 2, th - 26
    manifest = []

    for s_idx in range(0, len(items), args.per_sheet):
        chunk = items[s_idx : s_idx + args.per_sheet]
        sheet = Image.new('RGB', (cols * tw, rows * th), (12, 12, 12))
        draw = ImageDraw.Draw(sheet)
        for k, (d, st) in enumerate(chunk):
            gid = s_idx + k + 1
            seq, fn, idx = d['seq'], d['file'], d['idx']
            bgr = read_arw_preview_bgr(os.path.join(args.base, seq, fn))
            hp = make_hp(bgr)
            nb = np.zeros_like(hp)
            for off in (-1, 1):
                hd = get_hp_d(seq, idx + off)
                if hd is not None:
                    nb = np.maximum(nb, hd)
            res = np.maximum(hp - nb, 0.0)

            h, w = res.shape
            x1, y1, x2, y2 = st['x1'], st['y1'], st['x2'], st['y2']
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            hw = min(w // 2, max(120, int(abs(x2 - x1) * 0.65) + 60))
            hh = min(h // 2, max(120, int(abs(y2 - y1) * 0.65) + 60))
            asp = pw / ph
            if hw / max(hh, 1) < asp:
                hw = min(w // 2, int(hh * asp))
            else:
                hh = min(h // 2, int(hw / asp))
            xa, xb = max(0, int(cx - hw)), min(w, int(cx + hw))
            ya, yb = max(0, int(cy - hh)), min(h, int(cy + hh))
            if xb - xa < 40 or yb - ya < 40:
                xa, xb, ya, yb = 0, w, 0, h

            rgb_crop = cv2.cvtColor(stretch_bgr(bgr[ya:yb, xa:xb]), cv2.COLOR_BGR2RGB)
            gain = 10.0 if st['peak'] < 25 else (5.0 if st['peak'] < 60 else 3.0)
            res_crop = cv2.cvtColor(np.clip(res[ya:yb, xa:xb] * gain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)

            sx, sy = pw / max(1, xb - xa), ph / max(1, yb - ya)
            im_rgb = Image.fromarray(rgb_crop).resize((pw, ph))
            im_res = Image.fromarray(res_crop).resize((pw, ph))
            dr = ImageDraw.Draw(im_res)
            px1, py1 = int((x1 - xa) * sx), int((y1 - ya) * sy)
            px2, py2 = int((x2 - xa) * sx), int((y2 - ya) * sy)
            L = max(1.0, math.hypot(px2 - px1, py2 - py1))
            ux, uy = (px2 - px1) / L, (py2 - py1) / L
            # Draw endpoint markers OUTSIDE the streak so pixels stay unobstructed
            dr.ellipse((px1 - ux * 8 - 2, py1 - uy * 8 - 2, px1 - ux * 8 + 2, py1 - uy * 8 + 2), outline=(0, 255, 255))
            dr.ellipse((px2 + ux * 8 - 2, py2 + uy * 8 - 2, px2 + ux * 8 + 2, py2 + uy * 8 + 2), outline=(255, 180, 0))

            tx, ty = (k % cols) * tw + 2, (k // cols) * th + 22
            sheet.paste(im_rgb, (tx, ty))
            sheet.paste(im_res, (tx + pw + 2, ty))
            seq_short = os.path.basename(seq.rstrip('\\/'))
            has_air = '+A' if any(s['cls'] in ('airplane', 'likely_airplane', 'sat_or_plane_mf') for s in d['streaks']) else ''
            lbl = f"#{gid:03d} {seq_short}/{os.path.splitext(fn)[0]} L{st['len']:.0f} P{st['peak']:.0f} G{st['real_gaps']} M{st['mf_hit']}{has_air}"
            draw.text((tx + 2, ty - 18), lbl, fill=(130, 255, 130))
            manifest.append({
                'id': gid, 'camera': args.camera, 'seq': seq, 'file': fn,
                'len': st['len'], 'peak': st['peak'], 'score': st['score'],
                'fill': st['fill'], 'real_gaps': st['real_gaps'],
                'mf_hit': st['mf_hit'], 'has_air': bool(has_air),
            })

        out_p = os.path.join(args.out, f'{args.camera}_{tag}_{s_idx // args.per_sheet + 1:02d}.jpg')
        imwrite_u(out_p, cv2.cvtColor(np.array(sheet), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    man_p = os.path.join(args.out, f'{args.camera}_{tag}_manifest.json')
    with open(man_p, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f'Saved sheets & manifest to {args.out}')


if __name__ == '__main__':
    main()
