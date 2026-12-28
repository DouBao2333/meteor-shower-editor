#!/usr/bin/env python3
"""Publication finishing toolkit for final astrophotography JPEGs:
1. Lossless JPEG APP1 EXIF injection (0% re-compression, bit-exact pixel MD5 verification!)
   - Copies real camera/date/exposure metadata from a source RAW (optional) and fills manual lens fields
2. Fine-art gallery border framing (crisp pure-black film keyline + pure-white outer mat at 1:1 resolution)
3. Transparent PNG watermark compositing:
   - black:        Pure ink-black (#000000) lettering on white bottom border
   - white-shadow: 3-layer tactile embossed gallery shadow behind white lettering on white border
   - white-direct: Crisp shadowed white lettering directly on the bottom of a borderless night photo
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import time
import numpy as np
import cv2
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arw_utils


def read_arw_basic_exif(raw_path: str) -> dict:
    """Fast read of Make, Model, DateTimeOriginal, ExposureTime, ISO from a TIFF-based RAW (.ARW/.DNG)."""
    out = {}
    with open(raw_path, "rb") as f:
        h = f.read(65536)
    if len(h) < 16:
        return out
    e = "<" if h[:2] == b"II" else ">"
    off = struct.unpack(e + "HI", h[2:8])[1]

    def pifd(o):
        if not o or o + 2 > len(h):
            return {}
        n = struct.unpack(e + "H", h[o : o + 2])[0]
        d = {}
        for i in range(n):
            p = o + 2 + i * 12
            if p + 12 > len(h):
                break
            t, ty, c, v = struct.unpack(e + "HHII", h[p : p + 12])
            d[t] = (ty, c, v)
        return d

    def rstr(ty, c, v):
        if ty == 2 and v + c <= len(h):
            return h[v : v + c].rstrip(b"\x00").decode("utf-8", "ignore").strip()
        return ""

    d0 = pifd(off)
    if 0x010F in d0:
        out["make"] = rstr(*d0[0x010F])
    if 0x0110 in d0:
        out["model"] = rstr(*d0[0x0110])
    if 0x8769 in d0:
        de = pifd(d0[0x8769][2])
        if 0x829A in de:
            vo = de[0x829A][2]
            if vo + 8 <= len(h):
                a, b = struct.unpack(e + "II", h[vo : vo + 8])
                if b:
                    out["exposure"] = (a, b)
        if 0x8827 in de:
            out["iso"] = de[0x8827][2] & 0xFFFF
        if 0x9003 in de:
            out["datetime"] = rstr(*de[0x9003])
    return out


def build_exif_bytes(w: int, h: int, meta: dict) -> bytes:
    ex = Image.Exif()
    if meta.get("description"):
        ex[0x010E] = meta["description"]
    if meta.get("make"):
        ex[0x010F] = meta["make"]
    if meta.get("model"):
        ex[0x0110] = meta["model"]
    ex[0x0112] = 1
    ex[0x011A] = IFDRational(300, 1)
    ex[0x011B] = IFDRational(300, 1)
    ex[0x0128] = 2
    ex[0x0131] = meta.get("software", "Adobe Photoshop (Siril + Meteor Shower Editor)")
    if meta.get("datetime"):
        ex[0x0132] = meta["datetime"]
    if meta.get("artist"):
        ex[0x013B] = meta["artist"]
    if meta.get("copyright"):
        ex[0x8298] = meta["copyright"]

    ef = ex.get_ifd(0x8769)
    if meta.get("exposure"):
        a, b = meta["exposure"]
        ef[0x829A] = IFDRational(int(a), int(b))
    if meta.get("fnumber"):
        ef[0x829D] = IFDRational(int(round(meta["fnumber"] * 10)), 10)
    ef[0x8822] = 1  # Manual
    if meta.get("iso"):
        ef[0x8827] = int(meta["iso"])
    ef[0x9000] = b"0232"
    if meta.get("datetime"):
        ef[0x9003] = meta["datetime"]
        ef[0x9004] = meta["datetime"]
    if meta.get("tz_offset"):
        ef[0x9010] = meta["tz_offset"]
        ef[0x9011] = meta["tz_offset"]
        ef[0x9012] = meta["tz_offset"]
    ef[0x9204] = IFDRational(0, 10)
    ef[0x9207] = 5  # Pattern
    ef[0x9209] = 16  # Flash off
    if meta.get("focal_mm"):
        ef[0x920A] = IFDRational(int(round(meta["focal_mm"] * 10)), 10)
    ef[0xA001] = 1  # sRGB
    ef[0xA002] = int(w)
    ef[0xA003] = int(h)
    ef[0xA402] = 1
    ef[0xA403] = 1
    if meta.get("focal_35mm"):
        ef[0xA405] = int(round(meta["focal_35mm"]))
    if meta.get("lens_make"):
        ef[0xA433] = meta["lens_make"]
    if meta.get("lens_model"):
        ef[0xA434] = meta["lens_model"]
    return ex.tobytes()


def inject_exif_lossless(jpg_path: str, exif_payload: bytes, verify_hash: bool = True) -> None:
    """Inject APP1 Exif segment into a JPEG without re-compressing a single pixel."""
    px_before = None
    if verify_hash:
        with Image.open(jpg_path) as im:
            px_before = hashlib.md5(im.tobytes()).hexdigest()

    app1 = b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload
    with open(jpg_path, "rb") as f:
        data = f.read()
    assert data[:2] == b"\xff\xd8", f"Not a valid JPEG: {jpg_path}"

    pos = 2
    chunks = [b"\xff\xd8"]
    inserted = False
    while pos < len(data):
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker == 0xDA:
            if not inserted:
                chunks.append(app1)
                inserted = True
            chunks.append(b"\xff\xda" + data[pos:])
            break
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            chunks.append(bytes([0xFF, marker]))
            continue
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        seg_body = data[pos : pos + seg_len]
        pos += seg_len
        if marker == 0xE1 and seg_body[2:8] == b"Exif\x00\x00":
            continue
        if marker == 0xE0:
            chunks.append(bytes([0xFF, marker]) + seg_body)
            if not inserted:
                chunks.append(app1)
                inserted = True
        else:
            if not inserted:
                chunks.append(app1)
                inserted = True
            chunks.append(bytes([0xFF, marker]) + seg_body)

    tmp = jpg_path + ".exif_tmp"
    with open(tmp, "wb") as f:
        f.write(b"".join(chunks))
    os.replace(tmp, jpg_path)

    if verify_hash:
        with Image.open(jpg_path) as im2:
            assert hashlib.md5(im2.tobytes()).hexdigest() == px_before, "Pixel data changed during EXIF injection!"


def apply_watermark(
    canvas: np.ndarray,
    wm_path: str,
    mode: str = "black",
    wm_height: int = 220,
    bottom_border_px: int = 0,
    wm_y_ratio: float = 0.62,
    bottom_margin_px: int = 190,
) -> np.ndarray:
    """Composite a transparent PNG watermark cleanly onto a white border or borderless photo."""
    H, W = canvas.shape[:2]
    wm_raw = arw_utils.imread_u(wm_path, cv2.IMREAD_UNCHANGED)
    if wm_raw is None:
        raise FileNotFoundError(f"Could not read watermark: {wm_path}")
    alpha_raw = (wm_raw[..., 3] if wm_raw.shape[2] == 4 else cv2.cvtColor(wm_raw, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0
    ys, xs = np.where(alpha_raw > 0.04)
    a_tight = alpha_raw[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]

    tgt_h = int(wm_height)
    tgt_w = int(round(a_tight.shape[1] * (tgt_h / float(a_tight.shape[0]))))
    a_up = cv2.resize(a_tight, (tgt_w, tgt_h), interpolation=cv2.INTER_LANCZOS4)
    a_up = cv2.GaussianBlur(np.clip((a_up - 0.10) / 0.80, 0.0, 1.0), (0, 0), 0.55)

    pad = 80
    ph, pw = tgt_h + 2 * pad, tgt_w + 2 * pad
    mask = np.zeros((ph, pw), dtype=np.float32)
    mask[pad : pad + tgt_h, pad : pad + tgt_w] = a_up

    cx = W // 2
    if bottom_border_px > 0 and mode in ("black", "white-shadow"):
        cy = (H - bottom_border_px) + int(round(bottom_border_px * wm_y_ratio))
    else:
        cy = H - bottom_margin_px - tgt_h // 2

    x0 = max(0, min(W - pw, cx - pw // 2))
    y0 = max(0, min(H - ph, cy - ph // 2))
    roi = canvas[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)

    def _shift(m, dx, dy):
        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        return cv2.warpAffine(m, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def _over(dst, col_bgr, a):
        ac = np.clip(a, 0.0, 1.0)[..., None]
        return dst * (1.0 - ac) + np.array(col_bgr, dtype=np.float32)[None, None, :] * ac

    if mode == "black":
        roi = _over(roi, (0, 0, 0), mask)
    elif mode == "white-shadow":
        s_rim = cv2.GaussianBlur(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))), (0, 0), 1.8)
        s_con = cv2.GaussianBlur(_shift(mask, 4, 6), (0, 0), 4.5)
        s_amb = cv2.GaussianBlur(_shift(mask, 9, 15), (0, 0), 15.0)
        roi = _over(roi, (78, 68, 62), s_amb * 0.30)
        roi = _over(roi, (56, 48, 44), s_con * 0.56)
        roi = _over(roi, (70, 62, 58), s_rim * 0.28)
        roi = _over(roi, (255, 255, 255), mask)
    else:  # white-direct on dark night photo
        sh = cv2.GaussianBlur(_shift(mask, 0, 4), (0, 0), 12.0)
        roi = roi * (1.0 - 0.38 * sh[..., None])
        roi = _over(roi, (255, 255, 255), mask * 0.92)

    out = canvas.copy()
    out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(np.round(roi), 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description="Lossless EXIF injection, gallery framing, and watermarking for final astro JPEGs.")
    ap.add_argument("--input", required=True, help="Input finished JPEG.")
    ap.add_argument("--output", default="", help="Output JPEG path (omit to inject EXIF in-place losslessly on --input).")
    # Framing options
    ap.add_argument("--border-black", type=int, default=0, help="Pure-black inner keyline thickness in px (e.g. 69 for 61MP).")
    ap.add_argument("--border-white-lr", type=int, default=0, help="Pure-white left/right mat width in px (e.g. 500).")
    ap.add_argument("--border-white-tb", type=int, default=0, help="Pure-white top/bottom mat height in px (e.g. 860).")
    # Watermark options
    ap.add_argument("--watermark", default="", help="Optional transparent PNG watermark path.")
    ap.add_argument("--wm-mode", choices=["black", "white-shadow", "white-direct"], default="black", help="Watermark rendering style.")
    ap.add_argument("--wm-height", type=int, default=220, help="Target watermark height in px.")
    ap.add_argument("--wm-y-ratio", type=float, default=0.62, help="Vertical center ratio inside bottom white border (0.5=center, 0.62=lower).")
    ap.add_argument("--wm-bottom-margin", type=int, default=190, help="Bottom margin (px) for borderless white-direct watermark.")
    # EXIF options
    ap.add_argument("--source-raw", default="", help="Optional source RAW (.ARW) to copy camera, date, exposure & ISO from.")
    ap.add_argument("--make", default="", help="Camera make (overrides source RAW).")
    ap.add_argument("--model", default="", help="Camera model (overrides source RAW).")
    ap.add_argument("--lens-make", default="", help="Lens maker (useful for manual Cine/astro lenses).")
    ap.add_argument("--lens-model", default="", help="Lens model string.")
    ap.add_argument("--focal-mm", type=float, default=0.0, help="Actual focal length in mm.")
    ap.add_argument("--focal-35mm", type=float, default=0.0, help="35mm equivalent focal length in mm.")
    ap.add_argument("--fnumber", type=float, default=0.0, help="Aperture F/T-stop (e.g. 3.1).")
    ap.add_argument("--exposure-sec", type=float, default=0.0, help="Exposure time in seconds (overrides source RAW).")
    ap.add_argument("--iso", type=int, default=0, help="ISO speed (overrides source RAW).")
    ap.add_argument("--datetime", default="", help="EXIF datetime 'YYYY:MM:DD HH:MM:SS' (overrides source RAW).")
    ap.add_argument("--tz-offset", default="+08:00", help="Timezone offset string (default '+08:00').")
    ap.add_argument("--artist", default="", help="EXIF Artist name.")
    ap.add_argument("--copyright", default="", help="EXIF Copyright string.")
    ap.add_argument("--description", default="", help="EXIF ImageDescription.")
    ap.add_argument("--jpg-quality", type=int, default=98, help="Output JPEG quality when framing/watermarking (default 98, 4:4:4).")
    args = ap.parse_args()

    t0 = time.time()
    meta = read_arw_basic_exif(args.source_raw) if args.source_raw else {}
    if args.make:
        meta["make"] = args.make
    if args.model:
        meta["model"] = args.model
    if args.lens_make:
        meta["lens_make"] = args.lens_make
    if args.lens_model:
        meta["lens_model"] = args.lens_model
    if args.focal_mm > 0:
        meta["focal_mm"] = args.focal_mm
        meta["focal_35mm"] = args.focal_35mm if args.focal_35mm > 0 else args.focal_mm
    if args.fnumber > 0:
        meta["fnumber"] = args.fnumber
    if args.exposure_sec > 0:
        meta["exposure"] = (int(round(args.exposure_sec * 10)), 10) if args.exposure_sec < 1 else (int(round(args.exposure_sec)), 1)
    if args.iso > 0:
        meta["iso"] = args.iso
    if args.datetime:
        meta["datetime"] = args.datetime
    if args.tz_offset:
        meta["tz_offset"] = args.tz_offset
    if args.artist:
        meta["artist"] = args.artist
    if args.copyright:
        meta["copyright"] = args.copyright
    if args.description:
        meta["description"] = args.description

    pixel_edit = (args.border_black > 0) or (args.border_white_lr > 0) or (args.border_white_tb > 0) or bool(args.watermark)
    target = args.output if args.output else args.input

    if pixel_edit:
        im = arw_utils.imread_u(args.input, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Could not read {args.input}")
        if args.border_black > 0:
            b = args.border_black
            im = cv2.copyMakeBorder(im, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if args.border_white_lr > 0 or args.border_white_tb > 0:
            im = cv2.copyMakeBorder(
                im,
                args.border_white_tb,
                args.border_white_tb,
                args.border_white_lr,
                args.border_white_lr,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        if args.watermark:
            im = apply_watermark(
                im,
                args.watermark,
                mode=args.wm_mode,
                wm_height=args.wm_height,
                bottom_border_px=args.border_white_tb,
                wm_y_ratio=args.wm_y_ratio,
                bottom_margin_px=args.wm_bottom_margin,
            )
        H, W = im.shape[:2]
        arw_utils.imwrite_u(
            target,
            im,
            [
                int(cv2.IMWRITE_JPEG_QUALITY),
                args.jpg_quality,
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
            ],
        )
    else:
        if args.output and os.path.abspath(args.output) != os.path.abspath(args.input):
            import shutil
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            shutil.copyfile(args.input, args.output)
        with Image.open(target) as pil_im:
            W, H = pil_im.size

    if meta:
        payload = build_exif_bytes(W, H, meta)
        inject_exif_lossless(target, payload, verify_hash=not pixel_edit)
        print(f"Injected EXIF into {target} ({W}x{H})")

    print(f"Done in {time.time() - t0:.1f}s -> {target}")


if __name__ == "__main__":
    main()
