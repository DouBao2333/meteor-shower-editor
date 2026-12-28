"""Shared helpers for RAW preview reading, EXIF parsing, Unicode-safe I/O, and safe cleanup."""
from __future__ import annotations

import math
import os
import shutil
import struct
from datetime import datetime
from typing import Tuple

import cv2
import numpy as np


def imread_u(path: str, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """Unicode-safe OpenCV imread (works with non-ASCII / Chinese paths on Windows)."""
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)


def imwrite_u(path: str, img: np.ndarray, params: list | None = None) -> None:
    """Unicode-safe OpenCV imwrite (supports 16-bit 3-channel RGB TIFF)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img, params if params is not None else [])
    if not ok:
        raise RuntimeError(f'cv2.imencode failed for {path}')
    buf.tofile(path)


def ssf_path(path: str) -> str:
    """Normalize Windows paths to forward slashes for Siril .ssf scripts."""
    return path.replace('\\', '/')


def safe_rmtree(path: str) -> None:
    """Recursively remove a directory tree, clearing Windows Read-Only flags if needed."""
    if not os.path.exists(path):
        return

    def _on_err(func, p, _exc):
        try:
            os.chmod(p, 0o666)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onexc=_on_err)


def read_arw_preview_bgr(path: str) -> np.ndarray | None:
    """Fast extraction of the embedded ~1616x1080 JPEG preview from TIFF-based RAW files (.ARW)."""
    with open(path, 'rb') as f:
        head = f.read(131072)
        if len(head) < 16:
            return None
        endian = '<' if head[:2] == b'II' else '>'
        _, ifd_off = struct.unpack(endian + 'HI', head[2:8])

        def parse_ifd(off: int):
            if off <= 0 or off + 2 > len(head):
                return {}, 0
            n = struct.unpack(endian + 'H', head[off : off + 2])[0]
            if off + 2 + n * 12 + 4 > len(head):
                return {}, 0
            tags = {}
            for i in range(n):
                e = off + 2 + i * 12
                tag, typ, cnt, val = struct.unpack(endian + 'HHII', head[e : e + 12])
                tags[tag] = (typ, cnt, val)
            nxt = struct.unpack(endian + 'I', head[off + 2 + n * 12 : off + 6 + n * 12])[0]
            return tags, nxt

        off = ifd_off
        best: Tuple[int, int] | None = None
        while off and off + 2 < len(head):
            tags, nxt = parse_ifd(off)
            if 513 in tags and 514 in tags:
                jo, jl = tags[513][2], tags[514][2]
                if best is None or jl > best[1]:
                    best = (jo, jl)
            if 330 in tags:
                _, cnt, val = tags[330]
                if cnt == 1:
                    offs = [val]
                elif val + 4 * cnt <= len(head):
                    offs = list(struct.unpack(endian + f'{cnt}I', head[val : val + 4 * cnt]))
                else:
                    offs = []
                for so in offs:
                    st, _ = parse_ifd(so)
                    if 513 in st and 514 in st:
                        jo, jl = st[513][2], st[514][2]
                        if best is None or jl > best[1]:
                            best = (jo, jl)
            off = nxt

        if best is not None:
            f.seek(best[0])
            jb = f.read(best[1])
            arr = np.frombuffer(jb, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def read_exif_timestamp(path: str) -> float:
    """Read EXIF DateTimeOriginal as a UNIX timestamp (seconds)."""
    with open(path, 'rb') as fp:
        h = fp.read(65536)
    if len(h) < 16:
        return 0.0
    endian = '<' if h[:2] == b'II' else '>'
    _, ifd_off = struct.unpack(endian + 'HI', h[2:8])

    def parse_str_tags(off: int) -> dict:
        if not off or off + 2 > len(h):
            return {}
        n = struct.unpack(endian + 'H', h[off : off + 2])[0]
        res = {}
        for i in range(n):
            p = off + 2 + i * 12
            if p + 12 > len(h):
                break
            tag, typ, cnt, val = struct.unpack(endian + 'HHII', h[p : p + 12])
            if typ == 2 and cnt > 4 and val + cnt <= len(h):
                res[tag] = h[val : val + cnt].rstrip(b'\x00').decode('latin1', 'ignore')
        return res

    ifd0 = parse_str_tags(ifd_off)
    n0 = struct.unpack(endian + 'H', h[ifd_off : ifd_off + 2])[0]
    ex_off = 0
    for i in range(n0):
        p = ifd_off + 2 + i * 12
        if p + 12 > len(h):
            break
        tag, _, _, val = struct.unpack(endian + 'HHII', h[p : p + 12])
        if tag == 0x8769:
            ex_off = val
            break
    ex = parse_str_tags(ex_off)
    s = ex.get(36867) or ifd0.get(306) or ''
    try:
        return datetime.strptime(s, '%Y:%m:%d %H:%M:%S').timestamp()
    except ValueError:
        return 0.0


def rodrigues_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """3x3 SO(3) rotation matrix from unit axis and angle (radians)."""
    a = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def list_raw_files(folder: str, exts: tuple[str, ...] = ('.ARW', '.DNG', '.CR2', '.CR3', '.NEF', '.RAF')) -> list[str]:
    upper = {e.upper() for e in exts}
    return sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].upper() in upper)
