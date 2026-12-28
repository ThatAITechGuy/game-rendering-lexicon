#!/usr/bin/env python3
"""
Photo & Video Geometric, Proportional, Vertex, Angle, Distance, Texture &
Temporal Metrology Extractor
=========================================================================
100% pure Python 3 stdlib (zero numpy / OpenCV / Pillow dependencies).
Decodes ANY image (.jpg, .png, .webp, .bmp, .tif, .heic, .ppm) or video
(.mp4, .mov, .webm, .mkv) via fast `ffmpeg` P6 PPM pipes with a full
pure-Python RFC 2083 PNG fallback decoder.

Domain-agnostic: engineered to measure landscapes, vehicles, aircraft,
architecture, people, animals, products, real photographs, CG renders,
and multi-frame videos with deterministic, NaN/Inf-free telemetry.
"""
from __future__ import annotations

import argparse
import cmath
import collections
import concurrent.futures
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"

# Precomputed 8-bit sRGB -> linear float LUT for fast OKLab conversion
_SRGB_LUT: Tuple[float, ...] = tuple(
    (i / 255.0) / 12.92
    if (i / 255.0) <= 0.04045
    else (((i / 255.0) + 0.055) / 1.055) ** 2.4
    for i in range(256)
)

_CBRT = getattr(
    math,
    "cbrt",
    lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x) if x != 0.0 else 0.0,
)

# Precomputed cos/sin tables for integer degrees 0..179 (Hough transform)
_DEG_COS: Tuple[float, ...] = tuple(math.cos(math.radians(d)) for d in range(180))
_DEG_SIN: Tuple[float, ...] = tuple(math.sin(math.radians(d)) for d in range(180))


# ---------------------------------------------------------------------------
# Numeric & JSON Safety Utilities
# ---------------------------------------------------------------------------


def _safe_float(val: Any, default: float = 0.0, ndigits: int = 6) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return round(f, ndigits)


def _sanitize_json(obj: Any) -> Any:
    """Recursively ensure every float is finite so JSON output never has NaN/Inf."""
    if isinstance(obj, float):
        return 0.0 if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (max(0.0, min(100.0, pct)) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# Fast Image Header Probing, ffmpeg P6 PPM Pipe & Pure-Python PNG Fallback
# ---------------------------------------------------------------------------


def _probe_image_dims_fast(path: Path) -> Optional[Tuple[int, int]]:
    """Pure-Python fast header dimension parser for PNG, JPEG, WEBP, GIF, BMP, PPM."""
    try:
        with path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return None
    if len(head) < 12:
        return None

    # PNG
    if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
        w, h = struct.unpack(">II", head[16:24])
        if w > 0 and h > 0:
            return (w, h)

    # GIF
    if head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
        w, h = struct.unpack("<HH", head[6:10])
        if w > 0 and h > 0:
            return (w, h)

    # BMP
    if head[:2] == b"BM" and len(head) >= 26:
        w, h = struct.unpack("<ii", head[18:26])
        if w > 0 and abs(h) > 0:
            return (w, abs(h))

    # WEBP (RIFF....WEBP)
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
        chunk = head[12:16]
        if chunk == b"VP8X" and len(head) >= 30:
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            return (w, h)
        if chunk == b"VP8 " and len(head) >= 30:
            w = struct.unpack("<H", head[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", head[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return (w, h)
        if chunk == b"VP8L" and len(head) >= 25:
            bits = struct.unpack("<I", head[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                return (w, h)

    # PPM / PGM
    if head[:2] in (b"P6", b"P5"):
        tokens: List[bytes] = []
        i = 2
        n = len(head)
        while i < n and len(tokens) < 3:
            while i < n and head[i] in b" \t\r\n":
                i += 1
            if i < n and head[i] == ord("#"):
                while i < n and head[i] != ord("\n"):
                    i += 1
                continue
            start = i
            while i < n and head[i] not in b" \t\r\n#":
                i += 1
            if i > start:
                tokens.append(head[start:i])
        if len(tokens) >= 2:
            try:
                w, h = int(tokens[0]), int(tokens[1])
                if w > 0 and h > 0:
                    return (w, h)
            except ValueError:
                pass

    # JPEG (scan SOF markers; read more if header has big EXIF/ICC)
    if head[:2] == b"\xff\xd8":
        data = head
        try:
            if len(data) == 65536:
                with path.open("rb") as fh:
                    data = fh.read(524288)
        except OSError:
            pass
        idx = 2
        n = len(data)
        sof_markers = {
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        }
        while idx + 4 < n:
            if data[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and data[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = data[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if marker in sof_markers and idx + 7 <= n:
                h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                if w > 0 and h > 0:
                    return (w, h)
            if seg_len < 2:
                break
            idx += seg_len

    return None


def _parse_ppm_p6(raw: bytes) -> Tuple[int, int, bytes]:
    """Parse binary P6 PPM bytes -> (width, height, rgb_bytes)."""
    if len(raw) < 12 or raw[:2] != b"P6":
        raise ValueError("Invalid P6 PPM stream")
    i = 2
    n = len(raw)
    tokens: List[bytes] = []
    while i < n and len(tokens) < 3:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i < n and raw[i] == ord("#"):
            while i < n and raw[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < n and raw[i] not in b" \t\r\n#":
            i += 1
        if i > start:
            tokens.append(raw[start:i])
    if len(tokens) < 3:
        raise ValueError("Truncated P6 PPM header")
    w = int(tokens[0])
    h = int(tokens[1])
    maxval = int(tokens[2])
    # Exactly one whitespace byte separates maxval from binary pixel data
    if i < n and raw[i] in b" \t\r\n":
        i += 1
    expected = w * h * 3 * (2 if maxval > 255 else 1)
    payload = raw[i : i + expected]
    if len(payload) < expected:
        raise ValueError(f"Truncated P6 PPM payload: got {len(payload)}, expected {expected}")
    if maxval > 255:
        # Downshift 16-bit big-endian samples to 8-bit
        payload = bytes(payload[j] for j in range(0, expected, 2))
    return w, h, payload


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_pure_python(path: Path) -> Tuple[int, int, bytes]:
    """Full pure-Python RFC 2083 PNG decoder -> (orig_w, orig_h, rgb_bytes)."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")

    pos = 8
    n = len(data)
    w = h = bit_depth = color_type = interlace = 0
    palette: bytes = b""
    idat_chunks: List[bytes] = []

    while pos + 8 <= n:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data[:13]
            )
        elif ctype == b"PLTE":
            palette = chunk_data
        elif ctype == b"IDAT":
            idat_chunks.append(chunk_data)
        elif ctype == b"IEND":
            break

    if w <= 0 or h <= 0 or not idat_chunks:
        raise ValueError("PNG missing IHDR or IDAT chunks")
    if interlace != 0:
        raise ValueError("Adam7 interlaced PNG requires ffmpeg")
    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit depth {bit_depth} in pure-Python fallback")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color type {color_type}")
    ch = channels_map[color_type]
    bytes_per_sample = 2 if bit_depth == 16 else 1
    bpp = ch * bytes_per_sample
    stride = w * bpp

    raw = zlib.decompress(b"".join(idat_chunks))
    prev = bytearray(stride)
    out = bytearray(w * h * 3)
    src = 0

    for y in range(h):
        if src >= len(raw):
            break
        ftype = raw[src]
        src += 1
        row = bytearray(raw[src : src + stride])
        src += stride

        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth_predictor(a, b, c)) & 0xFF

        dst_base = y * w * 3
        if color_type == 2 and bit_depth == 8:
            out[dst_base : dst_base + w * 3] = row
        elif color_type == 6 and bit_depth == 8:
            for x in range(w):
                si = x * 4
                di = dst_base + x * 3
                out[di] = row[si]
                out[di + 1] = row[si + 1]
                out[di + 2] = row[si + 2]
        elif color_type == 0 and bit_depth == 8:
            for x in range(w):
                v = row[x]
                di = dst_base + x * 3
                out[di] = v
                out[di + 1] = v
                out[di + 2] = v
        elif color_type == 4 and bit_depth == 8:
            for x in range(w):
                v = row[x * 2]
                di = dst_base + x * 3
                out[di] = v
                out[di + 1] = v
                out[di + 2] = v
        elif color_type == 3 and palette:
            plen = len(palette) // 3
            for x in range(w):
                idx = min(row[x], max(0, plen - 1)) * 3
                di = dst_base + x * 3
                out[di] = palette[idx]
                out[di + 1] = palette[idx + 1]
                out[di + 2] = palette[idx + 2]
        else:
            # 16-bit fallback: take MSB of each sample
            for x in range(w):
                si = x * bpp
                di = dst_base + x * 3
                if ch >= 3:
                    out[di] = row[si]
                    out[di + 1] = row[si + 2]
                    out[di + 2] = row[si + 4]
                else:
                    v = row[si]
                    out[di] = v
                    out[di + 1] = v
                    out[di + 2] = v
        prev = row

    return w, h, bytes(out)


def _resize_rgb_bilinear(
    w: int, h: int, rgb: bytes, max_dim: int
) -> Tuple[int, int, bytes]:
    """Pure-Python bilinear resizer to fit within max_dim preserving aspect."""
    if max(w, h) <= max_dim:
        return w, h, rgb
    scale = max_dim / float(max(w, h))
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    out = bytearray(nw * nh * 3)
    xr = (w - 1) / float(max(nw - 1, 1))
    yr = (h - 1) / float(max(nh - 1, 1))
    for y in range(nh):
        fy = y * yr
        y0 = int(fy)
        y1 = min(h - 1, y0 + 1)
        wy = fy - y0
        wy0 = 1.0 - wy
        r0 = y0 * w * 3
        r1 = y1 * w * 3
        doff = y * nw * 3
        for x in range(nw):
            fx = x * xr
            x0 = int(fx)
            x1 = min(w - 1, x0 + 1)
            wx = fx - x0
            wx0 = 1.0 - wx
            w00 = wx0 * wy0
            w10 = wx * wy0
            w01 = wx0 * wy
            w11 = wx * wy
            i00 = r0 + x0 * 3
            i10 = r0 + x1 * 3
            i01 = r1 + x0 * 3
            i11 = r1 + x1 * 3
            di = doff + x * 3
            out[di] = int(rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11)
            out[di + 1] = int(
                rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11
            )
            out[di + 2] = int(
                rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11
            )
    return nw, nh, bytes(out)


def _probe_media_ffprobe(path: Path) -> Dict[str, Any]:
    """Probe width, height, duration, fps, codec via ffprobe with ffmpeg fallback."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,codec_name",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                info = json.loads(proc.stdout)
                streams = info.get("streams") or []
                fmt = info.get("format") or {}
                st = streams[0] if streams else {}
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                dur = 0.0
                for cand in (fmt.get("duration"), st.get("duration")):
                    if cand is not None and str(cand) not in ("N/A", ""):
                        try:
                            dur = float(cand)
                            if dur > 0:
                                break
                        except ValueError:
                            pass
                fps = 0.0
                for rkey in ("avg_frame_rate", "r_frame_rate"):
                    raw_r = str(st.get(rkey) or "")
                    if "/" in raw_r:
                        num, den = raw_r.split("/", 1)
                        try:
                            f_num, f_den = float(num), float(den)
                            if f_den > 0 and f_num > 0:
                                fps = f_num / f_den
                                break
                        except ValueError:
                            pass
                nb_frames = 0
                raw_nb = st.get("nb_frames")
                if raw_nb is not None and str(raw_nb).isdigit():
                    nb_frames = int(raw_nb)
                return {
                    "width": w,
                    "height": h,
                    "duration_sec": dur,
                    "fps": fps,
                    "nb_frames": nb_frames,
                    "codec": str(st.get("codec_name") or "unknown"),
                }
            except json.JSONDecodeError:
                pass

    # Fallback: parse `ffmpeg -i` stderr
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        stderr = proc.stderr or ""
        w = h = 0
        dur = fps = 0.0
        m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})\b", stderr)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m_dur:
            dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps\b", stderr)
        if m_fps:
            fps = float(m_fps.group(1))
        return {
            "width": w,
            "height": h,
            "duration_sec": dur,
            "fps": fps,
            "nb_frames": int(round(dur * fps)) if dur > 0 and fps > 0 else 0,
            "codec": "unknown",
        }
    return {"width": 0, "height": 0, "duration_sec": 0.0, "fps": 0.0, "nb_frames": 0, "codec": "unknown"}


def decode_image_rgb(
    image_path: str | os.PathLike[str], max_dim: int = 160
) -> Tuple[int, int, int, int, bytes]:
    """
    Decode any image to working-resolution RGB bytes.
    Returns (orig_width, orig_height, work_width, work_height, rgb_bytes).
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    dims = _probe_image_dims_fast(path)
    orig_w, orig_h = dims if dims else (0, 0)

    # Fast native P6 PPM shortcut
    if path.suffix.lower() == ".ppm":
        w, h, rgb = _parse_ppm_p6(path.read_bytes())
        orig_w = orig_w or w
        orig_h = orig_h or h
        ww, wh, wrgb = _resize_rgb_bilinear(w, h, rgb, max_dim)
        return orig_w, orig_h, ww, wh, wrgb

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        vf = f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease:flags=lanczos"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(path),
            "-frames:v", "1",
            "-vf", vf,
            "-f", "image2pipe",
            "-vcodec", "ppm",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode == 0 and proc.stdout.startswith(b"P6"):
            ww, wh, wrgb = _parse_ppm_p6(proc.stdout)
            if orig_w <= 0 or orig_h <= 0:
                meta = _probe_media_ffprobe(path)
                orig_w = meta["width"] or ww
                orig_h = meta["height"] or wh
            return orig_w, orig_h, ww, wh, wrgb

    # Pure-Python PNG fallback
    if path.suffix.lower() == ".png" or path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n":
        pw, ph, prgb = _decode_png_pure_python(path)
        orig_w = orig_w or pw
        orig_h = orig_h or ph
        ww, wh, wrgb = _resize_rgb_bilinear(pw, ph, prgb, max_dim)
        return orig_w, orig_h, ww, wh, wrgb

    raise RuntimeError(
        f"Unable to decode {path}: ffmpeg unavailable/failed and file is not a fallback PNG/PPM."
    )


# ---------------------------------------------------------------------------
# Color, Gradients & Fast Spatial Filters
# ---------------------------------------------------------------------------


def _rgb_to_oklab_and_luma(
    w: int, h: int, rgb: bytes
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Compute flat arrays of OKLab (L, a, b) and perceptual Rec.709 luma [0,1]."""
    n = w * h
    L_arr = [0.0] * n
    a_arr = [0.0] * n
    b_arr = [0.0] * n
    luma = [0.0] * n
    lut = _SRGB_LUT
    cbrt = _CBRT
    inv255 = 1.0 / 255.0

    for idx in range(n):
        j = idx * 3
        r = rgb[j]
        g = rgb[j + 1]
        b = rgb[j + 2]
        luma[idx] = (0.2126 * r + 0.7152 * g + 0.0722 * b) * inv255

        rl = lut[r]
        gl = lut[g]
        bl = lut[b]
        l_ = 0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl
        m_ = 0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl
        s_ = 0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl

        lc = cbrt(l_)
        mc = cbrt(m_)
        sc = cbrt(s_)

        L_arr[idx] = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc
        a_arr[idx] = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc
        b_arr[idx] = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc

    return L_arr, a_arr, b_arr, luma


def _compute_sobel(
    w: int, h: int, luma: Sequence[float]
) -> Tuple[List[float], List[float], List[float]]:
    """Normalized Sobel gradients (gx, gy, mag) in [-1, 1] scale."""
    n = w * h
    gx = [0.0] * n
    gy = [0.0] * n
    mag = [0.0] * n
    hypot = math.hypot
    inv8 = 0.125

    for y in range(1, h - 1):
        row_u = (y - 1) * w
        row_c = y * w
        row_d = (y + 1) * w
        for x in range(1, w - 1):
            tl = luma[row_u + x - 1]
            tc = luma[row_u + x]
            tr = luma[row_u + x + 1]
            ml = luma[row_c + x - 1]
            mr = luma[row_c + x + 1]
            bl = luma[row_d + x - 1]
            bc = luma[row_d + x]
            br = luma[row_d + x + 1]

            dx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * inv8
            dy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * inv8
            idx = row_c + x
            gx[idx] = dx
            gy[idx] = dy
            mag[idx] = hypot(dx, dy)

    return gx, gy, mag


def _box_blur_separable(
    w: int, h: int, src: Sequence[float], radius: int
) -> List[float]:
    """Fast O(W*H) separable box blur using sliding window."""
    n = w * h
    tmp = [0.0] * n
    out = [0.0] * n

    for y in range(h):
        base = y * w
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w - 1, x + radius)
            s = 0.0
            for xi in range(x0, x1 + 1):
                s += src[base + xi]
            tmp[base + x] = s / float(x1 - x0 + 1)

    for x in range(w):
        for y in range(h):
            y0 = max(0, y - radius)
            y1 = min(h - 1, y + radius)
            s = 0.0
            for yi in range(y0, y1 + 1):
                s += tmp[yi * w + x]
            out[y * w + x] = s / float(y1 - y0 + 1)

    return out


# ---------------------------------------------------------------------------
# Stage 1: Multi-Cue Subject Foreground Segmentation & Morphology
# ---------------------------------------------------------------------------


def _morph_close_3x3(w: int, h: int, mask: Sequence[int]) -> List[int]:
    """3x3 binary morphological close (dilate -> erode)."""
    n = w * h
    dil = [0] * n
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            hit = 0
            for yy in range(y0, y1 + 1):
                row = yy * w
                for xx in range(x0, x1 + 1):
                    if mask[row + xx]:
                        hit = 1
                        break
                if hit:
                    break
            dil[y * w + x] = hit

    ero = [0] * n
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            ok = 1
            for yy in range(y0, y1 + 1):
                row = yy * w
                for xx in range(x0, x1 + 1):
                    if not dil[row + xx]:
                        ok = 0
                        break
                if not ok:
                    break
            ero[y * w + x] = ok
    return ero


def _largest_connected_component(w: int, h: int, mask: Sequence[int]) -> List[int]:
    """Return binary mask containing only the largest 8-connected foreground component."""
    n = w * h
    visited = bytearray(n)
    best_pixels: List[int] = []

    for start in range(n):
        if not mask[start] or visited[start]:
            continue
        comp: List[int] = []
        q = collections.deque([start])
        visited[start] = 1
        while q:
            cur = q.popleft()
            comp.append(cur)
            cy, cx = divmod(cur, w)
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                nrow = ny * w
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < w:
                        ni = nrow + nx
                        if mask[ni] and not visited[ni]:
                            visited[ni] = 1
                            q.append(ni)
        if len(comp) > len(best_pixels):
            best_pixels = comp

    out = [0] * n
    for idx in best_pixels:
        out[idx] = 1
    return out


def _otsu_threshold(vals: Sequence[float], bins: int = 64) -> float:
    """Fast Otsu threshold on values normalized to [0, 1]."""
    hist = [0] * bins
    n = len(vals)
    if n == 0:
        return 0.5
    scale = bins - 1
    for v in vals:
        b = int(v * scale)
        if b < 0:
            b = 0
        elif b > scale:
            b = scale
        hist[b] += 1

    total_sum = sum(i * hist[i] for i in range(bins))
    sum_b = 0.0
    w_b = 0
    best_var = -1.0
    best_t = bins // 2

    for t in range(bins):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = n - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (total_sum - sum_b) / w_f
        var_between = float(w_b) * float(w_f) * (m_b - m_f) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = t

    return (best_t + 0.5) / float(bins)


def _morph_open_3x3(w: int, h: int, mask: Sequence[int]) -> List[int]:
    """3x3 binary morphological open (erode -> dilate) to prune thin 1px bridges/tendrils."""
    n = w * h
    ero = [0] * n
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            ok = 1
            for yy in range(y0, y1 + 1):
                row = yy * w
                for xx in range(x0, x1 + 1):
                    if not mask[row + xx]:
                        ok = 0
                        break
                if not ok:
                    break
            ero[y * w + x] = ok

    dil = [0] * n
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            hit = 0
            for yy in range(y0, y1 + 1):
                row = yy * w
                for xx in range(x0, x1 + 1):
                    if ero[row + xx]:
                        hit = 1
                        break
                if hit:
                    break
            dil[y * w + x] = hit
    return dil


def _compute_mbd_oklab(
    w: int,
    h: int,
    L_arr: Sequence[float],
    a_arr: Sequence[float],
    b_arr: Sequence[float],
) -> List[float]:
    """
    Fast 4-pass raster Minimum Barrier Distance (MBD) from all 4 image borders
    in OKLab space. Handles multi-zone backgrounds (e.g., sky + trees + road)
    where any pixel smoothly connected to any border receives near-zero score
    while enclosed foreground subjects receive strong barrier distance.
    """
    n = w * h
    c0 = list(L_arr)
    c1 = [v * 2.2 for v in a_arr]
    c2 = [v * 2.2 for v in b_arr]

    dist = [1e9] * n
    lo0 = [0.0] * n
    hi0 = [0.0] * n
    lo1 = [0.0] * n
    hi1 = [0.0] * n
    lo2 = [0.0] * n
    hi2 = [0.0] * n

    # Seed image perimeter as background (dist = 0)
    for x in range(w):
        for idx in (x, (h - 1) * w + x):
            dist[idx] = 0.0
            lo0[idx] = hi0[idx] = c0[idx]
            lo1[idx] = hi1[idx] = c1[idx]
            lo2[idx] = hi2[idx] = c2[idx]
    for y in range(h):
        for idx in (y * w, y * w + (w - 1)):
            dist[idx] = 0.0
            lo0[idx] = hi0[idx] = c0[idx]
            lo1[idx] = hi1[idx] = c1[idx]
            lo2[idx] = hi2[idx] = c2[idx]

    for _ in range(2):
        # Forward pass: top-left -> bottom-right (check W, N neighbors)
        for y in range(1, h - 1):
            row = y * w
            row_u = row - w
            for x in range(1, w - 1):
                i = row + x
                v0, v1, v2 = c0[i], c1[i], c2[i]
                best = dist[i]
                for nb in (i - 1, row_u + x):
                    if dist[nb] >= best:
                        continue
                    nl0 = lo0[nb] if lo0[nb] < v0 else v0
                    nh0 = hi0[nb] if hi0[nb] > v0 else v0
                    nl1 = lo1[nb] if lo1[nb] < v1 else v1
                    nh1 = hi1[nb] if hi1[nb] > v1 else v1
                    nl2 = lo2[nb] if lo2[nb] < v2 else v2
                    nh2 = hi2[nb] if hi2[nb] > v2 else v2
                    cand = (nh0 - nl0) + (nh1 - nl1) + (nh2 - nl2)
                    if cand < best:
                        best = cand
                        dist[i] = cand
                        lo0[i], hi0[i] = nl0, nh0
                        lo1[i], hi1[i] = nl1, nh1
                        lo2[i], hi2[i] = nl2, nh2

        # Backward pass: bottom-right -> top-left (check E, S neighbors)
        for y in range(h - 2, 0, -1):
            row = y * w
            row_d = row + w
            for x in range(w - 2, 0, -1):
                i = row + x
                v0, v1, v2 = c0[i], c1[i], c2[i]
                best = dist[i]
                for nb in (i + 1, row_d + x):
                    if dist[nb] >= best:
                        continue
                    nl0 = lo0[nb] if lo0[nb] < v0 else v0
                    nh0 = hi0[nb] if hi0[nb] > v0 else v0
                    nl1 = lo1[nb] if lo1[nb] < v1 else v1
                    nh1 = hi1[nb] if hi1[nb] > v1 else v1
                    nl2 = lo2[nb] if lo2[nb] < v2 else v2
                    nh2 = hi2[nb] if hi2[nb] > v2 else v2
                    cand = (nh0 - nl0) + (nh1 - nl1) + (nh2 - nl2)
                    if cand < best:
                        best = cand
                        dist[i] = cand
                        lo0[i], hi0[i] = nl0, nh0
                        lo1[i], hi1[i] = nl1, nh1
                        lo2[i], hi2[i] = nl2, nh2

    return dist


def _segment_subject(
    w: int,
    h: int,
    L_arr: Sequence[float],
    a_arr: Sequence[float],
    b_arr: Sequence[float],
    grad_mag: Sequence[float],
) -> Tuple[List[int], bool]:
    """
    Multi-cue foreground/subject segmentation:
    4-edge border-background Mahalanobis+Euclidean OKLab distance + Minimum
    Barrier Distance (MBD) + local Sobel edge energy + center prior fallback +
    3x3 morphological close/open + largest connected component.
    """
    n = w * h
    bw = max(1, min(3, min(w, h) // 20))

    def _edge_indices() -> List[List[int]]:
        top = [y * w + x for y in range(bw) for x in range(w)]
        bot = [y * w + x for y in range(h - bw, h) for x in range(w)]
        left = [y * w + x for y in range(h) for x in range(bw)]
        right = [y * w + x for y in range(h) for x in range(w - bw, w)]
        return [top, bot, left, right]

    def _robust_stats(vals: List[float], min_sig: float) -> Tuple[float, float]:
        s = sorted(vals)
        med = _percentile(s, 50.0)
        mad = _percentile(sorted(abs(v - med) for v in s), 50.0)
        return med, max(min_sig, 1.4826 * mad)

    edge_models: List[Tuple[float, float, float, float, float, float]] = []
    for idxs in _edge_indices():
        if not idxs:
            continue
        mL, sL = _robust_stats([L_arr[i] for i in idxs], 0.06)
        ma, sa = _robust_stats([a_arr[i] for i in idxs], 0.025)
        mb, sb = _robust_stats([b_arr[i] for i in idxs], 0.025)
        edge_models.append((mL, sL, ma, sa, mb, sb))

    bg_dist = [0.0] * n
    for i in range(n):
        Li, ai, bi = L_arr[i], a_arr[i], b_arr[i]
        best_d = 1e9
        for mL, sL, ma, sa, mb, sb in edge_models:
            dL = Li - mL
            da = ai - ma
            db = bi - mb
            euclid = math.sqrt(dL * dL + da * da + db * db)
            mahal = math.sqrt((dL / sL) ** 2 + (da / sa) ** 2 + (db / sb) ** 2)
            d = 0.55 * euclid + 0.45 * min(mahal, 8.0) * 0.125
            if d < best_d:
                best_d = d
        bg_dist[i] = best_d if best_d < 1e8 else 0.0

    mbd = _compute_mbd_oklab(w, h, L_arr, a_arr, b_arr)
    edge_smooth = _box_blur_separable(w, h, grad_mag, radius=1)

    p95_bg = max(_percentile(sorted(bg_dist), 95.0), 1e-5)
    p95_mbd = max(_percentile(sorted(mbd), 95.0), 1e-5)
    p95_ed = max(_percentile(sorted(edge_smooth), 95.0), 1e-5)

    cx0 = (w - 1) * 0.5
    cy0 = (h - 1) * 0.5
    inv_sx = 1.0 / max(w * 0.45, 1.0)
    inv_sy = 1.0 / max(h * 0.45, 1.0)

    sal = [0.0] * n
    cprior = [0.0] * n
    for y in range(h):
        dy = (y - cy0) * inv_sy
        dy2 = dy * dy
        row = y * w
        for x in range(w):
            dx = (x - cx0) * inv_sx
            cp = math.exp(-0.5 * (dx * dx + dy2))
            idx = row + x
            cprior[idx] = cp
            mn = min(1.0, mbd[idx] / p95_mbd)
            bn = min(1.0, bg_dist[idx] / p95_bg)
            en = min(1.0, edge_smooth[idx] / p95_ed)
            # Appearance-gated edge boost prevents edge halo dilation into background
            en_gated = en * (0.25 + 0.75 * (mn if mn > bn else bn))
            sal[idx] = 0.48 * mn + 0.28 * bn + 0.18 * en_gated + 0.06 * cp

    thresh = _otsu_threshold(sal)
    raw_mask = [1 if v >= thresh else 0 for v in sal]
    fg_frac = sum(raw_mask) / float(max(n, 1))
    fallback_used = False

    if fg_frac < 0.03:
        fallback_used = True
        fb = [0.5 * min(1.0, edge_smooth[i] / p95_ed) + 0.5 * cprior[i] for i in range(n)]
        t_fb = _percentile(sorted(fb), 72.0)
        raw_mask = [1 if v >= t_fb else 0 for v in fb]
    elif fg_frac > 0.85:
        t_hi = _percentile(sorted(sal), 48.0)
        raw_mask = [1 if v >= t_hi else 0 for v in sal]

    closed = _morph_close_3x3(w, h, raw_mask)
    opened = _morph_open_3x3(w, h, closed)
    # Keep opened mask unless it collapsed a very thin subject
    clean_mask = opened if sum(opened) >= max(16, int(0.01 * n)) else closed
    lcc = _largest_connected_component(w, h, clean_mask)

    if sum(lcc) < max(12, int(0.005 * n)):
        fallback_used = True
        fb = [0.45 * min(1.0, edge_smooth[i] / p95_ed) + 0.55 * cprior[i] for i in range(n)]
        t_fb = _percentile(sorted(fb), 68.0)
        lcc = _largest_connected_component(
            w, h, _morph_close_3x3(w, h, [1 if v >= t_fb else 0 for v in fb])
        )

    if sum(lcc) < 9:
        fallback_used = True
        lcc = [0] * n
        for y in range(h // 4, max(h // 4 + 3, (3 * h) // 4)):
            row = y * w
            for x in range(w // 4, max(w // 4 + 3, (3 * w) // 4)):
                lcc[row + x] = 1

    return lcc, fallback_used


# ---------------------------------------------------------------------------
# Stage 3 Geometry: Moore Contour, RDP Simplification, Convex Hull, Corners
# ---------------------------------------------------------------------------


def _trace_outer_contour(w: int, h: int, mask: Sequence[int]) -> List[Tuple[float, float]]:
    """Moore-Neighbor outer boundary tracer with Jacob's stopping criterion."""
    pw = w + 2
    ph = h + 2
    pad = bytearray(pw * ph)
    start_x = start_y = -1
    for y in range(h):
        row = y * w
        prow = (y + 1) * pw
        for x in range(w):
            if mask[row + x]:
                pad[prow + x + 1] = 1
                if start_y < 0:
                    start_x, start_y = x + 1, y + 1

    if start_y < 0:
        return []

    # Clockwise Moore neighborhood offsets starting from West (index 0)
    dirs = [
        (-1, 0), (-1, -1), (0, -1), (1, -1),
        (1, 0), (1, 1), (0, 1), (-1, 1),
    ]

    contour: List[Tuple[float, float]] = [(float(start_x - 1), float(start_y - 1))]
    cx, cy = start_x, start_y
    # Entry background pixel is West of start (start is top-most, left-most FG pixel)
    back_dir = 0
    first_step_dir = -1
    max_steps = max(256, 4 * w * h)

    for _ in range(max_steps):
        found = False
        start_search = (back_dir + 1) & 7
        for k in range(8):
            d = (start_search + k) & 7
            nx = cx + dirs[d][0]
            ny = cy + dirs[d][1]
            if pad[ny * pw + nx]:
                if cx == start_x and cy == start_y:
                    if first_step_dir == -1:
                        first_step_dir = d
                    elif d == first_step_dir:
                        return contour
                cx, cy = nx, ny
                # Backtrack direction points to the empty neighbor immediately preceding d
                prev_empty = (d - 1) & 7
                # From new pixel (nx, ny), direction toward that empty neighbor:
                ex = (nx - dirs[d][0]) + dirs[prev_empty][0] - nx
                ey = (ny - dirs[d][1]) + dirs[prev_empty][1] - ny
                # Map (ex, ey) back into dirs index
                back_dir = (d + 4) & 7
                for idx_d, (dx_d, dy_d) in enumerate(dirs):
                    if dx_d == ex and dy_d == ey:
                        back_dir = idx_d
                        break
                contour.append((float(cx - 1), float(cy - 1)))
                found = True
                break
        if not found:
            break

    return contour


def _point_line_dist(
    p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    return abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / denom


def _rdp_open(
    pts: Sequence[Tuple[float, float]], eps: float
) -> List[Tuple[float, float]]:
    """Iterative Ramer-Douglas-Peucker simplification for an open polyline."""
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    stack: List[Tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        a = pts[lo]
        b = pts[hi]
        max_d = -1.0
        best_i = lo
        for i in range(lo + 1, hi):
            d = _point_line_dist(pts[i], a, b)
            if d > max_d:
                max_d = d
                best_i = i
        if max_d > eps:
            keep[best_i] = 1
            stack.append((lo, best_i))
            stack.append((best_i, hi))
    return [pts[i] for i in range(n) if keep[i]]


def _rdp_closed(
    contour: Sequence[Tuple[float, float]], eps: float
) -> List[Tuple[float, float]]:
    """Closed-polygon Ramer-Douglas-Peucker simplification."""
    n = len(contour)
    if n <= 3:
        return list(contour)
    # Deduplicate consecutive identical points
    clean = [contour[0]]
    for p in contour[1:]:
        if p != clean[-1]:
            clean.append(p)
    if len(clean) > 1 and clean[-1] == clean[0]:
        clean.pop()
    n = len(clean)
    if n <= 3:
        return clean

    # Split at point 0 and its farthest point along contour
    p0 = clean[0]
    far_idx = max(
        range(1, n),
        key=lambda i: (clean[i][0] - p0[0]) ** 2 + (clean[i][1] - p0[1]) ** 2,
    )
    half1 = _rdp_open(clean[: far_idx + 1], eps)
    half2 = _rdp_open(clean[far_idx:] + [clean[0]], eps)
    poly = half1[:-1] + half2[:-1]

    # Prune redundant split vertices if nearly collinear with neighbors
    changed = True
    while changed and len(poly) > 3:
        changed = False
        m = len(poly)
        for i in range(m):
            prev_p = poly[(i - 1) % m]
            curr_p = poly[i]
            next_p = poly[(i + 1) % m]
            if _point_line_dist(curr_p, prev_p, next_p) <= eps * 0.5:
                poly.pop(i)
                changed = True
                break
    return poly


def _convex_hull(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Andrew's Monotone Chain convex hull (CCW order)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _polygon_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _polygon_perimeter(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 2:
        return 0.0
    p = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        p += math.hypot(x2 - x1, y2 - y1)
    return p


def _count_concavity_defects(
    contour: Sequence[Tuple[float, float]],
    hull: Sequence[Tuple[float, float]],
    min_depth_px: float,
) -> int:
    """Count significant inward concavity pockets between consecutive hull vertices on contour."""
    if len(contour) < 6 or len(hull) < 3:
        return 0
    hull_set = set(hull)
    hull_indices = [i for i, p in enumerate(contour) if p in hull_set]
    if len(hull_indices) < 2:
        return 0

    # Deduplicate consecutive identical hull points along contour
    uniq_idx: List[int] = [hull_indices[0]]
    for idx in hull_indices[1:]:
        if contour[idx] != contour[uniq_idx[-1]]:
            uniq_idx.append(idx)
    if len(uniq_idx) < 2:
        return 0

    defects = 0
    n = len(contour)
    m = len(uniq_idx)
    for k in range(m):
        i0 = uniq_idx[k]
        i1 = uniq_idx[(k + 1) % m]
        a = contour[i0]
        b = contour[i1]
        max_d = 0.0
        cur = (i0 + 1) % n
        steps = 0
        while cur != i1 and steps < n:
            d = _point_line_dist(contour[cur], a, b)
            if d > max_d:
                max_d = d
            cur = (cur + 1) % n
            steps += 1
        if max_d >= min_depth_px:
            defects += 1
    return defects


def _shi_tomasi_corners(
    w: int, h: int, gx: Sequence[float], gy: Sequence[float]
) -> Tuple[int, float, List[List[float]]]:
    """
    3x3 structure tensor Shi-Tomasi minimum-eigenvalue corner detector
    with 3x3 non-maximum suppression.
    Returns (corner_count, corner_density_per_kpix, top_16_corners_norm).
    """
    n = w * h
    lam_min = [0.0] * n
    max_lam = 0.0

    for y in range(2, h - 2):
        for x in range(2, w - 2):
            sxx = syy = sxy = 0.0
            for dy in (-1, 0, 1):
                row = (y + dy) * w
                for dx in (-1, 0, 1):
                    idx = row + x + dx
                    ix = gx[idx]
                    iy = gy[idx]
                    sxx += ix * ix
                    syy += iy * iy
                    sxy += ix * iy
            tr = sxx + syy
            diff = sxx - syy
            disc = math.sqrt(max(0.0, diff * diff + 4.0 * sxy * sxy))
            lmin = 0.5 * (tr - disc)
            if lmin > 0.0:
                lam_min[y * w + x] = lmin
                if lmin > max_lam:
                    max_lam = lmin

    if max_lam < 1e-6:
        return 0, 0.0, []

    thresh = max(0.001, 0.025 * max_lam)
    corners: List[Tuple[float, int, int]] = []

    for y in range(2, h - 2):
        row = y * w
        for x in range(2, w - 2):
            val = lam_min[row + x]
            if val < thresh:
                continue
            is_max = True
            for dy in (-1, 0, 1):
                nrow = (y + dy) * w
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nv = lam_min[nrow + x + dx]
                    if nv > val or (nv == val and (dy < 0 or (dy == 0 and dx < 0))):
                        is_max = False
                        break
                if not is_max:
                    break
            if is_max:
                corners.append((val, x, y))

    corners.sort(key=lambda t: t[0], reverse=True)
    count = len(corners)
    density = count * 1000.0 / float(max(n, 1))
    top16 = [
        [_safe_float(x / float(w), ndigits=5), _safe_float(y / float(h), ndigits=5), _safe_float(v, ndigits=6)]
        for (v, x, y) in corners[:16]
    ]
    return count, density, top16


# ---------------------------------------------------------------------------
# Stage 4: Orientation, EOH-18, Gradient-Directed Hough & Turning Angles
# ---------------------------------------------------------------------------


def _compute_eoh_and_hough(
    w: int,
    h: int,
    gx: Sequence[float],
    gy: Sequence[float],
    grad_mag: Sequence[float],
) -> Tuple[List[float], List[float], float]:
    """
    Compute 18-bin Edge Orientation Histogram (sum=1.0), top-5 dominant
    structural line angles in [-90, 90] via gradient-directed Hough, and
    horizon tilt deviation from 0 deg.
    """
    n = w * h
    eoh = [0.0] * 18
    pi = math.pi
    inv_pi_18 = 18.0 / pi
    atan2 = math.atan2

    nonzero_mags = [m for m in grad_mag if m > 1e-4]
    edge_thresh = max(0.03, _percentile(sorted(nonzero_mags), 86.0)) if nonzero_mags else 1.0
    strong_edges: List[Tuple[float, int, int, float]] = []

    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            idx = row + x
            m = grad_mag[idx]
            if m <= 1e-4:
                continue
            dx = gx[idx]
            dy = gy[idx]
            theta = atan2(dy, dx)
            if theta < 0.0:
                theta += pi
            b = int(theta * inv_pi_18)
            if b >= 18:
                b = 17
            eoh[b] += m
            if m >= edge_thresh:
                strong_edges.append((m, x, y, theta))

    eoh_sum = sum(eoh)
    if eoh_sum > 1e-12:
        eoh = [_safe_float(v / eoh_sum, ndigits=6) for v in eoh]
    else:
        eoh = [_safe_float(1.0 / 18.0, ndigits=6)] * 18

    # Cap edge votes to top 2500 strongest edges for speed (< 10ms)
    if len(strong_edges) > 2500:
        strong_edges.sort(key=lambda t: t[0], reverse=True)
        strong_edges = strong_edges[:2500]

    # Gradient-directed quantized Hough accumulator (1-deg theta x 2-px rho)
    acc: Dict[Tuple[int, int], float] = {}
    deg_cos = _DEG_COS
    deg_sin = _DEG_SIN
    rad2deg = 180.0 / pi

    for m, x, y, theta in strong_edges:
        t0 = int(round(theta * rad2deg)) % 180
        for dt in (-3, -2, -1, 0, 1, 2, 3):
            t = (t0 + dt) % 180
            weight = m * (1.0 - 0.18 * abs(dt))
            rho = x * deg_cos[t] + y * deg_sin[t]
            rbin = int(round(rho * 0.5))
            key = (t, rbin)
            acc[key] = acc.get(key, 0.0) + weight

    if not acc:
        return eoh, [0.0], 0.0

    # Aggregate directional support and pick top 5 distinct line orientations
    # Normal angle t in [0, 179] maps to line angle (t - 90) in [-90, 89]
    sorted_peaks = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)
    dominant_angles: List[float] = []
    horiz_num = 0.0
    horiz_den = 0.0

    for (t, _rbin), score in sorted_peaks[:250]:
        line_deg = float(t - 90)
        if abs(line_deg) <= 20.0:
            horiz_num += line_deg * score
            horiz_den += score
        if len(dominant_angles) < 5:
            too_close = False
            for prev in dominant_angles:
                diff = abs(line_deg - prev)
                diff = min(diff, 180.0 - diff)
                if diff < 7.0:
                    too_close = True
                    break
            if not too_close:
                dominant_angles.append(_safe_float(line_deg, ndigits=2))

    if not dominant_angles:
        dominant_angles = [0.0]

    horizon_tilt_deg = _safe_float(horiz_num / horiz_den, ndigits=3) if horiz_den > 1e-9 else 0.0
    return eoh, dominant_angles, horizon_tilt_deg


def _compute_vertex_turning_angles(
    rdp_pts: Sequence[Tuple[float, float]], sx: float, sy: float
) -> Dict[str, Any]:
    """Compute interior/turning angle statistics on aspect-corrected RDP polygon."""
    n = len(rdp_pts)
    if n < 3:
        return {
            "count": n,
            "mean_turn_deg": 0.0,
            "p90_turn_deg": 0.0,
            "right_angle_90_fraction": 0.0,
            "acute_angle_fraction": 0.0,
            "smooth_curve_fraction": 0.0,
            "turning_angles_list": [],
        }

    turns: List[float] = []
    right_cnt = 0
    acute_cnt = 0
    smooth_cnt = 0

    for i in range(n):
        p_prev = rdp_pts[(i - 1) % n]
        p_curr = rdp_pts[i]
        p_next = rdp_pts[(i + 1) % n]
        ux = (p_curr[0] - p_prev[0]) * sx
        uy = (p_curr[1] - p_prev[1]) * sy
        vx = (p_next[0] - p_curr[0]) * sx
        vy = (p_next[1] - p_curr[1]) * sy
        lu = math.hypot(ux, uy)
        lv = math.hypot(vx, vy)
        if lu < 1e-9 or lv < 1e-9:
            continue
        cos_a = max(-1.0, min(1.0, (ux * vx + uy * vy) / (lu * lv)))
        turn_deg = math.degrees(math.acos(cos_a))
        turns.append(turn_deg)
        if abs(turn_deg - 90.0) <= 12.0:
            right_cnt += 1
        if turn_deg > 120.0:  # interior angle < 60 deg
            acute_cnt += 1
        if turn_deg <= 55.0:  # interior angle >= 125 deg (smooth organic curvature)
            smooth_cnt += 1

    if not turns:
        return {
            "count": 0,
            "mean_turn_deg": 0.0,
            "p90_turn_deg": 0.0,
            "right_angle_90_fraction": 0.0,
            "acute_angle_fraction": 0.0,
            "smooth_curve_fraction": 0.0,
            "turning_angles_list": [],
        }

    m = float(len(turns))
    s_turns = sorted(turns)
    return {
        "count": len(turns),
        "mean_turn_deg": _safe_float(sum(turns) / m, ndigits=3),
        "p90_turn_deg": _safe_float(_percentile(s_turns, 90.0), ndigits=3),
        "right_angle_90_fraction": _safe_float(right_cnt / m, ndigits=5),
        "acute_angle_fraction": _safe_float(acute_cnt / m, ndigits=5),
        "smooth_curve_fraction": _safe_float(smooth_cnt / m, ndigits=5),
        "turning_angles_list": [_safe_float(t, ndigits=2) for t in turns[:64]],
    }


def _estimate_horizon_y_norm(
    w: int,
    h: int,
    gx: Sequence[float],
    gy: Sequence[float],
    L_arr: Sequence[float],
    a_arr: Sequence[float],
    b_arr: Sequence[float],
) -> float:
    """Estimate horizon vertical position in [0,1] from horizontal edge profile & sky-ground shift."""
    if h < 6:
        return 0.5
    row_scores = [0.0] * h
    row_L = [0.0] * h
    row_a = [0.0] * h
    row_b = [0.0] * h
    inv_w = 1.0 / float(max(w, 1))

    for y in range(h):
        base = y * w
        h_energy = 0.0
        sL = sa = sb = 0.0
        for x in range(w):
            idx = base + x
            sL += L_arr[idx]
            sa += a_arr[idx]
            sb += b_arr[idx]
            agy = abs(gy[idx])
            agx = abs(gx[idx])
            if agy > 1.25 * agx:
                h_energy += agy
        row_scores[y] = h_energy * inv_w
        row_L[y] = sL * inv_w
        row_a[y] = sa * inv_w
        row_b[y] = sb * inv_w

    y_min = max(1, int(0.15 * h))
    y_max = min(h - 2, int(0.82 * h))
    max_edge = max(row_scores[y_min : y_max + 1]) if y_max >= y_min else 0.0
    max_edge = max(max_edge, 1e-6)

    best_y = h // 2
    best_score = -1.0
    span = max(2, h // 12)
    for y in range(y_min, y_max + 1):
        # 3-row smoothed horizontal edge score
        e_val = (row_scores[y - 1] + 2.0 * row_scores[y] + row_scores[y + 1]) / (4.0 * max_edge)
        # Lab color transition between band above and band below y
        y_up = max(0, y - span)
        y_dn = min(h - 1, y + span)
        dL = row_L[y_up] - row_L[y_dn]
        da = row_a[y_up] - row_a[y_dn]
        db = row_b[y_up] - row_b[y_dn]
        c_jump = min(1.0, math.sqrt(dL * dL + da * da + db * db) * 2.2)
        score = 0.65 * e_val + 0.35 * c_jump
        if score > best_score:
            best_score = score
            best_y = y

    return _safe_float(best_y / float(max(h - 1, 1)), ndigits=5)


# ---------------------------------------------------------------------------
# Stage 6: GLCM (16-level, 4-dir), 64x64 2D Radix-2 FFT PSD, Anisotropy & OKLab
# ---------------------------------------------------------------------------


def _compute_glcm_16(w: int, h: int, luma: Sequence[float]) -> Dict[str, float]:
    """16-level symmetric GLCM averaged across 0, 45, 90, 135 degrees."""
    q = [min(15, max(0, int(v * 16.0))) for v in luma]
    offsets = ((1, 0), (1, -1), (0, 1), (1, 1))

    tot_contrast = 0.0
    tot_dissim = 0.0
    tot_homog = 0.0
    tot_energy = 0.0
    tot_corr = 0.0
    valid_dirs = 0

    for dx, dy in offsets:
        mat = [0] * 256
        count = 0
        y_start = 1 if dy < 0 else 0
        y_end = h - 1 if dy > 0 else h
        x_start = 0
        x_end = w - 1 if dx > 0 else w

        for y in range(y_start, y_end):
            row1 = y * w
            row2 = (y + dy) * w + dx
            for x in range(x_start, x_end):
                a = q[row1 + x]
                b = q[row2 + x]
                mat[(a << 4) | b] += 1
                mat[(b << 4) | a] += 1
                count += 2

        if count == 0:
            continue
        inv_c = 1.0 / float(count)
        probs = [c * inv_c for c in mat]

        # Symmetric matrix => mu_i == mu_j and sig_i == sig_j
        mu = 0.0
        for i in range(16):
            row_sum = 0.0
            base = i << 4
            for j in range(16):
                row_sum += probs[base + j]
            mu += i * row_sum

        var = 0.0
        for i in range(16):
            row_sum = 0.0
            base = i << 4
            for j in range(16):
                row_sum += probs[base + j]
            d = i - mu
            var += d * d * row_sum

        contrast = 0.0
        dissim = 0.0
        homog = 0.0
        asm = 0.0
        cov = 0.0
        for i in range(16):
            base = i << 4
            di = i - mu
            for j in range(16):
                p = probs[base + j]
                if p == 0.0:
                    continue
                diff = i - j
                d2 = diff * diff
                contrast += p * d2
                dissim += p * abs(diff)
                homog += p / (1.0 + d2)
                asm += p * p
                cov += p * di * (j - mu)

        corr = cov / var if var > 1e-12 else 1.0
        corr = max(-1.0, min(1.0, corr))

        tot_contrast += contrast
        tot_dissim += dissim
        tot_homog += homog
        tot_energy += math.sqrt(max(0.0, asm))
        tot_corr += corr
        valid_dirs += 1

    if valid_dirs == 0:
        return {
            "glcm_contrast": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_dissimilarity": 0.0,
        }

    inv_d = 1.0 / float(valid_dirs)
    return {
        "glcm_contrast": _safe_float(tot_contrast * inv_d, ndigits=5),
        "glcm_homogeneity": _safe_float(tot_homog * inv_d, ndigits=5),
        "glcm_energy": _safe_float(tot_energy * inv_d, ndigits=5),
        "glcm_correlation": _safe_float(tot_corr * inv_d, ndigits=5),
        "glcm_dissimilarity": _safe_float(tot_dissim * inv_d, ndigits=5),
    }


def _fft_1d_radix2(buf: List[complex]) -> List[complex]:
    """Iterative in-place Cooley-Tukey Radix-2 1D FFT (len must be power of 2)."""
    n = len(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            buf[i], buf[j] = buf[j], buf[i]

    length = 2
    while length <= n:
        half = length >> 1
        angle = -2.0 * math.pi / length
        w_step = complex(math.cos(angle), math.sin(angle))
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = buf[start + k]
                v = buf[start + k + half] * w
                buf[start + k] = u + v
                buf[start + k + half] = u - v
                w *= w_step
        length <<= 1
    return buf


def _compute_fft_radial_psd_64(w: int, h: int, luma: Sequence[float]) -> Dict[str, float]:
    """64x64 2D Radix-2 FFT Radial PSD + exact 1/f^beta log-log spectral slope."""
    N = 64
    # Bilinear resample luma -> 64x64
    grid = [0.0] * (N * N)
    xr = (w - 1) / float(N - 1) if w > 1 else 0.0
    yr = (h - 1) / float(N - 1) if h > 1 else 0.0
    mean_val = 0.0

    for y in range(N):
        fy = y * yr
        y0 = int(fy)
        y1 = min(h - 1, y0 + 1)
        wy = fy - y0
        r0 = y0 * w
        r1 = y1 * w
        out_r = y * N
        for x in range(N):
            fx = x * xr
            x0 = int(fx)
            x1 = min(w - 1, x0 + 1)
            wx = fx - x0
            v = (
                luma[r0 + x0] * (1.0 - wx) * (1.0 - wy)
                + luma[r0 + x1] * wx * (1.0 - wy)
                + luma[r1 + x0] * (1.0 - wx) * wy
                + luma[r1 + x1] * wx * wy
            )
            grid[out_r + x] = v
            mean_val += v

    mean_val /= float(N * N)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (N - 1))) for i in range(N)]

    rows: List[List[complex]] = []
    for y in range(N):
        hy = hann[y]
        base = y * N
        row_c = [complex((grid[base + x] - mean_val) * hy * hann[x], 0.0) for x in range(N)]
        rows.append(_fft_1d_radix2(row_c))

    # Column FFTs
    spec: List[List[complex]] = [[0j] * N for _ in range(N)]
    for x in range(N):
        col = [rows[y][x] for y in range(N)]
        _fft_1d_radix2(col)
        for y in range(N):
            spec[y][x] = col[y]

    # Radial bins k = 1..31
    radial_sum = [0.0] * 32
    radial_cnt = [0] * 32
    for u in range(N):
        fu = u if u <= 32 else u - N
        fu2 = fu * fu
        row_u = spec[u]
        for v in range(N):
            fv = v if v <= 32 else v - N
            r = int(round(math.sqrt(fu2 + fv * fv)))
            if 1 <= r <= 31:
                c = row_u[v]
                radial_sum[r] += c.real * c.real + c.imag * c.imag
                radial_cnt[r] += 1

    radial_mean = [
        radial_sum[k] / float(radial_cnt[k]) if radial_cnt[k] > 0 else 0.0
        for k in range(32)
    ]

    # OLS log-log fit of log10(P(k)) = a - beta * log10(k) over k = 2..28
    xs: List[float] = []
    ys: List[float] = []
    for k in range(2, 29):
        if radial_mean[k] > 1e-18:
            xs.append(math.log10(float(k)))
            ys.append(math.log10(radial_mean[k]))

    spectral_beta = 0.0
    if len(xs) >= 3:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den > 1e-12:
            spectral_beta = -(num / den)

    tot_power = sum(radial_sum[1:32])
    if tot_power <= 1e-18:
        return {
            "spectral_beta": 0.0,
            "psd_low_frac": 0.0,
            "psd_mid_frac": 0.0,
            "psd_high_frac": 0.0,
            "psd_micro_hf_ratio": 0.0,
        }

    low_p = sum(radial_sum[1:5])
    mid_p = sum(radial_sum[5:15])
    high_p = sum(radial_sum[15:32])
    micro_p = sum(radial_sum[20:32])
    return {
        "spectral_beta": _safe_float(spectral_beta, ndigits=5),
        "psd_low_frac": _safe_float(low_p / tot_power, ndigits=6),
        "psd_mid_frac": _safe_float(mid_p / tot_power, ndigits=6),
        "psd_high_frac": _safe_float(high_p / tot_power, ndigits=6),
        "psd_micro_hf_ratio": _safe_float(micro_p / tot_power, ndigits=6),
    }


def _compute_anisotropy_5x5(
    w: int, h: int, gx: Sequence[float], gy: Sequence[float]
) -> Tuple[float, float]:
    """5x5 structure-tensor anisotropy coherence (mean and p90)."""
    n = w * h
    ixx = [gx[i] * gx[i] for i in range(n)]
    iyy = [gy[i] * gy[i] for i in range(n)]
    ixy = [gx[i] * gy[i] for i in range(n)]

    jxx = _box_blur_separable(w, h, ixx, radius=2)
    jyy = _box_blur_separable(w, h, iyy, radius=2)
    jxy = _box_blur_separable(w, h, ixy, radius=2)

    active_coh: List[float] = []
    all_coh: List[float] = []
    for i in range(n):
        tr = jxx[i] + jyy[i]
        diff = jxx[i] - jyy[i]
        coh = math.sqrt(diff * diff + 4.0 * jxy[i] * jxy[i]) / (tr + 1e-6)
        coh = max(0.0, min(1.0, coh))
        all_coh.append(coh)
        if tr > 2e-4:
            active_coh.append(coh)

    target = active_coh if len(active_coh) >= max(20, int(0.04 * n)) else all_coh
    if not target:
        return 0.0, 0.0
    s_t = sorted(target)
    return _safe_float(sum(target) / len(target), ndigits=5), _safe_float(_percentile(s_t, 90.0), ndigits=5)


def _compute_oklab_photometrics(
    w: int,
    h: int,
    L_arr: Sequence[float],
    a_arr: Sequence[float],
    b_arr: Sequence[float],
    luma: Sequence[float],
) -> Dict[str, float]:
    """Exact OKLab color/chroma stats, specular envelope, kurtosis, entropy, micro-contrast."""
    n = max(1, w * h)
    L_mean = sum(L_arr) / n
    a_mean = sum(a_arr) / n
    b_mean = sum(b_arr) / n
    chroma = [math.hypot(a_arr[i], b_arr[i]) for i in range(n)]
    c_mean = sum(chroma) / n
    c_p95 = _percentile(sorted(chroma), 95.0)

    s_L = sorted(L_arr)
    p05 = _percentile(s_L, 5.0)
    p50 = _percentile(s_L, 50.0)
    p99 = _percentile(s_L, 99.0)
    spec_ratio = p99 / max(p50, 0.02)

    # Excess kurtosis of L*
    m2 = 0.0
    m4 = 0.0
    for v in L_arr:
        d = v - L_mean
        d2 = d * d
        m2 += d2
        m4 += d2 * d2
    m2 /= n
    m4 /= n
    kurtosis = (m4 / (m2 * m2) - 3.0) if m2 > 1e-12 else 0.0

    # 256-bin Shannon entropy of luma (bits)
    hist = [0] * 256
    for v in luma:
        bi = int(v * 255.0 + 0.5)
        if bi < 0:
            bi = 0
        elif bi > 255:
            bi = 255
        hist[bi] += 1
    entropy = 0.0
    inv_n = 1.0 / float(n)
    log2 = math.log2
    for c in hist:
        if c > 0:
            p = c * inv_n
            entropy -= p * log2(p)

    # RMS micro-contrast vs local 3x3 mean
    local_mean = _box_blur_separable(w, h, luma, radius=1)
    sq_diff = 0.0
    for i in range(n):
        d = luma[i] - local_mean[i]
        sq_diff += d * d
    rms_micro = math.sqrt(sq_diff * inv_n)

    return {
        "oklab_L_mean": _safe_float(L_mean, ndigits=5),
        "oklab_a_mean": _safe_float(a_mean, ndigits=5),
        "oklab_b_mean": _safe_float(b_mean, ndigits=5),
        "oklab_chroma_mean": _safe_float(c_mean, ndigits=5),
        "oklab_chroma_p95": _safe_float(c_p95, ndigits=5),
        "shadow_floor_p05": _safe_float(p05, ndigits=5),
        "specular_p99_p50_ratio": _safe_float(spec_ratio, ndigits=5),
        "highlight_kurtosis": _safe_float(kurtosis, ndigits=5),
        "luma_entropy_bits": _safe_float(entropy, ndigits=5),
        "rms_micro_contrast": _safe_float(rms_micro, ndigits=6),
    }


# ---------------------------------------------------------------------------
# Core Photo Analyzer (Works on Decoded RGB Buffer or Image Path)
# ---------------------------------------------------------------------------


def analyze_photo_from_rgb(
    orig_w: int,
    orig_h: int,
    w: int,
    h: int,
    rgb: bytes,
    source_label: str = "<memory>",
    known_height_m: Optional[float] = None,
    focal_mm: Optional[float] = None,
    subject_distance_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Run full 6-category photo metrology on an already-decoded RGB buffer."""
    t0 = time.perf_counter()
    n = w * h
    orig_w = max(1, int(orig_w))
    orig_h = max(1, int(orig_h))
    sx = orig_w / float(max(w, 1))
    sy = orig_h / float(max(h, 1))

    # 1. OKLab + Sobel
    L_arr, a_arr, b_arr, luma = _rgb_to_oklab_and_luma(w, h, rgb)
    gx, gy, grad_mag = _compute_sobel(w, h, luma)

    # 2. Foreground Segmentation
    mask, fallback_used = _segment_subject(w, h, L_arr, a_arr, b_arr, grad_mag)

    fg_xs: List[int] = []
    fg_ys: List[int] = []
    min_x, max_x = w - 1, 0
    min_y, max_y = h - 1, 0
    for y in range(h):
        row = y * w
        for x in range(w):
            if mask[row + x]:
                fg_xs.append(x)
                fg_ys.append(y)
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    fg_count = len(fg_xs)
    if fg_count == 0:
        min_x, min_y, max_x, max_y = 0, 0, w - 1, h - 1
        cx_w, cy_w = (w - 1) * 0.5, (h - 1) * 0.5
        fg_count = 1
    else:
        cx_w = sum(fg_xs) / float(fg_count)
        cy_w = sum(fg_ys) / float(fg_count)

    coverage_pct = 100.0 * fg_count / float(max(n, 1))
    bbox_x0_px = int(round(min_x * sx))
    bbox_y0_px = int(round(min_y * sy))
    bbox_x1_px = min(orig_w, int(round((max_x + 1) * sx)))
    bbox_y1_px = min(orig_h, int(round((max_y + 1) * sy)))
    subj_w_px = max(1, bbox_x1_px - bbox_x0_px)
    subj_h_px = max(1, bbox_y1_px - bbox_y0_px)
    subj_ar_wh = subj_w_px / float(subj_h_px)

    cx_norm = cx_w / float(max(w - 1, 1)) if w > 1 else 0.5
    cy_norm = cy_w / float(max(h - 1, 1)) if h > 1 else 0.5

    bbox_norm = {
        "x0": _safe_float(min_x / float(w), ndigits=5),
        "y0": _safe_float(min_y / float(h), ndigits=5),
        "x1": _safe_float((max_x + 1) / float(w), ndigits=5),
        "y1": _safe_float((max_y + 1) / float(h), ndigits=5),
    }

    # 3. Proportions & Symmetry
    bbox_h_w = max(1, max_y - min_y + 1)
    bbox_w_w = max(1, max_x - min_x + 1)

    # Compute row horizontal spans across subject
    row_spans: Dict[int, int] = {}
    max_row_span = 1
    for y in range(min_y, max_y + 1):
        row = y * w
        rmin = w
        rmax = -1
        for x in range(min_x, max_x + 1):
            if mask[row + x]:
                if x < rmin:
                    rmin = x
                if x > rmax:
                    rmax = x
        if rmax >= rmin:
            sp = rmax - rmin + 1
            row_spans[y] = sp
            if sp > max_row_span:
                max_row_span = sp

    slice_defs = (
        ("top_15pct", 0.15),
        ("upper_30pct", 0.30),
        ("mid_50pct", 0.50),
        ("lower_70pct", 0.70),
        ("base_85pct", 0.85),
    )
    band_half = max(1, int(round(0.03 * bbox_h_w)))
    band_width_ratios: Dict[str, float] = {}
    for bname, frac in slice_defs:
        yc = min_y + int(round(frac * (max_y - min_y)))
        spans_in_band = [
            row_spans[yy]
            for yy in range(max(min_y, yc - band_half), min(max_y, yc + band_half) + 1)
            if yy in row_spans
        ]
        if spans_in_band:
            span_val = max(spans_in_band)
        else:
            span_val = 0
        band_width_ratios[bname] = _safe_float(span_val / float(max_row_span), ndigits=5)

    top_to_mid = band_width_ratios["top_15pct"] / max(band_width_ratios["mid_50pct"], 1e-4)
    base_to_mid = band_width_ratios["base_85pct"] / max(band_width_ratios["mid_50pct"], 1e-4)

    mid_y_split = 0.5 * (min_y + max_y)
    upper_area = sum(1 for y in fg_ys if y < mid_y_split)
    lower_area = sum(1 for y in fg_ys if y >= mid_y_split)
    upper_to_lower = upper_area / float(max(lower_area, 1))

    # 2nd-order central moments in aspect-corrected pixel units
    mu20 = mu02 = mu11 = 0.0
    for x, y in zip(fg_xs, fg_ys):
        dx = (x - cx_w) * sx
        dy = (y - cy_w) * sy
        mu20 += dx * dx
        mu02 += dy * dy
        mu11 += dx * dy
    mu20 /= float(fg_count)
    mu02 /= float(fg_count)
    mu11 /= float(fg_count)

    tr_m = mu20 + mu02
    disc_m = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
    lam1 = max(0.5 * (tr_m + disc_m), 1e-9)
    lam2 = max(0.5 * (tr_m - disc_m), 1e-9)
    elongation = math.sqrt(lam1 / lam2)
    pca_axis_deg = math.degrees(0.5 * math.atan2(2.0 * mu11, mu20 - mu02))
    # Clamp strictly to [-90, 90]
    pca_axis_deg = max(-90.0, min(90.0, pca_axis_deg))

    # Bilateral symmetry IoU around centroid X
    sym_inter = 0
    for x, y in zip(fg_xs, fg_ys):
        mx = int(round(2.0 * cx_w - x))
        if 0 <= mx < w and mask[y * w + mx]:
            sym_inter += 1
    sym_union = max(1, 2 * fg_count - sym_inter)
    bilateral_symmetry = sym_inter / float(sym_union)

    # Rule of thirds alignment
    rot_pts = ((1.0 / 3.0, 1.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0))
    d_rot = min(math.hypot(cx_norm - rx, cy_norm - ry) for rx, ry in rot_pts)
    rot_alignment = max(0.0, min(1.0, 1.0 - d_rot / (math.sqrt(2.0) / 3.0)))

    horizon_y_norm = _estimate_horizon_y_norm(w, h, gx, gy, L_arr, a_arr, b_arr)

    # 4. Vertices: Outer Contour, RDP, Convex Hull, Concavity Defects, Shi-Tomasi Corners
    contour = _trace_outer_contour(w, h, mask)
    if len(contour) < 3:
        contour = [
            (float(min_x), float(min_y)),
            (float(max_x), float(min_y)),
            (float(max_x), float(max_y)),
            (float(min_x), float(max_y)),
        ]

    contour_perim = _polygon_perimeter(contour)
    contour_area = _polygon_area(contour)
    eps = max(0.75, 0.015 * contour_perim)
    rdp_pts = _rdp_closed(contour, eps)
    hull_pts = _convex_hull(contour)
    hull_area = _polygon_area(hull_pts)

    eff_area = contour_area if contour_area >= 1.0 else float(fg_count)
    if hull_area > 1e-6:
        solidity = min(1.0, max(0.0, eff_area / hull_area))
    else:
        solidity = 1.0

    min_defect_px = max(1.5, 0.02 * max(bbox_w_w, bbox_h_w))
    concavity_defects = _count_concavity_defects(contour, hull_pts, min_defect_px)
    p2_4pia = (contour_perim * contour_perim) / max(4.0 * math.pi * eff_area, 1e-6)
    p2_4pia = max(1.0, p2_4pia)

    corner_count, corner_density, top_corners_norm = _shi_tomasi_corners(w, h, gx, gy)

    # 5. Angles & Orientation
    eoh_18bin, dominant_line_angles, horizon_tilt_deg = _compute_eoh_and_hough(
        w, h, gx, gy, grad_mag
    )
    turning_angles = _compute_vertex_turning_angles(rdp_pts, sx, sy)

    # 6. Scale-Invariant & Calibrated Metric Distances (6 canonical landmarks)
    top_xs = [x for x in range(min_x, max_x + 1) if mask[min_y * w + x]]
    bot_xs = [x for x in range(min_x, max_x + 1) if mask[max_y * w + x]]
    left_ys = [y for y in range(min_y, max_y + 1) if mask[y * w + min_x]]
    right_ys = [y for y in range(min_y, max_y + 1) if mask[y * w + max_x]]

    top_apex_w = (sum(top_xs) / len(top_xs) if top_xs else cx_w, float(min_y))
    bottom_base_w = (sum(bot_xs) / len(bot_xs) if bot_xs else cx_w, float(max_y))
    left_ext_w = (float(min_x), sum(left_ys) / len(left_ys) if left_ys else cy_w)
    right_ext_w = (float(max_x), sum(right_ys) / len(right_ys) if right_ys else cy_w)
    centroid_w = (cx_w, cy_w)

    # Strongest Shi-Tomasi corner inside/nearest subject bbox
    strongest_corner_w = top_apex_w
    if top_corners_norm:
        chosen = None
        for cxn, cyn, _st in top_corners_norm:
            cpx, cpy = cxn * w, cyn * h
            if min_x - 2 <= cpx <= max_x + 2 and min_y - 2 <= cpy <= max_y + 2:
                chosen = (cpx, cpy)
                break
        if chosen is None:
            chosen = (top_corners_norm[0][0] * w, top_corners_norm[0][1] * h)
        strongest_corner_w = chosen

    landmarks_w: Dict[str, Tuple[float, float]] = {
        "top_apex": top_apex_w,
        "bottom_base": bottom_base_w,
        "left_extreme": left_ext_w,
        "right_extreme": right_ext_w,
        "centroid": centroid_w,
        "strongest_corner": strongest_corner_w,
    }
    landmarks_norm: Dict[str, List[float]] = {
        k: [_safe_float(pt[0] / float(max(w - 1, 1)), ndigits=5), _safe_float(pt[1] / float(max(h - 1, 1)), ndigits=5)]
        for k, pt in landmarks_w.items()
    }
    landmarks_orig_px: Dict[str, Tuple[float, float]] = {
        k: (pt[0] * sx, pt[1] * sy) for k, pt in landmarks_w.items()
    }

    lm_names = list(landmarks_w.keys())
    pair_px: Dict[str, float] = {}
    pair_ratios: Dict[str, float] = {}
    for i in range(len(lm_names)):
        for j in range(i + 1, len(lm_names)):
            na, nb = lm_names[i], lm_names[j]
            pa, pb = landmarks_orig_px[na], landmarks_orig_px[nb]
            d_px = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            key = f"{na}__to__{nb}"
            pair_px[key] = d_px
            pair_ratios[key] = _safe_float(d_px / float(max(subj_h_px, 1)), ndigits=5)

    mean_inter_lm = sum(pair_ratios.values()) / float(max(len(pair_ratios), 1))

    # Metric calibration
    meters_per_pixel: Optional[float] = None
    calib_method: Optional[str] = None
    pinhole_cross_check_h_m: Optional[float] = None

    if focal_mm is not None and subject_distance_m is not None and focal_mm > 0 and subject_distance_m > 0:
        # 35mm full-frame equivalent sensor width = 36.0 mm
        mpp_pinhole = (subject_distance_m * (36.0 / focal_mm)) / float(orig_w)
        pinhole_cross_check_h_m = _safe_float(subj_h_px * mpp_pinhole, ndigits=5)
        meters_per_pixel = mpp_pinhole
        calib_method = "pinhole_focal_35mm_equiv"

    if known_height_m is not None and known_height_m > 0:
        meters_per_pixel = float(known_height_m) / float(max(subj_h_px, 1))
        calib_method = "known_height_m"

    if meters_per_pixel is not None:
        est_h_m = _safe_float(subj_h_px * meters_per_pixel, ndigits=5)
        est_w_m = _safe_float(subj_w_px * meters_per_pixel, ndigits=5)
        est_diag_m = _safe_float(math.hypot(subj_w_px, subj_h_px) * meters_per_pixel, ndigits=5)
        canonical_dist_m = {
            k: _safe_float(d * meters_per_pixel, ndigits=5) for k, d in pair_px.items()
        }
        mpp_out: Optional[float] = _safe_float(meters_per_pixel, ndigits=8)
    else:
        est_h_m = est_w_m = est_diag_m = mpp_out = None
        canonical_dist_m = {}

    # Depth & foreshortening proxy
    third_h = max(1, h // 3)
    top_sharp_vals = grad_mag[: third_h * w]
    bot_sharp_vals = grad_mag[(h - third_h) * w :]
    top_sharp = sum(top_sharp_vals) / float(max(len(top_sharp_vals), 1))
    bot_sharp = sum(bot_sharp_vals) / float(max(len(bot_sharp_vals), 1))
    depth_layer_sep = min(20.0, bot_sharp / max(top_sharp, 0.005))
    vertical_contact_y_norm = _safe_float(max_y / float(max(h - 1, 1)), ndigits=5)

    # 7. Texture, Spectral 1/f^beta, Anisotropy & Physical OKLab Material Features
    glcm = _compute_glcm_16(w, h, luma)
    fft_psd = _compute_fft_radial_psd_64(w, h, luma)
    aniso_mean, aniso_p90 = _compute_anisotropy_5x5(w, h, gx, gy)
    photometrics = _compute_oklab_photometrics(w, h, L_arr, a_arr, b_arr, luma)

    texture_and_material: Dict[str, float] = {}
    texture_and_material.update(glcm)
    texture_and_material.update(fft_psd)
    texture_and_material["anisotropy_mean"] = aniso_mean
    texture_and_material["anisotropy_p90"] = aniso_p90
    texture_and_material.update(photometrics)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "media_type": "photo",
        "metadata": {
            "source": source_label,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_aspect_ratio": _safe_float(orig_w / float(orig_h), ndigits=5),
            "work_width": w,
            "work_height": h,
            "elapsed_ms": _safe_float(elapsed_ms, ndigits=2),
        },
        "subject": {
            "subject_coverage_pct": _safe_float(coverage_pct, ndigits=3),
            "subject_bbox_px": {
                "x0": bbox_x0_px,
                "y0": bbox_y0_px,
                "x1": bbox_x1_px,
                "y1": bbox_y1_px,
            },
            "subject_bbox_norm": bbox_norm,
            "subject_width_px": subj_w_px,
            "subject_height_px": subj_h_px,
            "subject_aspect_ratio_wh": _safe_float(subj_ar_wh, ndigits=5),
            "centroid_norm": [_safe_float(cx_norm, ndigits=5), _safe_float(cy_norm, ndigits=5)],
            "segmentation_fallback_used": fallback_used,
        },
        "proportions": {
            "aspect_ratio_wh": _safe_float(subj_ar_wh, ndigits=5),
            "band_width_ratios": band_width_ratios,
            "top_to_mid_ratio": _safe_float(top_to_mid, ndigits=5),
            "base_to_mid_ratio": _safe_float(base_to_mid, ndigits=5),
            "upper_to_lower_area_ratio": _safe_float(upper_to_lower, ndigits=5),
            "principal_elongation_ratio": _safe_float(elongation, ndigits=5),
            "bilateral_symmetry_score": _safe_float(bilateral_symmetry, ndigits=5),
            "rule_of_thirds_alignment": _safe_float(rot_alignment, ndigits=5),
            "horizon_y_norm": horizon_y_norm,
        },
        "vertices": {
            "rdp_vertex_count": len(rdp_pts),
            "rdp_vertices_norm": [
                [_safe_float(px / float(max(w - 1, 1)), ndigits=5), _safe_float(py / float(max(h - 1, 1)), ndigits=5)]
                for px, py in rdp_pts
            ],
            "convex_hull_vertex_count": len(hull_pts),
            "solidity_ratio": _safe_float(solidity, ndigits=5),
            "concavity_defects_count": concavity_defects,
            "perimeter_to_area_complexity": _safe_float(p2_4pia, ndigits=5),
            "corner_count": corner_count,
            "corner_density_per_kpix": _safe_float(corner_density, ndigits=4),
            "top_corners_norm": top_corners_norm,
        },
        "angles": {
            "pca_principal_axis_deg": _safe_float(pca_axis_deg, ndigits=3),
            "eoh_18bin": eoh_18bin,
            "dominant_line_angles_deg": dominant_line_angles,
            "horizon_tilt_deg": horizon_tilt_deg,
            "vertex_turning_angles_deg": turning_angles,
        },
        "distances": {
            "canonical_landmarks_norm": landmarks_norm,
            "canonical_distance_ratios": pair_ratios,
            "mean_inter_landmark_ratio": _safe_float(mean_inter_lm, ndigits=5),
            "calibrated": meters_per_pixel is not None,
            "calibration_method": calib_method,
            "meters_per_pixel": mpp_out,
            "estimated_height_m": est_h_m,
            "estimated_width_m": est_w_m,
            "estimated_diagonal_m": est_diag_m,
            "pinhole_cross_check_height_m": pinhole_cross_check_h_m,
            "canonical_distances_m": canonical_dist_m,
            "depth_layer_separation": _safe_float(depth_layer_sep, ndigits=5),
            "vertical_contact_y_norm": vertical_contact_y_norm,
        },
        "texture_and_material": texture_and_material,
    }
    return _sanitize_json(result)


def analyze_photo(
    image_path: str | os.PathLike[str],
    known_height_m: Optional[float] = None,
    focal_mm: Optional[float] = None,
    subject_distance_m: Optional[float] = None,
    max_dim: int = 160,
) -> Dict[str, Any]:
    """
    Decode and extract complete geometric, proportional, vertex, angle,
    distance, texture, spectral (1/f^beta), and physical OKLab material
    metrology from any photograph or rendered image.
    """
    t0 = time.perf_counter()
    orig_w, orig_h, w, h, rgb = decode_image_rgb(image_path, max_dim=max_dim)
    res = analyze_photo_from_rgb(
        orig_w=orig_w,
        orig_h=orig_h,
        w=w,
        h=h,
        rgb=rgb,
        source_label=Path(image_path).name,
        known_height_m=known_height_m,
        focal_mm=focal_mm,
        subject_distance_m=subject_distance_m,
    )
    res["metadata"]["elapsed_ms"] = _safe_float((time.perf_counter() - t0) * 1000.0, ndigits=2)
    return res


# ---------------------------------------------------------------------------
# Stage 7: Multi-Frame Video Temporal Metrology
# ---------------------------------------------------------------------------


def _extract_single_video_frame(
    ffmpeg: str, video_path: Path, timestamp_sec: float, max_dim: int
) -> Optional[Tuple[int, int, bytes]]:
    """Fast keyframe-seeking single-frame extraction via ffmpeg -> P6 PPM pipe."""
    vf = f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease:flags=lanczos"
    for attempt_ts in (max(0.0, timestamp_sec), max(0.0, timestamp_sec - 0.25)):
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{attempt_ts:.4f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", vf,
            "-f", "image2pipe",
            "-vcodec", "ppm",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode == 0 and proc.stdout.startswith(b"P6"):
            try:
                return _parse_ppm_p6(proc.stdout)
            except ValueError:
                continue
    return None


def _extract_video_frames_sequential_fallback(
    ffmpeg: str, video_path: Path, num_frames: int, max_dim: int
) -> List[Tuple[float, int, int, bytes]]:
    """Fallback single-pass decode for very short clips or streams without seekable duration."""
    vf = f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease:flags=lanczos"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-frames:v", str(max(1, num_frames)),
        "-vf", vf,
        "-f", "image2pipe",
        "-vcodec", "ppm",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30)
    raw = proc.stdout
    frames: List[Tuple[float, int, int, bytes]] = []
    pos = 0
    idx = 0
    while pos < len(raw) and len(frames) < num_frames:
        hdr_pos = raw.find(b"P6", pos)
        if hdr_pos < 0:
            break
        # Parse header at hdr_pos
        try:
            i = hdr_pos + 2
            tokens: List[bytes] = []
            while i < len(raw) and len(tokens) < 3:
                while i < len(raw) and raw[i] in b" \t\r\n":
                    i += 1
                if i < len(raw) and raw[i] == ord("#"):
                    while i < len(raw) and raw[i] != ord("\n"):
                        i += 1
                    continue
                s = i
                while i < len(raw) and raw[i] not in b" \t\r\n#":
                    i += 1
                if i > s:
                    tokens.append(raw[s:i])
            if len(tokens) < 3:
                break
            fw, fh, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
            if i < len(raw) and raw[i] in b" \t\r\n":
                i += 1
            nbytes = fw * fh * 3 * (2 if maxval > 255 else 1)
            payload = raw[i : i + nbytes]
            if len(payload) < nbytes:
                break
            if maxval > 255:
                payload = bytes(payload[j] for j in range(0, nbytes, 2))
            frames.append((float(idx) / 30.0, fw, fh, payload))
            pos = i + nbytes
            idx += 1
        except (ValueError, IndexError):
            break
    return frames


def _aggregate_median_tree(items: Sequence[Any]) -> Any:
    """Recursively aggregate median across a list of structurally matching photo results."""
    if not items:
        return None
    first = items[0]
    if isinstance(first, bool):
        return sum(1 for v in items if v) > (len(items) // 2)
    if isinstance(first, (int, float)):
        nums = [float(v) for v in items if isinstance(v, (int, float)) and math.isfinite(float(v))]
        if not nums:
            return 0.0
        med = statistics.median(nums)
        return int(round(med)) if all(isinstance(v, int) and not isinstance(v, bool) for v in items) else _safe_float(med, ndigits=6)
    if isinstance(first, dict):
        out: Dict[str, Any] = {}
        for k in first.keys():
            vals = [it[k] for it in items if isinstance(it, dict) and k in it]
            out[k] = _aggregate_median_tree(vals)
        return out
    if isinstance(first, list):
        # Aggregate fixed-length numeric vectors element-wise (e.g. eoh_18bin, centroid_norm)
        if first and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in first):
            if all(isinstance(it, list) and len(it) == len(first) for it in items):
                return [
                    _safe_float(statistics.median([float(it[i]) for it in items]), ndigits=6)
                    for i in range(len(first))
                ]
        # Variable-length geometry lists (e.g., RDP vertices): return median-frame representative
        return items[len(items) // 2]
    return first


def analyze_video(
    video_path: str | os.PathLike[str],
    num_frames: int = 8,
    known_height_m: Optional[float] = None,
    focal_mm: Optional[float] = None,
    subject_distance_m: Optional[float] = None,
    max_dim: int = 160,
) -> Dict[str, Any]:
    """
    Multi-frame temporal video metrology: probes stream metadata, extracts
    `num_frames` evenly-spaced frames via fast ffmpeg P6 PPM pipes, runs
    full photo metrology per frame, and computes proportion stability,
    centroid motion kinematics (velocity/acceleration/jerk), frame-to-frame
    diff, temporal specular flicker, scale zoom rate, frozen frames, and
    cross-frame aggregate median features.
    """
    t0 = time.perf_counter()
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required on PATH for video decoding.")

    num_frames = max(1, int(num_frames))
    probe = _probe_media_ffprobe(path)
    duration = float(probe.get("duration_sec") or 0.0)
    orig_w = int(probe.get("width") or 0)
    orig_h = int(probe.get("height") or 0)
    fps = float(probe.get("fps") or 0.0)

    extracted: List[Tuple[float, int, int, bytes]] = []
    if duration > 0.25:
        if num_frames == 1:
            timestamps = [0.5 * duration]
        else:
            t_start = 0.05 * duration
            t_end = 0.95 * duration
            step = (t_end - t_start) / float(num_frames - 1)
            timestamps = [t_start + i * step for i in range(num_frames)]

        max_workers = min(4, num_frames)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_extract_single_video_frame, ffmpeg, path, ts, max_dim)
                for ts in timestamps
            ]
            for ts, fut in zip(timestamps, futs):
                frame = fut.result()
                if frame is not None:
                    fw, fh, frgb = frame
                    extracted.append((ts, fw, fh, frgb))

    if not extracted:
        extracted = _extract_video_frames_sequential_fallback(ffmpeg, path, num_frames, max_dim)

    if not extracted:
        raise RuntimeError(f"Failed to decode any video frames from {path}")

    if orig_w <= 0 or orig_h <= 0:
        orig_w, orig_h = extracted[0][1], extracted[0][2]

    frame_results: List[Dict[str, Any]] = []
    for idx, (ts, fw, fh, frgb) in enumerate(extracted):
        res = analyze_photo_from_rgb(
            orig_w=orig_w,
            orig_h=orig_h,
            w=fw,
            h=fh,
            rgb=frgb,
            source_label=f"{path.name}#f{idx:02d}@{ts:.2f}s",
            known_height_m=known_height_m,
            focal_mm=focal_mm,
            subject_distance_m=subject_distance_m,
        )
        res["frame_index"] = idx
        res["timestamp_sec"] = _safe_float(ts, ndigits=4)
        frame_results.append(res)

    n_fr = len(frame_results)
    ts_list = [f["timestamp_sec"] for f in frame_results]

    # 1. Proportion stability: 1 - std(aspect_ratio_wh) / mean(aspect_ratio_wh)
    ars = [float(f["proportions"]["aspect_ratio_wh"]) for f in frame_results]
    mean_ar = sum(ars) / float(n_fr)
    std_ar = statistics.pstdev(ars) if n_fr > 1 else 0.0
    proportion_stability = max(0.0, min(1.0, 1.0 - std_ar / max(mean_ar, 1e-6)))

    # 2. Centroid trajectory (in original video pixels) + velocity, acceleration, jerk
    centroids_px: List[List[float]] = []
    for f in frame_results:
        cxn, cyn = f["subject"]["centroid_norm"]
        centroids_px.append([
            _safe_float(cxn * orig_w, ndigits=2),
            _safe_float(cyn * orig_h, ndigits=2),
        ])

    vel_vecs: List[Tuple[float, float]] = []
    vel_dts: List[float] = []
    for i in range(n_fr - 1):
        dt = max(1e-3, ts_list[i + 1] - ts_list[i])
        vx = (centroids_px[i + 1][0] - centroids_px[i][0]) / dt
        vy = (centroids_px[i + 1][1] - centroids_px[i][1]) / dt
        vel_vecs.append((vx, vy))
        vel_dts.append(dt)

    vel_mags = [math.hypot(vx, vy) for vx, vy in vel_vecs]
    mean_motion_velocity = sum(vel_mags) / float(len(vel_mags)) if vel_mags else 0.0

    acc_vecs: List[Tuple[float, float]] = []
    acc_dts: List[float] = []
    for i in range(len(vel_vecs) - 1):
        dt = max(1e-3, 0.5 * (vel_dts[i] + vel_dts[i + 1]))
        ax = (vel_vecs[i + 1][0] - vel_vecs[i][0]) / dt
        ay = (vel_vecs[i + 1][1] - vel_vecs[i][1]) / dt
        acc_vecs.append((ax, ay))
        acc_dts.append(dt)

    acc_mags = [math.hypot(ax, ay) for ax, ay in acc_vecs]
    motion_acceleration = sum(acc_mags) / float(len(acc_mags)) if acc_mags else 0.0

    jerk_mags: List[float] = []
    for i in range(len(acc_vecs) - 1):
        dt = max(1e-3, 0.5 * (acc_dts[i] + acc_dts[i + 1]))
        jx = (acc_vecs[i + 1][0] - acc_vecs[i][0]) / dt
        jy = (acc_vecs[i + 1][1] - acc_vecs[i][1]) / dt
        jerk_mags.append(math.hypot(jx, jy))
    motion_jerk = sum(jerk_mags) / float(len(jerk_mags)) if jerk_mags else 0.0

    # 3. Pixel-wise frame-to-frame diff & frozen frame count
    frame_diffs: List[float] = []
    frozen_frame_count = 0
    for i in range(n_fr - 1):
        _, w1, h1, rgb1 = extracted[i]
        _, w2, h2, rgb2 = extracted[i + 1]
        if w1 == w2 and h1 == h2 and len(rgb1) == len(rgb2) and len(rgb1) > 0:
            # Stride by 3 bytes (every pixel R+G+B) cleanly in pure Python
            s_diff = sum(abs(a - b) for a, b in zip(rgb1, rgb2))
            mad = s_diff / float(len(rgb1) * 255.0)
        else:
            mad = 0.0
        frame_diffs.append(mad)
        if mad < 0.002:
            frozen_frame_count += 1
    frame_to_frame_diff_mean = sum(frame_diffs) / float(len(frame_diffs)) if frame_diffs else 0.0

    # 4. Temporal specular flicker (std of p99/p50 deltas across adjacent frames)
    specs = [float(f["texture_and_material"]["specular_p99_p50_ratio"]) for f in frame_results]
    if n_fr >= 3:
        spec_deltas = [specs[i + 1] - specs[i] for i in range(n_fr - 1)]
        temporal_specular_flicker = statistics.pstdev(spec_deltas)
    elif n_fr == 2:
        temporal_specular_flicker = abs(specs[1] - specs[0])
    else:
        temporal_specular_flicker = 0.0
    specular_ratio_std = statistics.pstdev(specs) if n_fr > 1 else 0.0

    # 5. Scale zoom rate (% height change per second via OLS slope)
    heights_px = [float(f["subject"]["subject_height_px"]) for f in frame_results]
    mean_h_px = max(sum(heights_px) / float(n_fr), 1.0)
    scale_zoom_rate = 0.0
    if n_fr >= 2:
        mt = sum(ts_list) / float(n_fr)
        mh = sum(heights_px) / float(n_fr)
        num = sum((t - mt) * (hv - mh) for t, hv in zip(ts_list, heights_px))
        den = sum((t - mt) ** 2 for t in ts_list)
        if den > 1e-9:
            dh_dt = num / den
            scale_zoom_rate = (dh_dt / mean_h_px) * 100.0

    # 6. Aggregate median features across all sampled frames (mirrors photo schema)
    agg_sections = ("subject", "proportions", "vertices", "angles", "distances", "texture_and_material")
    aggregate_median: Dict[str, Any] = {}
    for sec in agg_sections:
        aggregate_median[sec] = _aggregate_median_tree([f[sec] for f in frame_results])
    # Re-normalize median EOH so it sums strictly to 1.0
    eoh_med = aggregate_median.get("angles", {}).get("eoh_18bin")
    if isinstance(eoh_med, list) and eoh_med:
        es = sum(eoh_med)
        if es > 1e-12:
            aggregate_median["angles"]["eoh_18bin"] = [_safe_float(v / es, ndigits=6) for v in eoh_med]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "media_type": "video",
        "metadata": {
            "source": path.name,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_aspect_ratio": _safe_float(orig_w / float(max(orig_h, 1)), ndigits=5),
            "duration_sec": _safe_float(duration, ndigits=4),
            "fps": _safe_float(fps, ndigits=3),
            "codec": probe.get("codec", "unknown"),
            "frames_requested": num_frames,
            "frames_analyzed": n_fr,
            "timestamps_sec": ts_list,
            "elapsed_ms": _safe_float(elapsed_ms, ndigits=2),
        },
        "temporal_metrics": {
            "proportion_stability": _safe_float(proportion_stability, ndigits=5),
            "centroid_trajectory_px": centroids_px,
            "mean_motion_velocity": _safe_float(mean_motion_velocity, ndigits=3),
            "motion_acceleration": _safe_float(motion_acceleration, ndigits=3),
            "motion_jerk": _safe_float(motion_jerk, ndigits=3),
            "frame_to_frame_diff_mean": _safe_float(frame_to_frame_diff_mean, ndigits=6),
            "temporal_specular_flicker": _safe_float(temporal_specular_flicker, ndigits=5),
            "specular_ratio_std": _safe_float(specular_ratio_std, ndigits=5),
            "scale_zoom_rate_pct_per_sec": _safe_float(scale_zoom_rate, ndigits=4),
            "frozen_frame_count": frozen_frame_count,
        },
        "aggregate_median_features": aggregate_median,
        "frames": frame_results,
    }
    return _sanitize_json(result)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure-Python Photo & Video Geometric, Vertex, Angle, Distance, Texture & Temporal Metrology Extractor"
    )
    p.add_argument("--photo", type=str, default=None, help="Path to input image (.jpg/.png/.webp/...)")
    p.add_argument("--video", type=str, default=None, help="Path to input video (.mp4/.mov/.webm/...)")
    p.add_argument("--known-height-m", type=float, default=None, help="Known subject real-world height in meters")
    p.add_argument("--focal-mm", type=float, default=None, help="35mm-equivalent camera focal length in mm")
    p.add_argument("--subject-distance-m", type=float, default=None, help="Subject distance from camera in meters")
    p.add_argument("--num-frames", type=int, default=8, help="Number of evenly-spaced video frames to sample (default: 8)")
    p.add_argument("--max-dim", type=int, default=160, help="Working max image dimension in pixels (default: 160)")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output file path")
    p.add_argument("--compact", action="store_true", help="Emit compact single-line JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    if not args.photo and not args.video:
        parser.error("Provide at least one of --photo or --video.")

    payload: Dict[str, Any]
    if args.photo and args.video:
        payload = {
            "photo": analyze_photo(
                args.photo,
                known_height_m=args.known_height_m,
                focal_mm=args.focal_mm,
                subject_distance_m=args.subject_distance_m,
                max_dim=args.max_dim,
            ),
            "video": analyze_video(
                args.video,
                num_frames=args.num_frames,
                known_height_m=args.known_height_m,
                focal_mm=args.focal_mm,
                subject_distance_m=args.subject_distance_m,
                max_dim=args.max_dim,
            ),
        }
    elif args.photo:
        payload = analyze_photo(
            args.photo,
            known_height_m=args.known_height_m,
            focal_mm=args.focal_mm,
            subject_distance_m=args.subject_distance_m,
            max_dim=args.max_dim,
        )
    else:
        payload = analyze_video(
            args.video,
            num_frames=args.num_frames,
            known_height_m=args.known_height_m,
            focal_mm=args.focal_mm,
            subject_distance_m=args.subject_distance_m,
            max_dim=args.max_dim,
        )

    indent = None if args.compact else 2
    serialized = json.dumps(payload, indent=indent, allow_nan=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
