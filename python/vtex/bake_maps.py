#!/usr/bin/env python3
"""
HoYo Character Studio — Zero-Dependency Curvature & Outline Mask Baker (.vtex).

Reads any `.vlad` character and bakes two AI-editable UV maps directly into a `.vtex` folder:
  - `curvature.png`: Ridge/crease curvature map (128 = flat, >128 = convex edge highlight, <128 = crease)
    for Arknights: Endfield / Genshin Impact crisp cloth & metal edge wear.
  - `outline_mask.png`: Per-part Inverted Hull outline thickness mask (thin on face/eyes, medium on
    body/hair, bold on outer cloth silhouette).
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import read_vlad  # noqa: E402


def _write_gray_png(path: Path, width: int, height: int, pixels: bytearray) -> None:
    """Minimal pure-Python 8-bit grayscale PNG writer (zero external dependencies)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        row_start = y * width
        raw.extend(pixels[row_start : row_start + width])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _outline_weight_for_mesh(name: str) -> float:
    l = name.lower()
    if any(k in l for k in ("face", "head", "eye")) or any(c in name for c in ("颜", "顔", "目")):
        return 0.35  # delicate inner facial lines
    if "hair" in l or any(c in name for c in ("髪", "发")):
        return 0.65
    if any(k in l for k in ("cloth", "skirt", "dress", "coat")) or "衣" in name:
        return 0.90  # bold outer anime silhouette
    return 0.60


def bake_vtex_maps(vlad_path: Path, out_vtex_dir: Path, size: int = 256) -> dict[str, Any]:
    doc = read_vlad(vlad_path)
    out_vtex_dir.mkdir(parents=True, exist_ok=True)

    curv_buf = bytearray([128] * (size * size))
    out_buf = bytearray([153] * (size * size))

    total_splats = 0
    for m in doc.meshes:
        if not m.vertices:
            continue
        outline_val = int(max(0, min(255, round(_outline_weight_for_mesh(m.name) * 255))))

        # Estimate local curvature from vertex normal vs. smooth_normal divergence
        for v in m.vertices:
            nx, ny, nz = v[3], v[4], v[5]
            snx, sny, snz = v[6], v[7], v[8]
            u, vv = v[9], v[10]
            dot = max(-1.0, min(1.0, nx * snx + ny * sny + nz * snz))
            # Sharp edges have lower dot -> higher ridge contrast
            ridge = math.sqrt(max(0.0, 1.0 - dot))
            curv_val = int(max(0, min(255, round(128 + ridge * 127))))

            px = int(u * (size - 1)) % size
            py = int((1.0 - vv) * (size - 1)) % size
            # 3x3 splat so sparse UVs still form clean readable masks
            for dy in (-1, 0, 1):
                yy = py + dy
                if 0 <= yy < size:
                    row = yy * size
                    for dx in (-1, 0, 1):
                        xx = px + dx
                        if 0 <= xx < size:
                            curv_buf[row + xx] = curv_val
                            out_buf[row + xx] = outline_val
            total_splats += 1

    curv_path = out_vtex_dir / "curvature.png"
    out_path = out_vtex_dir / "outline_mask.png"
    _write_gray_png(curv_path, size, size, curv_buf)
    _write_gray_png(out_path, size, size, out_buf)

    meta = {
        "source_vlad": str(vlad_path),
        "resolution": size,
        "vertices_baked": total_splats,
        "maps": {
            "curvature": str(curv_path),
            "outline_mask": str(out_path),
        },
    }
    (out_vtex_dir / "baked_maps.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: bake_maps.py <input.vlad> <out_vtex_dir> [size=256]")
        sys.exit(1)
    sz = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    print(json.dumps(bake_vtex_maps(Path(sys.argv[1]), Path(sys.argv[2]), size=sz), indent=2))
