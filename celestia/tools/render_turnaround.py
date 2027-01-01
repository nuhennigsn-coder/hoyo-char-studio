#!/usr/bin/env python3
"""CelestiaDSL Desafío 16 — Zero-Dependency Barycentric 4-View Orthogonal Toon Renderer.

Uses pure Python stdlib (`struct`, `json`, `math`, `zlib`) with exact barycentric
triangle rasterization, per-pixel Z-buffer interpolation, and silhouette outlines.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from pathlib import Path


def _write_png_rgb(path: Path, width: int, height: int, rgb_bytes: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _lin_to_u8(c: float) -> int:
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    s = c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return max(0, min(255, int(s * 255.0 + 0.5)))


def _load_prims(path: Path, bald_pass: bool = False, hair_only: bool = False):
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2, "Invalid GLB/VRM"
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_data = data[20 + jlen + 8 :]

    prims = []
    for p in gltf["meshes"][0]["primitives"]:
        mat = gltf["materials"][p["material"]]
        mname = mat["name"]
        is_hair = "Hair_" in mname
        if bald_pass and is_hair:
            continue
        if hair_only and not is_hair:
            continue
        ap = gltf["accessors"][p["attributes"]["POSITION"]]
        an = gltf["accessors"][p["attributes"]["NORMAL"]]
        ai = gltf["accessors"][p["indices"]]
        bp = gltf["bufferViews"][ap["bufferView"]]
        bn = gltf["bufferViews"][an["bufferView"]]
        bi = gltf["bufferViews"][ai["bufferView"]]

        pos = struct.unpack_from(f"<{ap['count'] * 3}f", bin_data, bp["byteOffset"])
        nrm = struct.unpack_from(f"<{an['count'] * 3}f", bin_data, bn["byteOffset"])
        idx = struct.unpack_from(f"<{ai['count']}I", bin_data, bi["byteOffset"])
        base = mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
        mtoon = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        shade = mtoon["shadeColorFactor"][:3] if mtoon else [c * 0.65 for c in base]
        lit_rgb = (_lin_to_u8(base[0]), _lin_to_u8(base[1]), _lin_to_u8(base[2]))
        shd_rgb = (_lin_to_u8(shade[0]), _lin_to_u8(shade[1]), _lin_to_u8(shade[2]))
        prims.append((mname, pos, nrm, idx, lit_rgb, shd_rgb))
    return prims


def _raster_scene(prims, yaw_deg: float, size: int, scale: float, cx: float, cy: float, y_focus: float,
                  sheet: bytearray, sheet_w: int, ox: int, oy: int) -> None:
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    lx, ly, lz = 0.35, 0.42, 0.84
    zbuf = [-1e9] * (size * size)
    mask = bytearray(size * size)

    for mname, pos, nrm, idx, lit_rgb, shd_rgb in prims:
        always_lit = mname.startswith("Face_Eye") or mname == "Face_Mouth"
        ic = len(idx)
        for t in range(0, ic, 3):
            a, b, c = idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3
            ax, ay, az = pos[a], pos[a + 1], pos[a + 2]
            bx, by, bz = pos[b], pos[b + 1], pos[b + 2]
            cxp, cyp, czp = pos[c], pos[c + 1], pos[c + 2]

            rax = ax * ca + az * sa
            rbx = bx * ca + bz * sa
            rcx = cxp * ca + czp * sa
            raz = -ax * sa + az * ca
            rbz = -bx * sa + bz * ca
            rcz = -cxp * sa + czp * ca

            x0, y0 = cx + rax * scale, cy - (ay - y_focus) * scale
            x1, y1 = cx + rbx * scale, cy - (by - y_focus) * scale
            x2, y2 = cx + rcx * scale, cy - (cyp - y_focus) * scale

            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            inv_area = 1.0 / area

            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(size - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(size - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            if always_lit:
                r, g, bl = lit_rgb
            else:
                nx = (nrm[a] + nrm[b] + nrm[c]) * 0.3333333
                ny = (nrm[a + 1] + nrm[b + 1] + nrm[c + 1]) * 0.3333333
                nz = (nrm[a + 2] + nrm[b + 2] + nrm[c + 2]) * 0.3333333
                rnx = nx * ca + nz * sa
                rnz = -nx * sa + nz * ca
                r, g, bl = lit_rgb if (rnx * lx + ny * ly + rnz * lz) > 0.05 else shd_rgb

            for py in range(miny, maxy + 1):
                pyf = py + 0.5
                zrow = py * size
                srow = ((oy + py) * sheet_w + ox) * 3
                for px in range(minx, maxx + 1):
                    pxf = px + 0.5
                    w0 = ((x1 - pxf) * (y2 - pyf) - (x2 - pxf) * (y1 - pyf)) * inv_area
                    if w0 < 0.0:
                        continue
                    w1 = ((x2 - pxf) * (y0 - pyf) - (x0 - pxf) * (y2 - pyf)) * inv_area
                    if w1 < 0.0:
                        continue
                    w2 = 1.0 - w0 - w1
                    if w2 < 0.0:
                        continue
                    zval = w0 * raz + w1 * rbz + w2 * rcz
                    zi = zrow + px
                    if zval > zbuf[zi]:
                        zbuf[zi] = zval
                        mask[zi] = 1
                        si = srow + px * 3
                        sheet[si] = r
                        sheet[si + 1] = g
                        sheet[si + 2] = bl

    # Clean 1px anime silhouette outline around foreground mask
    for py in range(1, size - 1):
        row = py * size
        srow = ((oy + py) * sheet_w + ox) * 3
        for px in range(1, size - 1):
            if mask[row + px] == 0:
                if mask[row + px - 1] or mask[row + px + 1] or mask[row - size + px] or mask[row + size + px]:
                    si = srow + px * 3
                    sheet[si] = 48
                    sheet[si + 1] = 44
                    sheet[si + 2] = 56


def render_turnaround(in_path: Path, out_png: Path, tile_size: int = 320, bald_pass: bool = False, hair_only: bool = False) -> Path:
    prims = _load_prims(in_path, bald_pass=bald_pass, hair_only=hair_only)
    w, h = tile_size * 2, tile_size * 2
    sheet = bytearray([232] * (w * h * 3))
    scale = (tile_size * 0.90) / 1.78
    for i, yaw in enumerate((0.0, 90.0, -90.0, 180.0)):
        _raster_scene(prims, yaw, tile_size, scale, tile_size * 0.5, tile_size * 0.5, 0.86,
                      sheet, w, (i % 2) * tile_size, (i // 2) * tile_size)
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


def render_face_closeup(in_path: Path, out_png: Path, size: int = 384) -> Path:
    prims = _load_prims(in_path)
    sheet = bytearray([232] * (size * size * 3))
    _raster_scene(prims, 0.0, size, size / 0.34, size * 0.5, size * 0.54, 1.545, sheet, size, 0, 0)
    _write_png_rgb(out_png, size, size, sheet)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="CelestiaDSL barycentric 4-view orthogonal turnaround renderer")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--closeup", type=Path, default=None, help="Optional face close-up PNG output")
    ap.add_argument("--bald-pass", action="store_true")
    ap.add_argument("--hair-only-pass", action="store_true")
    args = ap.parse_args()
    out = render_turnaround(args.input, args.out, tile_size=args.size, bald_pass=args.bald_pass, hair_only=args.hair_only_pass)
    print(f"[CELESTIA TURNAROUND OK] Rendered 4-view sheet -> {out}")
    if args.closeup:
        render_face_closeup(args.input, args.closeup, size=384)
        print(f"[CELESTIA CLOSEUP OK] Rendered face close-up -> {args.closeup}")


if __name__ == "__main__":
    main()
