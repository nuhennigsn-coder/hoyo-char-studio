#!/usr/bin/env python3
"""CelestiaDSL Desafío 16 — Zero-Dependency Headless 4-View Orthogonal Turnaround Renderer.

Uses only Python stdlib (`struct`, `json`, `math`, `zlib`) to rasterize any .glb / .vrm
from `celc` into a 2x2 orthogonal cel-shaded turnaround PNG (Front, Left, Right, Back).
Supports `--bald-pass` and `--hair-only-pass`.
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
        raw.append(0)  # filter type 0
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
        prims.append((pos, nrm, idx, lit_rgb, shd_rgb))
    return prims


def _render_tile(prims, yaw_deg: float, size: int, sheet: bytearray, sheet_w: int, ox: int, oy: int) -> None:
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    lx, ly, lz = 0.38, 0.45, 0.81
    scale = (size * 0.90) / 1.78
    cx, cy = size * 0.5, size * 0.95
    zbuf = [-1e9] * (size * size)

    for pos, nrm, idx, lit_rgb, shd_rgb in prims:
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

            x0, x1, x2 = int(cx + rax * scale), int(cx + rbx * scale), int(cx + rcx * scale)
            y0, y1, y2 = int(cy - ay * scale), int(cy - by * scale), int(cy - cyp * scale)
            minx = max(0, min(x0, x1, x2))
            maxx = min(size - 1, max(x0, x1, x2))
            miny = max(0, min(y0, y1, y2))
            maxy = min(size - 1, max(y0, y1, y2))
            if minx > maxx or miny > maxy:
                continue

            zval = (raz + rbz + rcz) * 0.3333333
            nx = (nrm[a] + nrm[b] + nrm[c]) * 0.3333333
            ny = (nrm[a + 1] + nrm[b + 1] + nrm[c + 1]) * 0.3333333
            nz = (nrm[a + 2] + nrm[b + 2] + nrm[c + 2]) * 0.3333333
            rnx = nx * ca + nz * sa
            rnz = -nx * sa + nz * ca
            col = lit_rgb if (rnx * lx + ny * ly + rnz * lz) > 0.05 else shd_rgb
            r, g, bl = col

            for py in range(miny, maxy + 1):
                zrow = py * size
                srow = ((oy + py) * sheet_w + ox) * 3
                for px in range(minx, maxx + 1):
                    zi = zrow + px
                    if zval > zbuf[zi]:
                        zbuf[zi] = zval
                        si = srow + px * 3
                        sheet[si] = r
                        sheet[si + 1] = g
                        sheet[si + 2] = bl


def render_turnaround(in_path: Path, out_png: Path, tile_size: int = 256, bald_pass: bool = False, hair_only: bool = False) -> Path:
    prims = _load_prims(in_path, bald_pass=bald_pass, hair_only=hair_only)
    w = tile_size * 2
    h = tile_size * 2
    sheet = bytearray([215] * (w * h * 3))
    for i, yaw in enumerate((0.0, 90.0, -90.0, 180.0)):
        _render_tile(prims, yaw, tile_size, sheet, w, (i % 2) * tile_size, (i // 2) * tile_size)
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="CelestiaDSL 4-view orthogonal turnaround renderer (zero-dependency)")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--bald-pass", action="store_true")
    ap.add_argument("--hair-only-pass", action="store_true")
    args = ap.parse_args()
    out = render_turnaround(args.input, args.out, tile_size=args.size, bald_pass=args.bald_pass, hair_only=args.hair_only_pass)
    print(f"[CELESTIA TURNAROUND OK] Rendered 4-view sheet -> {out}")


if __name__ == "__main__":
    main()
