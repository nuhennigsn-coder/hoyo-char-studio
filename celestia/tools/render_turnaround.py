#!/usr/bin/env python3
"""CelestiaDSL Desafío 16 — Zero-Dependency Smooth Toon 4-View & UV Atlas Renderer.

Uses pure Python stdlib (`struct`, `json`, `math`, `zlib`) with exact barycentric
triangle rasterization, per-pixel interpolated normal Phong toon shading,
subtle COLOR_0 AO modulation, silhouette outlines, and a 1024x1024 UV Atlas
inspection sheet (`--uv-atlas`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from pathlib import Path

_COMP_STRUCT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}


def _lin_to_u8(c: float) -> int:
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    s = c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return max(0, min(255, int(s * 255.0 + 0.5)))


# Fast 4096-entry linear->sRGB lookup table for smooth per-pixel toon blending
_LUT_MAX = 4095
_LIN_TO_U8_LUT = [_lin_to_u8(i / _LUT_MAX) for i in range(_LUT_MAX + 1)]


def _lin_to_u8_fast(c: float) -> int:
    if c <= 0.0:
        return 0
    if c >= 1.0:
        return 255
    return _LIN_TO_U8_LUT[int(c * _LUT_MAX + 0.5)]


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = (x - e0) / (e1 - e0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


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


def _read_flat_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> tuple[tuple, dict, int]:
    acc = gltf["accessors"][acc_idx]
    comp_fmt, comp_size = _COMP_STRUCT[acc["componentType"]]
    num_comps = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    bv = gltf["bufferViews"][acc["bufferView"]]
    base_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    elem_size = comp_size * num_comps
    stride = bv.get("byteStride") or elem_size
    if stride == elem_size:
        flat = struct.unpack_from(f"<{count * num_comps}{comp_fmt}", bin_data, base_off)
    else:
        fmt = f"<{num_comps}{comp_fmt}"
        tmp = []
        for i in range(count):
            tmp.extend(struct.unpack_from(fmt, bin_data, base_off + i * stride))
        flat = tuple(tmp)
    return flat, acc, num_comps


def _load_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2, "Invalid GLB/VRM"
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_data = data[20 + jlen + 8 :]
    return gltf, bin_data


def _load_prims(
    path: Path,
    bald_pass: bool = False,
    hair_only: bool = False,
    expression: str | None = None,
    expr_weight: float = 1.0,
):
    gltf, bin_data = _load_glb(path)
    cel_bounds = gltf.get("asset", {}).get("extras", {}).get("celestiaBounds")
    target_names: list[str] = gltf["meshes"][0].get("extras", {}).get("targetNames", [])
    expr_idx = -1
    if expression and expression.lower() != "neutral":
        req = expression.lower()
        for i, tn in enumerate(target_names):
            if tn.lower() == req:
                expr_idx = i
                break

    prims = []
    for p in gltf["meshes"][0]["primitives"]:
        mat = gltf["materials"][p["material"]]
        mname = mat["name"]
        is_hair = "Hair_" in mname
        if bald_pass and is_hair:
            continue
        if hair_only and not is_hair:
            continue
        attrs = p["attributes"]
        pos, ap, _ = _read_flat_accessor(gltf, bin_data, attrs["POSITION"])
        nrm, _, _ = _read_flat_accessor(gltf, bin_data, attrs["NORMAL"])
        idx, _, _ = _read_flat_accessor(gltf, bin_data, p["indices"])

        # Apply VRM/glTF morph target deltas when an expression is requested
        if expr_idx >= 0:
            targets = p.get("targets", [])
            if expr_idx < len(targets) and "POSITION" in targets[expr_idx]:
                deltas, _, _ = _read_flat_accessor(gltf, bin_data, targets[expr_idx]["POSITION"])
                w = float(expr_weight)
                pos = tuple(pos[i] + deltas[i] * w for i in range(len(pos)))

        col_r = col_g = col_b = col_a = None
        if "COLOR_0" in attrs:
            col_flat, col_acc, col_nc = _read_flat_accessor(gltf, bin_data, attrs["COLOR_0"])
            ctype = col_acc["componentType"]
            if ctype == 5123:
                inv = 1.0 / 65535.0
            elif ctype == 5121:
                inv = 1.0 / 255.0
            else:
                inv = 1.0
            vc = col_acc["count"]
            col_r = [max(0.0, min(1.0, col_flat[i * col_nc] * inv)) for i in range(vc)]
            if col_nc >= 2:
                col_g = [max(0.0, min(1.0, col_flat[i * col_nc + 1] * inv)) for i in range(vc)]
            if col_nc >= 3:
                col_b = [max(0.0, min(1.0, col_flat[i * col_nc + 2] * inv)) for i in range(vc)]
            if col_nc >= 4:
                col_a = [max(0.0, min(1.0, col_flat[i * col_nc + 3] * inv)) for i in range(vc)]

        base = mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
        mtoon = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        shade = mtoon["shadeColorFactor"][:3] if mtoon else [c * 0.65 for c in base]
        outline_col = mtoon.get("outlineColorFactor", [0.18, 0.16, 0.22])[:3] if mtoon else [0.18, 0.16, 0.22]
        lit_lin = (float(base[0]), float(base[1]), float(base[2]))
        shd_lin = (float(shade[0]), float(shade[1]), float(shade[2]))
        ink_rgb = (_lin_to_u8(outline_col[0] * 0.85), _lin_to_u8(outline_col[1] * 0.85), _lin_to_u8(outline_col[2] * 0.85))
        lit_rgb = (_lin_to_u8(base[0]), _lin_to_u8(base[1]), _lin_to_u8(base[2]))
        mn = ap.get("min")
        mx = ap.get("max")
        prims.append((mname, pos, nrm, idx, col_r, col_g, col_b, col_a, lit_lin, shd_lin, lit_rgb, ink_rgb, mn, mx))
    return prims, cel_bounds


def _scene_bounds(prims) -> tuple[float, float]:
    min_y = 1e9
    max_y = -1e9
    for p in prims:
        pos, mn, mx = p[1], p[12], p[13]
        if mn and mx:
            if mn[1] < min_y:
                min_y = mn[1]
            if mx[1] > max_y:
                max_y = mx[1]
        else:
            for i in range(1, len(pos), 3):
                y = pos[i]
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if min_y > max_y:
        return 0.0, 1.68
    return min_y, max_y


def _raster_scene(prims, yaw_deg: float, size: int, scale: float, cx: float, cy: float, y_focus: float,
                  sheet: bytearray, sheet_w: int, ox: int, oy: int, ssaa: int = 2) -> None:
    hi = size * ssaa
    hi_scale = scale * ssaa
    hi_cx = cx * ssaa
    hi_cy = cy * ssaa

    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Normalized key light direction in view space (classic 3/4 HoYoverse front-top key)
    lx, ly, lz = 0.34, 0.44, 0.83
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll
    # Half vector for anisotropic hair Angel-Ring & metallic MatCap specular (V = (0,0,1))
    hx, hy, hz = lx, ly, lz + 1.0
    hl = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx /= hl
    hy /= hl
    hz /= hl

    # Vertical studio gradient backdrop (#ECEFF6 -> #D8DDEA) for crisp pale/silver hair contrast
    hi_buf = bytearray(hi * hi * 3)
    inv_hm = 1.0 / max(1, hi - 1)
    for py in range(hi):
        t = py * inv_hm
        br = int(236.0 - 20.0 * t + 0.5)
        bg = int(239.0 - 18.0 * t + 0.5)
        bb = int(246.0 - 12.0 * t + 0.5)
        row_px = bytes((br, bg, bb)) * hi
        srow = py * hi * 3
        hi_buf[srow : srow + hi * 3] = row_px

    zbuf = [-1e9] * (hi * hi)
    mask = bytearray(hi * hi)
    ow_buf = bytearray(hi * hi)  # 0..255 outline weight per pixel
    ink_r_buf = bytearray(hi * hi)
    ink_g_buf = bytearray(hi * hi)
    ink_b_buf = bytearray(hi * hi)

    lut = _LIN_TO_U8_LUT
    lut_max = _LUT_MAX
    smoothstep = _smoothstep
    sqrt = math.sqrt

    for mname, pos, nrm, idx, cr_arr, cg_arr, cb_arr, ca_arr, lit_lin, shd_lin, lit_rgb, ink_rgb, _, _ in prims:
        clean_name = mname[4:] if mname.startswith("Mat_") else mname
        is_iris = (clean_name == "Face_EyeIris")
        is_eye_other = (clean_name.startswith("Face_Eye") and not is_iris)
        is_mouth_part = clean_name in ("Face_Mouth", "Face_OralCavity", "Face_Teeth")
        is_skin = clean_name in ("Head_AnimeFace", "Body_AnimeSkin")
        is_head_skin = (clean_name == "Head_AnimeFace")
        is_hair = (clean_name == "Hair_StrandField")
        is_metal = ("GoldTrim" in clean_name) or ("CutoutTrim" in clean_name) or ("VisionFrame" in clean_name)
        is_gem = ("VisionGem" in clean_name)
        always_lit = is_eye_other or is_mouth_part

        lr, lg, lb = lit_lin
        sr, sg, sb = shd_lin
        dr, dg, db = lr - sr, lg - sg, lb - sb
        ar_u8, ag_u8, ab_u8 = lit_rgb
        ir_u8, ig_u8, ib_u8 = ink_rgb
        if is_head_skin:
            ow_u8 = 95
        elif always_lit or is_iris:
            ow_u8 = 0
        else:
            ow_u8 = 230

        has_r = cr_arr is not None
        has_g = cg_arr is not None
        has_a = ca_arr is not None
        ic = len(idx)

        for t in range(0, ic, 3):
            ia, ib, icv = idx[t], idx[t + 1], idx[t + 2]
            a, b, c = ia * 3, ib * 3, icv * 3
            ax, ay, az = pos[a], pos[a + 1], pos[a + 2]
            bx, by, bz = pos[b], pos[b + 1], pos[b + 2]
            cxp, cyp, czp = pos[c], pos[c + 1], pos[c + 2]

            rax = ax * ca + az * sa
            rbx = bx * ca + bz * sa
            rcx = cxp * ca + czp * sa
            raz = -ax * sa + az * ca
            rbz = -bx * sa + bz * ca
            rcz = -cxp * sa + czp * ca

            x0, y0 = hi_cx + rax * hi_scale, hi_cy - (ay - y_focus) * hi_scale
            x1, y1 = hi_cx + rbx * hi_scale, hi_cy - (by - y_focus) * hi_scale
            x2, y2 = hi_cx + rcx * hi_scale, hi_cy - (cyp - y_focus) * hi_scale

            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            inv_area = 1.0 / area

            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(hi - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(hi - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            dw0_dx = (y1 - y2) * inv_area
            dw1_dx = (y2 - y0) * inv_area
            px0f = minx + 0.5

            if not always_lit:
                n0x, n0y, n0z = nrm[a], nrm[a + 1], nrm[a + 2]
                n1x, n1y, n1z = nrm[b], nrm[b + 1], nrm[b + 2]
                n2x, n2y, n2z = nrm[c], nrm[c + 1], nrm[c + 2]

                rn0x = n0x * ca + n0z * sa
                rn0z = -n0x * sa + n0z * ca
                rn1x = n1x * ca + n1z * sa
                rn1z = -n1x * sa + n1z * ca
                rn2x = n2x * ca + n2z * sa
                rn2z = -n2x * sa + n2z * ca

                ao0, ao1, ao2 = (cr_arr[ia], cr_arr[ib], cr_arr[icv]) if has_r else (1.0, 1.0, 1.0)
                g0, g1, g2 = (cg_arr[ia], cg_arr[ib], cg_arr[icv]) if (has_g and is_head_skin) else (0.5, 0.5, 0.5)
                a0, a1, a2 = (ca_arr[ia], ca_arr[ib], ca_arr[icv]) if (has_a and is_iris) else (0.5, 0.5, 0.5)

            for py in range(miny, maxy + 1):
                pyf = py + 0.5
                w0 = ((x1 - px0f) * (y2 - pyf) - (x2 - px0f) * (y1 - pyf)) * inv_area
                w1 = ((x2 - px0f) * (y0 - pyf) - (x0 - px0f) * (y2 - pyf)) * inv_area
                zrow = py * hi
                srow = zrow * 3

                for px in range(minx, maxx + 1):
                    if w0 >= -1e-6 and w1 >= -1e-6:
                        w2 = 1.0 - w0 - w1
                        if w2 >= -1e-6:
                            zval = w0 * raz + w1 * rbz + w2 * rcz
                            zi = zrow + px
                            if zval > zbuf[zi]:
                                zbuf[zi] = zval
                                mask[zi] = 1
                                ow_buf[zi] = ow_u8
                                ink_r_buf[zi] = ir_u8
                                ink_g_buf[zi] = ig_u8
                                ink_b_buf[zi] = ib_u8
                                si = srow + px * 3
                                if always_lit:
                                    hi_buf[si] = ar_u8
                                    hi_buf[si + 1] = ag_u8
                                    hi_buf[si + 2] = ab_u8
                                elif is_iris:
                                    # Jewel iris dome: dark upper limbus -> luminous lower crescent
                                    lum = w0 * ao0 + w1 * ao1 + w2 * ao2
                                    sp = w0 * a0 + w1 * a1 + w2 * a2
                                    if lum < 0.55:
                                        kt = lum / 0.55
                                        cr = sr * 0.52 * (1.0 - kt) + lr * kt
                                        cg = sg * 0.52 * (1.0 - kt) + lg * kt
                                        cb = sb * 0.52 * (1.0 - kt) + lb * kt
                                    else:
                                        kt = (lum - 0.55) / 0.45
                                        boost = 1.0 + 0.38 * kt
                                        glow = 0.06 * kt * sp
                                        cr = lr * boost + glow
                                        cg = lg * boost + glow
                                        cb = lb * boost + glow
                                    hi_buf[si] = 0 if cr <= 0.0 else (255 if cr >= 1.0 else lut[int(cr * lut_max + 0.5)])
                                    hi_buf[si + 1] = 0 if cg <= 0.0 else (255 if cg >= 1.0 else lut[int(cg * lut_max + 0.5)])
                                    hi_buf[si + 2] = 0 if cb <= 0.0 else (255 if cb >= 1.0 else lut[int(cb * lut_max + 0.5)])
                                else:
                                    nx = w0 * rn0x + w1 * rn1x + w2 * rn2x
                                    ny = w0 * n0y + w1 * n1y + w2 * n2y
                                    nz = w0 * rn0z + w1 * rn1z + w2 * rn2z
                                    inv_nl = 1.0 / sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
                                    nx *= inv_nl
                                    ny *= inv_nl
                                    nz *= inv_nl
                                    ndotl = nx * lx + ny * ly + nz * lz

                                    # Soft cel terminator
                                    toon = smoothstep(-0.04, 0.14, ndotl)
                                    cr = sr + dr * toon
                                    cg = sg + dg * toon
                                    cb = sb + db * toon
                                    if ndotl > 0.14:
                                        lift = 1.0 + 0.055 * (ndotl - 0.14)
                                        cr *= lift
                                        cg *= lift
                                        cb *= lift

                                    # Skin warm coral SSS terminator + rosy cheek/nose blush
                                    if is_skin:
                                        sss = toon * (1.0 - toon) * 4.0
                                        cr += 0.055 * sss
                                        cg -= 0.012 * sss
                                        cb -= 0.018 * sss
                                        if is_head_skin and has_g:
                                            gv = w0 * g0 + w1 * g1 + w2 * g2
                                            if gv > 0.52:
                                                bm = min(1.0, (gv - 0.52) * 2.1)
                                                cr += 0.095 * bm
                                                cg -= 0.025 * bm
                                                cb -= 0.020 * bm

                                    # Anisotropic Hair Angel-Ring highlight band
                                    elif is_hair:
                                        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)
                                        ring = smoothstep(0.68, 0.90, ndoth) * smoothstep(0.18, 0.58, ny)
                                        if ring > 0.01:
                                            cr += 0.16 * ring
                                            cg += 0.16 * ring
                                            cb += 0.19 * ring

                                    # Metallic Gold MatCap specular
                                    elif is_metal:
                                        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)
                                        spec = (ndoth ** 18) * 0.55
                                        cr += spec
                                        cg += spec * 0.94
                                        cb += spec * 0.72

                                    # Luminous Vision Gem center lift
                                    elif is_gem:
                                        fres = max(0.0, nz)
                                        cr = cr * 1.15 + 0.12 * fres
                                        cg = cg * 1.15 + 0.12 * fres
                                        cb = cb * 1.15 + 0.14 * fres

                                    # COLOR_0 AO modulation (R channel)
                                    if has_r:
                                        ao = w0 * ao0 + w1 * ao1 + w2 * ao2
                                        ao_mod = 0.70 + 0.30 * ao
                                        cr *= ao_mod
                                        cg *= ao_mod
                                        cb *= ao_mod

                                    hi_buf[si] = 0 if cr <= 0.0 else (255 if cr >= 1.0 else lut[int(cr * lut_max + 0.5)])
                                    hi_buf[si + 1] = 0 if cg <= 0.0 else (255 if cg >= 1.0 else lut[int(cg * lut_max + 0.5)])
                                    hi_buf[si + 2] = 0 if cb <= 0.0 else (255 if cb >= 1.0 else lut[int(cb * lut_max + 0.5)])
                    w0 += dw0_dx
                    w1 += dw1_dx

    # Crisp anti-aliased silhouette + internal depth-edge ink outlines at hi-res before 2x2 downsample
    z_thresh = 0.045 * (hi / max(hi_scale, 1.0)) * 0.55
    if z_thresh < 0.042:
        z_thresh = 0.042
    edge_buf = bytearray(hi * hi)
    for py in range(1, hi - 1):
        row = py * hi
        for px in range(1, hi - 1):
            idx_p = row + px
            if mask[idx_p] == 0:
                if mask[idx_p - 1] or mask[idx_p + 1] or mask[idx_p - hi] or mask[idx_p + hi]:
                    edge_buf[idx_p] = 1
            elif ow_buf[idx_p] > 40:
                zc = zbuf[idx_p]
                if (zbuf[idx_p - 1] - zc > z_thresh and ow_buf[idx_p - 1] > 40) or \
                   (zbuf[idx_p + 1] - zc > z_thresh and ow_buf[idx_p + 1] > 40) or \
                   (zbuf[idx_p - hi] - zc > z_thresh and ow_buf[idx_p - hi] > 40) or \
                   (zbuf[idx_p + hi] - zc > z_thresh and ow_buf[idx_p + hi] > 40):
                    edge_buf[idx_p] = 2

    for py in range(1, hi - 1):
        row = py * hi
        srow = row * 3
        for px in range(1, hi - 1):
            idx_p = row + px
            ev = edge_buf[idx_p]
            if ev == 1:
                si = srow + px * 3
                hi_buf[si] = 44
                hi_buf[si + 1] = 40
                hi_buf[si + 2] = 52
            elif ev == 2:
                si = srow + px * 3
                # Blend material-tinted dark ink subtly over surface
                hi_buf[si] = (hi_buf[si] * 1 + ink_r_buf[idx_p] * 2) // 3
                hi_buf[si + 1] = (hi_buf[si + 1] * 1 + ink_g_buf[idx_p] * 2) // 3
                hi_buf[si + 2] = (hi_buf[si + 2] * 1 + ink_b_buf[idx_p] * 2) // 3

    # 2x2 box-filter downsample into final sheet tile
    if ssaa == 2:
        for py in range(size):
            r0 = (py * 2) * hi * 3
            r1 = r0 + hi * 3
            drow = ((oy + py) * sheet_w + ox) * 3
            for px in range(size):
                p0 = px * 6
                p1 = p0 + 3
                di = drow + px * 3
                sheet[di]     = (hi_buf[r0 + p0]     + hi_buf[r0 + p1]     + hi_buf[r1 + p0]     + hi_buf[r1 + p1]) >> 2
                sheet[di + 1] = (hi_buf[r0 + p0 + 1] + hi_buf[r0 + p1 + 1] + hi_buf[r1 + p0 + 1] + hi_buf[r1 + p1 + 1]) >> 2
                sheet[di + 2] = (hi_buf[r0 + p0 + 2] + hi_buf[r0 + p1 + 2] + hi_buf[r1 + p0 + 2] + hi_buf[r1 + p1 + 2]) >> 2
    else:
        for py in range(size):
            srow = py * hi * 3
            drow = ((oy + py) * sheet_w + ox) * 3
            sheet[drow : drow + size * 3] = hi_buf[srow : srow + size * 3]


def render_turnaround(
    in_path: Path,
    out_png: Path,
    tile_size: int = 320,
    bald_pass: bool = False,
    hair_only: bool = False,
    expression: str | None = None,
    expr_weight: float = 1.0,
) -> Path:
    prims, cel_bounds = _load_prims(
        in_path,
        bald_pass=bald_pass,
        hair_only=hair_only,
        expression=expression,
        expr_weight=expr_weight,
    )
    if cel_bounds and "minY" in cel_bounds and "maxY" in cel_bounds:
        min_y, max_y = float(cel_bounds["minY"]), float(cel_bounds["maxY"])
    else:
        min_y, max_y = _scene_bounds(prims)
    span = max(1.78, (max_y - min_y) * 1.08)
    y_focus = 0.86 if max_y <= 1.72 else 0.5 * (min_y + max_y)
    w, h = tile_size * 2, tile_size * 2
    sheet = bytearray([232] * (w * h * 3))
    scale = (tile_size * 0.90) / span
    for i, yaw in enumerate((0.0, 90.0, -90.0, 180.0)):
        _raster_scene(prims, yaw, tile_size, scale, tile_size * 0.5, tile_size * 0.5, y_focus,
                      sheet, w, (i % 2) * tile_size, (i // 2) * tile_size)
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


def _face_camera(prims, cel_bounds, size: int) -> tuple[float, float]:
    y_focus = 1.545
    scale = size / 0.34
    head_prim = next((p for p in prims if p[0] == "Mat_Head_AnimeFace" and p[12] and p[13]), None)
    if head_prim:
        mn, mx = head_prim[12], head_prim[13]
        hh = mx[1] - mn[1]
        y_focus = 0.5 * (mn[1] + mx[1]) - hh * 0.04
        scale = size / max(0.30, hh * 1.45)
    else:
        if cel_bounds and "maxY" in cel_bounds:
            max_y = float(cel_bounds["maxY"])
        else:
            _, max_y = _scene_bounds(prims)
        if max_y > 0.2:
            y_focus = max_y * 0.92
            scale = size / (max_y * 0.24)
    return y_focus, scale


def render_face_closeup(
    in_path: Path,
    out_png: Path,
    size: int = 384,
    expression: str | None = None,
    expr_weight: float = 1.0,
) -> Path:
    prims, cel_bounds = _load_prims(in_path, expression=expression, expr_weight=expr_weight)
    y_focus, scale = _face_camera(prims, cel_bounds, size)
    sheet = bytearray([232] * (size * size * 3))
    _raster_scene(prims, 0.0, size, scale, size * 0.5, size * 0.54, y_focus, sheet, size, 0, 0)
    _write_png_rgb(out_png, size, size, sheet)
    return out_png


def render_expression_sheet(in_path: Path, out_png: Path, tile_size: int = 384) -> Path:
    """Render a 2x2 close-up expression sheet: NEUTRAL, BLINK, AA_ORAL_BOX, HAPPY."""
    w, h = tile_size * 2, tile_size * 2
    sheet = bytearray([232] * (w * h * 3))
    panels = (
        ("NEUTRAL", "neutral", 0.0),
        ("BLINK", "blink", 1.0),
        ("AA_ORAL_BOX", "aa", 1.0),
        ("HAPPY", "happy", 1.0),
    )
    for i, (label, expr_name, weight) in enumerate(panels):
        prims, cel_bounds = _load_prims(in_path, expression=expr_name, expr_weight=weight)
        y_focus, scale = _face_camera(prims, cel_bounds, tile_size)
        ox = (i % 2) * tile_size
        oy = (i // 2) * tile_size
        _raster_scene(prims, 0.0, tile_size, scale, tile_size * 0.5, tile_size * 0.54, y_focus,
                      sheet, w, ox, oy)
        _draw_label(sheet, w, ox + 10, oy + 10, label, (240, 244, 255))
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


# Compact 3x5 bitmap font for UV tile labels (zero-dependency)
_FONT_3X5: dict[str, tuple[str, ...]] = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "101", "101", "101"),
    "N": ("110", "101", "101", "101", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "001"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "101", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    "_": ("000", "000", "000", "000", "111"),
}


def _boost_tint(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Lift very dark material colors so UV edges stay clearly visible on #181A22."""
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum < 95.0:
        lift = 0.42 if lum < 40.0 else 0.28
        r = int(r + (235 - r) * lift)
        g = int(g + (235 - g) * lift)
        b = int(b + (245 - b) * lift)
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def _blend_px(buf: bytearray, size: int, x: int, y: int, r: int, g: int, b: int, alpha: float) -> None:
    if x < 0 or x >= size or y < 0 or y >= size:
        return
    i = (y * size + x) * 3
    inv = 1.0 - alpha
    buf[i] = int(buf[i] * inv + r * alpha + 0.5)
    buf[i + 1] = int(buf[i + 1] * inv + g * alpha + 0.5)
    buf[i + 2] = int(buf[i + 2] * inv + b * alpha + 0.5)


def _draw_line(buf: bytearray, size: int, x0: int, y0: int, x1: int, y1: int,
               r: int, g: int, b: int, alpha: float) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    inv = 1.0 - alpha
    ra, ga, ba = r * alpha, g * alpha, b * alpha
    while True:
        if 0 <= x0 < size and 0 <= y0 < size:
            i = (y0 * size + x0) * 3
            buf[i] = int(buf[i] * inv + ra + 0.5)
            buf[i + 1] = int(buf[i + 1] * inv + ga + 0.5)
            buf[i + 2] = int(buf[i + 2] * inv + ba + 0.5)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_label(buf: bytearray, size: int, x: int, y: int, text: str, fg: tuple[int, int, int]) -> None:
    text = text.upper()
    pw = len(text) * 4 + 3
    ph = 7
    for py in range(y, min(size, y + ph)):
        for px in range(x, min(size, x + pw)):
            _blend_px(buf, size, px, py, 16, 18, 26, 0.82)
    cx = x + 2
    for ch in text:
        glyph = _FONT_3X5.get(ch)
        if glyph:
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        px, py = cx + gx, y + 1 + gy
                        if 0 <= px < size and 0 <= py < size:
                            i = (py * size + px) * 3
                            buf[i] = fg[0]
                            buf[i + 1] = fg[1]
                            buf[i + 2] = fg[2]
        cx += 4


def render_uv_atlas(in_path: Path, out_png: Path, size: int = 1024) -> Path:
    """Render a 1024x1024 dark-slate (#181A22) UV Atlas Inspection Sheet."""
    gltf, bin_data = _load_glb(in_path)
    bg = (24, 26, 34)  # #181A22
    sheet = bytearray(bg * (size * size))

    pad = 8
    span = size - 1 - pad * 2

    # Subtle background grid over [0, 1]^2 UV domain
    for step in range(17):
        gx = int(round(pad + span * (step / 16.0)))
        gy = int(round(pad + span * (step / 16.0)))
        major = (step % 4 == 0)
        gc = (46, 52, 70) if major else (34, 38, 52)
        if step == 0 or step == 16:
            gc = (78, 86, 110)
        for p in range(pad, size - pad):
            si_v = (p * size + gx) * 3
            sheet[si_v] = gc[0]
            sheet[si_v + 1] = gc[1]
            sheet[si_v + 2] = gc[2]
            si_h = (gy * size + p) * 3
            sheet[si_h] = gc[0]
            sheet[si_h + 1] = gc[1]
            sheet[si_h + 2] = gc[2]

    tiles = []
    for p in gltf["meshes"][0]["primitives"]:
        attrs = p["attributes"]
        if "TEXCOORD_0" not in attrs:
            continue
        mat = gltf["materials"][p["material"]]
        mname = mat["name"]
        base = mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
        raw_rgb = (_lin_to_u8(base[0]), _lin_to_u8(base[1]), _lin_to_u8(base[2]))
        tint = _boost_tint(raw_rgb)
        uvs, _, _ = _read_flat_accessor(gltf, bin_data, attrs["TEXCOORD_0"])
        idx, _, _ = _read_flat_accessor(gltf, bin_data, p["indices"])
        vc = len(uvs) // 2
        if vc == 0:
            continue
        umin = vmin = 1e9
        umax = vmax = -1e9
        for i in range(vc):
            u, v = uvs[i * 2], uvs[i * 2 + 1]
            if u < umin:
                umin = u
            if u > umax:
                umax = u
            if v < vmin:
                vmin = v
            if v > vmax:
                vmax = v
        tiles.append((mname, tint, uvs, idx, (umin, umax, vmin, vmax)))

    # Detect any pairwise overlapping tile bounding boxes to flag in red
    overlapped = [False] * len(tiles)
    for i in range(len(tiles)):
        a = tiles[i][4]
        for j in range(i + 1, len(tiles)):
            b = tiles[j][4]
            if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                overlapped[i] = True
                overlapped[j] = True

    # Subtle tile interior fill
    for _, tint, _, _, (umin, umax, vmin, vmax) in tiles:
        x0 = max(0, int(round(pad + umin * span)))
        x1 = min(size - 1, int(round(pad + umax * span)))
        y0 = max(0, int(round(pad + vmin * span)))
        y1 = min(size - 1, int(round(pad + vmax * span)))
        tr, tg, tb = tint
        for py in range(y0, y1 + 1):
            row_off = py * size
            for px in range(x0, x1 + 1):
                si = (row_off + px) * 3
                sheet[si] = int(sheet[si] * 0.90 + tr * 0.10 + 0.5)
                sheet[si + 1] = int(sheet[si + 1] * 0.90 + tg * 0.10 + 0.5)
                sheet[si + 2] = int(sheet[si + 2] * 0.90 + tb * 0.10 + 0.5)

    # Wireframe UV edges (deduplicated per primitive)
    for _, tint, uvs, idx, _ in tiles:
        tr, tg, tb = tint
        seen: set[tuple[int, int]] = set()
        ic = len(idx)
        for t in range(0, ic, 3):
            a, b, c = idx[t], idx[t + 1], idx[t + 2]
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                if key in seen:
                    continue
                seen.add(key)
                px0 = int(round(pad + uvs[u * 2] * span))
                py0 = int(round(pad + uvs[u * 2 + 1] * span))
                px1 = int(round(pad + uvs[v * 2] * span))
                py1 = int(round(pad + uvs[v * 2 + 1] * span))
                _draw_line(sheet, size, px0, py0, px1, py1, tr, tg, tb, 0.72)

    # Crisp 1px tile bounding box borders + readable submesh labels
    for i, (mname, tint, _, _, (umin, umax, vmin, vmax)) in enumerate(tiles):
        x0 = max(0, int(round(pad + umin * span)))
        x1 = min(size - 1, int(round(pad + umax * span)))
        y0 = max(0, int(round(pad + vmin * span)))
        y1 = min(size - 1, int(round(pad + vmax * span)))
        if overlapped[i]:
            br, bgc, bb = (255, 59, 78)
        else:
            br = min(255, int(tint[0] * 0.75 + 64))
            bgc = min(255, int(tint[1] * 0.75 + 64))
            bb = min(255, int(tint[2] * 0.75 + 64))
        _draw_line(sheet, size, x0, y0, x1, y0, br, bgc, bb, 0.95)
        _draw_line(sheet, size, x0, y1, x1, y1, br, bgc, bb, 0.95)
        _draw_line(sheet, size, x0, y0, x0, y1, br, bgc, bb, 0.95)
        _draw_line(sheet, size, x1, y0, x1, y1, br, bgc, bb, 0.95)

        bw = x1 - x0
        bh = y1 - y0
        if bw >= 36 and bh >= 14:
            short = mname[4:] if mname.startswith("Mat_") else mname
            max_chars = max(1, (bw - 8) // 4)
            label = short[:max_chars]
            _draw_label(sheet, size, x0 + 2, y0 + 2, label, (br, bgc, bb))

    _write_png_rgb(out_png, size, size, sheet)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="CelestiaDSL smooth barycentric 4-view turnaround, expression & UV atlas renderer")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--closeup", type=Path, default=None, help="Optional face close-up PNG output")
    ap.add_argument("--uv-atlas", type=Path, default=None, help="Optional 1024x1024 UV atlas inspection sheet PNG")
    ap.add_argument("--expression", type=str, default=None, help="Optional VRM expression preset (blink|aa|ih|ou|happy)")
    ap.add_argument("--weight", type=float, default=1.0, help="Expression morph weight (default: 1.0)")
    ap.add_argument("--expr-sheet", type=Path, default=None, help="Optional 768x768 (2x2) expression sheet PNG")
    ap.add_argument("--bald-pass", action="store_true")
    ap.add_argument("--hair-only-pass", action="store_true")
    args = ap.parse_args()
    out = render_turnaround(
        args.input,
        args.out,
        tile_size=args.size,
        bald_pass=args.bald_pass,
        hair_only=args.hair_only_pass,
        expression=args.expression,
        expr_weight=args.weight,
    )
    print(f"[CELESTIA TURNAROUND OK] Rendered 4-view sheet -> {out}")
    if args.closeup:
        render_face_closeup(
            args.input,
            args.closeup,
            size=384,
            expression=args.expression,
            expr_weight=args.weight,
        )
        print(f"[CELESTIA CLOSEUP OK] Rendered face close-up -> {args.closeup}")
    if args.expr_sheet:
        render_expression_sheet(args.input, args.expr_sheet, tile_size=384)
        print(f"[CELESTIA EXPR SHEET OK] Rendered 2x2 expression sheet -> {args.expr_sheet}")
    if args.uv_atlas:
        render_uv_atlas(args.input, args.uv_atlas, size=1024)
        print(f"[CELESTIA UV ATLAS OK] Rendered 1024x1024 UV sheet -> {args.uv_atlas}")


if __name__ == "__main__":
    main()
