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


def _srgb_u8_to_lin(u: int) -> float:
    s = u / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


_U8_TO_LIN_LUT = [_srgb_u8_to_lin(i) for i in range(256)]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_glb_png_rgb(gltf: dict, bin_data: bytes, img_index: int = 0, srgb_to_lin: bool = True) -> tuple[int, int, list[float], list[float], list[float]] | None:
    """Decode embedded RGB8/RGBA8 PNG from glTF images[img_index] using pure stdlib."""
    images = gltf.get("images")
    if not images or img_index >= len(images):
        return None
    img = images[img_index]
    bv_idx = img.get("bufferView")
    if bv_idx is None:
        return None
    bv = gltf["bufferViews"][bv_idx]
    off = bv.get("byteOffset", 0)
    png = bin_data[off : off + bv["byteLength"]]
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = 0
    ctype = 2
    idat_parts = []
    while pos + 8 <= len(png):
        clen, tag = struct.unpack_from(">I4s", png, pos)
        pos += 8
        cdata = png[pos : pos + clen]
        pos += clen + 4
        if tag == b"IHDR":
            w, h, bitd, ctype, _, _, _ = struct.unpack_from(">IIBBBBB", cdata, 0)
            if bitd != 8 or ctype not in (2, 6):
                return None
        elif tag == b"IDAT":
            idat_parts.append(cdata)
        elif tag == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat_parts:
        return None
    raw = zlib.decompress(b"".join(idat_parts))
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    prev = bytearray(stride)
    u8_lin = _U8_TO_LIN_LUT
    npx = w * h
    tex_r = [0.0] * npx
    tex_g = [0.0] * npx
    tex_b = [0.0] * npx
    rp = 0
    for py in range(h):
        ftype = raw[rp]
        rp += 1
        row = bytearray(raw[rp : rp + stride])
        rp += stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, ul)) & 0xFF
        prev = row
        dst = py * w
        if srgb_to_lin:
            for px in range(w):
                si = px * bpp
                tex_r[dst + px] = u8_lin[row[si]]
                tex_g[dst + px] = u8_lin[row[si + 1]]
                tex_b[dst + px] = u8_lin[row[si + 2]]
        else:
            inv_u8 = 1.0 / 255.0
            for px in range(w):
                si = px * bpp
                tex_r[dst + px] = row[si] * inv_u8
                tex_g[dst + px] = row[si + 1] * inv_u8
                tex_b[dst + px] = row[si + 2] * inv_u8
    return (w, h, tex_r, tex_g, tex_b)


def _decode_glb_png_gray16(gltf: dict, bin_data: bytes, img_index: int = 1) -> tuple[int, int, list[float]] | None:
    """Decode embedded 16-bit linear grayscale PNG (Face SDF) from glTF images[img_index]."""
    images = gltf.get("images")
    if not images or img_index >= len(images):
        return None
    img = images[img_index]
    bv_idx = img.get("bufferView")
    if bv_idx is None:
        return None
    bv = gltf["bufferViews"][bv_idx]
    off = bv.get("byteOffset", 0)
    png = bin_data[off : off + bv["byteLength"]]
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = 0
    idat_parts = []
    while pos + 8 <= len(png):
        clen, tag = struct.unpack_from(">I4s", png, pos)
        pos += 8
        cdata = png[pos : pos + clen]
        pos += clen + 4
        if tag == b"IHDR":
            w, h, bitd, ctype, _, _, _ = struct.unpack_from(">IIBBBBB", cdata, 0)
            if bitd != 16 or ctype != 0:
                return None
        elif tag == b"IDAT":
            idat_parts.append(cdata)
        elif tag == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat_parts:
        return None
    raw = zlib.decompress(b"".join(idat_parts))
    bpp = 2
    stride = w * bpp
    prev = bytearray(stride)
    buf = [0.0] * (w * h)
    inv_u16 = 1.0 / 65535.0
    rp = 0
    for py in range(h):
        ftype = raw[rp]
        rp += 1
        row = bytearray(raw[rp : rp + stride])
        rp += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, ul)) & 0xFF
        prev = row
        dst = py * w
        for px in range(w):
            si = px * 2
            buf[dst + px] = ((row[si] << 8) | row[si + 1]) * inv_u16
    return (w, h, buf)


def _decode_glb_png_rgba(gltf: dict, bin_data: bytes, img_index: int = 2) -> tuple[int, int, list[float], list[float], list[float], list[float]] | None:
    """Decode embedded RGBA8 PNG (CelestiaILM) from glTF images[img_index] using pure stdlib."""
    images = gltf.get("images")
    if not images or img_index >= len(images):
        return None
    img = images[img_index]
    bv_idx = img.get("bufferView")
    if bv_idx is None:
        return None
    bv = gltf["bufferViews"][bv_idx]
    off = bv.get("byteOffset", 0)
    png = bin_data[off : off + bv["byteLength"]]
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = 0
    ctype = 6
    idat_parts = []
    while pos + 8 <= len(png):
        clen, tag = struct.unpack_from(">I4s", png, pos)
        pos += 8
        cdata = png[pos : pos + clen]
        pos += clen + 4
        if tag == b"IHDR":
            w, h, bitd, ctype, _, _, _ = struct.unpack_from(">IIBBBBB", cdata, 0)
            if bitd != 8 or ctype != 6:
                return None
        elif tag == b"IDAT":
            idat_parts.append(cdata)
        elif tag == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat_parts:
        return None
    raw = zlib.decompress(b"".join(idat_parts))
    bpp = 4
    stride = w * bpp
    prev = bytearray(stride)
    rr = [0.0] * (w * h)
    gg = [0.0] * (w * h)
    bb = [0.0] * (w * h)
    aa = [0.0] * (w * h)
    inv_u8 = 1.0 / 255.0
    rp = 0
    for py in range(h):
        ftype = raw[rp]
        rp += 1
        row = bytearray(raw[rp : rp + stride])
        rp += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, ul)) & 0xFF
        prev = row
        dst = py * w
        for px in range(w):
            si = px * 4
            rr[dst + px] = row[si] * inv_u8
            gg[dst + px] = row[si + 1] * inv_u8
            bb[dst + px] = row[si + 2] * inv_u8
            aa[dst + px] = row[si + 3] * inv_u8
    return (w, h, rr, gg, bb, aa)


def _quat_from_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> tuple[float, float, float, float]:
    rx = math.radians(rx_deg) * 0.5
    ry = math.radians(ry_deg) * 0.5
    rz = math.radians(rz_deg) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    )


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _mat4_from_trs(
    t: tuple[float, float, float],
    q: tuple[float, float, float, float],
    s: tuple[float, float, float],
) -> list[float]:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    sx, sy, sz = s
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx,         (2.0 * (xz - wy)) * sx,         0.0,
        (2.0 * (xy - wz)) * sy,         (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy,         0.0,
        (2.0 * (xz + wy)) * sz,         (2.0 * (yz - wx)) * sz,         (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0],                           t[1],                           t[2],                           1.0,
    ]


def _mat4_mul_col(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * 16
    for col in range(4):
        c4 = col * 4
        b0, b1, b2, b3 = b[c4], b[c4 + 1], b[c4 + 2], b[c4 + 3]
        out[c4 + 0] = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3
        out[c4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3
        out[c4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
        out[c4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
    return out


_HERO_IDLE_POSE: dict[str, tuple[float, float, float]] = {
    "leftShoulder": (0.0, 0.0, -6.0),
    "rightShoulder": (0.0, 0.0, 6.0),
    "hips": (0.0, -4.0, 2.5),
    "spine": (1.5, 3.0, -1.8),
    "chest": (1.5, 3.5, -1.2),
    "neck": (0.0, -2.0, 0.5),
    "head": (2.0, -8.5, 2.2),
    "leftUpperArm": (6.0, -10.0, -48.0),
    "rightUpperArm": (2.0, 8.0, 54.0),
    "leftLowerArm": (0.0, -34.0, -8.0),
    "rightLowerArm": (0.0, 16.0, 6.0),
    "leftHand": (0.0, -8.0, -10.0),
    "rightHand": (0.0, 6.0, 8.0),
    "leftIndexProximal": (0.0, 0.0, -10.0),
    "leftIndexIntermediate": (0.0, 0.0, -10.0),
    "leftIndexDistal": (0.0, 0.0, -10.0),
    "leftMiddleProximal": (0.0, 0.0, -10.0),
    "leftMiddleIntermediate": (0.0, 0.0, -10.0),
    "leftMiddleDistal": (0.0, 0.0, -10.0),
    "leftRingProximal": (0.0, 0.0, -10.0),
    "leftRingIntermediate": (0.0, 0.0, -10.0),
    "leftRingDistal": (0.0, 0.0, -10.0),
    "leftLittleProximal": (0.0, 0.0, -10.0),
    "leftLittleIntermediate": (0.0, 0.0, -10.0),
    "leftLittleDistal": (0.0, 0.0, -10.0),
    "rightIndexProximal": (0.0, 0.0, 10.0),
    "rightIndexIntermediate": (0.0, 0.0, 10.0),
    "rightIndexDistal": (0.0, 0.0, 10.0),
    "rightMiddleProximal": (0.0, 0.0, 10.0),
    "rightMiddleIntermediate": (0.0, 0.0, 10.0),
    "rightMiddleDistal": (0.0, 0.0, 10.0),
    "rightRingProximal": (0.0, 0.0, 10.0),
    "rightRingIntermediate": (0.0, 0.0, 10.0),
    "rightRingDistal": (0.0, 0.0, 10.0),
    "rightLittleProximal": (0.0, 0.0, 10.0),
    "rightLittleIntermediate": (0.0, 0.0, 10.0),
    "rightLittleDistal": (0.0, 0.0, 10.0),
    "leftUpperLeg": (-2.0, 0.0, -1.8),
    "rightUpperLeg": (2.0, 0.0, 2.0),
    "leftFoot": (2.0, 0.0, 1.8),
    "rightFoot": (-2.0, 0.0, -2.0),
}


def _pose_prims_lbs(
    gltf: dict,
    bin_data: bytes,
    prims: list,
    rot_map: dict[str, tuple[float, float, float]],
) -> list:
    """Apply pure-stdlib glTF VRM 1.0 Forward-Kinematics + Linear Blend Skinning to prims."""
    skins = gltf.get("skins", [])
    hb = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    if not skins or not hb:
        return prims
    skin = skins[0]
    joints: list[int] = skin.get("joints", [])
    if not joints or "inverseBindMatrices" not in skin:
        return prims

    nodes = gltf.get("nodes", [])
    ibm_acc = gltf["accessors"][skin["inverseBindMatrices"]]
    ibm_bv = gltf["bufferViews"][ibm_acc["bufferView"]]
    ibm_off = ibm_bv.get("byteOffset", 0) + ibm_acc.get("byteOffset", 0)
    ibm_flat = struct.unpack_from(f"<{ibm_acc['count'] * 16}f", bin_data, ibm_off)
    n_joints = len(joints)
    ibm_mats = [list(ibm_flat[j * 16 : (j + 1) * 16]) for j in range(n_joints)]

    bone_to_node = {k: v["node"] for k, v in hb.items() if isinstance(v, dict) and "node" in v}
    parent_of: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni

    rot_override: dict[int, tuple[float, float, float, float]] = {}
    for bname, (rx, ry, rz) in rot_map.items():
        ni = bone_to_node.get(bname)
        if ni is not None:
            rot_override[ni] = _quat_from_euler_xyz(rx, ry, rz)

    world_cache: dict[int, list[float]] = {}

    def get_world(ni: int) -> list[float]:
        wm = world_cache.get(ni)
        if wm is not None:
            return wm
        nd = nodes[ni]
        tr = nd.get("translation", (0.0, 0.0, 0.0))
        qr = nd.get("rotation", (0.0, 0.0, 0.0, 1.0))
        sr = nd.get("scale", (1.0, 1.0, 1.0))
        q = (float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3]))
        if ni in rot_override:
            q = _quat_mul(q, rot_override[ni])
        local = _mat4_from_trs((float(tr[0]), float(tr[1]), float(tr[2])), q, (float(sr[0]), float(sr[1]), float(sr[2])))
        par = parent_of.get(ni)
        wm = _mat4_mul_col(get_world(par), local) if par is not None else local
        world_cache[ni] = wm
        return wm

    skin_mats = [_mat4_mul_col(get_world(joints[ji]), ibm_mats[ji]) for ji in range(n_joints)]
    raw_prims = gltf["meshes"][0]["primitives"]
    posed = []
    for p_tuple, rp in zip(prims, raw_prims):
        attrs = rp["attributes"]
        if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
            posed.append(p_tuple)
            continue
        jnt_flat, _, j_nc = _read_flat_accessor(gltf, bin_data, attrs["JOINTS_0"])
        wgt_flat, _, w_nc = _read_flat_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
        pos = p_tuple[1]
        nrm = p_tuple[2]
        vc = len(pos) // 3
        new_pos = [0.0] * len(pos)
        new_nrm = [0.0] * len(nrm)
        min_x = min_y = min_z = 1e9
        max_x = max_y = max_z = -1e9
        sqrt = math.sqrt
        for i in range(vc):
            i3 = i * 3
            vx, vy, vz = pos[i3], pos[i3 + 1], pos[i3 + 2]
            nx, ny, nz = nrm[i3], nrm[i3 + 1], nrm[i3 + 2]
            ij = i * j_nc
            iw = i * w_nc
            ox = oy = oz = 0.0
            onx = ony = onz = 0.0
            for k in range(4):
                w = wgt_flat[iw + k]
                if w <= 0.0:
                    continue
                ji = int(jnt_flat[ij + k])
                if ji < 0 or ji >= n_joints:
                    continue
                m = skin_mats[ji]
                ox += w * (m[0] * vx + m[4] * vy + m[8]  * vz + m[12])
                oy += w * (m[1] * vx + m[5] * vy + m[9]  * vz + m[13])
                oz += w * (m[2] * vx + m[6] * vy + m[10] * vz + m[14])
                onx += w * (m[0] * nx + m[4] * ny + m[8]  * nz)
                ony += w * (m[1] * nx + m[5] * ny + m[9]  * nz)
                onz += w * (m[2] * nx + m[6] * ny + m[10] * nz)
            nl = sqrt(onx * onx + ony * ony + onz * onz + 1e-12)
            new_pos[i3], new_pos[i3 + 1], new_pos[i3 + 2] = ox, oy, oz
            new_nrm[i3], new_nrm[i3 + 1], new_nrm[i3 + 2] = onx / nl, ony / nl, onz / nl
            if ox < min_x: min_x = ox
            if oy < min_y: min_y = oy
            if oz < min_z: min_z = oz
            if ox > max_x: max_x = ox
            if oy > max_y: max_y = oy
            if oz > max_z: max_z = oz
        pl = list(p_tuple)
        pl[1] = tuple(new_pos)
        pl[2] = tuple(new_nrm)
        pl[12] = [min_x, min_y, min_z] if vc > 0 else p_tuple[12]
        pl[13] = [max_x, max_y, max_z] if vc > 0 else p_tuple[13]
        posed.append(tuple(pl))
    return posed


def _load_prims(
    path: Path,
    bald_pass: bool = False,
    hair_only: bool = False,
    expression: str | None = None,
    expr_weight: float = 1.0,
    pose_rot_map: dict[str, tuple[float, float, float]] | None = None,
):
    gltf, bin_data = _load_glb(path)
    atlas = _decode_glb_png_rgb(gltf, bin_data)
    face_sdf = _decode_glb_png_gray16(gltf, bin_data, 1)
    ilm_atlas = _decode_glb_png_rgba(gltf, bin_data, 2)
    nrm_atlas = _decode_glb_png_rgb(gltf, bin_data, 3, srgb_to_lin=False)
    cel_bounds = dict(gltf.get("asset", {}).get("extras", {}).get("celestiaBounds") or {})
    face_sdf_tile = None
    dna_mats: set[str] = set()
    for mat_d in gltf.get("materials", []):
        if mat_d.get("name") == "Mat_Head_AnimeFace":
            uvt = mat_d.get("extras", {}).get("celestiaFaceSdf", {}).get("uvTile")
            if uvt and len(uvt) == 4:
                face_sdf_tile = (float(uvt[0]), float(uvt[1]), float(uvt[2]), float(uvt[3]))
        if mat_d.get("extras", {}).get("celestiaDna"):
            dna_mats.add(str(mat_d.get("name", "")))
    head_yaw_rad = 0.0
    if pose_rot_map:
        for bn in ("spine", "chest", "upperChest", "neck", "head"):
            if bn in pose_rot_map:
                head_yaw_rad += math.radians(pose_rot_map[bn][1])
    cel_bounds["_sdf"] = (face_sdf, face_sdf_tile, head_yaw_rad)
    cel_bounds["_dna"] = (ilm_atlas, nrm_atlas, dna_mats)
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
        uvs = None
        if "TEXCOORD_0" in attrs:
            uvs, _, _ = _read_flat_accessor(gltf, bin_data, attrs["TEXCOORD_0"])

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

        pmr = mat["pbrMetallicRoughness"]
        has_tex = ("baseColorTexture" in pmr) and (atlas is not None)
        extras_col = mat.get("extras", {}).get("celestiaBaseColor")
        base_f = pmr["baseColorFactor"][:3]
        base = extras_col[:3] if (extras_col and not has_tex) else base_f
        mtoon = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        shade = mtoon["shadeColorFactor"][:3] if mtoon else [0.72, 0.70, 0.74]
        outline_col = mtoon.get("outlineColorFactor", [0.18, 0.16, 0.22])[:3] if mtoon else [0.18, 0.16, 0.22]
        lit_lin = (float(base[0]), float(base[1]), float(base[2]))
        if has_tex:
            shade_mul = (float(shade[0]), float(shade[1]), float(shade[2]))
            shd_lin = shade_mul
        else:
            shade_mul = (
                (float(shade[0]) / max(lit_lin[0], 0.03)) if lit_lin[0] > 0.03 else 0.72,
                (float(shade[1]) / max(lit_lin[1], 0.03)) if lit_lin[1] > 0.03 else 0.72,
                (float(shade[2]) / max(lit_lin[2], 0.03)) if lit_lin[2] > 0.03 else 0.72,
            )
            shd_lin = (float(shade[0]), float(shade[1]), float(shade[2]))
        ink_rgb = (_lin_to_u8(outline_col[0] * 0.85), _lin_to_u8(outline_col[1] * 0.85), _lin_to_u8(outline_col[2] * 0.85))
        lit_rgb = (_lin_to_u8(extras_col[0] if extras_col else base[0]),
                   _lin_to_u8(extras_col[1] if extras_col else base[1]),
                   _lin_to_u8(extras_col[2] if extras_col else base[2]))
        mn = ap.get("min")
        mx = ap.get("max")
        prims.append((mname, pos, nrm, idx, col_r, col_g, col_b, col_a, lit_lin, shd_lin, lit_rgb, ink_rgb, mn, mx, uvs, has_tex, shade_mul))
    if pose_rot_map:
        prims = _pose_prims_lbs(gltf, bin_data, prims, pose_rot_map)
    return prims, cel_bounds, atlas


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
                  sheet: bytearray, sheet_w: int, ox: int, oy: int, ssaa: int = 2,
                  atlas=None, out_h: int | None = None,
                  face_sdf=None, face_sdf_tile=None, head_yaw_rad: float = 0.0,
                  sun_yaw_deg: float | None = None, ground_shadow: bool = False,
                  dna_bundle=None) -> None:
    sw = size
    sh = out_h if out_h is not None else size
    hi_w = sw * ssaa
    hi_h = sh * ssaa
    hi_scale = scale * ssaa
    hi_cx = cx * ssaa
    hi_cy = cy * ssaa

    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Normalized key light direction in view space (classic 3/4 HoYoverse front-top key, or custom world sun_yaw_deg)
    if sun_yaw_deg is not None:
        srad = math.radians(sun_yaw_deg)
        ce = math.cos(math.radians(14.0))
        se = math.sin(math.radians(14.0))
        wlx, wly, wlz = math.sin(srad) * ce, se, math.cos(srad) * ce
        lx = wlx * ca + wlz * sa
        ly = wly
        lz = -wlx * sa + wlz * ca
    else:
        lx, ly, lz = 0.34, 0.44, 0.83
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll
    # Head-local horizontal sun angle for 16-bit Linear Face SDF lookup
    hrot = -(rad + head_yaw_rad)
    ch, sh_r = math.cos(hrot), math.sin(hrot)
    lx_head = lx * ch + lz * sh_r
    lz_head = -lx * sh_r + lz * ch
    tau_sdf = math.atan2(abs(lx_head), lz_head) / math.pi
    mirror_sdf = lx_head < 0.0
    use_face_sdf = (face_sdf is not None) and (face_sdf_tile is not None)
    if use_face_sdf:
        sdf_w, sdf_h, sdf_buf = face_sdf
        sdf_wm1 = float(sdf_w - 1)
        sdf_hm1 = float(sdf_h - 1)
        f_u0, f_u1, f_v0, f_v1 = face_sdf_tile
        inv_fuw = 1.0 / max(f_u1 - f_u0, 1e-6)
        inv_fvh = 1.0 / max(f_v1 - f_v0, 1e-6)
    ilm_atlas, nrm_atlas, dna_mats = (dna_bundle if dna_bundle else (None, None, set()))
    has_ilm = ilm_atlas is not None
    has_nrm = nrm_atlas is not None
    if has_ilm:
        ilm_w, ilm_h, ilm_r_b, ilm_g_b, ilm_b_b, ilm_a_b = ilm_atlas
        ilm_wm1, ilm_hm1 = float(ilm_w - 1), float(ilm_h - 1)
    if has_nrm:
        nrm_w, nrm_h, nrm_r_b, nrm_g_b, nrm_b_b = nrm_atlas
        nrm_wm1, nrm_hm1 = float(nrm_w - 1), float(nrm_h - 1)
    # Half vector for anisotropic hair Angel-Ring & metallic MatCap specular (V = (0,0,1))
    hx, hy, hz = lx, ly, lz + 1.0
    hl = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx /= hl
    hy /= hl
    hz /= hl

    # Vertical studio gradient backdrop (#ECEFF6 -> #D8DDEA) with soft pearl radial lift
    hi_buf = bytearray(hi_w * hi_h * 3)
    inv_hm = 1.0 / max(1, hi_h - 1)
    inv_wm = 1.0 / max(1, hi_w - 1)
    for py in range(hi_h):
        t = py * inv_hm
        dy_b = (t - 0.42) * 1.45
        br0 = 236.0 - 20.0 * t
        bg0 = 239.0 - 18.0 * t
        bb0 = 246.0 - 12.0 * t
        srow = py * hi_w * 3
        for px in range(hi_w):
            dx_b = (px * inv_wm - 0.5) * 1.45
            glow = max(0.0, 1.0 - (dx_b * dx_b + dy_b * dy_b)) * 10.0
            i = srow + px * 3
            hi_buf[i] = min(255, int(br0 + glow + 0.5))
            hi_buf[i + 1] = min(255, int(bg0 + glow + 0.5))
            hi_buf[i + 2] = min(255, int(bb0 + glow * 0.8 + 0.5))

    # Optional grounded elliptical contact shadow right under min_y boots
    if ground_shadow and prims:
        min_y_s, _ = _scene_bounds(prims)
        fy_px = hi_cy - (min_y_s - y_focus) * hi_scale
        rx_s = max(12.0, hi_scale * 0.16)
        ry_s = max(4.0, hi_scale * 0.032)
        sy0 = max(0, int(fy_px - ry_s * 1.4))
        sy1 = min(hi_h - 1, int(fy_px + ry_s * 1.4))
        sx0 = max(0, int(hi_cx - rx_s * 1.4))
        sx1 = min(hi_w - 1, int(hi_cx + rx_s * 1.4))
        for py in range(sy0, sy1 + 1):
            ny_s = (py - fy_px) / ry_s
            srow = py * hi_w * 3
            for px in range(sx0, sx1 + 1):
                nx_s = (px - hi_cx) / rx_s
                d2 = nx_s * nx_s + ny_s * ny_s
                if d2 < 1.35:
                    sh_k = 1.0 - 0.24 * math.exp(-d2 * 2.2)
                    i = srow + px * 3
                    hi_buf[i] = int(hi_buf[i] * sh_k)
                    hi_buf[i + 1] = int(hi_buf[i + 1] * sh_k)
                    hi_buf[i + 2] = int(hi_buf[i + 2] * (sh_k + 0.015 * (1.0 - sh_k)))

    zbuf = [-1e9] * (hi_w * hi_h)
    mask = bytearray(hi_w * hi_h)
    ow_buf = bytearray(hi_w * hi_h)  # 0..255 outline weight per pixel
    ink_r_buf = bytearray(hi_w * hi_h)
    ink_g_buf = bytearray(hi_w * hi_h)
    ink_b_buf = bytearray(hi_w * hi_h)

    lut = _LIN_TO_U8_LUT
    lut_max = _LUT_MAX
    smoothstep = _smoothstep
    sqrt = math.sqrt
    if atlas is not None:
        tw_tex, th_tex, tex_r, tex_g, tex_b = atlas
        tw_m1 = tw_tex - 1
        th_m1 = th_tex - 1
    else:
        tw_tex = th_tex = tw_m1 = th_m1 = 0
        tex_r = tex_g = tex_b = None

    for (mname, pos, nrm, idx, cr_arr, cg_arr, cb_arr, ca_arr, lit_lin, shd_lin,
         lit_rgb, ink_rgb, _, _, uvs_arr, use_tex_prim, shade_mul) in prims:
        clean_name = mname[4:] if mname.startswith("Mat_") else mname
        is_iris = (clean_name == "Face_EyeIris")
        is_eye_other = (clean_name.startswith("Face_Eye") and not is_iris)
        is_mouth_part = clean_name in ("Face_Mouth", "Face_OralCavity", "Face_Teeth")
        is_skin = clean_name in ("Head_AnimeFace", "Body_AnimeSkin")
        is_head_skin = (clean_name == "Head_AnimeFace")
        is_hair = (clean_name == "Hair_StrandField")
        is_metal = ("GoldTrim" in clean_name) or ("CutoutTrim" in clean_name) or ("VisionFrame" in clean_name) or ("HeadwearCrown" in clean_name) or ("Neckwear_GoldTrim" in clean_name)
        is_gem = ("VisionGem" in clean_name) or ("HeadwearGem" in clean_name) or ("Neckwear_Gem" in clean_name)
        always_lit = is_eye_other or is_mouth_part
        sample_tex = bool(use_tex_prim and uvs_arr is not None and tex_r is not None)
        is_dna_garment = bool(sample_tex and (mname in dna_mats) and (not is_iris) and (has_ilm or has_nrm))

        lr, lg, lb = lit_lin
        sr, sg, sb = shd_lin
        smr, smg, smb = shade_mul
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
            maxx = min(hi_w - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(hi_h - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            dw0_dx = (y1 - y2) * inv_area
            dw1_dx = (y2 - y0) * inv_area
            px0f = minx + 0.5

            if sample_tex:
                u0, v0 = uvs_arr[ia * 2], uvs_arr[ia * 2 + 1]
                u1, v1 = uvs_arr[ib * 2], uvs_arr[ib * 2 + 1]
                u2, v2 = uvs_arr[icv * 2], uvs_arr[icv * 2 + 1]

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
                zrow = py * hi_w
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
                                if sample_tex:
                                    tu = w0 * u0 + w1 * u1 + w2 * u2
                                    tv = w0 * v0 + w1 * v1 + w2 * v2
                                    tx = int(tu * tw_m1 + 0.5)
                                    ty = int(tv * th_m1 + 0.5)
                                    if tx < 0: tx = 0
                                    elif tx > tw_m1: tx = tw_m1
                                    if ty < 0: ty = 0
                                    elif ty > th_m1: ty = th_m1
                                    ti_px = ty * tw_tex + tx
                                    plr = tex_r[ti_px] * lr
                                    plg = tex_g[ti_px] * lg
                                    plb = tex_b[ti_px] * lb
                                    psr = plr * smr
                                    psg = plg * smg
                                    psb = plb * smb
                                else:
                                    plr, plg, plb = lr, lg, lb
                                    psr, psg, psb = sr, sg, sb

                                if always_lit:
                                    if sample_tex:
                                        hi_buf[si] = 0 if plr <= 0.0 else (255 if plr >= 1.0 else lut[int(plr * lut_max + 0.5)])
                                        hi_buf[si + 1] = 0 if plg <= 0.0 else (255 if plg >= 1.0 else lut[int(plg * lut_max + 0.5)])
                                        hi_buf[si + 2] = 0 if plb <= 0.0 else (255 if plb >= 1.0 else lut[int(plb * lut_max + 0.5)])
                                    else:
                                        hi_buf[si] = ar_u8
                                        hi_buf[si + 1] = ag_u8
                                        hi_buf[si + 2] = ab_u8
                                elif is_iris:
                                    # Textured concave jewel iris dome modulated by vertex lum/spec
                                    lum = w0 * ao0 + w1 * ao1 + w2 * ao2
                                    sp = w0 * a0 + w1 * a1 + w2 * a2
                                    if sample_tex:
                                        boost = 0.72 + 0.52 * lum
                                        glow = 0.05 * max(0.0, lum - 0.55) * sp
                                        cr = plr * boost + glow
                                        cg = plg * boost + glow
                                        cb = plb * boost + glow
                                        if has_ilm:
                                            i_tx = int(tu * ilm_wm1 + 0.5)
                                            i_ty = int(tv * ilm_hm1 + 0.5)
                                            if i_tx < 0: i_tx = 0
                                            elif i_tx >= ilm_w: i_tx = ilm_w - 1
                                            if i_ty < 0: i_ty = 0
                                            elif i_ty >= ilm_h: i_ty = ilm_h - 1
                                            ii = i_ty * ilm_w + i_tx
                                            ec = ilm_r_b[ii]
                                            ea = ilm_a_b[ii]
                                            cr = (cr + 0.28 * ec) * (0.65 + 0.35 * ea)
                                            cg = (cg + 0.30 * ec) * (0.65 + 0.35 * ea)
                                            cb = (cb + 0.34 * ec) * (0.65 + 0.35 * ea)
                                    elif lum < 0.55:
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
                                    ilm_rv = 0.0
                                    ilm_gv = 0.5
                                    ilm_bv = 0.0
                                    if is_dna_garment:
                                        if has_nrm:
                                            ntx = int(tu * nrm_wm1 + 0.5)
                                            nty = int(tv * nrm_hm1 + 0.5)
                                            if ntx < 0: ntx = 0
                                            elif ntx >= nrm_w: ntx = nrm_w - 1
                                            if nty < 0: nty = 0
                                            elif nty >= nrm_h: nty = nrm_h - 1
                                            ni_p = nty * nrm_w + ntx
                                            nx += (nrm_r_b[ni_p] * 2.0 - 1.0) * 0.24
                                            ny += (nrm_g_b[ni_p] * 2.0 - 1.0) * 0.24
                                        if has_ilm:
                                            itx = int(tu * ilm_wm1 + 0.5)
                                            ity = int(tv * ilm_hm1 + 0.5)
                                            if itx < 0: itx = 0
                                            elif itx >= ilm_w: itx = ilm_w - 1
                                            if ity < 0: ity = 0
                                            elif ity >= ilm_h: ity = ilm_h - 1
                                            ii_p = ity * ilm_w + itx
                                            ilm_rv = ilm_r_b[ii_p]
                                            ilm_gv = ilm_g_b[ii_p]
                                            ilm_bv = ilm_b_b[ii_p]
                                    inv_nl = 1.0 / sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
                                    nx *= inv_nl
                                    ny *= inv_nl
                                    nz *= inv_nl
                                    ndotl = nx * lx + ny * ly + nz * lz
                                    if is_dna_garment and has_ilm:
                                        ndotl += (ilm_gv - 0.5) * 0.18

                                    # Soft cel terminator (coupled 16-bit Linear Face SDF on Head_AnimeFace front)
                                    toon = smoothstep(-0.04, 0.14, ndotl)
                                    if is_head_skin and sample_tex and use_face_sdf:
                                        nu_f = (tu - f_u0) * inv_fuw
                                        nv_f = ((1.0 - tv) - f_v0) * inv_fvh
                                        if nu_f < 0.0:
                                            nu_f = 0.0
                                        elif nu_f > 1.0:
                                            nu_f = 1.0
                                        if nv_f < 0.0:
                                            nv_f = 0.0
                                        elif nv_f > 1.0:
                                            nv_f = 1.0
                                        du_f = abs(nu_f - 0.5)
                                        if du_f < 0.28:
                                            su_f = (1.0 - nu_f) if mirror_sdf else nu_f
                                            fx_s = su_f * sdf_wm1
                                            fy_s = (1.0 - nv_f) * sdf_hm1
                                            ix0 = int(fx_s)
                                            iy0 = int(fy_s)
                                            ix1 = ix0 + 1 if ix0 + 1 < sdf_w else ix0
                                            iy1 = iy0 + 1 if iy0 + 1 < sdf_h else iy0
                                            ax_s = fx_s - ix0
                                            ay_s = fy_s - iy0
                                            r0 = iy0 * sdf_w
                                            r1 = iy1 * sdf_w
                                            s00 = sdf_buf[r0 + ix0]
                                            s10 = sdf_buf[r0 + ix1]
                                            s01 = sdf_buf[r1 + ix0]
                                            s11 = sdf_buf[r1 + ix1]
                                            sdf_val = (s00 * (1.0 - ax_s) + s10 * ax_s) * (1.0 - ay_s) + (s01 * (1.0 - ax_s) + s11 * ax_s) * ay_s
                                            toon_sdf = smoothstep(-0.020, 0.020, sdf_val - tau_sdf)
                                            w_sdf = 1.0 - smoothstep(0.21, 0.28, du_f)
                                            toon = toon * (1.0 - w_sdf) + toon_sdf * w_sdf
                                    if sample_tex:
                                        cr = psr + (plr - psr) * toon
                                        cg = psg + (plg - psg) * toon
                                        cb = psb + (plb - psb) * toon
                                    else:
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
                                                cr += 0.075 * bm
                                                cg -= 0.018 * bm
                                                cb -= 0.014 * bm

                                    # Anisotropic Hair Angel-Ring highlight band
                                    elif is_hair:
                                        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)
                                        ring = smoothstep(0.68, 0.90, ndoth) * smoothstep(0.18, 0.58, ny)
                                        if ring > 0.01:
                                            cr += 0.22 * ring
                                            cg += 0.22 * ring
                                            cb += 0.26 * ring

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

                                    # Multi-Channel Fabric DNA anisotropic satin sheen + burnished gold zari
                                    elif is_dna_garment and has_ilm:
                                        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)
                                        satin = ilm_rv * smoothstep(0.62, 0.90, ndoth) * (0.42 + 0.58 * toon) * 0.20
                                        if satin > 0.005:
                                            cr += satin
                                            cg += satin
                                            cb += satin * 1.04
                                        if ilm_bv > 0.35:
                                            zari = (ndoth ** 14) * 0.48 * ilm_bv
                                            cr += zari
                                            cg += zari * 0.92
                                            cb += zari * 0.68

                                    # Subtle Fresnel silhouette rim light on non-skin surfaces
                                    if not is_skin and not is_gem:
                                        rim = smoothstep(0.70, 0.93, 1.0 - max(0.0, nz)) * smoothstep(-0.05, 0.45, ny)
                                        if rim > 0.005:
                                            cr += 0.075 * rim
                                            cg += 0.080 * rim
                                            cb += 0.095 * rim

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
    z_thresh = 0.045 * (hi_h / max(hi_scale, 1.0)) * 0.55
    if z_thresh < 0.042:
        z_thresh = 0.042
    edge_buf = bytearray(hi_w * hi_h)
    for py in range(1, hi_h - 1):
        row = py * hi_w
        for px in range(1, hi_w - 1):
            idx_p = row + px
            if mask[idx_p] == 0:
                if mask[idx_p - 1] or mask[idx_p + 1] or mask[idx_p - hi_w] or mask[idx_p + hi_w]:
                    edge_buf[idx_p] = 1
            elif ow_buf[idx_p] > 40:
                zc = zbuf[idx_p]
                if (zbuf[idx_p - 1] - zc > z_thresh and ow_buf[idx_p - 1] > 40) or \
                   (zbuf[idx_p + 1] - zc > z_thresh and ow_buf[idx_p + 1] > 40) or \
                   (zbuf[idx_p - hi_w] - zc > z_thresh and ow_buf[idx_p - hi_w] > 40) or \
                   (zbuf[idx_p + hi_w] - zc > z_thresh and ow_buf[idx_p + hi_w] > 40):
                    edge_buf[idx_p] = 2

    for py in range(1, hi_h - 1):
        row = py * hi_w
        srow = row * 3
        for px in range(1, hi_w - 1):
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
        for py in range(sh):
            r0 = (py * 2) * hi_w * 3
            r1 = r0 + hi_w * 3
            drow = ((oy + py) * sheet_w + ox) * 3
            for px in range(sw):
                p0 = px * 6
                p1 = p0 + 3
                di = drow + px * 3
                sheet[di]     = (hi_buf[r0 + p0]     + hi_buf[r0 + p1]     + hi_buf[r1 + p0]     + hi_buf[r1 + p1]) >> 2
                sheet[di + 1] = (hi_buf[r0 + p0 + 1] + hi_buf[r0 + p1 + 1] + hi_buf[r1 + p0 + 1] + hi_buf[r1 + p1 + 1]) >> 2
                sheet[di + 2] = (hi_buf[r0 + p0 + 2] + hi_buf[r0 + p1 + 2] + hi_buf[r1 + p0 + 2] + hi_buf[r1 + p1 + 2]) >> 2
    else:
        for py in range(sh):
            srow = py * hi_w * 3
            drow = ((oy + py) * sheet_w + ox) * 3
            sheet[drow : drow + sw * 3] = hi_buf[srow : srow + sw * 3]


def render_turnaround(
    in_path: Path,
    out_png: Path,
    tile_size: int = 320,
    bald_pass: bool = False,
    hair_only: bool = False,
    expression: str | None = None,
    expr_weight: float = 1.0,
    sun_yaw_deg: float | None = None,
) -> Path:
    prims, cel_bounds, atlas = _load_prims(
        in_path,
        bald_pass=bald_pass,
        hair_only=hair_only,
        expression=expression,
        expr_weight=expr_weight,
    )
    face_sdf, face_sdf_tile, head_yaw_rad = cel_bounds.get("_sdf", (None, None, 0.0)) if cel_bounds else (None, None, 0.0)
    dna_bundle = cel_bounds.get("_dna") if cel_bounds else None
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
                      sheet, w, (i % 2) * tile_size, (i // 2) * tile_size, atlas=atlas,
                      face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                      sun_yaw_deg=sun_yaw_deg, ground_shadow=True, dna_bundle=dna_bundle)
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
    sun_yaw_deg: float | None = None,
) -> Path:
    prims, cel_bounds, atlas = _load_prims(in_path, expression=expression, expr_weight=expr_weight)
    face_sdf, face_sdf_tile, head_yaw_rad = cel_bounds.get("_sdf", (None, None, 0.0)) if cel_bounds else (None, None, 0.0)
    dna_bundle = cel_bounds.get("_dna") if cel_bounds else None
    y_focus, scale = _face_camera(prims, cel_bounds, size)
    sheet = bytearray([232] * (size * size * 3))
    _raster_scene(prims, 0.0, size, scale, size * 0.5, size * 0.54, y_focus, sheet, size, 0, 0, atlas=atlas,
                  face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                  sun_yaw_deg=sun_yaw_deg, dna_bundle=dna_bundle)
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
        prims, cel_bounds, atlas = _load_prims(in_path, expression=expr_name, expr_weight=weight)
        face_sdf, face_sdf_tile, head_yaw_rad = cel_bounds.get("_sdf", (None, None, 0.0)) if cel_bounds else (None, None, 0.0)
        dna_bundle = cel_bounds.get("_dna") if cel_bounds else None
        y_focus, scale = _face_camera(prims, cel_bounds, tile_size)
        ox = (i % 2) * tile_size
        oy = (i // 2) * tile_size
        _raster_scene(prims, 0.0, tile_size, scale, tile_size * 0.5, tile_size * 0.54, y_focus,
                      sheet, w, ox, oy, atlas=atlas,
                      face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                      dna_bundle=dna_bundle)
        _draw_label(sheet, w, ox + 10, oy + 10, label, (240, 244, 255))
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


def render_sdf_turntable(
    vrm_path: Path,
    out_png: Path,
    tile_size: int = 320,
    angles: tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0),
) -> Path:
    """Render a 5-panel horizontal Face SDF sun-angle turntable strip."""
    prims, cel_bounds, atlas = _load_prims(vrm_path)
    face_sdf, face_sdf_tile, head_yaw_rad = cel_bounds.get("_sdf", (None, None, 0.0)) if cel_bounds else (None, None, 0.0)
    dna_bundle = cel_bounds.get("_dna") if cel_bounds else None
    y_focus, scale = _face_camera(prims, cel_bounds, tile_size)
    n = len(angles)
    w, h = tile_size * n, tile_size
    sheet = bytearray([232] * (w * h * 3))
    for i, ang in enumerate(angles):
        ox = i * tile_size
        _raster_scene(prims, 0.0, tile_size, scale, tile_size * 0.5, tile_size * 0.54, y_focus,
                      sheet, w, ox, 0, ssaa=2, atlas=atlas, out_h=tile_size,
                      face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                      sun_yaw_deg=ang, dna_bundle=dna_bundle)
        if i > 0:
            for py in range(h):
                p = (py * w + ox) * 3
                sheet[p] = 198
                sheet[p + 1] = 204
                sheet[p + 2] = 218
        tag = f"SDF_+{int(ang)}" if ang > 0 else f"SDF_{int(ang)}"
        _draw_label(sheet, w, ox + 10, 10, tag, (240, 244, 255))
    _write_png_rgb(out_png, w, h, sheet)
    return out_png


def render_hero_card(in_path: Path, out_png: Path, panel_w: int = 480, panel_h: int = 540,
                     sun_yaw_deg: float | None = None) -> Path:
    """Render a 960x540 (2x2 SSAA) dual-panel posed 3/4 HoYoverse hero showcase card."""
    prims, cel_bounds, atlas = _load_prims(in_path, pose_rot_map=_HERO_IDLE_POSE)
    face_sdf, face_sdf_tile, head_yaw_rad = cel_bounds.get("_sdf", (None, None, 0.0)) if cel_bounds else (None, None, 0.0)
    dna_bundle = cel_bounds.get("_dna") if cel_bounds else None
    if cel_bounds and "minY" in cel_bounds and "maxY" in cel_bounds:
        min_y, max_y = float(cel_bounds["minY"]), float(cel_bounds["maxY"])
    else:
        min_y, max_y = _scene_bounds(prims)
    span = max(1.78, (max_y - min_y) * 1.08)
    y_full = 0.5 * (min_y + max_y)
    scale_full = (panel_h * 0.90) / span

    w, h = panel_w * 2, panel_h
    sheet = bytearray([232] * (w * h * 3))
    # Left panel: 3/4 full-body hero view (yaw=26 deg) with grounded contact shadow
    _raster_scene(prims, 26.0, panel_w, scale_full, panel_w * 0.5, panel_h * 0.50, y_full,
                  sheet, w, 0, 0, ssaa=2, atlas=atlas, out_h=panel_h,
                  face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                  sun_yaw_deg=sun_yaw_deg, ground_shadow=True, dna_bundle=dna_bundle)
    _draw_label(sheet, w, 12, 12, "3_4_HERO", (240, 244, 255))

    # Right panel: 3/4 portrait close-up (yaw=16 deg)
    y_face, scale_face = _face_camera(prims, cel_bounds, panel_w)
    _raster_scene(prims, 16.0, panel_w, scale_face * 0.98, panel_w * 0.5, panel_h * 0.56, y_face - 0.015,
                  sheet, w, panel_w, 0, ssaa=2, atlas=atlas, out_h=panel_h,
                  face_sdf=face_sdf, face_sdf_tile=face_sdf_tile, head_yaw_rad=head_yaw_rad,
                  sun_yaw_deg=sun_yaw_deg, dna_bundle=dna_bundle)
    _draw_label(sheet, w, panel_w + 12, 12, "3_4_PORTRAIT", (240, 244, 255))

    # Subtle 2px vertical divider between panels
    for py in range(h):
        for dx in (-1, 0):
            i = (py * w + panel_w + dx) * 3
            sheet[i] = 198
            sheet[i + 1] = 204
            sheet[i + 2] = 218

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
    "-": ("000", "000", "111", "000", "000"),
    "+": ("000", "010", "111", "010", "000"),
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
        extras_col = mat.get("extras", {}).get("celestiaBaseColor")
        base = extras_col[:3] if extras_col else mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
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


def render_dna_channels(in_path: Path, out_png: Path, tile_size: int = 512) -> Path:
    """Render a 2x2 multi-channel DNA texture sheet: Atlas, ILM, Normal, Face SDF."""
    import io
    from PIL import Image

    data = in_path.read_bytes()
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_data = data[20 + jlen + 8 :]
    images = gltf.get("images") or []
    w, h = tile_size * 2, tile_size * 2
    canvas = Image.new("RGB", (w, h), (22, 25, 34))

    specs = (
        (0, "ATLAS_RGB8", "RGB"),
        (2, "ILM_RGBA8", "RGBA"),
        (3, "NORMAL_RGB8", "RGB"),
        (1, "FACE_SDF_16BIT", "I;16"),
    )
    for i, (img_idx, label, _mode) in enumerate(specs):
        ox = (i % 2) * tile_size
        oy = (i // 2) * tile_size
        if img_idx < len(images):
            bv_idx = images[img_idx].get("bufferView")
            if bv_idx is not None:
                bv = gltf["bufferViews"][bv_idx]
                off = bv.get("byteOffset", 0)
                png_bytes = bin_data[off : off + bv["byteLength"]]
                im = Image.open(io.BytesIO(png_bytes))
                if img_idx == 1:
                    # 16-bit linear grayscale -> 8-bit display
                    arr = im.convert("I")
                    lo_hi = arr.getextrema()
                    if lo_hi[1] > 255:
                        im_rgb = arr.point(lambda v: v * (1.0 / 257.0), "L").convert("RGB")
                    else:
                        im_rgb = arr.convert("RGB")
                elif img_idx == 2:
                    # Composite RGBA ILM cleanly over dark slate background to inspect RGB + A
                    rgba = im.convert("RGBA")
                    im_rgb = rgba.convert("RGB")
                else:
                    im_rgb = im.convert("RGB")
                im_rgb = im_rgb.resize((tile_size, tile_size), Image.Resampling.NEAREST)
                canvas.paste(im_rgb, (ox, oy))

    # Draw subtle 2px divider and crisp labels using existing bytearray helper
    buf = bytearray(canvas.tobytes())
    for py in range(h):
        for dx in (-1, 0):
            p = (py * w + tile_size + dx) * 3
            buf[p], buf[p + 1], buf[p + 2] = 68, 76, 98
    for px in range(w):
        for dy in (-1, 0):
            p = ((tile_size + dy) * w + px) * 3
            buf[p], buf[p + 1], buf[p + 2] = 68, 76, 98
    for i, (_img_idx, label, _mode) in enumerate(specs):
        ox = (i % 2) * tile_size
        oy = (i // 2) * tile_size
        # Small dark badge behind label for readability on light SDF/Atlas tiles
        bw = len(label) * 4 + 10
        for by in range(oy + 6, oy + 19):
            for bx in range(ox + 6, ox + 6 + bw):
                p = (by * w + bx) * 3
                buf[p], buf[p + 1], buf[p + 2] = 18, 22, 32
        _draw_label(buf, w, ox + 11, oy + 10, label, (240, 244, 255))
    _write_png_rgb(out_png, w, h, buf)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="CelestiaDSL smooth barycentric 4-view turnaround, expression & UV atlas renderer")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--closeup", type=Path, default=None, help="Optional face close-up PNG output")
    ap.add_argument("--uv-atlas", type=Path, default=None, help="Optional 1024x1024 UV atlas inspection sheet PNG")
    ap.add_argument("--dna-channels", type=Path, default=None, help="Optional 1024x1024 (2x2) multi-channel DNA texture sheet PNG")
    ap.add_argument("--expression", type=str, default=None, help="Optional VRM expression preset (blink|aa|ih|ou|happy)")
    ap.add_argument("--weight", type=float, default=1.0, help="Expression morph weight (default: 1.0)")
    ap.add_argument("--expr-sheet", type=Path, default=None, help="Optional 768x768 (2x2) expression sheet PNG")
    ap.add_argument("--hero", type=Path, default=None, help="Optional 960x540 dual-panel 3/4 hero showcase card PNG")
    ap.add_argument("--sun-yaw", type=float, default=None, help="Optional world sun azimuth angle in degrees for Face SDF lighting")
    ap.add_argument("--sdf-turntable", type=Path, default=None, help="Optional 5-panel horizontal Face SDF sun-angle turntable PNG")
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
        sun_yaw_deg=args.sun_yaw,
    )
    print(f"[CELESTIA TURNAROUND OK] Rendered 4-view sheet -> {out}")
    if args.hero:
        render_hero_card(args.input, args.hero, panel_w=480, panel_h=540, sun_yaw_deg=args.sun_yaw)
        print(f"[CELESTIA HERO OK] Rendered 3/4 hero showcase card -> {args.hero}")
    if args.sdf_turntable:
        render_sdf_turntable(args.input, args.sdf_turntable, tile_size=args.size)
        print(f"[CELESTIA SDF TURNTABLE OK] Rendered 5-angle Face SDF strip -> {args.sdf_turntable}")
    if args.closeup:
        render_face_closeup(
            args.input,
            args.closeup,
            size=384,
            expression=args.expression,
            expr_weight=args.weight,
            sun_yaw_deg=args.sun_yaw,
        )
        print(f"[CELESTIA CLOSEUP OK] Rendered face close-up -> {args.closeup}")
    if args.expr_sheet:
        render_expression_sheet(args.input, args.expr_sheet, tile_size=384)
        print(f"[CELESTIA EXPR SHEET OK] Rendered 2x2 expression sheet -> {args.expr_sheet}")
    if args.uv_atlas:
        render_uv_atlas(args.input, args.uv_atlas, size=1024)
        print(f"[CELESTIA UV ATLAS OK] Rendered 1024x1024 UV sheet -> {args.uv_atlas}")
    if args.dna_channels:
        render_dna_channels(args.input, args.dna_channels, tile_size=512)
        print(f"[CELESTIA DNA CHANNELS OK] Rendered 1024x1024 2x2 DNA sheet -> {args.dna_channels}")


if __name__ == "__main__":
    main()
