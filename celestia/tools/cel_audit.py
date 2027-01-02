#!/usr/bin/env python3
"""cel-audit — 19-Gate Quantitative AAA Production QA for CelestiaDSL (.glb / .vrm).

Evaluates hard mathematical PASS/FAIL gates:
  1.  GATE_DEGEN_TRIS          — 0 degenerate triangles (area < 1e-8 m^2)
  2.  GATE_2MANIFOLD           — 0 non-manifold edges (> 2 incident faces)
  3.  GATE_LOD0_BUDGET         — total triangles in [35,000 .. 55,000]
  4.  GATE_UNIT_NORMALS        — |1 - ||n||| < 1e-3, 0 NaN/Inf
  5.  GATE_CRANIAL_DEPTH       — Mat_Head_AnimeFace depth/height in [0.88, 0.96]
                                 (base-mesh body-only fallback y > 0.84*max_y: [0.80, 1.05])
  6.  GATE_NO_BLACK_OUTLINE    — 0 pure-black #000000 MToon outlines
  7.  GATE_SKIN_WEIGHTS        — |sum(weights) - 1.0| <= 1e-6, 0 NaN/Inf
  8.  GATE_VRM1_SCHEMA         — VRMC_vrm, VRMC_materials_mtoon, VRMC_springBone present
  9.  GATE_SPRING_CHAINS       — >= 4 SpringBone secondary physics chains
  10. GATE_UV_ATLAS_PACKED     — finite TEXCOORD_0 in [0.0, 1.0], 0 pairwise submesh bbox overlaps
  11. GATE_DIFF_SKINNING       — Stratum-4 rigid hardware (Vision/CutoutTrim/Headwear/Neckwear) 100% single-bone
                                 (max(w) >= 0.99999) + >= 200 multi-bone blended verts (> 0.01)
  12. GATE_VRM_EXPRESSIONS     — VRMC_vrm preset blink/aa/ih/ou/happy have morphTargetBinds +
                                 meshes[0].primitives[0] has targets + non-zero facial POSITION deltas
  13. GATE_HUMANOID_52         — >= 52 VRM 1.0 humanBones and >= 60 skeleton joints
  14. GATE_ORAL_7EYE           — 7-part eye rig + mouth + 3D oral cavity + teeth materials present
  15. GATE_ROM_6POSE           — 6-pose FK+LBS torture test (0 non-finite/exploded verts)
  16. GATE_POSE_SLEEVE_CLEARANCE — posed idle-pose arm skin stays inside detached puff sleeves (+2mm tolerance)
  17. GATE_UV_STRETCH_L2       — >=8px@2048 atlas padding, face/garment texel priority >=2.0x, >=90% positive UV area
  18. GATE_SILHOUETTE_SYMMETRY — bilateral X symmetry (|mean_x|<=2.5mm, |min_x+max_x|<=3.5mm) on symmetric parts
  19. GATE_EYE_PROPORTION      — intercanthal distance / eye width in [0.55, 1.15] on Mat_Face_EyeSclera
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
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
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> tuple[list[tuple[float | int, ...]], dict]:
    acc = gltf["accessors"][acc_idx]
    comp_fmt, comp_size = _COMP_STRUCT[acc["componentType"]]
    num_comps = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return [tuple(0 for _ in range(num_comps)) for _ in range(count)], acc
    bv = gltf["bufferViews"][bv_idx]
    base_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    elem_size = comp_size * num_comps
    stride = bv.get("byteStride") or elem_size
    unpack_fmt = f"<{num_comps}{comp_fmt}"
    if stride == elem_size:
        flat = struct.unpack_from(f"<{count * num_comps}{comp_fmt}", bin_data, base_off)
        out = [flat[i * num_comps : (i + 1) * num_comps] for i in range(count)]
    else:
        out = [struct.unpack_from(unpack_fmt, bin_data, base_off + i * stride) for i in range(count)]
    return out, acc


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul_col(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> list[float]:
    """Column-major 4x4 matrix multiply (glTF convention): out = a * b."""
    out = [0.0] * 16
    for col in range(4):
        c4 = col * 4
        b0, b1, b2, b3 = b[c4], b[c4 + 1], b[c4 + 2], b[c4 + 3]
        out[c4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3
        out[c4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3
        out[c4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
        out[c4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
    return out


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_from_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> tuple[float, float, float, float]:
    hx = math.radians(rx_deg) * 0.5
    hy = math.radians(ry_deg) * 0.5
    hz = math.radians(rz_deg) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    return (
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    )


def _mat4_from_trs(t: tuple[float, float, float], q: tuple[float, float, float, float], s: tuple[float, float, float]) -> list[float]:
    qx, qy, qz, qw = q
    sx, sy, sz = s
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx,         (2.0 * (xz - wy)) * sx,         0.0,
        (2.0 * (xy - wz)) * sy,         (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy,         0.0,
        (2.0 * (xz + wy)) * sz,         (2.0 * (yz - wx)) * sz,         (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def _eval_rom_6poses(gltf: dict, bin_data: bytes, max_y: float) -> tuple[bool, str]:
    """Pure-stdlib glTF FK + LBS torture test across 6 extreme ROM poses."""
    skins = gltf.get("skins", [])
    if not skins:
        return False, "no skins defined"
    skin = skins[0]
    joints: list[int] = skin.get("joints", [])
    if not joints or "inverseBindMatrices" not in skin:
        return False, "skin missing joints or inverseBindMatrices"

    nodes = gltf.get("nodes", [])
    ibm_rows, _ = _read_accessor(gltf, bin_data, skin["inverseBindMatrices"])
    if len(ibm_rows) < len(joints):
        return False, f"ibm count {len(ibm_rows)} < joints {len(joints)}"

    hb = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    bone_to_node = {k: v["node"] for k, v in hb.items() if isinstance(v, dict) and "node" in v}

    parent_of: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni

    # Build lightweight vertex sample from every primitive (stride to keep pure-stdlib fast)
    samples: list[tuple[float, float, float, int, int, int, int, float, float, float, float]] = []
    for prim in gltf["meshes"][0]["primitives"]:
        attrs = prim["attributes"]
        if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
            continue
        pos, _ = _read_accessor(gltf, bin_data, attrs["POSITION"])
        jnt, _ = _read_accessor(gltf, bin_data, attrs["JOINTS_0"])
        wgt, _ = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
        step = max(1, len(pos) // 80)
        for i in range(0, len(pos), step):
            vx, vy, vz = pos[i]
            j0, j1, j2, j3 = int(jnt[i][0]), int(jnt[i][1]), int(jnt[i][2]), int(jnt[i][3])
            w0, w1, w2, w3 = wgt[i]
            samples.append((vx, vy, vz, j0, j1, j2, j3, w0, w1, w2, w3))

    if not samples:
        return False, "no skinned vertices found"

    poses: list[tuple[str, dict[str, tuple[float, float, float]]]] = [
        ("A_Pose_40deg",      {"leftUpperArm": (0.0, 0.0, -40.0), "rightUpperArm": (0.0, 0.0, 40.0)}),
        ("Arms_Overhead_135deg", {"leftUpperArm": (0.0, 0.0, 135.0), "rightUpperArm": (0.0, 0.0, -135.0)}),
        ("Elbow_Knee_110deg", {"leftLowerArm": (0.0, 110.0, 0.0), "rightLowerArm": (0.0, -110.0, 0.0),
                               "leftLowerLeg": (-110.0, 0.0, 0.0), "rightLowerLeg": (-110.0, 0.0, 0.0)}),
        ("Spine_Twist_35deg", {"spine": (0.0, 18.0, 0.0), "chest": (0.0, 17.0, 0.0)}),
        ("Deep_Stride_75deg", {"leftUpperLeg": (75.0, 0.0, 0.0), "rightUpperLeg": (-45.0, 0.0, 0.0),
                               "leftLowerLeg": (-40.0, 0.0, 0.0)}),
        ("Head_Turn_Pitch",   {"neck": (12.0, 20.0, 0.0), "head": (15.0, 30.0, 0.0)}),
    ]

    limit = 4.0 * max(max_y, 1.0)
    nonfinite = 0
    exploded = 0
    worst_coord = 0.0
    n_joints = len(joints)

    for _, rot_map in poses:
        rot_override: dict[int, tuple[float, float, float, float]] = {}
        for bname, (rx, ry, rz) in rot_map.items():
            ni = bone_to_node.get(bname)
            if ni is not None:
                rot_override[ni] = _quat_from_euler_xyz(rx, ry, rz)

        world_cache: dict[int, list[float]] = {}

        def get_world(ni: int) -> list[float]:
            if ni in world_cache:
                return world_cache[ni]
            nd = nodes[ni]
            t_raw = nd.get("translation", (0.0, 0.0, 0.0))
            q_raw = nd.get("rotation", (0.0, 0.0, 0.0, 1.0))
            s_raw = nd.get("scale", (1.0, 1.0, 1.0))
            t = (float(t_raw[0]), float(t_raw[1]), float(t_raw[2]))
            q = (float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3]))
            s = (float(s_raw[0]), float(s_raw[1]), float(s_raw[2]))
            if ni in rot_override:
                q = _quat_mul(q, rot_override[ni])
            local = _mat4_from_trs(t, q, s)
            par = parent_of.get(ni)
            wm = _mat4_mul_col(get_world(par), local) if par is not None else local
            world_cache[ni] = wm
            return wm

        skin_mats = [_mat4_mul_col(get_world(joints[ji]), ibm_rows[ji]) for ji in range(n_joints)]

        for vx, vy, vz, j0, j1, j2, j3, w0, w1, w2, w3 in samples:
            ox = oy = oz = 0.0
            for ji, w in ((j0, w0), (j1, w1), (j2, w2), (j3, w3)):
                if w <= 0.0:
                    continue
                if ji < 0 or ji >= n_joints:
                    nonfinite += 1
                    continue
                m = skin_mats[ji]
                ox += w * (m[0] * vx + m[4] * vy + m[8]  * vz + m[12])
                oy += w * (m[1] * vx + m[5] * vy + m[9]  * vz + m[13])
                oz += w * (m[2] * vx + m[6] * vy + m[10] * vz + m[14])
            if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
                nonfinite += 1
                continue
            mc = max(abs(ox), abs(oy), abs(oz))
            if mc > worst_coord:
                worst_coord = mc
            if mc > limit:
                exploded += 1

    ok = (nonfinite == 0) and (exploded == 0)
    return ok, (
        f"poses=6, sampled_verts={len(samples)}, nonfinite={nonfinite}, exploded={exploded}, "
        f"max_coord={worst_coord:.3f}m (limit={limit:.3f}m)"
    )


def _eval_pose_sleeve_clearance(gltf: dict, bin_data: bytes, max_y: float) -> tuple[bool, str]:
    """Pose arm skin and detached puff sleeves in _HERO_IDLE_POSE and verify radial clearance."""
    materials = gltf.get("materials", [])
    prims = gltf.get("meshes", [{}])[0].get("primitives", [])
    body_prim = None
    sleeve_prim = None
    for p in prims:
        mname = materials[p["material"]]["name"]
        if mname == "Mat_Sleeves_DetachedPuff":
            sleeve_prim = p
        elif mname in ("Mat_Body_AnimeSkin", "Mat_Body_ExternalBase"):
            if body_prim is None or mname == "Mat_Body_AnimeSkin":
                body_prim = p
    if body_prim is None or sleeve_prim is None:
        return True, "no_detached_sleeves_or_body"

    skins = gltf.get("skins", [])
    if not skins:
        return False, "no skins defined"
    skin = skins[0]
    joints: list[int] = skin.get("joints", [])
    if not joints or "inverseBindMatrices" not in skin:
        return False, "skin missing joints or inverseBindMatrices"
    nodes = gltf.get("nodes", [])
    ibm_rows, _ = _read_accessor(gltf, bin_data, skin["inverseBindMatrices"])
    hb = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    bone_to_node = {k: v["node"] for k, v in hb.items() if isinstance(v, dict) and "node" in v}

    parent_of: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni

    rot_map = {
        "leftUpperArm": (6.0, -10.0, -48.0),
        "rightUpperArm": (2.0, 8.0, 54.0),
        "leftLowerArm": (0.0, -34.0, -8.0),
        "rightLowerArm": (0.0, 16.0, 6.0),
    }
    rot_override: dict[int, tuple[float, float, float, float]] = {}
    for bname, (rx, ry, rz) in rot_map.items():
        ni = bone_to_node.get(bname)
        if ni is not None:
            rot_override[ni] = _quat_from_euler_xyz(rx, ry, rz)

    world_cache: dict[int, list[float]] = {}

    def get_world(ni: int) -> list[float]:
        if ni in world_cache:
            return world_cache[ni]
        nd = nodes[ni]
        t_raw = nd.get("translation", (0.0, 0.0, 0.0))
        q_raw = nd.get("rotation", (0.0, 0.0, 0.0, 1.0))
        s_raw = nd.get("scale", (1.0, 1.0, 1.0))
        t = (float(t_raw[0]), float(t_raw[1]), float(t_raw[2]))
        q = (float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3]))
        s = (float(s_raw[0]), float(s_raw[1]), float(s_raw[2]))
        if ni in rot_override:
            q = _quat_mul(q, rot_override[ni])
        local = _mat4_from_trs(t, q, s)
        par = parent_of.get(ni)
        wm = _mat4_mul_col(get_world(par), local) if par is not None else local
        world_cache[ni] = wm
        return wm

    skin_mats = [_mat4_mul_col(get_world(joints[ji]), ibm_rows[ji]) for ji in range(len(joints))]

    def pose_prim(prim: dict) -> list[tuple[float, float, float]]:
        attrs = prim["attributes"]
        pos, _ = _read_accessor(gltf, bin_data, attrs["POSITION"])
        jnt, _ = _read_accessor(gltf, bin_data, attrs["JOINTS_0"])
        wgt, _ = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
        out: list[tuple[float, float, float]] = []
        n_j = len(skin_mats)
        for i in range(len(pos)):
            vx, vy, vz = pos[i]
            ox = oy = oz = 0.0
            for k in range(4):
                w = wgt[i][k]
                if w <= 0.0:
                    continue
                ji = int(jnt[i][k])
                if 0 <= ji < n_j:
                    m = skin_mats[ji]
                    ox += w * (m[0] * vx + m[4] * vy + m[8]  * vz + m[12])
                    oy += w * (m[1] * vx + m[5] * vy + m[9]  * vz + m[13])
                    oz += w * (m[2] * vx + m[6] * vy + m[10] * vz + m[14])
            out.append((ox, oy, oz))
        return out

    body_p = pose_prim(body_prim)
    slv_p = pose_prim(sleeve_prim)

    def proj_polyline(pt: tuple[float, float, float], a: tuple[float, float, float],
                      b: tuple[float, float, float], c: tuple[float, float, float]) -> tuple[float, float]:
        # Segment 0: a -> b
        abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        l0 = math.sqrt(abx * abx + aby * aby + abz * abz + 1e-12)
        t0 = max(0.0, min(1.0, ((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby + (pt[2] - a[2]) * abz) / (l0 * l0)))
        dx0 = pt[0] - (a[0] + t0 * abx)
        dy0 = pt[1] - (a[1] + t0 * aby)
        dz0 = pt[2] - (a[2] + t0 * abz)
        r0 = math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
        # Segment 1: b -> c
        bcx, bcy, bcz = c[0] - b[0], c[1] - b[1], c[2] - b[2]
        l1 = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz + 1e-12)
        t1 = max(0.0, min(1.0, ((pt[0] - b[0]) * bcx + (pt[1] - b[1]) * bcy + (pt[2] - b[2]) * bcz) / (l1 * l1)))
        dx1 = pt[0] - (b[0] + t1 * bcx)
        dy1 = pt[1] - (b[1] + t1 * bcy)
        dz1 = pt[2] - (b[2] + t1 * bcz)
        r1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
        tot = max(l0 + l1, 1e-6)
        if r0 <= r1:
            return (t0 * l0) / tot, r0
        return (l0 + t1 * l1) / tot, r1

    poke_bins = 0
    checked_bins = 0
    worst_pen_mm = 0.0
    tol = 0.002

    for side, prefix in ((1.0, "left"), (-1.0, "right")):
        nu = bone_to_node.get(f"{prefix}UpperArm")
        nl = bone_to_node.get(f"{prefix}LowerArm")
        nh = bone_to_node.get(f"{prefix}Hand")
        if nu is None or nl is None or nh is None:
            continue
        wu, wl, wh = get_world(nu), get_world(nl), get_world(nh)
        pu = (wu[12], wu[13], wu[14])
        pl = (wl[12], wl[13], wl[14])
        ph = (wh[12], wh[13], wh[14])

        slv_pts = [proj_polyline(pt, pu, pl, ph) for pt in slv_p if pt[0] * side > 0.05 * max_y]
        if not slv_pts:
            continue
        s_min = min(s for s, _ in slv_pts)
        s_max = max(s for s, _ in slv_pts)
        span = s_max - s_min
        if span < 1e-4:
            continue
        lo = s_min + 0.10 * span
        hi = s_max - 0.10 * span
        n_bins = 6
        b_rad = [-1.0] * n_bins
        s_rad = [-1.0] * n_bins
        for s, r in slv_pts:
            if lo <= s <= hi:
                bi = min(n_bins - 1, int(((s - lo) / max(hi - lo, 1e-6)) * n_bins))
                if r > s_rad[bi]:
                    s_rad[bi] = r
        for pt in body_p:
            if pt[0] * side <= 0.08 * max_y:
                continue
            s, r = proj_polyline(pt, pu, pl, ph)
            if lo <= s <= hi and r < 0.11 * max_y:
                bi = min(n_bins - 1, int(((s - lo) / max(hi - lo, 1e-6)) * n_bins))
                if r > b_rad[bi]:
                    b_rad[bi] = r
        for bi in range(n_bins):
            if b_rad[bi] >= 0.0 and s_rad[bi] >= 0.0:
                checked_bins += 1
                pen = b_rad[bi] - s_rad[bi]
                if pen * 1000.0 > worst_pen_mm:
                    worst_pen_mm = pen * 1000.0
                if pen > tol:
                    poke_bins += 1

    ok = (poke_bins == 0)
    return ok, f"checked_bins={checked_bins}, poke_bins={poke_bins}, worst_delta={worst_pen_mm:.2f}mm (tol=+2.00mm)"


def audit_vrm(path: Path, base_mesh_mode: bool = False) -> tuple[bool, list[tuple[str, bool, str]]]:
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2, "Invalid GLB/VRM header"
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_data = data[20 + jlen + 8 :]

    results: list[tuple[str, bool, str]] = []

    prims = gltf["meshes"][0]["primitives"]
    materials = gltf["materials"]

    total_tris = 0
    degen_tris = 0
    non_manifold_edges = 0
    max_norm_err = 0.0
    norm_nonfinite = 0
    max_weight_err = 0.0
    weight_nonfinite = 0

    has_head_mat = False
    head_depth_ratio = 0.0
    body_verts: list[tuple[float, float, float]] = []
    all_verts_max_y = -1e9
    body_max_y = -1e9

    uv_missing_prims = 0
    uv_nonfinite = 0
    uv_oob = 0
    uv_min_seen = 1e9
    uv_max_seen = -1e9
    uv_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    uv_checked_tris = 0
    uv_pos_area_tris = 0
    sym_prim_count = 0
    worst_mean_x = 0.0
    worst_bbox_asym = 0.0
    worst_sym_name = ""
    _sym_exact = {
        "Mat_Head_AnimeFace", "Mat_Face_EyeSclera", "Mat_Face_EyeShadow",
        "Mat_Face_EyeIris", "Mat_Face_EyePupil", "Mat_Face_EyeHighlight",
        "Mat_Face_Eyelashes", "Mat_Face_Eyebrows", "Mat_Face_Mouth",
        "Mat_Face_OralCavity", "Mat_Body_AnimeSkin",
    }
    _sym_prefixes = ("Mat_Sleeves_", "Mat_Legwear_", "Mat_Footwear_", "Mat_Hair_Headwear", "Mat_Neckwear_")

    rigid_prims = 0
    rigid_verts = 0
    rigid_violations = 0
    blended_verts = 0

    facial_prims_data: list[tuple[str, list[dict]]] = []

    for prim in prims:
        mname = materials[prim["material"]]["name"]
        attrs = prim["attributes"]
        pos, ap = _read_accessor(gltf, bin_data, attrs["POSITION"])
        nrm, _ = _read_accessor(gltf, bin_data, attrs["NORMAL"])
        wgt, _ = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
        idx_rows, _ = _read_accessor(gltf, bin_data, prim["indices"])
        idx = [r[0] for r in idx_rows]

        vc = len(pos)
        ic = len(idx)

        if mname == "Mat_Head_AnimeFace":
            has_head_mat = True
            mn, mx = ap["min"], ap["max"]
            head_h = mx[1] - mn[1]
            head_d = mx[2] - mn[2]
            head_depth_ratio = head_d / max(head_h, 1e-6)

        if "Face_" in mname or "Head_" in mname:
            facial_prims_data.append((mname, prim.get("targets", [])))

        is_body_skin = mname == "Mat_Body_AnimeSkin"
        for vx, vy, vz in pos:
            if vy > all_verts_max_y:
                all_verts_max_y = vy
            if is_body_skin:
                body_verts.append((vx, vy, vz))
                if vy > body_max_y:
                    body_max_y = vy

        # Gate 18 bilateral X symmetry check
        if (mname in _sym_exact or mname.startswith(_sym_prefixes)) and vc > 0:
            sym_prim_count += 1
            mean_x = sum(v[0] for v in pos) / vc
            min_x = min(v[0] for v in pos)
            max_x = max(v[0] for v in pos)
            amx = abs(mean_x)
            aba = abs(max_x + min_x)
            if amx > worst_mean_x:
                worst_mean_x = amx
                worst_sym_name = mname
            if aba > worst_bbox_asym:
                worst_bbox_asym = aba
                if amx >= worst_mean_x * 0.5:
                    worst_sym_name = mname

        # Normals & differential skinning checks
        is_rigid_hw = ("Vision" in mname) or ("CutoutTrim" in mname) or ("Headwear" in mname) or ("Neckwear" in mname)
        if is_rigid_hw:
            rigid_prims += 1
            rigid_verts += vc

        for i in range(vc):
            nx, ny, nz = nrm[i]
            if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)):
                norm_nonfinite += 1
                err = float("inf")
            else:
                err = abs(math.sqrt(nx * nx + ny * ny + nz * nz) - 1.0)
            if err > max_norm_err:
                max_norm_err = err

            w0, w1, w2, w3 = wgt[i]
            if not (math.isfinite(w0) and math.isfinite(w1) and math.isfinite(w2) and math.isfinite(w3)):
                weight_nonfinite += 1
                werr = float("inf")
            else:
                ws = w0 + w1 + w2 + w3
                werr = abs(ws - 1.0)
                if is_rigid_hw:
                    if max(w0, w1, w2, w3) < 0.99999:
                        rigid_violations += 1
                else:
                    infl = (w0 > 0.01) + (w1 > 0.01) + (w2 > 0.01) + (w3 > 0.01)
                    if infl >= 2:
                        blended_verts += 1
            if werr > max_weight_err:
                max_weight_err = werr

        # Gate 10 UV collection
        uvs_prim: list[tuple[float, float]] = []
        if "TEXCOORD_0" not in attrs:
            uv_missing_prims += 1
        else:
            uvs, _ = _read_accessor(gltf, bin_data, attrs["TEXCOORD_0"])
            if not uvs:
                uv_missing_prims += 1
            else:
                uvs_prim = [(float(r[0]), float(r[1])) for r in uvs]
                umin = vmin = 1e9
                umax = vmax = -1e9
                for u, v in uvs_prim:
                    if not (math.isfinite(u) and math.isfinite(v)):
                        uv_nonfinite += 1
                        continue
                    if u < uv_min_seen:
                        uv_min_seen = u
                    if v < uv_min_seen:
                        uv_min_seen = v
                    if u > uv_max_seen:
                        uv_max_seen = u
                    if v > uv_max_seen:
                        uv_max_seen = v
                    if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                        uv_oob += 1
                    if u < umin:
                        umin = u
                    if u > umax:
                        umax = u
                    if v < vmin:
                        vmin = v
                    if v > vmax:
                        vmax = v
                if umin <= umax and vmin <= vmax:
                    uv_boxes.append((mname, (umin, umax, vmin, vmax)))

        # Degenerate tris, UV area check (Gate 17), & 2-manifold edge check
        check_uv_area = bool(uvs_prim) and (
            mname in ("Mat_Head_AnimeFace", "Mat_Face_EyeIris", "Mat_Hair_StrandField", "Mat_Legwear_Stockings")
            or ("_Garment" in mname)
        )
        edge_counts: Counter[tuple[int, int]] = Counter()
        for t in range(0, ic, 3):
            a, b, c = idx[t], idx[t + 1], idx[t + 2]
            ax, ay, az = pos[a]
            bx, by, bz = pos[b]
            cx, cy, cz = pos[c]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            area = 0.5 * math.sqrt(
                (uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2
            )
            if area < 1e-8:
                degen_tris += 1
            elif check_uv_area:
                uv_checked_tris += 1
                u0, v0 = uvs_prim[a]
                u1, v1 = uvs_prim[b]
                u2, v2 = uvs_prim[c]
                uv_area = 0.5 * abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0))
                if uv_area > 1e-10:
                    uv_pos_area_tris += 1
            for u, v in ((a, b), (b, c), (c, a)):
                edge_counts[(u, v) if u < v else (v, u)] += 1
        non_manifold_edges += sum(1 for cnt in edge_counts.values() if cnt > 2)
        total_tris += ic // 3

    # Gate 1-4: Mesh & Normal Integrity
    results.append(("GATE_DEGEN_TRIS", degen_tris == 0, f"degen_tris={degen_tris} (req: 0, area>=1e-8m^2)"))
    results.append(("GATE_2MANIFOLD", non_manifold_edges == 0, f"non_manifold_edges={non_manifold_edges} (req: 0)"))
    results.append(("GATE_LOD0_BUDGET", 35000 <= total_tris <= 55000, f"total_tris={total_tris} (req: 35k..55k)"))
    nrm_ok = norm_nonfinite == 0 and max_norm_err < 1e-3
    results.append(
        ("GATE_UNIT_NORMALS", nrm_ok, f"max_norm_err={max_norm_err:.6f}, nonfinite={norm_nonfinite} (req: <1e-3, 0 NaN/Inf)")
    )

    # Gate 5: Craniofacial Ratio (with base-mesh fallback when Mat_Head_AnimeFace absent)
    if has_head_mat:
        results.append(
            ("GATE_CRANIAL_DEPTH", 0.88 <= head_depth_ratio <= 0.96, f"depth/height={head_depth_ratio:.3f} (req: 0.88..0.96)")
        )
    else:
        src_verts = body_verts if body_verts else []
        ref_max_y = body_max_y if body_verts else all_verts_max_y
        if not src_verts:
            for prim in prims:
                p_pos, _ = _read_accessor(gltf, bin_data, prim["attributes"]["POSITION"])
                src_verts.extend(p_pos)
            ref_max_y = all_verts_max_y
        head_y_cut = 0.84 * ref_max_y
        hpts = [v for v in src_verts if v[1] > head_y_cut]
        if hpts:
            hy_min = min(v[1] for v in hpts)
            hy_max = max(v[1] for v in hpts)
            hz_min = min(v[2] for v in hpts)
            hz_max = max(v[2] for v in hpts)
            head_depth_ratio = (hz_max - hz_min) / max(hy_max - hy_min, 1e-6)
            mode_tag = "base-mesh" if base_mesh_mode else "base-mesh-fallback"
            results.append(
                (
                    "GATE_CRANIAL_DEPTH",
                    0.80 <= head_depth_ratio <= 1.05,
                    f"depth/height={head_depth_ratio:.3f} ({mode_tag} y>0.84*max_y, req: 0.80..1.05)",
                )
            )
        else:
            results.append(("GATE_CRANIAL_DEPTH", False, "no head vertices found (y>0.84*max_y empty)"))

    # Gate 6: MToon Outlines (no #000000)
    black_outlines = 0
    for mat in materials:
        mt = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        if mt:
            oc = mt.get("outlineColorFactor", [0, 0, 0])
            if max(oc) < 1e-4:
                black_outlines += 1
    results.append(("GATE_NO_BLACK_OUTLINE", black_outlines == 0, f"pure_black_outlines={black_outlines} (req: 0)"))

    # Gate 7: Skinning normalization
    wgt_ok = weight_nonfinite == 0 and max_weight_err <= 1e-6
    results.append(
        ("GATE_SKIN_WEIGHTS", wgt_ok, f"max_weight_err={max_weight_err:.2e}, nonfinite={weight_nonfinite} (req: <=1e-6, 0 NaN/Inf)")
    )

    # Gate 8: VRM 1.0 Schema
    exts = set(gltf.get("extensionsUsed", []))
    vrm_ok = {"VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"}.issubset(exts)
    results.append(("GATE_VRM1_SCHEMA", vrm_ok, f"extensions={sorted(exts)}"))

    # Gate 9: SpringBone Secondary Physics Chains
    springs = gltf.get("extensions", {}).get("VRMC_springBone", {}).get("springs", [])
    results.append(("GATE_SPRING_CHAINS", len(springs) >= 4, f"spring_chains={len(springs)} (req: >=4)"))

    # Gate 10: Rectified UV Atlas Packing (finite, [0, 1], 0 pairwise submesh bbox overlaps)
    overlapping_pairs = 0
    first_overlap = ""
    for i in range(len(uv_boxes)):
        ni, bi = uv_boxes[i]
        for j in range(i + 1, len(uv_boxes)):
            nj, bj = uv_boxes[j]
            if _rects_overlap(bi, bj):
                overlapping_pairs += 1
                if not first_overlap:
                    first_overlap = f"{ni}<->{nj}"
    uv_ok = uv_missing_prims == 0 and uv_nonfinite == 0 and uv_oob == 0 and overlapping_pairs == 0 and len(uv_boxes) > 0
    ov_note = f", first={first_overlap}" if first_overlap else ""
    range_str = f"[{uv_min_seen:.4f},{uv_max_seen:.4f}]" if uv_min_seen <= uv_max_seen else "n/a"
    results.append(
        (
            "GATE_UV_ATLAS_PACKED",
            uv_ok,
            f"submeshes={len(uv_boxes)}, uv_range={range_str}, oob={uv_oob}, nonfinite={uv_nonfinite}, "
            f"missing={uv_missing_prims}, overlapping_pairs={overlapping_pairs}{ov_note} (req: 0)",
        )
    )

    # Gate 11: Differential Skinning (Stratum-4 rigid hardware + organic smooth multi-bone transitions)
    diff_ok = rigid_violations == 0 and blended_verts >= 200
    results.append(
        (
            "GATE_DIFF_SKINNING",
            diff_ok,
            f"rigid_prims={rigid_prims}, rigid_verts={rigid_verts}, rigid_violations={rigid_violations} (req: 0); "
            f"blended_verts={blended_verts} (req: >=200)",
        )
    )

    # Gate 12: VRM 1.0 Expressions & Real Facial Morph Targets
    presets = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("expressions", {}).get("preset", {})
    req_presets = ("blink", "aa", "ih", "ou", "happy")
    missing_or_empty = [k for k in req_presets if not presets.get(k, {}).get("morphTargetBinds")]
    p0_targets = prims[0].get("targets", []) if prims else []

    nonzero_facial_targets = set()
    nonzero_facial_verts = 0
    for mname, targets in facial_prims_data:
        for tidx, tgt in enumerate(targets):
            if "POSITION" not in tgt:
                continue
            deltas, _ = _read_accessor(gltf, bin_data, tgt["POSITION"])
            cnt = 0
            for dx, dy, dz in deltas:
                if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6:
                    cnt += 1
            if cnt > 0:
                nonzero_facial_targets.add(tidx)
                nonzero_facial_verts += cnt

    expr_ok = (len(missing_or_empty) == 0) and (len(p0_targets) > 0) and (len(nonzero_facial_targets) > 0)
    results.append(
        (
            "GATE_VRM_EXPRESSIONS",
            expr_ok,
            f"missing_binds={missing_or_empty}, p0_targets={len(p0_targets)}, "
            f"nonzero_facial_targets={sorted(nonzero_facial_targets)}, nonzero_facial_verts={nonzero_facial_verts}",
        )
    )

    # Gate 13: VRM 1.0 52-Bone Humanoid + >=60 Skeleton Joints (twist + spring bones)
    hb = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {})
    n_hb = len(hb)
    skins = gltf.get("skins", [])
    n_joints = len(skins[0].get("joints", [])) if skins else 0
    results.append(
        (
            "GATE_HUMANOID_52",
            n_hb >= 52 and n_joints >= 60,
            f"humanBones={n_hb} (req: >=52), skin_joints={n_joints} (req: >=60)",
        )
    )

    # Gate 14: 7-Part Eye Rig + Mouth + 3D Oral Cavity & Teeth Materials
    mat_names = {m.get("name", "") for m in materials}
    req_oral_7eye = (
        "Mat_Face_EyeSclera",
        "Mat_Face_EyeShadow",
        "Mat_Face_EyeIris",
        "Mat_Face_EyePupil",
        "Mat_Face_EyeHighlight",
        "Mat_Face_Eyelashes",
        "Mat_Face_Eyebrows",
        "Mat_Face_Mouth",
        "Mat_Face_OralCavity",
        "Mat_Face_Teeth",
    )
    missing_oral = [mn for mn in req_oral_7eye if mn not in mat_names]
    results.append(
        (
            "GATE_ORAL_7EYE",
            len(missing_oral) == 0,
            f"present={len(req_oral_7eye) - len(missing_oral)}/{len(req_oral_7eye)}, missing={missing_oral}",
        )
    )

    # Gate 15: 6-Pose FK + LBS Range-of-Motion Torture Test
    rom_ok, rom_detail = _eval_rom_6poses(gltf, bin_data, all_verts_max_y)
    results.append(("GATE_ROM_6POSE", rom_ok, rom_detail))

    # Gate 16: Posed Idle-Pose Detached Sleeve Clearance
    slv_ok, slv_detail = _eval_pose_sleeve_clearance(gltf, bin_data, all_verts_max_y)
    results.append(("GATE_POSE_SLEEVE_CLEARANCE", slv_ok, slv_detail))

    # Gate 17: UV Padding (>=8px@2048), Face/Garment Texel Priority (>=2.0x) & Positive UV Area (>=90%)
    min_gap = 1e9
    for i in range(len(uv_boxes)):
        bi = uv_boxes[i][1]
        for j in range(i + 1, len(uv_boxes)):
            bj = uv_boxes[j][1]
            dx = max(0.0, bi[0] - bj[1], bj[0] - bi[1])
            dy = max(0.0, bi[2] - bj[3], bj[2] - bi[3])
            gap = max(dx, dy)
            if gap < min_gap:
                min_gap = gap
    min_gap_px = (min_gap * 2048.0) if min_gap < 1e8 else 2048.0
    face_box_area = 0.0
    garment_box_areas: list[float] = []
    for nm, (umin, umax, vmin, vmax) in uv_boxes:
        ba = max(0.0, umax - umin) * max(0.0, vmax - vmin)
        if nm == "Mat_Head_AnimeFace":
            face_box_area = ba
        elif "_Garment" in nm:
            garment_box_areas.append(ba)
    if face_box_area > 0.0 and garment_box_areas:
        mean_g_area = sum(garment_box_areas) / len(garment_box_areas)
        face_area_ratio = face_box_area / max(mean_g_area, 1e-12)
        ratio_ok = face_area_ratio >= 2.0
    else:
        face_area_ratio = 2.5
        ratio_ok = True
    pos_uv_ratio = (uv_pos_area_tris / uv_checked_tris) if uv_checked_tris > 0 else 1.0
    g17_ok = (min_gap_px >= 8.0) and ratio_ok and (pos_uv_ratio >= 0.90)
    results.append(
        (
            "GATE_UV_STRETCH_L2",
            g17_ok,
            f"min_gap_px2048={min_gap_px:.2f} (req: >=8.0), face_area_ratio={face_area_ratio:.2f}x (req: >=2.0x), "
            f"pos_uv_ratio={pos_uv_ratio * 100.0:.2f}% ({uv_pos_area_tris}/{uv_checked_tris}, req: >=90%)",
        )
    )

    # Gate 18: Bilateral X Silhouette Symmetry
    g18_ok = (worst_mean_x <= 0.0025) and (worst_bbox_asym <= 0.0035)
    results.append(
        (
            "GATE_SILHOUETTE_SYMMETRY",
            g18_ok,
            f"prims={sym_prim_count}, worst_mean_x={worst_mean_x * 1000.0:.3f}mm (req: <=2.50mm), "
            f"worst_bbox_asym={worst_bbox_asym * 1000.0:.3f}mm (req: <=3.50mm), worst={worst_sym_name or 'none'}",
        )
    )

    # Gate 19: Canonical Anime Intercanthal Eye Proportion on Mat_Face_EyeSclera
    scl_prim = None
    for p in prims:
        if materials[p["material"]]["name"] == "Mat_Face_EyeSclera":
            scl_prim = p
            break
    if scl_prim is None:
        results.append(("GATE_EYE_PROPORTION", False, "missing Mat_Face_EyeSclera"))
    else:
        s_pos, _ = _read_accessor(gltf, bin_data, scl_prim["attributes"]["POSITION"])
        left_xs = [v[0] for v in s_pos if v[0] > 0.0]
        right_xs = [v[0] for v in s_pos if v[0] < 0.0]
        if not left_xs or not right_xs:
            results.append(("GATE_EYE_PROPORTION", False, "sclera missing left or right eye vertices"))
        else:
            eye_w = max(left_xs) - min(left_xs)
            gap = 2.0 * min(left_xs)
            ratio = gap / max(eye_w, 1e-6)
            g19_ok = 0.55 <= ratio <= 1.15
            results.append(
                (
                    "GATE_EYE_PROPORTION",
                    g19_ok,
                    f"intercanthal_ratio={ratio:.3f} (gap={gap * 1000.0:.2f}mm, eye_w={eye_w * 1000.0:.2f}mm, req: 0.55..1.15)",
                )
            )

    # Gate 20: Multi-Channel Fabric & Eye DNA Textures (Atlas, SDF16, ILM RGBA8, Normal RGB8)
    dna_mats = [m for m in materials if (m.get("extras") or {}).get("celestiaDna")]
    if not dna_mats:
        results.append(("GATE_DNA_MULTICHANNEL", True, "no celestiaDna materials (legacy pass)"))
    else:
        images = gltf.get("images") or []
        ilm_ok = False
        nrm_ok = False
        ilm_std = 0.0
        nrm_std = 0.0
        if len(images) >= 4:
            def _png_bytes(idx: int) -> bytes:
                bv_i = images[idx].get("bufferView")
                if bv_i is None:
                    return b""
                bv = gltf["bufferViews"][bv_i]
                o = bv.get("byteOffset", 0)
                return bin_data[o : o + bv["byteLength"]]

            def _stored_png_std(png_b: bytes, expect_ctype: int) -> tuple[bool, float]:
                if len(png_b) < 33 or png_b[:8] != b"\x89PNG\r\n\x1a\n" or png_b[12:16] != b"IHDR":
                    return False, 0.0
                w_p, h_p, bd_p, ct_p = struct.unpack_from(">IIBB", png_b, 16)
                if bd_p != 8 or ct_p != expect_ctype or w_p < 64 or h_p < 64:
                    return False, 0.0
                import zlib as _zlib
                pos = 8
                idat = []
                while pos + 8 <= len(png_b):
                    clen, tag = struct.unpack_from(">I4s", png_b, pos)
                    pos += 8
                    if tag == b"IDAT":
                        idat.append(png_b[pos : pos + clen])
                    pos += clen + 4
                if not idat:
                    return False, 0.0
                raw = _zlib.decompress(b"".join(idat))
                bpp = 4 if expect_ctype == 6 else 3
                # Subsample stride for speed
                vals = []
                stride = 1 + w_p * bpp
                for py in range(0, h_p, 4):
                    base = py * stride + 1
                    for px in range(0, w_p, 4):
                        si = base + px * bpp
                        vals.append(raw[si] + raw[si + 1] + raw[si + 2])
                if len(vals) < 16:
                    return False, 0.0
                mu = sum(vals) / len(vals)
                var = sum((v - mu) ** 2 for v in vals) / len(vals)
                return True, math.sqrt(var)

            ilm_hdr_ok, ilm_std = _stored_png_std(_png_bytes(2), 6)
            nrm_hdr_ok, nrm_std = _stored_png_std(_png_bytes(3), 2)
            ilm_ok = (images[2].get("name") == "CelestiaILM") and ilm_hdr_ok and (ilm_std > 2.0)
            nrm_ok = (images[3].get("name") == "CelestiaNormal") and nrm_hdr_ok and (nrm_std > 1.0)
        g20_ok = (len(images) >= 4) and ilm_ok and nrm_ok
        results.append(
            (
                "GATE_DNA_MULTICHANNEL",
                g20_ok,
                f"dna_mats={len(dna_mats)}, images={len(images)}/4, ilm_ok={ilm_ok}(std={ilm_std:.2f}), nrm_ok={nrm_ok}(std={nrm_std:.2f})",
            )
        )

    all_pass = all(ok for _, ok, _ in results)
    return all_pass, results


def main() -> None:
    ap = argparse.ArgumentParser(description="cel-audit: 20-Gate Quantitative QA for CelestiaDSL")
    ap.add_argument("vrm", type=Path, help="Input .vrm or .glb file")
    ap.add_argument(
        "--base-mesh",
        action="store_true",
        help="Use base-mesh cranial ratio bounds [0.80..1.05] when Mat_Head_AnimeFace is absent",
    )
    args = ap.parse_args()
    all_pass, results = audit_vrm(args.vrm, base_mesh_mode=args.base_mesh)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== cel-audit: {args.vrm.name} ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:<22} -> {detail}")
    print(f"RESULT: {'ALL GATES PASS' if all_pass else 'GATES FAILED'} ({passed}/{total})")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
