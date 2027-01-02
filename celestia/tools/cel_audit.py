#!/usr/bin/env python3
"""cel-audit — 15-Gate Quantitative AAA Production QA for CelestiaDSL (.glb / .vrm).

Evaluates hard mathematical PASS/FAIL gates:
  1.  GATE_DEGEN_TRIS       — 0 degenerate triangles (area < 1e-8 m^2)
  2.  GATE_2MANIFOLD        — 0 non-manifold edges (> 2 incident faces)
  3.  GATE_LOD0_BUDGET      — total triangles in [35,000 .. 55,000]
  4.  GATE_UNIT_NORMALS     — |1 - ||n||| < 1e-3, 0 NaN/Inf
  5.  GATE_CRANIAL_DEPTH    — Mat_Head_AnimeFace depth/height in [0.88, 0.96]
                              (base-mesh body-only fallback y > 0.84*max_y: [0.80, 1.05])
  6.  GATE_NO_BLACK_OUTLINE — 0 pure-black #000000 MToon outlines
  7.  GATE_SKIN_WEIGHTS     — |sum(weights) - 1.0| <= 1e-6, 0 NaN/Inf
  8.  GATE_VRM1_SCHEMA      — VRMC_vrm, VRMC_materials_mtoon, VRMC_springBone present
  9.  GATE_SPRING_CHAINS    — >= 4 SpringBone secondary physics chains
  10. GATE_UV_ATLAS_PACKED  — finite TEXCOORD_0 in [0.0, 1.0], 0 pairwise submesh bbox overlaps
  11. GATE_DIFF_SKINNING    — Stratum-4 rigid hardware (Vision/CutoutTrim) 100% single-bone
                              (max(w) >= 0.99999) + >= 200 multi-bone blended verts (> 0.01)
  12. GATE_VRM_EXPRESSIONS  — VRMC_vrm preset blink/aa/ih/ou/happy have morphTargetBinds +
                              meshes[0].primitives[0] has targets + non-zero facial POSITION deltas
  13. GATE_HUMANOID_52      — >= 52 VRM 1.0 humanBones and >= 60 skeleton joints
  14. GATE_ORAL_7EYE        — 7-part eye rig + mouth + 3D oral cavity + teeth materials present
  15. GATE_ROM_6POSE        — 6-pose FK+LBS torture test (0 non-finite/exploded verts)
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

        # Normals & differential skinning checks
        is_rigid_hw = ("Vision" in mname) or ("CutoutTrim" in mname)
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
        if "TEXCOORD_0" not in attrs:
            uv_missing_prims += 1
        else:
            uvs, _ = _read_accessor(gltf, bin_data, attrs["TEXCOORD_0"])
            if not uvs:
                uv_missing_prims += 1
            else:
                umin = vmin = 1e9
                umax = vmax = -1e9
                for u, v in uvs:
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

        # Degenerate tris & 2-manifold edge check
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

    all_pass = all(ok for _, ok, _ in results)
    return all_pass, results


def main() -> None:
    ap = argparse.ArgumentParser(description="cel-audit: 15-Gate Quantitative QA for CelestiaDSL")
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
