#!/usr/bin/env python3
"""cel-audit — 12-Gate Quantitative AAA Production QA for CelestiaDSL (.glb / .vrm).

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
  12. GATE_VRM_EXPRESSIONS  — VRMC_vrm preset blink/aa/happy have morphTargetBinds +
                              meshes[0].primitives[0] has targets + non-zero facial POSITION deltas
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
    req_presets = ("blink", "aa", "happy")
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

    all_pass = all(ok for _, ok, _ in results)
    return all_pass, results


def main() -> None:
    ap = argparse.ArgumentParser(description="cel-audit: 12-Gate Quantitative QA for CelestiaDSL")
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
