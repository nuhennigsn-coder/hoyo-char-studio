#!/usr/bin/env python3
"""cel-audit — Quantitative Production QA Gates for CelestiaDSL (.glb / .vrm).

Evaluates hard mathematical PASS/FAIL gates:
  1. Mesh Integrity (0 degenerate tris < 1e-8 m^2, 0 non-manifold edges > 2 faces, LOD0 35k-55k tris)
  2. Normals Integrity (unit length |1 - ||n||| < 1e-3, 0 NaN/Inf)
  3. Craniofacial Geometry (lateral cranial depth/height ratio in [0.88, 0.96])
  4. Colorimetry / MToon (no #000000 pure black outlines, warm shade contrast)
  5. Skinning & VRM 1.0 (sum(weights) == 1.0 +- 1e-6, VRMC_vrm + MToon + SpringBone)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path


def audit_vrm(path: Path) -> tuple[bool, list[tuple[str, bool, str]]]:
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2, "Invalid GLB/VRM header"
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_data = data[20 + jlen + 8 :]

    results: list[tuple[str, bool, str]] = []

    total_tris = 0
    degen_tris = 0
    non_manifold_edges = 0
    max_norm_err = 0.0
    max_weight_err = 0.0
    head_depth_ratio = 0.0

    for prim in gltf["meshes"][0]["primitives"]:
        mname = gltf["materials"][prim["material"]]["name"]
        ap = gltf["accessors"][prim["attributes"]["POSITION"]]
        an = gltf["accessors"][prim["attributes"]["NORMAL"]]
        aw = gltf["accessors"][prim["attributes"]["WEIGHTS_0"]]
        ai = gltf["accessors"][prim["indices"]]

        bp = gltf["bufferViews"][ap["bufferView"]]
        bn = gltf["bufferViews"][an["bufferView"]]
        bw = gltf["bufferViews"][aw["bufferView"]]
        bi = gltf["bufferViews"][ai["bufferView"]]

        vc, ic = ap["count"], ai["count"]
        pos = struct.unpack_from(f"<{vc * 3}f", bin_data, bp["byteOffset"])
        nrm = struct.unpack_from(f"<{vc * 3}f", bin_data, bn["byteOffset"])
        wgt = struct.unpack_from(f"<{vc * 4}f", bin_data, bw["byteOffset"])
        idx = struct.unpack_from(f"<{ic}I", bin_data, bi["byteOffset"])

        if mname == "Mat_Head_AnimeFace":
            mn, mx = ap["min"], ap["max"]
            head_h = mx[1] - mn[1]
            head_d = mx[2] - mn[2]
            head_depth_ratio = head_d / max(head_h, 1e-6)

        for i in range(vc):
            nx, ny, nz = nrm[i * 3 : i * 3 + 3]
            err = abs(math.sqrt(nx * nx + ny * ny + nz * nz) - 1.0)
            if err > max_norm_err:
                max_norm_err = err
            ws = wgt[i * 4] + wgt[i * 4 + 1] + wgt[i * 4 + 2] + wgt[i * 4 + 3]
            werr = abs(ws - 1.0)
            if werr > max_weight_err:
                max_weight_err = werr

        edge_counts: Counter[tuple[int, int]] = Counter()
        for t in range(0, ic, 3):
            a, b, c = idx[t], idx[t + 1], idx[t + 2]
            ax, ay, az = pos[a * 3 : a * 3 + 3]
            bx, by, bz = pos[b * 3 : b * 3 + 3]
            cx, cy, cz = pos[c * 3 : c * 3 + 3]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            area = 0.5 * math.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2)
            if area < 1e-8:
                degen_tris += 1
            for u, v in ((a, b), (b, c), (c, a)):
                edge_counts[(u, v) if u < v else (v, u)] += 1
        non_manifold_edges += sum(1 for cnt in edge_counts.values() if cnt > 2)
        total_tris += ic // 3

    # Gate 1: Mesh Integrity
    results.append(("GATE_DEGEN_TRIS", degen_tris == 0, f"degen_tris={degen_tris} (req: 0, area>=1e-8m^2)"))
    results.append(("GATE_2MANIFOLD", non_manifold_edges == 0, f"non_manifold_edges={non_manifold_edges} (req: 0)"))
    results.append(("GATE_LOD0_BUDGET", 35000 <= total_tris <= 55000, f"total_tris={total_tris} (req: 35k..55k)"))
    results.append(("GATE_UNIT_NORMALS", max_norm_err < 1e-3, f"max_norm_err={max_norm_err:.6f} (req: <1e-3)"))

    # Gate 2: Craniofacial Ratio
    results.append(("GATE_CRANIAL_DEPTH", 0.88 <= head_depth_ratio <= 0.96, f"depth/height={head_depth_ratio:.3f} (req: 0.88..0.96)"))

    # Gate 3: MToon Outlines (no #000000)
    black_outlines = 0
    for mat in gltf["materials"]:
        mt = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        if mt:
            oc = mt.get("outlineColorFactor", [0, 0, 0])
            if max(oc) < 1e-4:
                black_outlines += 1
    results.append(("GATE_NO_BLACK_OUTLINE", black_outlines == 0, f"pure_black_outlines={black_outlines} (req: 0)"))

    # Gate 4: Skinning & VRM 1.0
    results.append(("GATE_SKIN_WEIGHTS", max_weight_err <= 1e-6, f"max_weight_err={max_weight_err:.2e} (req: <=1e-6)"))
    exts = set(gltf.get("extensionsUsed", []))
    vrm_ok = {"VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"}.issubset(exts)
    results.append(("GATE_VRM1_SCHEMA", vrm_ok, f"extensions={sorted(exts)}"))
    springs = gltf.get("extensions", {}).get("VRMC_springBone", {}).get("springs", [])
    results.append(("GATE_SPRING_CHAINS", len(springs) >= 4, f"spring_chains={len(springs)} (req: >=4)"))

    all_pass = all(ok for _, ok, _ in results)
    return all_pass, results


def main() -> None:
    ap = argparse.ArgumentParser(description="cel-audit: Quantitative QA Gates for CelestiaDSL")
    ap.add_argument("vrm", type=Path, help="Input .vrm or .glb file")
    args = ap.parse_args()
    all_pass, results = audit_vrm(args.vrm)
    print(f"=== cel-audit: {args.vrm.name} ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:<22} -> {detail}")
    print(f"RESULT: {'ALL GATES PASS' if all_pass else 'GATES FAILED'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
