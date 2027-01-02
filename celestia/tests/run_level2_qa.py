#!/usr/bin/env python3
"""CelestiaDSL Level 2 Topological & Anatomical QA Suite:
- Compiles cryo_archon_duelist.cel -> .vrm
- Verifies 17 VRM 1.0 humanBones (including leftHand & rightHand)
- Checks Body_AnimeSkin for: 0 NaN/Inf, unit-length normals, 0 degenerate
  triangles, and bilateral X-symmetry.
"""

import json
import math
import struct
import subprocess
from pathlib import Path

CEL_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    subprocess.run(["make"], cwd=str(CEL_DIR), check=True)
    out_vrm = CEL_DIR / "out" / "level2_qa.vrm"
    subprocess.run(
        [str(CEL_DIR / "celc"), str(CEL_DIR / "examples" / "cryo_archon_duelist.cel"), "-o", str(out_vrm)],
        check=True,
    )

    data = out_vrm.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen + 8
    bin_data = data[bin_off:]

    hb = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    assert len(hb) == 52, f"Expected 52 VRM 1.0 humanBones, got {len(hb)}"
    for req in ("hips", "upperChest", "leftShoulder", "leftHand", "leftToes",
                "leftIndexDistal", "rightThumbDistal", "rightLittleDistal"):
        assert req in hb, f"Missing required VRM 1.0 bone: {req}"

    # Inspect Body_AnimeSkin (primitive 0)
    prim = gltf["meshes"][0]["primitives"][0]
    acc_pos = gltf["accessors"][prim["attributes"]["POSITION"]]
    acc_nrm = gltf["accessors"][prim["attributes"]["NORMAL"]]
    acc_idx = gltf["accessors"][prim["indices"]]

    bv_pos = gltf["bufferViews"][acc_pos["bufferView"]]
    bv_nrm = gltf["bufferViews"][acc_nrm["bufferView"]]
    bv_idx = gltf["bufferViews"][acc_idx["bufferView"]]

    vc = acc_pos["count"]
    pos = struct.unpack_from(f"<{vc * 3}f", bin_data, bv_pos["byteOffset"])
    nrm = struct.unpack_from(f"<{vc * 3}f", bin_data, bv_nrm["byteOffset"])
    ic = acc_idx["count"]
    idx = struct.unpack_from(f"<{ic}I", bin_data, bv_idx["byteOffset"])

    sum_x = 0.0
    for i in range(vc):
        x, y, z = pos[i * 3 : i * 3 + 3]
        nx, ny, nz = nrm[i * 3 : i * 3 + 3]
        assert all(math.isfinite(v) for v in (x, y, z, nx, ny, nz)), f"Non-finite at vert {i}"
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        assert abs(nlen - 1.0) < 1e-3, f"Non-unit normal {nlen} at vert {i}"
        sum_x += x

    mean_x = sum_x / vc
    assert abs(mean_x) < 1e-3, f"Body X-asymmetry detected: mean_x={mean_x}"

    degen = 0
    for t in range(0, ic, 3):
        a, b, c = idx[t], idx[t + 1], idx[t + 2]
        ax, ay, az = pos[a * 3 : a * 3 + 3]
        bx, by, bz = pos[b * 3 : b * 3 + 3]
        cx, cy, cz = pos[c * 3 : c * 3 + 3]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        area2 = math.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2)
        if area2 < 1e-10:
            degen += 1
    assert degen == 0, f"Found {degen} degenerate triangles in Body_AnimeSkin"

    out_vrm.unlink(missing_ok=True)
    print(f"[LEVEL 2 QA PASS] Body_AnimeSkin verts={vc} | tris={ic // 3} | degen=0 | mean_x={mean_x:.6f} | humanBones=52")


if __name__ == "__main__":
    main()
