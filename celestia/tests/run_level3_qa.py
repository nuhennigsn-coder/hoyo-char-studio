#!/usr/bin/env python3
"""CelestiaDSL Level 3 Geodesic Garment & Cutout QA Suite:
- Compiles a 4-layer outfit with diamond sternum cutout + gold trims
- Verifies Layer3_CutoutTrim bezel mesh is emitted
- Verifies 0 NaN/Inf and 0 degenerate triangles across ALL garment & trim sub-meshes.
"""

import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

CEL_DIR = Path(__file__).resolve().parent.parent

LEVEL3_CEL = '''character "Level3_Cutout_Test" {
    archetype: medium_female { height: 1.64m bust_scale: 0.72 }
    palette { base: #FAF3E8 vest: #2E6F40 gold: #F4C465 accent: #E86A24 }
    hair {
        shader: cel_hair(color: #C84B28, shadow_tint: #7A2218)
        base_cap { volume: 0.35 }
        fringe "f" { strands: 5 length: eyebrow_level curve: inward_soft }
    }
    outfit {
        layer 1 "bodice" {
            type: wrap_bodice(top: sweetheart, bottom: natural_waist)
            material: silk(color: palette.base)
            trim(edges.top): gold_piping(color: palette.gold, width: 6mm)
        }
        layer 2 "shorts" {
            type: fitted_shorts(length: mid_thigh, cuff_fold: true)
            material: leather_matte(color: palette.vest)
        }
        layer 3 "vest_with_cutout" {
            type: structured_vest(cut: cropped_asymmetric)
            material: leather_matte(color: palette.vest)
            cutout(chest.sternum): diamond(size: 5cm)
            trim(edges.top): gold_piping(color: palette.gold, width: 5mm)
        }
        layer 4 "swallowtails" {
            attach_to: waist.back
            type: split_swallowtail(count: 2, length: knee_level, flare: 0.65)
            material: silk(color: palette.accent)
        }
    }
}
'''


def main() -> None:
    subprocess.run(["make"], cwd=str(CEL_DIR), check=True)
    with tempfile.TemporaryDirectory() as td:
        cel_p = Path(td) / "l3.cel"
        vrm_p = Path(td) / "l3.vrm"
        cel_p.write_text(LEVEL3_CEL, encoding="utf-8")
        subprocess.run([str(CEL_DIR / "celc"), str(cel_p), "-o", str(vrm_p)], check=True)

        data = vrm_p.read_bytes()
        jlen, _ = struct.unpack_from("<II", data, 12)
        gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
        bin_data = data[20 + jlen + 8 :]

        mat_names = [m["name"] for m in gltf["materials"]]
        assert "Mat_Layer3_CutoutTrim" in mat_names, f"Missing CutoutTrim in {mat_names}"

        checked_prims = 0
        total_tris = 0
        for prim in gltf["meshes"][0]["primitives"]:
            mname = gltf["materials"][prim["material"]]["name"]
            if not mname.startswith("Mat_Layer"):
                continue
            acc_p = gltf["accessors"][prim["attributes"]["POSITION"]]
            acc_i = gltf["accessors"][prim["indices"]]
            bv_p = gltf["bufferViews"][acc_p["bufferView"]]
            bv_i = gltf["bufferViews"][acc_i["bufferView"]]
            vc, ic = acc_p["count"], acc_i["count"]
            pos = struct.unpack_from(f"<{vc * 3}f", bin_data, bv_p["byteOffset"])
            idx = struct.unpack_from(f"<{ic}I", bin_data, bv_i["byteOffset"])
            assert all(math.isfinite(v) for v in pos), f"Non-finite in {mname}"
            for t in range(0, ic, 3):
                a, b, c = idx[t], idx[t + 1], idx[t + 2]
                ax, ay, az = pos[a * 3 : a * 3 + 3]
                bx, by, bz = pos[b * 3 : b * 3 + 3]
                cx, cy, cz = pos[c * 3 : c * 3 + 3]
                ux, uy, uz = bx - ax, by - ay, bz - az
                vx, vy, vz = cx - ax, cy - ay, cz - az
                area2 = math.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2)
                assert area2 > 1e-10, f"Degenerate triangle in {mname}"
            checked_prims += 1
            total_tris += ic // 3

    print(f"[LEVEL 3 QA PASS] garment_submeshes={checked_prims} | total_tris={total_tris} | degen=0 | cutout_bezel=Mat_Layer3_CutoutTrim")


if __name__ == "__main__":
    main()
