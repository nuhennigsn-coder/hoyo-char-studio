#!/usr/bin/env python3
"""CelestiaDSL v1.4 — 7 Foundational Goals & 15-Gate Matrix QA Suite."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CELC = ROOT / "celc"
AUDIT = ROOT / "tools" / "cel_audit.py"
BASE_OBJ = Path("/tmp/anime_assets/anime_base_body.obj")

TARGETS = [
    ("emerald_pyro_alchemist", ROOT / "examples" / "emerald_pyro_alchemist.cel", None),
    ("cryo_archon_duelist", ROOT / "examples" / "cryo_archon_duelist.cel", None),
    ("aaa_alchemist_v12", ROOT / "examples" / "aaa_alchemist_v12.cel", None),
    ("electro_ronin_male", ROOT / "examples" / "electro_ronin_male.cel", None),
    ("astral_hydro_sovereign_v14", ROOT / "examples" / "astral_hydro_sovereign_v14.cel", None),
    ("aaa_alchemist_v12_basemesh", ROOT / "examples" / "aaa_alchemist_v12.cel", BASE_OBJ),
]


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


def _extract_hash(text: str, key: str) -> str:
    m = re.search(rf"{re.escape(key)}=([0-9a-f]{{64}})", text)
    if not m:
        raise AssertionError(f"Could not find {key}=<64hex> in output:\n{text}")
    return m.group(1)


def _parse_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and ver == 2
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    return gltf, data[20 + jlen + 8 :]


def _read_vec3_positions(gltf: dict, bin_data: bytes, prim: dict) -> list[tuple[float, float, float]]:
    acc = gltf["accessors"][prim["attributes"]["POSITION"]]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    flat = struct.unpack_from(f"<{count * 3}f", bin_data, off)
    return [(flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]) for i in range(count)]


def _prim_material_positions(path: Path) -> tuple[dict | None, dict[str, list[tuple[float, float, float]]]]:
    gltf, bin_data = _parse_glb(path)
    bounds = gltf.get("asset", {}).get("extras", {}).get("celestiaBounds")
    mats = gltf["materials"]
    out: dict[str, list[tuple[float, float, float]]] = {}
    for p in gltf["meshes"][0]["primitives"]:
        mname = mats[p["material"]]["name"]
        out[mname] = _read_vec3_positions(gltf, bin_data, p)
    return bounds, out


def main() -> None:
    assert CELC.exists(), f"Missing {CELC}; run make in celestia/"
    summary: list[tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="cel_v14_qa_") as td:
        tmp = Path(td)

        # ---- GOAL 1: Semantic Compression (<160 lines -> 35k..55k tris) ----
        g1_lines = []
        g1_ok = True
        for name, cel_path, _ in TARGETS[:5]:
            lc = sum(1 for _ in cel_path.open("r", encoding="utf-8"))
            if lc >= 160:
                g1_ok = False
            g1_lines.append(f"{name}={lc}L")
        summary.append(("GOAL_1_COMPRESSION", g1_ok, ", ".join(g1_lines)))
        print(f"[{'PASS' if g1_ok else 'FAIL'}] GOAL_1_COMPRESSION -> {', '.join(g1_lines)}")

        # ---- GOAL 2: Zero-Garbage Output (15/15 cel_audit + --strict-qa on 6 targets) ----
        g2_ok = True
        g2_details = []
        for name, cel_path, base_mesh in TARGETS:
            if base_mesh is not None and not base_mesh.exists():
                print(f"[SKIP] {name} (missing {base_mesh})")
                continue
            out_vrm = tmp / f"{name}.vrm"
            cmd = [str(CELC), str(cel_path), "-o", str(out_vrm), "--strict-qa"]
            if base_mesh is not None:
                cmd.extend(["--base-mesh", str(base_mesh)])
            res_c = _run(cmd, check=False)
            if res_c.returncode != 0:
                g2_ok = False
                g2_details.append(f"{name}=CELC_FAIL")
                print(f"  [FAIL] {name} compile rc={res_c.returncode}:\n{res_c.stdout}{res_c.stderr}")
                continue

            acmd = [sys.executable, str(AUDIT), str(out_vrm)]
            if base_mesh is not None:
                acmd.append("--base-mesh")
            res_a = _run(acmd, check=False)
            ok_a = res_a.returncode == 0
            m_tri = re.search(r"total_tris=(\d+)", res_a.stdout)
            tris = int(m_tri.group(1)) if m_tri else -1
            m_res = re.search(r"\((\d+/\d+)\)", res_a.stdout)
            score = m_res.group(1) if m_res else "?"
            ok_20 = ok_a and (score == "20/20")
            if not ok_20:
                g2_ok = False
            g2_details.append(f"{name}={score}({tris}t)")
            print(f"  [{'PASS' if ok_20 else 'FAIL'}] {name}: {score}, tris={tris}")
            if not ok_20:
                print(res_a.stdout)
        summary.append(("GOAL_2_ZERO_GARBAGE_20GATES", g2_ok, ", ".join(g2_details)))

        # ---- GOAL 3: Bit-Exact Determinism (.cel vs --emit-json round-trip, BLAKE3) ----
        hydro_cel = ROOT / "examples" / "astral_hydro_sovereign_v14.cel"
        hydro_json = tmp / "hydro.json"
        vrm_cel = tmp / "hydro_from_cel.vrm"
        vrm_json = tmp / "hydro_from_json.vrm"
        r1 = _run([str(CELC), str(hydro_cel), "--emit-json", str(hydro_json), "--ir-hash", "-o", str(vrm_cel)])
        r2 = _run([str(CELC), str(hydro_json), "--ir-hash", "-o", str(vrm_json)])
        ir1 = _extract_hash(r1.stdout + r1.stderr, "ir_blake3")
        ir2 = _extract_hash(r2.stdout + r2.stderr, "ir_blake3")
        o1 = _extract_hash(r1.stdout + r1.stderr, "out_blake3")
        o2 = _extract_hash(r2.stdout + r2.stderr, "out_blake3")
        bytes_eq = vrm_cel.read_bytes() == vrm_json.read_bytes()
        g3_ok = (ir1 == ir2) and (o1 == o2) and bytes_eq
        g3_msg = f"ir_match={ir1 == ir2} ({ir1[:16]}...), out_match={o1 == o2} ({o1[:16]}...), bytes_eq={bytes_eq}"
        summary.append(("GOAL_3_BLAKE3_DETERMINISM", g3_ok, g3_msg))
        print(f"[{'PASS' if g3_ok else 'FAIL'}] GOAL_3_BLAKE3_DETERMINISM -> {g3_msg}")

        # ---- GOAL 4: Sub-Frame Speed (AVX2+FMA vs Scalar + Vulkan fallback) ----
        def _bench(backend: str) -> tuple[float, str]:
            best_ms = float("inf")
            bk = "?"
            for _ in range(3):
                rb = _run([str(CELC), str(hydro_cel), "--bench", f"--backend={backend}", "-o", str(tmp / f"b_{backend}.vrm")])
                out = rb.stdout + rb.stderr
                m_ms = re.search(r"total=([0-9.]+)ms", out)
                m_bk = re.search(r"backend=([^\s,|\]]+)", out)
                if m_ms:
                    val = float(m_ms.group(1))
                    if val < best_ms:
                        best_ms = val
                if m_bk:
                    bk = m_bk.group(1)
            return (best_ms if best_ms < float("inf") else -1.0), bk

        avx_ms, avx_bk = _bench("avx2")
        sca_ms, sca_bk = _bench("scalar")
        vk_ms, vk_bk = _bench("vulkan")
        g4_ok = (0.0 < avx_ms < 25.0) and (sca_ms > 0.0) and (vk_ms > 0.0)
        g4_msg = f"avx2={avx_ms:.2f}ms({avx_bk}), scalar={sca_ms:.2f}ms({sca_bk}), vulkan_fallback={vk_ms:.2f}ms({vk_bk})"
        summary.append(("GOAL_4_SUBFRAME_SPEED", g4_ok, g4_msg))
        print(f"[{'PASS' if g4_ok else 'FAIL'}] GOAL_4_SUBFRAME_SPEED -> {g4_msg}")

        # ---- GOAL 5: Any-Model Schema Sync + 1-Line AI-Repair ----
        sch_dir = tmp / "schemas"
        sch_dir.mkdir(parents=True, exist_ok=True)
        _run([str(CELC), "--emit-schemas", str(sch_dir)])
        gbnf_eq = (sch_dir / "celestia_gen.gbnf").read_text() == (ROOT / "grammar" / "celestia_gen.gbnf").read_text()
        jsch_eq = (sch_dir / "celestia_gen.schema.json").read_text() == (ROOT / "grammar" / "celestia_gen.schema.json").read_text()
        bad_cel = tmp / "bad.cel"
        bad_cel.write_text(
            'character "Bad" {\n'
            '  outfit {\n'
            '    layer 3 "outer" { type: structured_vest(cut: bolero) }\n'
            '    layer 1 "inner" { type: wrap_bodice(top: sweetheart, bottom: natural_waist) }\n'
            '  }\n'
            '}\n',
            encoding="utf-8",
        )
        rbad = _run([str(CELC), str(bad_cel), "-o", str(tmp / "bad.vrm")], check=False)
        diag_lines = [ln for ln in (rbad.stdout + rbad.stderr).splitlines() if "[CEL-ERR" in ln]
        g5_ok = gbnf_eq and jsch_eq and rbad.returncode != 0 and len(diag_lines) == 1
        g5_msg = f"gbnf_0diff={gbnf_eq}, schema_0diff={jsch_eq}, err_lines={len(diag_lines)}"
        summary.append(("GOAL_5_SCHEMA_AI_REPAIR", g5_ok, g5_msg))
        print(f"[{'PASS' if g5_ok else 'FAIL'}] GOAL_5_SCHEMA_AI_REPAIR -> {g5_msg}")

        # ---- GOAL 6: Engine-Ready NPR (SPIR-V 1.3 + 16-bit SDF + ILM RGBA8 + Normal RGB8) ----
        spv_path = tmp / "celestia_eval.spv"
        sdf_path = tmp / "face_sdf.pgm"
        _run([str(CELC), "--emit-spirv", str(spv_path)])
        _run([str(CELC), "--bake-sdf", str(sdf_path)])
        spv_bytes = spv_path.read_bytes()
        spv_magic = struct.unpack_from("<I", spv_bytes, 0)[0]
        sdf_hdr = sdf_path.read_bytes()[:20]
        g6_gltf, g6_bin = _parse_glb(vrm_cel)
        g6_imgs = g6_gltf.get("images", [])

        def _chk_png(idx: int, name: str, w_e: int, h_e: int, bd_e: int, ct_e: int) -> bool:
            if len(g6_imgs) <= idx or g6_imgs[idx].get("name") != name:
                return False
            sbv = g6_gltf["bufferViews"][g6_imgs[idx]["bufferView"]]
            spng = g6_bin[sbv.get("byteOffset", 0) : sbv.get("byteOffset", 0) + sbv["byteLength"]]
            if len(spng) > 29 and spng[:8] == b"\x89PNG\r\n\x1a\n" and spng[12:16] == b"IHDR":
                sw, sh, sbd, sct = struct.unpack_from(">IIBB", spng, 16)
                return (sw == w_e and sh == h_e and sbd == bd_e and sct == ct_e)
            return False

        emb_sdf_ok = _chk_png(1, "CelestiaFaceSDF", 128, 128, 16, 0)
        emb_ilm_ok = _chk_png(2, "CelestiaILM", 256, 256, 8, 6)
        emb_nrm_ok = _chk_png(3, "CelestiaNormal", 256, 256, 8, 2)
        g6_ok = (spv_magic == 0x07230203) and sdf_hdr.startswith(b"P5\n512 512\n65535\n") and emb_sdf_ok and emb_ilm_ok and emb_nrm_ok
        g6_msg = (
            f"spv_magic=0x{spv_magic:08x}({len(spv_bytes)}B), "
            f"sdf_hdr_ok={sdf_hdr.startswith(b'P5\n512 512\n65535\n')}, "
            f"emb_sdf16_ok={emb_sdf_ok}, emb_ilm_ok={emb_ilm_ok}, emb_nrm_ok={emb_nrm_ok}"
        )
        summary.append(("GOAL_6_SPIRV_SDF_DNA_NPR", g6_ok, g6_msg))
        print(f"[{'PASS' if g6_ok else 'FAIL'}] GOAL_6_SPIRV_SDF_DNA_NPR -> {g6_msg}")

        # ---- GOAL 7: Modular Layer Export (0.000mm drift + identical celestiaBounds) ----
        vrm_all = tmp / "layer_all.vrm"
        vrm_bald = tmp / "layer_bald.vrm"
        vrm_hair = tmp / "layer_hair.vrm"
        _run([str(CELC), str(hydro_cel), "--export-layer=all", "-o", str(vrm_all)])
        _run([str(CELC), str(hydro_cel), "--export-layer=bald_body", "-o", str(vrm_bald)])
        _run([str(CELC), str(hydro_cel), "--export-layer=hair_only", "-o", str(vrm_hair)])
        b_all, m_all = _prim_material_positions(vrm_all)
        b_bald, m_bald = _prim_material_positions(vrm_bald)
        b_hair, m_hair = _prim_material_positions(vrm_hair)

        max_drift = 0.0
        for sub_map in (m_bald, m_hair):
            for mn, pts in sub_map.items():
                ref = m_all.get(mn)
                assert ref is not None and len(ref) == len(pts), f"Mismatch for material {mn}"
                for (ax, ay, az), (bx, by, bz) in zip(ref, pts):
                    d = max(abs(ax - bx), abs(ay - by), abs(az - bz))
                    if d > max_drift:
                        max_drift = d

        bounds_eq = (b_all == b_bald) and (b_all == b_hair) and (b_all is not None)
        no_hair_in_bald = not any("Hair_" in mn for mn in m_bald)
        only_hair_in_hair = len(m_hair) > 0 and all("Hair_" in mn for mn in m_hair)
        g7_ok = bounds_eq and max_drift == 0.0 and no_hair_in_bald and only_hair_in_hair
        g7_msg = (
            f"bounds_eq={bounds_eq}, max_drift={max_drift:.6f}m, "
            f"bald_prims={len(m_bald)}, hair_prims={len(m_hair)}"
        )
        summary.append(("GOAL_7_MODULAR_LAYERS", g7_ok, g7_msg))
        print(f"[{'PASS' if g7_ok else 'FAIL'}] GOAL_7_MODULAR_LAYERS -> {g7_msg}")

    passed = sum(1 for _, ok, _ in summary if ok)
    total = len(summary)
    print(f"\n=== CelestiaDSL v1.4 GOALS QA: {passed}/{total} PASS ===")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
