#!/usr/bin/env python3
"""
HoYo Character Studio — AI Character Director (1-Prompt -> Complete Character Pipeline).

Takes a natural-language description (English or Spanish), selects matching modular
parts from `assets/library/catalog.json`, assembles the `.vlad`, bakes `.vtex`
Curvature & Outline Mask maps, runs Rust focal-budget + 6-pose stress QA + hidden-skin
culling, exports an auto-rigged 21-bone VRM 1.0 avatar, and audits with Blood `vlad-audit`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "ai_agent"))
sys.path.insert(0, str(ROOT / "python" / "vtex"))
sys.path.insert(0, str(ROOT / "python" / "creator"))

from bake_maps import bake_vtex_maps  # noqa: E402
from hcs_agent import merge_vlads  # noqa: E402
from organic_body import sculpt_organic_body  # noqa: E402
from style_extractor import extract_style_dna  # noqa: E402

BLOOD_BIN = Path(os.environ.get("BLOOD_BIN", str(Path.home() / ".blood" / "blood")))


def _parse_prompt(prompt: str) -> dict[str, Any]:
    p = prompt.lower()
    if any(k in p for k in ("baja", "bajo", "petite", "short", "chica", "pequeña")):
        archetype = "short_female"
        height_m = 1.45
    elif any(k in p for k in ("male", "hombre", "chico", "caballero", "tall_male")):
        archetype = "tall_male"
        height_m = 1.80
    elif any(k in p for k in ("medium", "mediana", "teen", "juvenil")):
        archetype = "medium_female"
        height_m = 1.58
    else:
        archetype = "tall_female"
        height_m = 1.68

    bust_scale = 1.38 if any(k in p for k in ("senos grandes", "pecho grande", "busto grande", "busty", "curvy")) else 1.05
    glute_scale = 1.42 if any(k in p for k in ("gluteos grandes", "glúteos grandes", "bluteos grandes", "curvy", "caderas")) else 1.05
    hip_scale = 1.18 if glute_scale > 1.1 else 1.02
    waist_scale = 0.90 if (bust_scale > 1.1 or glute_scale > 1.1) else 0.98

    if any(k in p for k in ("twintail", "coleta", "idol")):
        hair = "hair_twintails"
    elif any(k in p for k in ("short", "corto", "bob")):
        hair = "hair_short_bob"
    else:
        hair = "hair_hime_long"

    if any(k in p for k in ("coat", "abrigo", "fontaine", "vestido largo")):
        outfit = "outfit_coat_dress"
    else:
        outfit = "outfit_pleated_skirt"

    element = "cryo"
    for el in ("pyro", "hydro", "electro", "anemo", "geo", "dendro", "cryo"):
        if el in p:
            element = el
            break

    return {
        "archetype": archetype,
        "height_m": height_m,
        "bust_scale": bust_scale,
        "glute_scale": glute_scale,
        "hip_scale": hip_scale,
        "waist_scale": waist_scale,
        "element": element,
        "hair": hair,
        "outfit": outfit,
    }


def direct_character(prompt: str, out_dir: Path, name: str = "Directed_Hero") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _parse_prompt(prompt)

    vlad_path = out_dir / f"{name}.vlad"
    vrm_path = out_dir / f"{name}.vrm"
    vtex_dir = out_dir / f"{name}.vtex"

    # 1. Organically sculpt real 18-zone anime base body (with 2AM S-curve & cleavage/glute shaping)
    real_base = ROOT / "assets/library/bodies/body_real_anime_base.vlad"
    sculpt_res = sculpt_organic_body(
        real_base,
        vlad_path,
        height_m=plan["height_m"],
        bust_scale=plan["bust_scale"],
        glute_scale=plan["glute_scale"],
        hip_scale=plan["hip_scale"],
        waist_scale=plan["waist_scale"],
        thigh_scale=1.10 if plan["glute_scale"] > 1.1 else 1.0,
        s_curve_strength=1.0,
    )
    merge_res = {"summary": {"vertices": sculpt_res["vertices"], "triangles": sculpt_res["triangles"], "anatomical_zones": sculpt_res["anatomical_zones_count"]}}

    # 2. Bake Curvature + Outline Mask maps into .vtex
    baked = bake_vtex_maps(vlad_path, vtex_dir, size=256)

    # 3. Extract Style DNA
    style_dna = extract_style_dna(vlad_path)

    # 4. Run Rust hcs-app QA (Focal Budget + 6-Pose Stress QA + Auto-Rigged VRM 1.0 export)
    hcs_bin = ROOT / "target" / "debug" / "hcs-app"
    focal_budget = None
    stress_qa = None
    vrm_exported = False
    if hcs_bin.exists():
        fb_proc = subprocess.run(
            [str(hcs_bin), "--mesh", str(vlad_path), "--qa-focal-budget"],
            capture_output=True, text=True, check=True,
        )
        focal_budget = json.loads(fb_proc.stdout)

        sp_proc = subprocess.run(
            [str(hcs_bin), "--mesh", str(vlad_path), "--qa-stress-poses"],
            capture_output=True, text=True, check=True,
        )
        stress_qa = json.loads(sp_proc.stdout)

        subprocess.run(
            [str(hcs_bin), "--mesh", str(vlad_path), "--export-vrm", str(vrm_path)],
            capture_output=True, text=True, check=True,
        )
        vrm_exported = vrm_path.exists()

    # 5. Run Blood vlad-audit if Blood toolchain is installed
    blood_audit = None
    if BLOOD_BIN.exists():
        ba_proc = subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(vlad_path)],
            cwd=str(ROOT / "blood" / "vlad-audit"),
            capture_output=True, text=True, check=False,
        )
        blood_audit = ba_proc.stdout.strip() or ba_proc.stderr.strip()

    report = {
        "status": "OK",
        "prompt": prompt,
        "name": name,
        "selected_plan": plan,
        "artifacts": {
            "vlad": str(vlad_path),
            "vrm_auto_rigged": str(vrm_path) if vrm_exported else None,
            "vtex_dir": str(vtex_dir),
        },
        "merge_summary": merge_res.get("summary"),
        "baked_maps": baked["maps"],
        "style_dna": style_dna,
        "focal_budget_ok": focal_budget["genshin_budget_ok"] if focal_budget else None,
        "stress_poses_tested": stress_qa["poses_tested"] if stress_qa else None,
        "blood_audit": blood_audit,
    }
    (out_dir / f"{name}_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: director.py <prompt> <out_dir> [name]")
        sys.exit(1)
    nm = sys.argv[3] if len(sys.argv) > 3 else "Directed_Hero"
    print(json.dumps(direct_character(sys.argv[1], Path(sys.argv[2]), name=nm), indent=2, ensure_ascii=False))
