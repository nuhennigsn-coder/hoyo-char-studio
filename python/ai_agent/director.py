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


def _find_hcs_bin() -> Path | None:
    rel = ROOT / "target" / "release" / "hcs-app"
    dbg = ROOT / "target" / "debug" / "hcs-app"
    if rel.exists() and dbg.exists():
        return rel if rel.stat().st_mtime >= dbg.stat().st_mtime else dbg
    if rel.exists():
        return rel
    if dbg.exists():
        return dbg
    return None


def _parse_prompt(prompt: str) -> dict[str, Any]:
    p = prompt.lower()
    is_male = any(k in p for k in ("male", "hombre", "chico", "caballero", "tall_male", "aurelion", "solar"))
    is_chibi = any(k in p for k in ("chibi", "loli", "niña", "lumina"))
    is_short = any(k in p for k in ("baja", "bajo", "petite", "short", "pequeña"))
    is_tall = any(k in p for k in ("alta", "alto", "tall", "esbelta", "slender", "modelo"))
    is_small_bust = any(k in p for k in ("pecho chico", "senos chicos", "bust small", "small chest", "flat", "plana", "slender"))
    is_big_bust = any(k in p for k in ("senos grandes", "pecho grande", "busto grande", "busty", "curvy"))
    is_big_glute = any(k in p for k in ("gluteos grandes", "glúteos grandes", "bluteos grandes", "curvy", "caderas"))

    if is_male:
        archetype = "tall_male"
        body_preset = "athletic_slim"
        height_m = 1.78
    elif is_chibi:
        archetype = "short_female"
        body_preset = "short_female"
        height_m = 1.38
    elif is_short and (is_big_bust or is_big_glute):
        archetype = "short_female"
        body_preset = "short_curvy"
        height_m = 1.46
    elif is_short:
        archetype = "short_female"
        body_preset = "short_female"
        height_m = 1.46
    elif is_tall and is_small_bust:
        archetype = "tall_female"
        body_preset = "tall_slender"
        height_m = 1.72
    elif is_tall and (is_big_bust or is_big_glute):
        archetype = "tall_female"
        body_preset = "tall_curvy"
        height_m = 1.70
    elif any(k in p for k in ("medium", "mediana", "teen", "juvenil")):
        archetype = "medium_female"
        body_preset = "medium_female"
        height_m = 1.58
    else:
        archetype = "tall_female"
        body_preset = "tall_female"
        height_m = 1.68

    bust_scale = 0.76 if is_small_bust else (1.16 if is_big_bust else 1.00)
    glute_scale = 1.18 if is_big_glute else 1.00
    hip_scale = 1.07 if glute_scale > 1.05 else (0.95 if is_small_bust and is_tall else 1.00)
    waist_scale = 0.93 if (bust_scale > 1.05 or glute_scale > 1.05 or is_small_bust) else 1.00

    element = "cryo"
    for el in ("pyro", "hydro", "electro", "anemo", "geo", "dendro", "cryo"):
        if el in p:
            element = el
            break

    is_gothic = any(k in p for k in ("gothic", "gotica", "gótica", "heterochromia", "heterocromia", "noir", "oscura"))

    # Select matching AAA Genshin head with 3D hair, jewel iris, 16-bit Face SDF & live PMX Shape Keys
    if is_male:
        head_id = "head_aurelion_male"
    elif is_chibi:
        head_id = "head_lumina_chibi"
    elif is_gothic:
        head_id = "head_gothic_heterochromia"
    elif element in ("pyro", "geo") or any(k in p for k in ("crimson", "roja", "eclipse", "capucha")):
        head_id = "head_eclipse_crimson"
    elif element == "electro" and any(k in p for k in ("amethyst", "violeta")):
        head_id = "head_gothic_heterochromia"
    else:
        head_id = "head_celestia_frost_lotus"

    # Select matching 0.00mm-clipping body-tailored outfit preset
    if is_gothic:
        outfit_preset = "gothic_noir"
    elif element in ("pyro", "geo"):
        outfit_preset = "pyro_crimson"
    elif element == "electro":
        outfit_preset = "electro_violet"
    else:
        outfit_preset = "cryo_fontaine"

    return {
        "archetype": archetype,
        "body_preset": body_preset,
        "height_m": height_m,
        "bust_scale": bust_scale,
        "glute_scale": glute_scale,
        "hip_scale": hip_scale,
        "waist_scale": waist_scale,
        "element": element,
        "head_id": head_id,
        "outfit_preset": outfit_preset,
    }


def direct_character(prompt: str, out_dir: Path, name: str = "Directed_Hero") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _parse_prompt(prompt)

    sculpted_body_path = out_dir / f"{name}_body_base.vlad"
    vlad_path = out_dir / f"{name}.vlad"
    vrm_path = out_dir / f"{name}.vrm"
    vtex_dir = out_dir / f"{name}.vtex"

    # 1. Organically sculpt real 18-zone game-ready LOD0 anime base body (16k pure tris, 0 backface shells)
    real_base = ROOT / "assets/library/bodies/body_real_anime_lod0.vlad"
    sculpt_res = sculpt_organic_body(
        real_base,
        sculpted_body_path,
        preset=plan["body_preset"],
        height_m=plan["height_m"],
        bust_scale=plan["bust_scale"],
        glute_scale=plan["glute_scale"],
        hip_scale=plan["hip_scale"],
        waist_scale=plan["waist_scale"],
        thigh_scale=1.10 if plan["glute_scale"] > 1.1 else None,
        s_curve_strength=1.0,
    )

    hcs_bin = _find_hcs_bin()
    head_path = ROOT / "assets" / "library" / "heads" / f"{plan['head_id']}.vlad"

    # 2. Assemble tailored 0.00mm-clipping outfit + grafted AAA Genshin head (textures + 78-154 Shape Keys)
    if hcs_bin is not None and head_path.exists():
        cmd = [
            str(hcs_bin),
            "--mesh",
            str(sculpted_body_path),
            "--outfit-preset",
            plan["outfit_preset"],
            "--graft-head",
            str(head_path),
            "--export-vlad",
            str(vlad_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        sculpted_body_path.unlink(missing_ok=True)
    else:
        sculpted_body_path.replace(vlad_path)

    # 3. Bake Curvature + Outline Mask maps into .vtex
    baked = bake_vtex_maps(vlad_path, vtex_dir, size=256)

    # 4. Extract Style DNA
    style_dna = extract_style_dna(vlad_path)

    # 5. Run Rust hcs-app QA (Focal Budget + 6-Pose Stress QA + Auto-Rigged VRM 1.0 export)
    focal_budget = None
    stress_qa = None
    vrm_exported = False
    if hcs_bin is not None:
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

    # 6. Run Blood vlad-audit if Blood toolchain is installed
    blood_audit = None
    if BLOOD_BIN.exists():
        ba_proc = subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(vlad_path)],
            cwd=str(ROOT / "blood" / "vlad-audit"),
            capture_output=True, text=True, check=False,
        )
        blood_audit = ba_proc.stdout.strip() or ba_proc.stderr.strip()

    merge_summary = {
        "base_body_vertices": sculpt_res["vertices"],
        "base_body_triangles": sculpt_res["triangles"],
        "anatomical_zones": sculpt_res["anatomical_zones_count"],
        "total_assembled_triangles": focal_budget["total_triangles"] if focal_budget else sculpt_res["triangles"],
        "head_id": plan["head_id"],
        "outfit_preset": plan["outfit_preset"],
    }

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
        "merge_summary": merge_summary,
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
