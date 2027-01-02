"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for `hoyo-char-studio`.

Exposes holistic `.vlad`, `.vtex`, Rust (`hcs-app`), and Blood (`vlad-audit`, `sdf-baker`)
tools directly to any MCP-compatible AI agent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "ai_agent"))
sys.path.insert(0, str(REPO_ROOT / "python" / "vtex"))
sys.path.insert(0, str(REPO_ROOT / "python" / "creator"))

from bake_maps import bake_vtex_maps
from create_character import ARCHETYPE_HEIGHTS, GENSHIN_PALETTES, create_character
from director import direct_character
from hcs_agent import apply_plan, describe_vlad, merge_vlads
from lipsync import generate_lipsync
from organic_body import sculpt_organic_body
from style_extractor import extract_style_dna
from vtex_tool import cmd_merge_atlas, cmd_pack, cmd_set_tier, cmd_unpack

BLOOD_BIN = Path(os.environ.get("BLOOD_BIN", str(Path.home() / ".blood" / "blood")))

TOOLS = [
    {
        "name": "vlad_describe",
        "description": "Return a holistic JSON snapshot of a .vlad character (meshes, roles, bounds, poly-budget QA, Shape Keys, and .vtex textures).",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string", "description": "Path to .vlad file"}},
        },
    },
    {
        "name": "vlad_apply",
        "description": "Apply a declarative holistic edit plan (set_shape_keys, set_palette, fix_hair_normals, fix_clipping, export_glb, export_vrm) to a .vlad character.",
        "inputSchema": {
            "type": "object",
            "required": ["path", "plan", "out_path"],
            "properties": {
                "path": {"type": "string"},
                "plan": {"type": "object"},
                "out_path": {"type": "string"},
            },
        },
    },
    {
        "name": "vlad_audit",
        "description": "Run the Blood binary auditor (blood/vlad-audit) on a .vlad file to verify structure and Genshin poly-budget.",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string"}},
        },
    },
    {
        "name": "vtex_unpack",
        "description": "Unpack embedded TXTR chunks from a .vlad file into an AI-editable .vtex folder (PNG/PGM + vtex.json).",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path", "out_dir"],
            "properties": {
                "vlad_path": {"type": "string"},
                "out_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "vtex_pack",
        "description": "Pack an edited .vtex folder back into a .vlad file's TXTR chunks.",
        "inputSchema": {
            "type": "object",
            "required": ["vtex_dir", "vlad_path"],
            "properties": {
                "vtex_dir": {"type": "string"},
                "vlad_path": {"type": "string"},
                "out_path": {"type": "string"},
            },
        },
    },
    {
        "name": "vtex_set_tier",
        "description": "Change texture quality tier (preview_512, game_1k, game_2k, hero_4k, cinema_8k) of a .vtex folder while protecting 16-bit linear Face SDFs.",
        "inputSchema": {
            "type": "object",
            "required": ["vtex_dir", "tier"],
            "properties": {
                "vtex_dir": {"type": "string"},
                "tier": {
                    "type": "string",
                    "enum": ["preview_512", "game_1k", "game_2k", "hero_4k", "cinema_8k"],
                },
            },
        },
    },
    {
        "name": "sdf_bake",
        "description": "Bake a 16-bit linear Genshin Face SDF PGM map using blood/sdf-baker.",
        "inputSchema": {
            "type": "object",
            "required": ["out_path"],
            "properties": {
                "out_path": {"type": "string"},
                "size": {"type": "integer", "default": 256},
                "steps": {"type": "integer", "default": 8},
            },
        },
    },
    {
        "name": "vlad_render_turntable",
        "description": "Headless offscreen 2x-SSAA Genshin NPR turntable render of a .vlad character into PNGs for AI visual QA.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path", "out_dir"],
            "properties": {
                "vlad_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "camera_mode": {"type": "string", "enum": ["full", "portrait"], "default": "full"},
                "angles": {"type": "integer", "default": 4},
                "width": {"type": "integer", "default": 768},
                "height": {"type": "integer", "default": 1024},
            },
        },
    },
    {
        "name": "vlad_create_character",
        "description": "1-Click Genshin/HoYoverse character creator: builds a canonical .vlad starter (or clones a base .vlad), applies an element palette, bakes a 16-bit Face SDF in Blood, and runs vlad-audit.",
        "inputSchema": {
            "type": "object",
            "required": ["name", "out_path"],
            "properties": {
                "name": {"type": "string"},
                "out_path": {"type": "string"},
                "archetype": {"type": "string", "enum": list(ARCHETYPE_HEIGHTS.keys()), "default": "tall_female"},
                "palette": {"type": "string", "enum": list(GENSHIN_PALETTES.keys()), "default": "sakura_pastel"},
                "base_vlad": {"type": "string"},
            },
        },
    },
    {
        "name": "vlad_merge",
        "description": "Split-mesh kitbashing assembler: merge multiple .vlad parts (body, head, hair, outfit) into one unified .vlad.",
        "inputSchema": {
            "type": "object",
            "required": ["inputs", "out_path"],
            "properties": {
                "inputs": {"type": "array", "items": {"type": "string"}},
                "out_path": {"type": "string"},
                "name": {"type": "string"},
            },
        },
    },
    {
        "name": "vtex_merge_atlas",
        "description": "Combine separate per-part albedo PNGs in a .vtex folder into one clean grid atlas PNG + UV layout JSON.",
        "inputSchema": {
            "type": "object",
            "required": ["vtex_dir", "out_png"],
            "properties": {
                "vtex_dir": {"type": "string"},
                "out_png": {"type": "string"},
                "tile_size": {"type": "integer", "default": 1024},
            },
        },
    },
    {
        "name": "vlad_lipsync",
        "description": "Generate timed PMX/Genshin vowel Shape Key keyframes (あ/い/う/え/お) + natural eye blinks (まばたき) from dialogue text for realtime AI avatars.",
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {"type": "string"},
                "fps": {"type": "integer", "default": 30},
                "emotion": {"type": "string", "enum": ["neutral", "happy", "wink", "surprised"], "default": "neutral"},
            },
        },
    },
    {
        "name": "vlad_stress_poses",
        "description": "Run the 6-pose anatomical QA stress-test suite (A-Pose, T-Pose, Arms Overhead, Deep Squat, High Kick, Torso Twist) on a .vlad character and return per-pose clipping metrics.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path"],
            "properties": {
                "vlad_path": {"type": "string"},
                "margin_mm": {"type": "number", "default": 15.0},
            },
        },
    },
    {
        "name": "vlad_list_library",
        "description": "List all modular starter .vlad parts (bodies, heads with PMX morphs, hairstyles, outfits) from assets/library/catalog.json.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "vlad_assemble_from_library",
        "description": "Assemble a complete .vlad character by combining modular part IDs from assets/library/catalog.json.",
        "inputSchema": {
            "type": "object",
            "required": ["part_ids", "out_path"],
            "properties": {
                "part_ids": {"type": "array", "items": {"type": "string"}},
                "out_path": {"type": "string"},
                "name": {"type": "string"},
            },
        },
    },
    {
        "name": "vlad_cull_hidden_skin",
        "description": "Remove skin triangles completely occluded behind opaque clothing (2AM technique) to save 20-40% tris and eliminate under-cloth clipping.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path", "out_path"],
            "properties": {
                "vlad_path": {"type": "string"},
                "out_path": {"type": "string"},
            },
        },
    },
    {
        "name": "vlad_focal_budget",
        "description": "Analyze triangle budget across canonical HoYoverse focal zones (face/eyes, hair, cloth, body) and return optimization recommendations.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path"],
            "properties": {"vlad_path": {"type": "string"}},
        },
    },
    {
        "name": "vlad_extract_style",
        "description": "Reverse-engineer a reference .vlad character into Style DNA JSON (height, head-to-body ratio, focal triangle distribution, palette tints, Shape Keys).",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path"],
            "properties": {"vlad_path": {"type": "string"}},
        },
    },
    {
        "name": "vlad_auto_rig_vrm",
        "description": "Auto-rig a .vlad character with a 21-bone Genshin/VRM 1.0 humanoid skeleton (17 VRM humanBones + 4 twist bones) and export a ready-to-animate .vrm avatar.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path", "out_vrm"],
            "properties": {
                "vlad_path": {"type": "string"},
                "out_vrm": {"type": "string"},
            },
        },
    },
    {
        "name": "vtex_bake_maps",
        "description": "Bake Curvature (ridge/crease) and Inverted Hull Outline Thickness Mask PNGs directly into a .vtex folder.",
        "inputSchema": {
            "type": "object",
            "required": ["vlad_path", "out_vtex_dir"],
            "properties": {
                "vlad_path": {"type": "string"},
                "out_vtex_dir": {"type": "string"},
                "size": {"type": "integer", "default": 256},
            },
        },
    },
    {
        "name": "vlad_direct_character",
        "description": "1-Prompt AI Character Director: parses a natural-language description, assembles modular .vlad parts, bakes .vtex maps, runs Rust focal-budget + 6-pose stress QA, exports an auto-rigged 21-bone .vrm, and audits with Blood.",
        "inputSchema": {
            "type": "object",
            "required": ["prompt", "out_dir"],
            "properties": {
                "prompt": {"type": "string"},
                "out_dir": {"type": "string"},
                "name": {"type": "string", "default": "Directed_Hero"},
            },
        },
    },
    {
        "name": "vlad_sculpt_body",
        "description": "Parametric Anime Body Studio: sculpt a real 18-zone anime base body using 7 HoYoverse presets (tall_female, medium_female, short_female, short_curvy, tall_curvy, tall_slender, athletic_slim) and 12 individual proportion controls.",
        "inputSchema": {
            "type": "object",
            "required": ["out_vlad"],
            "properties": {
                "in_vlad": {"type": "string", "description": "Optional base .vlad (defaults to body_real_anime_lod0.vlad)"},
                "out_vlad": {"type": "string"},
                "preset": {"type": "string", "enum": ["tall_female", "medium_female", "short_female", "short_curvy", "tall_curvy", "tall_slender", "athletic_slim"]},
                "height_m": {"type": "number"},
                "head_scale": {"type": "number"},
                "shoulder_width": {"type": "number"},
                "arm_thickness": {"type": "number"},
                "bust_scale": {"type": "number"},
                "waist_scale": {"type": "number"},
                "hip_scale": {"type": "number"},
                "glute_scale": {"type": "number"},
                "thigh_scale": {"type": "number"},
                "calf_scale": {"type": "number"},
                "leg_length": {"type": "number"},
                "s_curve_strength": {"type": "number"},
            },
        },
    },
    {
        "name": "celestia_compile",
        "description": "Compile CelestiaDSL (.cel/.json) source code or file into a rigged 52-bone VRM 1.0 + MToon 1.0 (.vrm) or glTF 2.0 (.glb) 3D character using celestia/celc.",
        "inputSchema": {
            "type": "object",
            "required": ["out_path"],
            "properties": {
                "cel_code": {"type": "string", "description": "Inline CelestiaDSL (.cel) source code"},
                "cel_path": {"type": "string", "description": "Path to an existing .cel or .json file"},
                "out_path": {"type": "string", "description": "Output path ending in .vrm or .glb"},
                "base_mesh": {"type": "string", "description": "Optional base body .obj mesh path for radial wrap fitting"},
                "export_layer": {
                    "type": "string",
                    "enum": ["all", "bald_body", "hair_only", "outfit_only"],
                    "description": "Optional modular layer export mode (0.000mm drift, shared celestiaBounds)",
                },
                "strict_qa": {"type": "boolean", "default": False, "description": "Enable --strict-qa topology/ROM gate inside celc"},
            },
        },
    },
    {
        "name": "celestia_render_turnaround",
        "description": "Compile a CelestiaDSL (.cel) character (or load a .vrm/.glb) and render a 4-view orthogonal T-pose turnaround PNG (Front, Left, Right, Back) and optional 2x2 expression sheet for AI visual self-critique.",
        "inputSchema": {
            "type": "object",
            "required": ["out_png"],
            "properties": {
                "cel_code": {"type": "string"},
                "cel_path": {"type": "string"},
                "model_path": {"type": "string", "description": "Existing .vrm/.glb path (optional if cel_code/cel_path given)"},
                "out_png": {"type": "string"},
                "bald_pass": {"type": "boolean", "default": False},
                "hair_only_pass": {"type": "boolean", "default": False},
                "expression": {
                    "type": "string",
                    "enum": ["neutral", "blink", "aa", "ih", "ou", "happy"],
                    "description": "Optional VRM 1.0 expression preset to apply",
                },
                "expr_sheet": {"type": "string", "description": "Optional output PNG path for 768x768 (2x2) expression sheet"},
            },
        },
    },
    {
        "name": "celestia_audit",
        "description": "Run the 15-Gate quantitative AAA QA auditor (celestia/tools/cel_audit.py) including 52-bone humanoid, 7-part eye + 3D oral box, and 6-pose FK+LBS ROM torture test on a .vrm/.glb file.",
        "inputSchema": {
            "type": "object",
            "required": ["model_path"],
            "properties": {
                "model_path": {"type": "string", "description": "Path to .vrm or .glb file to audit"},
                "base_mesh": {"type": "boolean", "default": False, "description": "Use base-mesh cranial ratio bounds [0.80..1.05]"},
            },
        },
    },
    {
        "name": "vlad_assemble_character",
        "description": "Assemble a complete AAA Genshin character in 1 call: organically sculpts the 18-zone quad body, tailors a 0.00mm-clipping outfit (bodice + 360° A-line pleated skirt + gold belt + sheer Fresnel thigh-highs), grafts a textured Genshin head with 3D hair + jewel iris + 16-bit Face SDF + 78-154 live PMX Shape Keys, and optionally exports VRM 1.0 + 2x-SSAA turntable renders.",
        "inputSchema": {
            "type": "object",
            "required": ["out_vlad"],
            "properties": {
                "body_id": {"type": "string", "enum": ["body_real_anime_lod0", "body_gothic_155m"], "default": "body_real_anime_lod0"},
                "body_preset": {"type": "string", "enum": ["tall_female", "medium_female", "short_female", "short_curvy", "tall_curvy", "tall_slender", "athletic_slim"], "default": "medium_female"},
                "head_id": {"type": "string", "enum": ["head_celestia_frost_lotus", "head_eclipse_crimson", "head_gothic_heterochromia", "head_lumina_chibi", "head_aurelion_male"], "default": "head_celestia_frost_lotus"},
                "outfit_preset": {"type": "string", "enum": ["cryo_fontaine", "pyro_crimson", "electro_violet", "gothic_noir", "none"], "default": "cryo_fontaine"},
                "out_vlad": {"type": "string"},
                "out_vrm": {"type": "string"},
                "render_dir": {"type": "string"},
                "camera_mode": {"type": "string", "enum": ["full", "portrait"], "default": "full"},
            },
        },
    },
]


def _hcs_bin() -> Path:
    rel = REPO_ROOT / "target" / "release" / "hcs-app"
    dbg = REPO_ROOT / "target" / "debug" / "hcs-app"
    if rel.exists() and dbg.exists():
        return rel if rel.stat().st_mtime >= dbg.stat().st_mtime else dbg
    return rel if rel.exists() else dbg


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "vlad_describe":
        return describe_vlad(Path(args["path"]))
    if name == "vlad_apply":
        return apply_plan(Path(args["path"]), args["plan"], Path(args["out_path"]))
    if name == "vlad_audit":
        proc = subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(args["path"])],
            cwd=str(REPO_ROOT / "blood" / "vlad-audit"),
            capture_output=True,
            text=True,
            check=True,
        )
        return {"output": proc.stdout.strip()}
    if name == "vtex_unpack":
        cmd_unpack(Path(args["vlad_path"]), Path(args["out_dir"]))
        return {"status": "OK", "out_dir": args["out_dir"]}
    if name == "vtex_pack":
        out = Path(args["out_path"]) if args.get("out_path") else None
        cmd_pack(Path(args["vtex_dir"]), Path(args["vlad_path"]), out)
        return {"status": "OK", "out_path": str(out or args["vlad_path"])}
    if name == "vtex_set_tier":
        cmd_set_tier(Path(args["vtex_dir"]), args["tier"])
        return {"status": "OK", "tier": args["tier"]}
    if name == "sdf_bake":
        size = str(args.get("size", 256))
        steps = str(args.get("steps", 8))
        proc = subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(args["out_path"]), size, steps],
            cwd=str(REPO_ROOT / "blood" / "sdf-baker"),
            capture_output=True,
            text=True,
            check=True,
        )
        return {"output": proc.stdout.strip()}
    if name == "vlad_render_turntable":
        hcs_bin = _hcs_bin()
        proc = subprocess.run(
            [
                str(hcs_bin),
                "--mesh",
                str(args["vlad_path"]),
                "--camera-mode",
                str(args.get("camera_mode", "full")),
                "--render-turntable",
                str(args["out_dir"]),
                "--angles",
                str(args.get("angles", 4)),
                "--width",
                str(args.get("width", 768)),
                "--height",
                str(args.get("height", 1024)),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return {"output": proc.stdout.strip(), "out_dir": args["out_dir"]}
    if name == "vlad_create_character":
        base = Path(args["base_vlad"]) if args.get("base_vlad") else None
        return create_character(
            name=args["name"],
            out_path=Path(args["out_path"]),
            archetype=args.get("archetype", "tall_female"),
            palette_name=args.get("palette", "sakura_pastel"),
            base_vlad=base,
        )
    if name == "vlad_merge":
        return merge_vlads(
            [Path(p) for p in args["inputs"]],
            Path(args["out_path"]),
            name=args.get("name"),
        )
    if name == "vtex_merge_atlas":
        return cmd_merge_atlas(
            Path(args["vtex_dir"]),
            Path(args["out_png"]),
            tile_size=int(args.get("tile_size", 1024)),
        )
    if name == "vlad_lipsync":
        return generate_lipsync(
            args["text"],
            fps=int(args.get("fps", 30)),
            emotion=args.get("emotion", "neutral"),
        )
    if name == "vlad_stress_poses":
        hcs_bin = _hcs_bin()
        proc = subprocess.run(
            [
                str(hcs_bin),
                "--mesh",
                str(args["vlad_path"]),
                "--qa-stress-poses",
                "--qa-margin-mm",
                str(args.get("margin_mm", 15.0)),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    if name == "vlad_list_library":
        cat_path = REPO_ROOT / "assets" / "library" / "catalog.json"
        return json.loads(cat_path.read_text(encoding="utf-8"))
    if name == "vlad_assemble_from_library":
        cat_path = REPO_ROOT / "assets" / "library" / "catalog.json"
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        by_id = {p["id"]: REPO_ROOT / p["path"] for p in catalog["parts"]}
        missing = [pid for pid in args["part_ids"] if pid not in by_id]
        if missing:
            raise ValueError(f"Unknown library part_ids: {missing}")
        inputs = [by_id[pid] for pid in args["part_ids"]]
        return merge_vlads(inputs, Path(args["out_path"]), name=args.get("name"))
    if name == "vlad_cull_hidden_skin":
        hcs_bin = _hcs_bin()
        proc = subprocess.run(
            [str(hcs_bin), "--mesh", str(args["vlad_path"]), "--qa-cull-skin", str(args["out_path"])],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    if name == "vlad_focal_budget":
        hcs_bin = _hcs_bin()
        proc = subprocess.run(
            [str(hcs_bin), "--mesh", str(args["vlad_path"]), "--qa-focal-budget"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    if name == "vlad_extract_style":
        return extract_style_dna(Path(args["vlad_path"]))
    if name == "vlad_auto_rig_vrm":
        hcs_bin = _hcs_bin()
        proc = subprocess.run(
            [str(hcs_bin), "--mesh", str(args["vlad_path"]), "--export-vrm", str(args["out_vrm"])],
            capture_output=True,
            text=True,
            check=True,
        )
        return {"status": "OK", "output": proc.stdout.strip(), "out_vrm": args["out_vrm"]}
    if name == "vtex_bake_maps":
        return bake_vtex_maps(
            Path(args["vlad_path"]),
            Path(args["out_vtex_dir"]),
            size=int(args.get("size", 256)),
        )
    if name == "vlad_direct_character":
        return direct_character(
            args["prompt"],
            Path(args["out_dir"]),
            name=args.get("name", "Directed_Hero"),
        )
    if name == "vlad_sculpt_body":
        in_p = Path(args["in_vlad"]) if args.get("in_vlad") else (REPO_ROOT / "assets/library/bodies/body_real_anime_lod0.vlad")
        return sculpt_organic_body(
            in_vlad=in_p,
            out_vlad=Path(args["out_vlad"]),
            preset=args.get("preset"),
            height_m=args.get("height_m"),
            head_scale=args.get("head_scale"),
            shoulder_width=args.get("shoulder_width"),
            arm_thickness=args.get("arm_thickness"),
            bust_scale=args.get("bust_scale"),
            waist_scale=args.get("waist_scale"),
            hip_scale=args.get("hip_scale"),
            glute_scale=args.get("glute_scale"),
            thigh_scale=args.get("thigh_scale"),
            calf_scale=args.get("calf_scale"),
            leg_length=args.get("leg_length"),
            s_curve_strength=args.get("s_curve_strength"),
        )
    if name == "celestia_compile":
        cel_dir = REPO_ROOT / "celestia"
        celc_bin = cel_dir / "celc"
        if not celc_bin.exists():
            subprocess.run(["make"], cwd=str(cel_dir), check=True, capture_output=True, text=True)
        out_p = Path(args["out_path"]).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_cel: Path | None = None
        if args.get("cel_code"):
            tmp_cel = out_p.with_suffix(".cel")
            tmp_cel.write_text(args["cel_code"], encoding="utf-8")
            in_p = tmp_cel
        elif args.get("cel_path"):
            in_p = Path(args["cel_path"]).resolve()
        else:
            raise ValueError("celestia_compile requires either 'cel_code' or 'cel_path'")
        cmd = [str(celc_bin), str(in_p), "-o", str(out_p)]
        if args.get("base_mesh"):
            cmd.extend(["--base-mesh", str(Path(args["base_mesh"]).resolve())])
        if args.get("export_layer"):
            cmd.append(f"--export-layer={args['export_layer']}")
        if args.get("strict_qa"):
            cmd.append("--strict-qa")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )
        return {
            "returncode": proc.returncode,
            "out_path": str(out_p),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    if name == "celestia_render_turnaround":
        out_png = Path(args["out_png"]).resolve()
        if args.get("model_path"):
            model_p = Path(args["model_path"]).resolve()
        else:
            model_p = out_png.with_suffix(".vrm")
            comp = _call_tool("celestia_compile", {
                "cel_code": args.get("cel_code"),
                "cel_path": args.get("cel_path"),
                "out_path": str(model_p),
            })
            if comp["returncode"] != 0:
                return comp
        cmd = [sys.executable, str(REPO_ROOT / "celestia" / "tools" / "render_turnaround.py"), str(model_p), "-o", str(out_png)]
        if args.get("bald_pass"):
            cmd.append("--bald-pass")
        if args.get("hair_only_pass"):
            cmd.append("--hair-only-pass")
        if args.get("expression"):
            cmd.extend(["--expression", str(args["expression"])])
        if args.get("expr_sheet"):
            cmd.extend(["--expr-sheet", str(Path(args["expr_sheet"]).resolve())])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "returncode": proc.returncode,
            "out_png": str(out_png),
            "model_path": str(model_p),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    if name == "celestia_audit":
        model_p = Path(args["model_path"]).resolve()
        cmd = [sys.executable, str(REPO_ROOT / "celestia" / "tools" / "cel_audit.py"), str(model_p)]
        if args.get("base_mesh"):
            cmd.append("--base-mesh")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "returncode": proc.returncode,
            "model_path": str(model_p),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    if name == "vlad_assemble_character":
        hcs_bin = _hcs_bin()
        body_id = args.get("body_id", "body_real_anime_lod0")
        body_preset = args.get("body_preset", "medium_female")
        head_id = args.get("head_id", "head_celestia_frost_lotus")
        outfit_preset = args.get("outfit_preset", "cryo_fontaine")
        out_vlad = Path(args["out_vlad"])
        out_vlad.parent.mkdir(parents=True, exist_ok=True)

        body_path = REPO_ROOT / "assets" / "library" / "bodies" / f"{body_id}.vlad"
        head_path = REPO_ROOT / "assets" / "library" / "heads" / f"{head_id}.vlad"
        cmd = [
            str(hcs_bin),
            "--mesh",
            str(body_path),
            "--body-preset",
            body_preset,
            "--graft-head",
            str(head_path),
        ]
        if outfit_preset and outfit_preset != "none":
            cmd.extend(["--outfit-preset", outfit_preset])
        cmd.extend(["--export-vlad", str(out_vlad)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

        result: dict[str, Any] = {
            "status": "OK",
            "out_vlad": str(out_vlad),
            "body_id": body_id,
            "body_preset": body_preset,
            "head_id": head_id,
            "outfit_preset": outfit_preset,
            "export_log": proc.stdout.strip(),
        }
        if args.get("out_vrm"):
            vrm_p = Path(args["out_vrm"])
            vrm_p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [str(hcs_bin), "--mesh", str(out_vlad), "--export-vrm", str(vrm_p)],
                capture_output=True,
                text=True,
                check=True,
            )
            result["out_vrm"] = str(vrm_p)
        if args.get("render_dir"):
            rdir = Path(args["render_dir"])
            subprocess.run(
                [
                    str(hcs_bin),
                    "--mesh",
                    str(out_vlad),
                    "--camera-mode",
                    str(args.get("camera_mode", "full")),
                    "--render-turntable",
                    str(rdir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            result["render_dir"] = str(rdir)
        return result
    raise ValueError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hoyo-char-studio", "version": "0.1.0"},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        try:
            out = _call_tool(params["name"], params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}
                    ]
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
