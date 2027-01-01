#!/usr/bin/env python3
"""
HoYo Character Studio — Modular .vlad Starter Asset Library Generator.

Generates a lightweight, AI-ready library of modular anime character parts
(bodies, heads with PMX/Genshin Shape Keys, hairstyles, and outfits) under
`assets/library/` along with `assets/library/catalog.json`.

All parts use canonical HoYoverse real-world scale (meters, Y-up) and can be
combined directly with `python/ai_agent/hcs_agent.py merge` or the MCP tool
`vlad_assemble_from_library`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import (  # noqa: E402
    VladDocument,
    VladMesh,
    VladMorph,
    write_vlad,
)


def _lathe_mesh(
    name: str,
    profile: list[tuple[float, float]],
    segments: int = 24,
    z_scale: float = 0.85,
    y_offset: float = 0.0,
) -> VladMesh:
    """Builds a smooth, watertight UV-mapped lathe mesh from (radius, y) pairs."""
    verts: list[tuple[float, ...]] = []
    indices: list[int] = []
    rings = len(profile)

    for r_idx, (rad, y) in enumerate(profile):
        v_coord = r_idx / max(rings - 1, 1)
        for s in range(segments + 1):
            u_coord = s / segments
            theta = u_coord * math.tau
            x = math.cos(theta) * rad
            z = math.sin(theta) * rad * z_scale
            nx = math.cos(theta)
            nz = math.sin(theta) / max(z_scale, 0.1)
            nlen = math.hypot(nx, nz) or 1.0
            nx, nz = nx / nlen, nz / nlen
            # (px,py,pz, nx,ny,nz, snx,sny,snz, u,v, r,g,b,a)
            verts.append(
                (x, y + y_offset, z, nx, 0.0, nz, nx, 0.0, nz, u_coord, v_coord, 1.0, 1.0, 1.0, 1.0)
            )

    stride = segments + 1
    for r_idx in range(rings - 1):
        for s in range(segments):
            i0 = r_idx * stride + s
            i1 = i0 + 1
            i2 = (r_idx + 1) * stride + s
            i3 = i2 + 1
            indices.extend([i0, i2, i1, i1, i2, i3])

    return VladMesh(name=name, vertices=verts, indices=indices)


def _build_body(name: str, height_m: float, hip_scale: float = 1.0) -> VladMesh:
    s = height_m / 1.68
    profile = [
        (0.04 * s, 0.00 * s),   # ankles
        (0.06 * s, 0.42 * s),   # knees
        (0.11 * s * hip_scale, 0.85 * s),  # hips
        (0.08 * s, 1.05 * s),   # waist
        (0.12 * s, 1.28 * s),   # chest
        (0.14 * s, 1.38 * s),   # shoulders
        (0.045 * s, 1.44 * s),  # neck base
        (0.042 * s, 1.50 * s),  # neck top
    ]
    return _lathe_mesh(name, profile, segments=24, z_scale=0.72)


def _build_head_with_morphs(y_base: float = 1.50) -> tuple[VladMesh, list[VladMorph]]:
    profile = [
        (0.005, 0.00),  # chin tip
        (0.055, 0.03),  # jaw
        (0.085, 0.08),  # cheeks
        (0.095, 0.14),  # forehead
        (0.075, 0.19),  # crown
        (0.005, 0.21),  # top
    ]
    mesh = _lathe_mesh("Face_Head", profile, segments=24, z_scale=0.92, y_offset=y_base)

    # Canonical PMX/Genshin vowel + blink Shape Keys
    morphs: list[VladMorph] = []
    specs = [
        ("あ", 0.02, 0.06, (0.0, -0.012, 0.005)),
        ("い", 0.02, 0.06, (0.006, -0.004, 0.003)),
        ("う", 0.02, 0.06, (-0.004, -0.005, 0.008)),
        ("え", 0.02, 0.06, (0.004, -0.008, 0.004)),
        ("お", 0.02, 0.06, (-0.002, -0.010, 0.006)),
        ("まばたき", 0.09, 0.13, (0.0, -0.006, 0.0)),
    ]
    for m_name, y0, y1, (dx, dy, dz) in specs:
        deltas = []
        for idx, v in enumerate(mesh.vertices):
            ly = v[1] - y_base
            if y0 <= ly <= y1 and v[2] > 0.02:
                sx = dx if v[0] >= 0 else -dx
                deltas.append((idx, sx, dy, dz))
        morphs.append(VladMorph(mesh_name=mesh.name, name=m_name, weight=0.0, deltas=deltas))
    return mesh, morphs


def _build_hair(style: str, y_base: float = 1.50) -> VladMesh:
    if style == "hime_long":
        profile = [
            (0.115, -0.35),
            (0.112, -0.10),
            (0.108, 0.08),
            (0.105, 0.16),
            (0.085, 0.21),
            (0.010, 0.23),
        ]
    elif style == "twintails":
        profile = [
            (0.135, -0.25),
            (0.120, -0.05),
            (0.108, 0.09),
            (0.106, 0.16),
            (0.085, 0.21),
            (0.010, 0.23),
        ]
    else:  # short_bob
        profile = [
            (0.102, 0.00),
            (0.108, 0.08),
            (0.105, 0.16),
            (0.085, 0.21),
            (0.010, 0.23),
        ]
    return _lathe_mesh(f"Hair_{style}", profile, segments=24, z_scale=0.96, y_offset=y_base)


def _build_outfit(style: str) -> VladMesh:
    if style == "pleated_skirt":
        profile = [
            (0.24, 0.62),  # hem
            (0.18, 0.78),  # mid skirt
            (0.115, 0.96), # hip
            (0.095, 1.06), # waistband
        ]
    else:  # coat_dress
        profile = [
            (0.26, 0.55),
            (0.20, 0.75),
            (0.13, 0.98),
            (0.11, 1.08),
            (0.145, 1.30),
            (0.155, 1.40),
        ]
    return _lathe_mesh(f"Cloth_{style}", profile, segments=28, z_scale=0.80)


def build_library(out_dir: Path | None = None) -> dict:
    lib_dir = out_dir or (ROOT / "assets" / "library")
    parts_meta: list[dict] = []

    def _save(category: str, part_id: str, meshes: list[VladMesh], morphs: list[VladMorph], tags: list[str], archetype: str):
        cat_dir = lib_dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        path = cat_dir / f"{part_id}.vlad"
        height_map = {"tall_female": 1.68, "medium_female": 1.58, "tall_male": 1.80, "universal": 1.68}
        rust_archetype = "tall_female" if archetype in ("tall_female", "universal") else (
            "medium_female" if archetype == "medium_female" else "tall_male"
        )
        manifest = {
            "schema_version": "1.0.0",
            "name": part_id,
            "archetype": rust_archetype,
            "scale_meters": height_map.get(archetype, 1.68),
            "slots": {},
            "category": category,
            "tags": tags,
        }
        doc = VladDocument(manifest=manifest, meshes=meshes, morphs=morphs, textures=[])
        write_vlad(path, doc)
        total_v = sum(len(m.vertices) for m in meshes)
        total_t = sum(len(m.indices) // 3 for m in meshes)
        parts_meta.append(
            {
                "id": part_id,
                "category": category,
                "archetype": archetype,
                "tags": tags,
                "path": str(path.relative_to(ROOT)),
                "vertices": total_v,
                "triangles": total_t,
                "morphs": [m.name for m in morphs],
            }
        )

    # Bodies
    _save("bodies", "body_tall_female_168", [_build_body("Body_Skin", 1.68, 1.05)], [], ["genshin", "tall_female", "1.68m"], "tall_female")
    _save("bodies", "body_medium_female_158", [_build_body("Body_Skin", 1.58, 1.00)], [], ["genshin", "medium_female", "1.58m"], "medium_female")
    _save("bodies", "body_tall_male_180", [_build_body("Body_Skin", 1.80, 0.92)], [], ["genshin", "tall_male", "1.80m"], "tall_male")

    # Heads
    head_mesh, head_morphs = _build_head_with_morphs(1.50)
    _save("heads", "head_anime_standard", [head_mesh], head_morphs, ["genshin", "pmx_vowels", "blink"], "universal")

    # Hairs
    _save("hairs", "hair_hime_long", [_build_hair("hime_long")], [], ["long", "hime", "angel_ring"], "universal")
    _save("hairs", "hair_twintails", [_build_hair("twintails")], [], ["twintails", "idol", "angel_ring"], "universal")
    _save("hairs", "hair_short_bob", [_build_hair("short_bob")], [], ["short", "bob", "angel_ring"], "universal")

    # Outfits
    _save("outfits", "outfit_pleated_skirt", [_build_outfit("pleated_skirt")], [], ["skirt", "pleated", "cloth"], "tall_female")
    _save("outfits", "outfit_coat_dress", [_build_outfit("coat_dress")], [], ["coat", "dress", "fontaine"], "tall_female")

    catalog = {
        "schema_version": "1.0.0",
        "description": "HoYo Character Studio modular .vlad starter library",
        "part_count": len(parts_meta),
        "parts": parts_meta,
    }
    (lib_dir / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return catalog


if __name__ == "__main__":
    cat = build_library()
    print(f"Built modular .vlad library: {cat['part_count']} parts -> assets/library/catalog.json")
