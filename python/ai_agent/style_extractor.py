#!/usr/bin/env python3
"""
HoYo Character Studio — 2AM Reverse-Engineering Style DNA Extractor.

Inspired by 2AM's "Hack ANY 3D Art Style w/ this Reverse Engineering Method!":
Analyzes any reference `.vlad` character and extracts a structured Style DNA JSON:
  - Real-world height & estimated head-to-body ratio (e.g. 7.2 heads = Tall Female)
  - Focal triangle distribution (face/eyes, hair, cloth, body)
  - Average vertex color / dominant tint per part
  - Shape Key / expression inventory (PMX vowels, blinks, emotions)
  - Actionable style recipe so an AI agent can clone the art style onto new characters.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import read_vlad  # noqa: E402


def _classify_part(name: str) -> str:
    l = name.lower()
    if any(k in l for k in ("face", "head", "eye")) or any(c in name for c in ("颜", "顔", "脸", "目", "瞳")):
        return "face_eyes"
    if "hair" in l or any(c in name for c in ("髪", "发")):
        return "hair"
    if any(k in l for k in ("cloth", "dress", "skirt", "coat", "sleeve")) or "衣" in name:
        return "cloth"
    return "body"


def extract_style_dna(vlad_path: Path) -> dict[str, Any]:
    doc = read_vlad(vlad_path)

    min_y, max_y = float("inf"), float("-inf")
    head_min_y, head_max_y = float("inf"), float("-inf")
    zone_tris = {"face_eyes": 0, "hair": 0, "cloth": 0, "body": 0}
    part_tints: dict[str, str] = {}

    for m in doc.meshes:
        zone = _classify_part(m.name)
        zone_tris[zone] += len(m.indices) // 3
        if not m.vertices:
            continue
        r_sum = g_sum = b_sum = 0.0
        for v in m.vertices:
            y = v[1]
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            if zone == "face_eyes":
                if y < head_min_y:
                    head_min_y = y
                if y > head_max_y:
                    head_max_y = y
            r_sum += v[11]
            g_sum += v[12]
            b_sum += v[13]
        n = len(m.vertices)
        r = max(0, min(255, round((r_sum / n) * 255)))
        g = max(0, min(255, round((g_sum / n) * 255)))
        b = max(0, min(255, round((b_sum / n) * 255)))
        part_tints[m.name] = f"#{r:02x}{g:02x}{b:02x}"

    height_m = round(max_y - min_y, 3) if max_y > min_y else 0.0
    head_h = round(head_max_y - head_min_y, 3) if head_max_y > head_min_y else 0.0
    heads_tall = round(height_m / head_h, 2) if head_h > 0.05 else None
    total_tris = sum(zone_tris.values())

    archetype_guess = "tall_female"
    if height_m >= 1.74:
        archetype_guess = "tall_male"
    elif height_m <= 1.45:
        archetype_guess = "short_female"
    elif height_m <= 1.62:
        archetype_guess = "medium_female"

    return {
        "source": str(vlad_path),
        "height_meters": height_m,
        "head_height_meters": head_h,
        "heads_tall_ratio": heads_tall,
        "inferred_archetype": archetype_guess,
        "total_triangles": total_tris,
        "focal_triangle_share_pct": {
            k: round((v / total_tris) * 100.0, 1) if total_tris else 0.0
            for k, v in zone_tris.items()
        },
        "shape_key_count": len(doc.morphs),
        "shape_keys": [m.name for m in doc.morphs[:20]],
        "texture_count": len(doc.textures),
        "part_tints_hex": part_tints,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: style_extractor.py <character.vlad>")
        sys.exit(1)
    print(json.dumps(extract_style_dna(Path(sys.argv[1])), indent=2, ensure_ascii=False))
