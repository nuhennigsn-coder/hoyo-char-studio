#!/usr/bin/env python3
"""
HoYo Character Studio — Official HoYoverse Corpus Reference DNA Extractor.

Audits real official HoYoverse `.vlad` models (e.g. Asta, Black Swan, Bronya,
Castorice, Clara, Dan Heng) and `body_real_anime_base.vlad` to extract empirical
2AM / HoYoverse proportions (real height, shoulder/waist/hip widths, triangle
budgets, and mesh part counts) into `assets/library/hoyo_reference_dna.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import read_vlad  # noqa: E402


def analyze_reference_model(vlad_path: Path) -> dict[str, Any]:
    doc = read_vlad(vlad_path)
    min_y, max_y = float("inf"), float("-inf")
    total_v = 0
    total_t = 0
    all_pts: list[tuple[float, float, float]] = []

    for m in doc.meshes:
        total_v += len(m.vertices)
        total_t += len(m.indices) // 3
        for v in m.vertices:
            x, y, z = v[0], v[1], v[2]
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            all_pts.append((x, y, z))

    h = max(max_y - min_y, 1e-4)

    def band_width(ny0: float, ny1: float, max_ax_ratio: float = 0.25) -> float:
        xs = [abs(x) for x, y, _ in all_pts if ny0 <= (y - min_y) / h <= ny1 and abs(x) / h <= max_ax_ratio]
        return round(max(xs) * 2.0, 3) if xs else 0.0

    return {
        "name": vlad_path.stem,
        "height_m": round(h, 3),
        "meshes": len(doc.meshes),
        "vertices": total_v,
        "triangles": total_t,
        "shape_keys": len(doc.morphs),
        "shoulder_width_m": band_width(0.77, 0.82, 0.22),
        "waist_width_m": band_width(0.60, 0.65, 0.14),
        "hip_width_m": band_width(0.49, 0.54, 0.18),
    }


def build_reference_dna(corpus_dir: Path, out_json: Path) -> dict[str, Any]:
    entries = []
    for p in sorted(corpus_dir.glob("*.vlad")):
        if p.name.endswith("_tex.vlad"):
            continue
        entries.append(analyze_reference_model(p))

    base_body = ROOT / "assets/library/bodies/body_real_anime_base.vlad"
    if base_body.exists():
        entries.append(analyze_reference_model(base_body))

    payload = {
        "schema_version": "1.0.0",
        "source": "Empirical audit of official HoYoverse PMX->VLAD corpus + HoYo_Expert_LowHeight_BigChest",
        "model_count": len(entries),
        "models": entries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = ROOT / "assets/library/hoyo_reference_dna.json"
    dna = build_reference_dna(Path("/tmp/hoyo_corpus"), out)
    print(json.dumps(dna, indent=2, ensure_ascii=False))
