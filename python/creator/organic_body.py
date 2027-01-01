#!/usr/bin/env python3
"""
HoYo Character Studio — Anatomical Zone Segmenter & Organic Body Deformer.

Segments any real `.vlad` humanoid base mesh into 18 canonical anime anatomical zones
(head, neck, shoulders, upper_arms, elbows, forearms, hands_fingers, bust, ribcage,
waist, pelvis, glutes, thighs, knees, calves, ankles, feet_heels, toes) and applies
smooth, seam-free organic deformations per zone.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import VladDocument, VladMesh, compute_smooth_normals, read_vlad, write_vlad  # noqa: E402


def classify_vertex_zone(x: float, y: float, z: float, min_y: float, height: float) -> str:
    """Classifies a real-scale Y-up humanoid vertex into one of 18 anatomical zones."""
    ny = (y - min_y) / max(height, 1e-4)
    ax = abs(x) / max(height, 1e-4)

    # Arms & hands (lateral |X| outside torso core)
    if ny >= 0.42 and ny <= 0.85 and ax > 0.115:
        if ax > 0.34:
            return "hands_fingers"
        if ax > 0.25:
            return "forearms"
        if ax > 0.21:
            return "elbows"
        if ax > 0.15:
            return "upper_arms"
        return "shoulders"

    # Head & neck
    if ny >= 0.855:
        return "head"
    if ny >= 0.815:
        return "neck"

    # Torso (front +Z vs back -Z)
    if ny >= 0.68:
        return "bust" if z > 0.015 else "ribcage"
    if ny >= 0.59:
        return "waist"
    if ny >= 0.46:
        return "glutes" if z < -0.005 else "pelvis"

    # Legs & feet
    if ny >= 0.30:
        return "thighs"
    if ny >= 0.24:
        return "knees"
    if ny >= 0.085:
        return "calves"
    if ny >= 0.045:
        return "ankles"
    return "toes" if z > 0.045 else "feet_heels"


def segment_anatomical_zones(mesh: VladMesh) -> dict[str, list[int]]:
    ys = [v[1] for v in mesh.vertices]
    min_y, max_y = min(ys), max(ys)
    height = max(max_y - min_y, 1e-4)
    zones: dict[str, list[int]] = {}
    for i, v in enumerate(mesh.vertices):
        zname = classify_vertex_zone(v[0], v[1], v[2], min_y, height)
        zones.setdefault(zname, []).append(i)
    return zones


def _gauss(val: float, center: float, sigma: float) -> float:
    d = (val - center) / max(sigma, 1e-5)
    return math.exp(-0.5 * d * d)


def sculpt_organic_body(
    in_vlad: Path,
    out_vlad: Path,
    height_m: float = 1.45,
    bust_scale: float = 1.35,
    glute_scale: float = 1.40,
    hip_scale: float = 1.18,
    waist_scale: float = 0.92,
    thigh_scale: float = 1.12,
    s_curve_strength: float = 1.0,
) -> dict[str, Any]:
    """Applies smooth, organic 2AM anatomical deformations to a real `.vlad` base body."""
    doc = read_vlad(in_vlad)
    if not doc.meshes:
        raise ValueError(f"No meshes found in {in_vlad}")

    body = doc.meshes[0]
    ys = [v[1] for v in body.vertices]
    min_y, max_y = min(ys), max(ys)
    orig_h = max(max_y - min_y, 1e-4)
    scale_h = height_m / orig_h

    new_positions: list[tuple[float, float, float]] = []
    new_normals: list[tuple[float, float, float]] = []
    new_verts: list[tuple[float, ...]] = []

    for v in body.vertices:
        x, y, z = v[0], v[1], v[2]
        ny = (y - min_y) / orig_h
        ax = abs(x) / orig_h

        # Uniformly scale to target height first (preserving feet at y=0)
        px = x * scale_h
        py = (y - min_y) * scale_h
        pz = z * scale_h

        # 0. 2AM Anatomical S-Curve Spine Posture (subtle thoracic forward, lumbar arch, pelvis tilt)
        if abs(s_curve_strength) > 1e-4:
            s_off = (
                0.008 * _gauss(ny, 0.72, 0.08)   # ribcage/chest slightly forward (+Z)
                - 0.007 * _gauss(ny, 0.60, 0.06) # lumbar waist gentle arch (-Z)
                - 0.006 * _gauss(ny, 0.50, 0.07) # glute/pelvis natural tilt (-Z)
            ) * height_m * s_curve_strength
            pz += s_off

        # Exclude arms from torso radial sculpting
        torso_mask = 1.0 - max(0.0, min(1.0, (ax - 0.10) / 0.04))

        # 1. 2AM Natural Gravity-Tear Bust Expansion (recessed sternum cleavage valley, full lower pole)
        w_bust = _gauss(ny, 0.720, 0.046) * torso_mask * (1.0 if pz > 0.0 else 0.0)
        if w_bust > 1e-4 and abs(bust_scale - 1.0) > 1e-4:
            cleavage_valley = 1.0 - 0.55 * math.exp(-((px / (0.022 * height_m)) ** 2))
            delta = (bust_scale - 1.0) * w_bust * cleavage_valley
            pz += pz * delta * 0.88
            px += px * delta * 0.18
            py -= height_m * 0.009 * max(0.0, delta)

        # 2. Waist organic cinch
        w_waist = _gauss(ny, 0.625, 0.042) * torso_mask
        if w_waist > 1e-4 and abs(waist_scale - 1.0) > 1e-4:
            delta = (waist_scale - 1.0) * w_waist
            px *= 1.0 + delta
            pz *= 1.0 + delta * 0.65

        # 3. Glutes (-Z posterior fullness + bilateral glute fold) & Hips (lateral X curve)
        w_glute = _gauss(ny, 0.512, 0.056) * torso_mask * (1.0 if pz < 0.0 else 0.0)
        if w_glute > 1e-4 and abs(glute_scale - 1.0) > 1e-4:
            glute_cleft = 1.0 - 0.35 * math.exp(-((px / (0.018 * height_m)) ** 2))
            delta = (glute_scale - 1.0) * w_glute * glute_cleft
            pz += pz * delta * 0.92
            px += px * delta * 0.16

        w_hip = _gauss(ny, 0.510, 0.060) * torso_mask
        if w_hip > 1e-4 and abs(hip_scale - 1.0) > 1e-4:
            px *= 1.0 + (hip_scale - 1.0) * w_hip

        # 4. Thighs organic fullness
        w_thigh = _gauss(ny, 0.39, 0.075) * (1.0 if ny < 0.49 else 0.0)
        if w_thigh > 1e-4 and abs(thigh_scale - 1.0) > 1e-4:
            delta = (thigh_scale - 1.0) * w_thigh
            px *= 1.0 + delta * 0.55
            pz *= 1.0 + delta * 0.55

        new_positions.append((px, py, pz))
        new_verts.append((px, py, pz, v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14]))

    # Recompute true area-weighted vertex normals from deformed triangles (fixes zero-normal Blender 4.0 exports)
    n_accum = [[0.0, 0.0, 0.0] for _ in range(len(new_positions))]
    idxs = body.indices
    for k in range(0, len(idxs) - 2, 3):
        i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
        p0, p1, p2 = new_positions[i0], new_positions[i1], new_positions[i2]
        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        fnx = e1y * e2z - e1z * e2y
        fny = e1z * e2x - e1x * e2z
        fnz = e1x * e2y - e1y * e2x
        for vi in (i0, i1, i2):
            n_accum[vi][0] += fnx
            n_accum[vi][1] += fny
            n_accum[vi][2] += fnz

    recomputed_n: list[tuple[float, float, float]] = []
    for nx, ny, nz in n_accum:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl > 1e-8:
            recomputed_n.append((nx / nl, ny / nl, nz / nl))
        else:
            recomputed_n.append((0.0, 1.0, 0.0))

    smooth_n = compute_smooth_normals(new_positions, recomputed_n)
    final_verts = [
        (v[0], v[1], v[2], rn[0], rn[1], rn[2], sn[0], sn[1], sn[2], v[9], v[10], v[11], v[12], v[13], v[14])
        for v, rn, sn in zip(new_verts, recomputed_n, smooth_n)
    ]

    sculpted = VladMesh(name=body.name, vertices=final_verts, indices=body.indices)
    zones = segment_anatomical_zones(sculpted)
    zone_counts = {k: len(v) for k, v in sorted(zones.items())}

    manifest = {
        "schema_version": "1.0.0",
        "name": out_vlad.stem,
        "archetype": "short_female" if height_m <= 1.50 else ("medium_female" if height_m <= 1.62 else "tall_female"),
        "scale_meters": round(height_m, 3),
        "slots": {},
        "anatomical_zones": zone_counts,
        "sculpt_params": {
            "height_m": height_m,
            "bust_scale": bust_scale,
            "glute_scale": glute_scale,
            "hip_scale": hip_scale,
            "waist_scale": waist_scale,
            "thigh_scale": thigh_scale,
        },
    }
    write_vlad(out_vlad, VladDocument(manifest=manifest, meshes=[sculpted], morphs=doc.morphs, textures=doc.textures))
    return {
        "status": "OK",
        "output": str(out_vlad),
        "vertices": len(sculpted.vertices),
        "triangles": len(sculpted.indices) // 3,
        "height_m": round(height_m, 3),
        "anatomical_zones_count": len(zone_counts),
        "anatomical_zones": zone_counts,
    }


if __name__ == "__main__":
    in_p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "assets/library/bodies/body_real_anime_base.vlad"
    out_p = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/test_short_curvy/Real_Short_Curvy.vlad")
    res = sculpt_organic_body(in_p, out_p, height_m=1.45, bust_scale=1.35, glute_scale=1.45, hip_scale=1.18, waist_scale=0.90, thigh_scale=1.12)
    print(json.dumps(res, indent=2))
