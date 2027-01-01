#!/usr/bin/env python3
"""
HoYo Character Studio — Parametric Anime Body Studio (6 Presets + 12 Individual Controls).

Segments any real `.vlad` humanoid base mesh into 18 canonical anime anatomical zones
and applies smooth, seam-free organic deformations with safe anatomical clamping
and automatic area-weighted 3D vertex normal recomputation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "blender_bridge"))

from vlad_codec import VladDocument, VladMesh, compute_smooth_normals, read_vlad, write_vlad  # noqa: E402

DEFAULT_BASE_VLAD = ROOT / "assets/library/bodies/body_real_anime_lod0.vlad"

# 6 canonical anime body presets calibrated against our 39-model HoYoverse benchmark
BODY_PRESETS: dict[str, dict[str, float]] = {
    "tall_female": {
        "height_m": 1.68,
        "head_scale": 0.94,
        "shoulder_width": 1.00,
        "arm_thickness": 0.95,
        "bust_scale": 1.02,
        "waist_scale": 0.96,
        "hip_scale": 1.02,
        "glute_scale": 1.04,
        "thigh_scale": 0.98,
        "calf_scale": 0.96,
        "leg_length": 1.04,
        "s_curve_strength": 1.0,
    },
    "medium_female": {
        "height_m": 1.58,
        "head_scale": 1.00,
        "shoulder_width": 0.98,
        "arm_thickness": 0.96,
        "bust_scale": 0.96,
        "waist_scale": 0.98,
        "hip_scale": 0.98,
        "glute_scale": 0.98,
        "thigh_scale": 0.98,
        "calf_scale": 0.98,
        "leg_length": 1.00,
        "s_curve_strength": 0.9,
    },
    "short_female": {
        "height_m": 1.42,
        "head_scale": 1.08,
        "shoulder_width": 0.94,
        "arm_thickness": 0.95,
        "bust_scale": 0.88,
        "waist_scale": 1.02,
        "hip_scale": 0.94,
        "glute_scale": 0.94,
        "thigh_scale": 0.96,
        "calf_scale": 0.98,
        "leg_length": 0.96,
        "s_curve_strength": 0.8,
    },
    "short_curvy": {
        "height_m": 1.45,
        "head_scale": 1.04,
        "shoulder_width": 0.96,
        "arm_thickness": 0.98,
        "bust_scale": 1.14,
        "waist_scale": 0.94,
        "hip_scale": 1.07,
        "glute_scale": 1.16,
        "thigh_scale": 1.06,
        "calf_scale": 0.98,
        "leg_length": 0.98,
        "s_curve_strength": 1.05,
    },
    "tall_curvy": {
        "height_m": 1.70,
        "head_scale": 0.94,
        "shoulder_width": 1.00,
        "arm_thickness": 0.98,
        "bust_scale": 1.16,
        "waist_scale": 0.92,
        "hip_scale": 1.08,
        "glute_scale": 1.16,
        "thigh_scale": 1.05,
        "calf_scale": 0.96,
        "leg_length": 1.04,
        "s_curve_strength": 1.1,
    },
    "athletic_slim": {
        "height_m": 1.64,
        "head_scale": 0.96,
        "shoulder_width": 1.05,
        "arm_thickness": 1.02,
        "bust_scale": 0.94,
        "waist_scale": 0.96,
        "hip_scale": 0.96,
        "glute_scale": 1.02,
        "thigh_scale": 1.00,
        "calf_scale": 1.00,
        "leg_length": 1.03,
        "s_curve_strength": 0.95,
    },
}


def classify_vertex_zone(x: float, y: float, z: float, min_y: float, height: float) -> str:
    """Classifies a real-scale Y-up humanoid vertex into one of 18 anatomical zones."""
    ny = (y - min_y) / max(height, 1e-4)
    ax = abs(x) / max(height, 1e-4)

    if 0.42 <= ny <= 0.85 and ax > 0.115:
        if ax > 0.34:
            return "hands_fingers"
        if ax > 0.25:
            return "forearms"
        if ax > 0.21:
            return "elbows"
        if ax > 0.15:
            return "upper_arms"
        return "shoulders"

    if ny >= 0.855:
        return "head"
    if ny >= 0.815:
        return "neck"

    if ny >= 0.68:
        return "bust" if z > 0.015 else "ribcage"
    if ny >= 0.59:
        return "waist"
    if ny >= 0.46:
        return "glutes" if z < -0.005 else "pelvis"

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


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def sculpt_organic_body(
    in_vlad: Path = DEFAULT_BASE_VLAD,
    out_vlad: Path | None = None,
    preset: str | None = None,
    height_m: float | None = None,
    head_scale: float | None = None,
    shoulder_width: float | None = None,
    arm_thickness: float | None = None,
    bust_scale: float | None = None,
    waist_scale: float | None = None,
    hip_scale: float | None = None,
    glute_scale: float | None = None,
    thigh_scale: float | None = None,
    calf_scale: float | None = None,
    leg_length: float | None = None,
    s_curve_strength: float | None = None,
) -> dict[str, Any]:
    """Applies smooth, organic 2AM anatomical deformations to a real `.vlad` base body."""
    if out_vlad is None:
        raise ValueError("out_vlad is required")

    params = dict(BODY_PRESETS.get(preset or "medium_female", BODY_PRESETS["medium_female"]))
    overrides = {
        "height_m": height_m,
        "head_scale": head_scale,
        "shoulder_width": shoulder_width,
        "arm_thickness": arm_thickness,
        "bust_scale": bust_scale,
        "waist_scale": waist_scale,
        "hip_scale": hip_scale,
        "glute_scale": glute_scale,
        "thigh_scale": thigh_scale,
        "calf_scale": calf_scale,
        "leg_length": leg_length,
        "s_curve_strength": s_curve_strength,
    }
    for k, v in overrides.items():
        if v is not None:
            params[k] = float(v)

    # Safe anatomical clamps so proportions always stay smooth and non-distorted
    H = _clamp(params["height_m"], 1.25, 1.90)
    p_head = _clamp(params["head_scale"], 0.85, 1.20)
    p_shld = _clamp(params["shoulder_width"], 0.85, 1.20)
    p_arm = _clamp(params["arm_thickness"], 0.80, 1.25)
    p_bust = _clamp(params["bust_scale"], 0.75, 1.25)
    p_waist = _clamp(params["waist_scale"], 0.82, 1.20)
    p_hip = _clamp(params["hip_scale"], 0.85, 1.20)
    p_glute = _clamp(params["glute_scale"], 0.80, 1.25)
    p_thigh = _clamp(params["thigh_scale"], 0.82, 1.22)
    p_calf = _clamp(params["calf_scale"], 0.82, 1.20)
    p_leg = _clamp(params["leg_length"], 0.90, 1.12)
    p_scurve = _clamp(params["s_curve_strength"], 0.0, 1.5)

    doc = read_vlad(in_vlad)
    if not doc.meshes:
        raise ValueError(f"No meshes found in {in_vlad}")

    body = doc.meshes[0]
    ys = [v[1] for v in body.vertices]
    min_y, max_y = min(ys), max(ys)
    orig_h = max(max_y - min_y, 1e-4)
    scale_h = H / orig_h
    head_pivot_y = 0.855 * H

    new_positions: list[tuple[float, float, float]] = []
    new_verts: list[tuple[float, ...]] = []

    for v in body.vertices:
        x, y, z = v[0], v[1], v[2]
        ny = (y - min_y) / orig_h
        ax = abs(x) / orig_h

        px = x * scale_h
        py = (y - min_y) * scale_h
        pz = z * scale_h

        # 0. Leg-to-torso ratio (smoothly shifts pelvis height while keeping feet at y=0 and top at y=H)
        if abs(p_leg - 1.0) > 1e-4:
            pelvis_ny = 0.51
            if ny < pelvis_ny:
                py *= p_leg
            else:
                new_pelvis_y = pelvis_ny * H * p_leg
                t_up = (ny - pelvis_ny) / max(1.0 - pelvis_ny, 1e-4)
                py = new_pelvis_y + t_up * (H - new_pelvis_y)

        # 1. Head scale around neck pivot (key for anime short vs tall head-to-body ratio)
        w_head = max(0.0, min(1.0, (ny - 0.83) / 0.04))
        if w_head > 1e-4 and abs(p_head - 1.0) > 1e-4:
            s_hd = 1.0 + (p_head - 1.0) * w_head
            px *= s_hd
            pz *= s_hd
            py = head_pivot_y + (py - head_pivot_y) * s_hd

        # 2. 2AM Anatomical S-Curve Spine Posture
        if p_scurve > 1e-4:
            s_off = (
                0.006 * _gauss(ny, 0.72, 0.08)
                - 0.005 * _gauss(ny, 0.60, 0.06)
                - 0.005 * _gauss(ny, 0.50, 0.07)
            ) * H * p_scurve
            pz += s_off

        torso_mask = 1.0 - _clamp((ax - 0.10) / 0.04, 0.0, 1.0)
        arm_mask = _clamp((ax - 0.12) / 0.04, 0.0, 1.0) * (1.0 if 0.42 <= ny <= 0.85 else 0.0)

        # 3. Shoulder width & Arm thickness
        w_shld = _gauss(ny, 0.79, 0.05)
        if w_shld > 1e-4 and abs(p_shld - 1.0) > 1e-4:
            px *= 1.0 + (p_shld - 1.0) * w_shld
        if arm_mask > 1e-4 and abs(p_arm - 1.0) > 1e-4:
            arm_cy = 0.785 * H
            py = arm_cy + (py - arm_cy) * (1.0 + (p_arm - 1.0) * arm_mask * 0.6)
            pz *= 1.0 + (p_arm - 1.0) * arm_mask * 0.6

        # 4. Bust (natural gravity-tear with recessed sternum cleavage valley)
        w_bust = _gauss(ny, 0.720, 0.046) * torso_mask * (1.0 if pz > 0.0 else 0.0)
        if w_bust > 1e-4 and abs(p_bust - 1.0) > 1e-4:
            cleavage_valley = 1.0 - 0.55 * math.exp(-((px / (0.022 * H)) ** 2))
            delta = (p_bust - 1.0) * w_bust * cleavage_valley
            pz += pz * delta * 0.85
            px += px * delta * 0.16
            py -= H * 0.006 * max(0.0, delta)

        # 5. Waist cinch
        w_waist = _gauss(ny, 0.625, 0.042) * torso_mask
        if w_waist > 1e-4 and abs(p_waist - 1.0) > 1e-4:
            delta = (p_waist - 1.0) * w_waist
            px *= 1.0 + delta
            pz *= 1.0 + delta * 0.65

        # 6. Glutes (-Z posterior fullness + bilateral cleft) & Hips (lateral X)
        w_glute = _gauss(ny, 0.512, 0.056) * torso_mask * (1.0 if pz < 0.0 else 0.0)
        if w_glute > 1e-4 and abs(p_glute - 1.0) > 1e-4:
            glute_cleft = 1.0 - 0.35 * math.exp(-((px / (0.018 * H)) ** 2))
            delta = (p_glute - 1.0) * w_glute * glute_cleft
            pz += pz * delta * 0.88
            px += px * delta * 0.15

        w_hip = _gauss(ny, 0.510, 0.060) * torso_mask
        if w_hip > 1e-4 and abs(p_hip - 1.0) > 1e-4:
            px *= 1.0 + (p_hip - 1.0) * w_hip

        # 7. Thighs & Calves
        w_thigh = _gauss(ny, 0.39, 0.075) * (1.0 if ny < 0.49 else 0.0)
        if w_thigh > 1e-4 and abs(p_thigh - 1.0) > 1e-4:
            delta = (p_thigh - 1.0) * w_thigh
            px *= 1.0 + delta * 0.55
            pz *= 1.0 + delta * 0.55

        w_calf = _gauss(ny, 0.17, 0.065) * (1.0 if ny < 0.27 else 0.0)
        if w_calf > 1e-4 and abs(p_calf - 1.0) > 1e-4:
            delta = (p_calf - 1.0) * w_calf
            px *= 1.0 + delta * 0.50
            pz *= 1.0 + delta * 0.50

        new_positions.append((px, py, pz))
        new_verts.append((px, py, pz, v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14]))

    # Recompute true area-weighted 3D vertex normals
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
    for nx, ny_v, nz in n_accum:
        nl = math.sqrt(nx * nx + ny_v * ny_v + nz * nz)
        recomputed_n.append((nx / nl, ny_v / nl, nz / nl) if nl > 1e-8 else (0.0, 1.0, 0.0))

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
        "archetype": "short_female" if H <= 1.50 else ("medium_female" if H <= 1.62 else "tall_female"),
        "scale_meters": round(H, 3),
        "slots": {},
        "preset": preset or "custom",
        "anatomical_zones": zone_counts,
        "sculpt_params": {k: round(v, 3) for k, v in params.items()},
    }
    out_vlad.parent.mkdir(parents=True, exist_ok=True)
    write_vlad(out_vlad, VladDocument(manifest=manifest, meshes=[sculpted], morphs=doc.morphs, textures=doc.textures))
    return {
        "status": "OK",
        "output": str(out_vlad),
        "preset": preset or "custom",
        "vertices": len(sculpted.vertices),
        "triangles": len(sculpted.indices) // 3,
        "height_m": round(H, 3),
        "anatomical_zones_count": len(zone_counts),
        "sculpt_params": manifest["sculpt_params"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="HoYo Parametric Anime Body Studio")
    ap.add_argument("--list-presets", action="store_true", help="List all 6 body presets")
    ap.add_argument("--preset", choices=sorted(BODY_PRESETS.keys()), default="medium_female")
    ap.add_argument("--in-vlad", type=Path, default=DEFAULT_BASE_VLAD)
    ap.add_argument("--out", type=Path, required=False)
    for field in (
        "height_m", "head_scale", "shoulder_width", "arm_thickness",
        "bust_scale", "waist_scale", "hip_scale", "glute_scale",
        "thigh_scale", "calf_scale", "leg_length", "s_curve_strength",
    ):
        ap.add_argument(f"--{field.replace('_', '-')}", type=float, default=None)
    args = ap.parse_args()

    if args.list_presets:
        print(json.dumps(BODY_PRESETS, indent=2))
        return
    if not args.out:
        ap.error("--out is required unless --list-presets is set")

    res = sculpt_organic_body(
        in_vlad=args.in_vlad,
        out_vlad=args.out,
        preset=args.preset,
        height_m=args.height_m,
        head_scale=args.head_scale,
        shoulder_width=args.shoulder_width,
        arm_thickness=args.arm_thickness,
        bust_scale=args.bust_scale,
        waist_scale=args.waist_scale,
        hip_scale=args.hip_scale,
        glute_scale=args.glute_scale,
        thigh_scale=args.thigh_scale,
        calf_scale=args.calf_scale,
        leg_length=args.leg_length,
        s_curve_strength=args.s_curve_strength,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
