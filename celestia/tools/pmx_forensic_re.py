#!/usr/bin/env python3
"""Binary PMX forensic reverse-engineering extractor for all HoYoverse models in /tmp/anime_assets/pmx.

Reuses parse_pmx() from hoyoverse-cloth-re and merges cohort triangle-allocation medians from
/tmp/anime_assets/re/master_cloth_re_dataset.json (38 official Genshin + HSR PMX models).
Outputs audited canonical proportions to celestia/re/hoyoverse_forensic_canon.json.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path

PMX_PARSER_DIR = Path("/home/antigravity/nuhennigsn-coder/hoyoverse-cloth-re/tools")
if str(PMX_PARSER_DIR) not in sys.path:
    sys.path.insert(0, str(PMX_PARSER_DIR))

from pmx_parser import parse_pmx  # type: ignore

PMX_ZIP_DIR = Path("/tmp/anime_assets/pmx")
CLOTH_RE_JSON = Path("/tmp/anime_assets/re/master_cloth_re_dataset.json")
OUT_JSON = Path(__file__).resolve().parent.parent / "re" / "hoyoverse_forensic_canon.json"

SCALE = 0.08  # meters per MMD unit

ARCHETYPE_MAP = {
    "Acheron": "tall_female",
    "Aglaea": "tall_female",
    "BlackSwan": "tall_female",
    "Asta": "medium_female",
    "Bronya": "medium_female",
    "Castorice": "medium_female",
    "Ganyu": "medium_female",
    "Bailu": "short_female",
    "Clara": "short_female",
    "Anaxa": "tall_male",
    "Argenti": "tall_male",
    "Aventurine": "tall_male",
    "Blade": "tall_male",
    "Boothill": "tall_male",
    "Caelus": "tall_male",
    "DanHengIL": "tall_male",
    "Arlan": "medium_male",
    "DanHeng": "medium_male",
}

PROP_TOKENS = (
    "lance", "sword", "bat", "book", "staff", "spear", "bullet",
    "bayonet", "horoscope", "garmentmaker", "yin-yang", "(ult)",
    "ult)", "weapon", "ball", "hat", "mask", "prop", "phone",
)

FACE_TOKENS = ("顔", "face", "head", "肌", "skin", "体", "body", "ear", "耳")
HAIR_TOKENS = ("髪", "hair", "bang", "ponytail", "braid", "twintail")
EYE_TOKENS = ("目", "eye", "白目", "瞳", "iris", "sclera", "brow", "lash", "まつげ", "眉")


def _select_character_pmx(zf: zipfile.ZipFile, stem: str) -> str | None:
    pmxs = [n for n in zf.namelist() if n.lower().endswith(".pmx")]
    if not pmxs:
        return None
    candidates = []
    for n in pmxs:
        bn = Path(n).name.lower()
        if any(tok in bn for tok in PROP_TOKENS):
            continue
        info = zf.getinfo(n)
        candidates.append((info.file_size, n))
    if not candidates:
        candidates = [(zf.getinfo(n).file_size, n) for n in pmxs]
    # Prefer exact stem match if present and reasonably large
    stem_low = stem.lower()
    for sz, n in sorted(candidates, reverse=True):
        if stem_low in Path(n).name.lower().replace(" ", ""):
            return n
    return sorted(candidates, reverse=True)[0][1]


def _bone_y(bones: list[dict], names: tuple[str, ...]) -> float | None:
    for b in bones:
        nm = b.get("name_jp") or b.get("name") or ""
        ne = (b.get("name_en") or "").lower()
        if nm in names or any(nm == k for k in names) or any(k.lower() == ne for k in names):
            pos = b.get("pos")
            if pos and len(pos) >= 2:
                return float(pos[1]) * SCALE
    return None


def _bone_pos(bones: list[dict], names: tuple[str, ...]) -> tuple[float, float, float] | None:
    for b in bones:
        nm = b.get("name_jp") or b.get("name") or ""
        ne = (b.get("name_en") or "").lower()
        if nm in names or any(k.lower() == ne for k in names):
            pos = b.get("pos")
            if pos and len(pos) >= 3:
                return (float(pos[0]) * SCALE, float(pos[1]) * SCALE, float(pos[2]) * SCALE)
    return None


def _band_half_width(verts_xyz: list[tuple[float, float, float]], y_target: float, half_band: float) -> float | None:
    xs = [abs(v[0]) for v in verts_xyz if abs(v[1] - y_target) <= half_band and abs(v[0]) < 0.35]
    if len(xs) < 8:
        return None
    xs.sort()
    # Use 96th percentile to reject stray cape/sleeve fringe outliers
    idx = min(len(xs) - 1, int(len(xs) * 0.96))
    return xs[idx]


def _analyze_pmx(pmx_path: Path, stem: str) -> dict:
    pmx = parse_pmx(str(pmx_path), include_morph_offsets=False, parse_vertices=True, parse_faces=True)
    raw_verts = pmx["vertices"]
    faces = pmx["faces"]
    mats = pmx["materials"]
    bones = pmx["bones"]

    verts_xyz = [(float(v["pos"][0]) * SCALE, float(v["pos"][1]) * SCALE, float(v["pos"][2]) * SCALE) for v in raw_verts]

    used_v: set[int] = set()
    face_offset = 0
    mat_face_verts: dict[str, set[int]] = {"face": set(), "hair": set(), "eye": set(), "other": set()}
    for m in mats:
        fc = int(m.get("face_count", 0)) // 3 if "face_count" in m else int(m.get("surface_count", 0)) // 3
        mname = ((m.get("name_jp") or "") + " " + (m.get("name_en") or "")).lower()
        if any(t in mname for t in EYE_TOKENS):
            grp = "eye"
        elif any(t in mname for t in HAIR_TOKENS):
            grp = "hair"
        elif any(t in mname for t in FACE_TOKENS):
            grp = "face"
        else:
            grp = "other"
        end_f = min(len(faces), face_offset + fc)
        for fi in range(face_offset, end_f):
            f = faces[fi]
            for vi in f:
                used_v.add(vi)
                mat_face_verts[grp].add(vi)
        face_offset = end_f

    if not used_v:
        used_v = set(range(len(verts_xyz)))

    used_pts = [verts_xyz[i] for i in used_v]
    min_y = min(p[1] for p in used_pts)
    max_y = max(p[1] for p in used_pts)
    height_m = max(max_y - min_y, 0.1)

    head_y = _bone_y(bones, ("頭", "head"))
    neck_y = _bone_y(bones, ("首", "neck"))
    chest_y = _bone_y(bones, ("上半身2", "chest", "upperChest"))
    spine_y = _bone_y(bones, ("上半身", "spine", "upperBody"))
    hips_y = _bone_y(bones, ("下半身", "hips", "lowerBody"))
    l_arm = _bone_pos(bones, ("左腕", "leftUpperArm", "Arm_L"))
    l_elbow = _bone_pos(bones, ("左ひじ", "leftLowerArm", "Elbow_L"))
    l_hand = _bone_pos(bones, ("左手首", "leftHand", "Wrist_L"))
    l_leg = _bone_pos(bones, ("左足", "leftUpperLeg", "Leg_L"))

    neck_cut = (neck_y if neck_y is not None else (min_y + 0.84 * height_m))
    head_pts = [verts_xyz[i] for i in mat_face_verts["face"] if verts_xyz[i][1] >= neck_cut - 0.015]
    if len(head_pts) < 40:
        head_pts = [p for p in used_pts if p[1] >= neck_cut and abs(p[0]) < 0.12]
    hair_head_pts = [verts_xyz[i] for i in mat_face_verts["hair"] if verts_xyz[i][1] >= neck_cut - 0.02]
    eye_pts = [verts_xyz[i] for i in mat_face_verts["eye"] if verts_xyz[i][1] >= neck_cut]

    def _bbox_dims(pts: list[tuple[float, float, float]]) -> tuple[float, float, float]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))

    head_w, head_h, head_d = _bbox_dims(head_pts) if head_pts else (0.18, 0.22, 0.20)
    hair_w = _bbox_dims(hair_head_pts)[0] if hair_head_pts else head_w * 1.25
    eye_h = _bbox_dims(eye_pts)[1] if eye_pts else head_h * 0.12

    # Intercanthal ratio from eye vertices (if separable by X sign)
    intercanthal_ratio = None
    left_ex = [p[0] for p in eye_pts if p[0] > 0.004]
    if len(left_ex) >= 6:
        ew = max(left_ex) - min(left_ex)
        gap = 2.0 * min(left_ex)
        if ew > 0.005:
            r = gap / ew
            if 0.3 <= r <= 1.8:
                intercanthal_ratio = round(r, 3)

    chest_ref = chest_y if chest_y is not None else (min_y + 0.72 * height_m)
    waist_ref = spine_y if spine_y is not None else (min_y + 0.62 * height_m)
    hips_ref = hips_y if hips_y is not None else (min_y + 0.54 * height_m)

    sh_w = _band_half_width(used_pts, chest_ref, 0.025)
    wa_w = _band_half_width(used_pts, waist_ref, 0.025)
    hi_w = _band_half_width(used_pts, hips_ref, 0.025)

    def _norm_y(val: float | None) -> float | None:
        return round((val - min_y) / height_m, 4) if val is not None else None

    return {
        "model": stem,
        "pmx_file": pmx_path.name,
        "archetype": ARCHETYPE_MAP.get(stem, "medium_female"),
        "height_m": round(height_m, 4),
        "verts_used": len(used_v),
        "tris": len(faces),
        "materials": len(mats),
        "bones": len(bones),
        "landmarks_norm": {
            "head_y": _norm_y(head_y),
            "neck_y": _norm_y(neck_y),
            "chest_y": _norm_y(chest_y),
            "spine_y": _norm_y(spine_y),
            "hips_y": _norm_y(hips_y),
            "leg_ratio": _norm_y(l_leg[1] if l_leg else hips_y),
            "shoulder_x_norm": round(abs(l_arm[0]) / height_m, 4) if l_arm else None,
            "elbow_x_norm": round(abs(l_elbow[0]) / height_m, 4) if l_elbow else None,
            "hand_x_norm": round(abs(l_hand[0]) / height_m, 4) if l_hand else None,
        },
        "cranial": {
            "head_h_norm": round(head_h / height_m, 4),
            "head_w_over_h": round(head_w / max(head_h, 1e-4), 3),
            "head_d_over_h": round(head_d / max(head_h, 1e-4), 3),
            "hair_rx_over_head_rx": round(hair_w / max(head_w, 1e-4), 3),
            "eye_h_over_head_h": round(eye_h / max(head_h, 1e-4), 3),
            "intercanthal_ratio": intercanthal_ratio,
        },
        "torso_norm": {
            "shoulder_half_w": round(sh_w / height_m, 4) if sh_w else None,
            "waist_half_w": round(wa_w / height_m, 4) if wa_w else None,
            "hip_half_w": round(hi_w / height_m, 4) if hi_w else None,
        },
    }


def _med(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return round(float(statistics.median(clean)), 4) if clean else None


def main() -> None:
    models: list[dict] = []
    skipped: list[str] = []

    with tempfile.TemporaryDirectory(prefix="pmx_re_") as td:
        tmp = Path(td)
        for zp in sorted(PMX_ZIP_DIR.glob("*.zip")):
            stem = zp.stem
            with zipfile.ZipFile(zp) as zf:
                member = _select_character_pmx(zf, stem)
                if not member:
                    skipped.append(stem)
                    continue
                out_dir = tmp / stem
                out_dir.mkdir(parents=True, exist_ok=True)
                zf.extract(member, out_dir)
                pmx_path = out_dir / member
                try:
                    rec = _analyze_pmx(pmx_path, stem)
                    models.append(rec)
                except Exception as exc:
                    print(f"[WARN] Failed {stem} ({member}): {exc}", file=sys.stderr)
                    skipped.append(stem)

    # Aggregate per-archetype medians
    by_arch: dict[str, dict] = {}
    for arch in sorted({m["archetype"] for m in models}):
        grp = [m for m in models if m["archetype"] == arch]
        by_arch[arch] = {
            "n": len(grp),
            "height_m": _med([m["height_m"] for m in grp]),
            "tris": _med([float(m["tris"]) for m in grp]),
            "neck_y_norm": _med([m["landmarks_norm"]["neck_y"] for m in grp]),
            "hips_y_norm": _med([m["landmarks_norm"]["hips_y"] for m in grp]),
            "leg_ratio": _med([m["landmarks_norm"]["leg_ratio"] for m in grp]),
            "shoulder_x_norm": _med([m["landmarks_norm"]["shoulder_x_norm"] for m in grp]),
            "head_h_norm": _med([m["cranial"]["head_h_norm"] for m in grp]),
            "head_w_over_h": _med([m["cranial"]["head_w_over_h"] for m in grp]),
            "head_d_over_h": _med([m["cranial"]["head_d_over_h"] for m in grp]),
            "hair_rx_over_head_rx": _med([m["cranial"]["hair_rx_over_head_rx"] for m in grp]),
            "eye_h_over_head_h": _med([m["cranial"]["eye_h_over_head_h"] for m in grp]),
            "intercanthal_ratio": _med([m["cranial"]["intercanthal_ratio"] for m in grp]),
            "waist_half_w": _med([m["torso_norm"]["waist_half_w"] for m in grp]),
            "hip_half_w": _med([m["torso_norm"]["hip_half_w"] for m in grp]),
        }

    cloth_bible = {}
    if CLOTH_RE_JSON.exists():
        raw_re = json.loads(CLOTH_RE_JSON.read_text(encoding="utf-8"))
        rt = raw_re.get("metadata", {}).get("checksum_role_tris", {})
        tot = max(1, int(raw_re.get("metadata", {}).get("checksum_total_tris", 1)))
        cloth_bible = {
            "source_models": int(raw_re.get("metadata", {}).get("pmx_analyzed", 0)),
            "total_tris": tot,
            "cloth_hw_pct": round(100.0 * (rt.get("cloth_outer", 0) + rt.get("cloth_lining", 0) + rt.get("cloth_overlay", 0) + rt.get("metal_hardware", 0) + rt.get("vfx_trans", 0)) / tot, 2),
            "hair_pct": round(100.0 * rt.get("hair", 0) / tot, 2),
            "face_eye_pct": round(100.0 * rt.get("face_eye", 0) / tot, 2),
            "skin_pct": round(100.0 * rt.get("skin", 0) / tot, 2),
        }

    canon = {
        "pmx_models_analyzed": len(models),
        "skipped": skipped,
        "scale_m_per_mmd": SCALE,
        "cloth_re_bible_38pmx": cloth_bible,
        "archetype_medians": by_arch,
        "models": models,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(canon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== HoYoverse Forensic RE Canon ({len(models)} PMX analyzed, skipped={skipped}) ===")
    print(f"{'Model':12s} {'Archetype':14s} {'H(m)':>6s} {'Tris':>7s} {'NeckY':>6s} {'LegR':>6s} {'HeadD/H':>7s} {'Hair/Hd':>7s} {'EyeGap':>6s}")
    for m in models:
        c = m["cranial"]
        lm = m["landmarks_norm"]
        print(
            f"{m['model']:12s} {m['archetype']:14s} {m['height_m']:6.3f} {m['tris']:7d} "
            f"{str(lm['neck_y'] or '-'):>6s} {str(lm['leg_ratio'] or '-'):>6s} "
            f"{c['head_d_over_h']:7.3f} {c['hair_rx_over_head_rx']:7.3f} {str(c['intercanthal_ratio'] or '-'):>6s}"
        )
    print("\n--- Archetype Medians ---")
    for arch, d in by_arch.items():
        print(f"  {arch:14s} (n={d['n']}): H={d['height_m']}m | tris={d['tris']} | head_h={d['head_h_norm']} | d/h={d['head_d_over_h']} | hair/hd={d['hair_rx_over_head_rx']} | leg={d['leg_ratio']}")
    if cloth_bible:
        print(
            f"\n--- 38-PMX Cloth RE Bible Allocation ---\n"
            f"  cloth+hw={cloth_bible['cloth_hw_pct']}% | hair={cloth_bible['hair_pct']}% | "
            f"face_eye={cloth_bible['face_eye_pct']}% | skin={cloth_bible['skin_pct']}%"
        )
    print(f"\n[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()
