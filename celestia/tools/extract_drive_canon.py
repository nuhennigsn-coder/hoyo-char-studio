#!/usr/bin/env python3
"""Extract binary PMX forensic canon from Drive zip archives and merge cloth RE stats.

Scans all `.zip` archives in `/tmp/anime_assets/pmx` (or `--pmx-dir`), parses the
primary character PMX 2.0/2.1 binary header directly in memory (validating bone
and morph section offsets), computes real-world metric bounds at 0.08 m/MMD unit,
infers the 5-archetype HoYoverse body class, and merges cohort summaries (role
triangle budgets, skin/face culling rates, era/gender/game-gender averages) from
`/tmp/anime_assets/re/master_cloth_re_dataset.json` into
`celestia/data/hoyo_forensic_canon.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
from pathlib import Path
import re
import statistics
import struct
import zipfile
from typing import Any

SCALE_M_PER_PMX_UNIT = 0.08

PROP_NAME_TOKENS = (
    "sword",
    "staff",
    "lance",
    "rose",
    "bayonet",
    "garmentmaker",
    "weapon",
    "shield",
    "spear",
    "gun",
    "pistol",
    "rifle",
    "cannon",
    "hat",
    "fan",
    "book",
    "orb",
    "dragon",
    "summon",
    "pet",
    "prop",
    "arrow",
    "bow",
    "scabbard",
    "sheath",
    "umbrella",
    "hammer",
    "axe",
    "scythe",
    "guitar",
    "mic",
    "flag",
    "flower",
    "coin",
    "card",
    "dice",
    "gourd",
    "lantern",
    "mask",
)

# Known gender overrides for models present in the Drive PMX set (augmented from RE dataset).
KNOWN_GENDERS = {
    "acheron": "F",
    "aglaea": "F",
    "anaxa": "M",
    "argenti": "M",
    "arlan": "M",
    "asta": "F",
    "aventurine": "M",
    "bailu": "F",
    "blackswan": "F",
    "blade": "M",
    "boothill": "M",
    "bronya": "F",
    "caelus": "M",
    "castorice": "F",
    "clara": "F",
    "danheng": "M",
    "danhengil": "M",
    "ganyu": "F",
    "tsaritsa": "F",
}

COHORT_KEY_METRICS = (
    "height_visible_m",
    "total_tris",
    "total_materials",
    "cloth_hw_vfx_tris",
    "cloth_pure_tris",
    "cloth_hw_pct_model",
    "co_clean_quad_pct",
    "co_pos_split_rate_pct",
    "co_dihedral_median_deg",
    "co_no_cull_pct",
    "co_edge_flag_pct",
    "cl_edge_flag_pct",
    "co_td_px_cm",
    "hw_td_px_cm",
    "uv_islands",
    "skin_boundary_welded_pct",
    "bdef1_pct",
    "bdef2_pct",
    "bdef4_pct",
    "active_bones_mean",
    "hw_single_bone_rigid_pct",
    "hw_smooth_blended_pct",
    "cloth_chain_count",
    "skirt_dyn_roots",
    "total_rbs",
    "total_joints",
    "flipped_0mm_outer_area_pct",
    "solidified_area_pct",
    "solidified_thickness_mm",
    "clearance_inner_L3_mm",
    "clearance_host_L4_mm",
    "clearance_host_L5_mm",
)


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


class _BinReader:
    __slots__ = ("data", "pos", "encoding")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.encoding = "utf-16-le"

    def read_bytes(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"Unexpected EOF at {self.pos} needing {n} bytes (len={len(self.data)})")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def skip(self, n: int) -> None:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"Unexpected EOF skipping {n} bytes at {self.pos} (len={len(self.data)})")
        self.pos = end

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += sz
        return out

    def read_u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def read_u16(self) -> int:
        (v,) = self.unpack("<H")
        return v

    def read_i32(self) -> int:
        (v,) = self.unpack("<i")
        return v

    def read_f32(self) -> float:
        (v,) = self.unpack("<f")
        return v

    def read_index(self, size: int, unsigned: bool = False) -> int:
        if size == 1:
            fmt = "<B" if unsigned else "<b"
        elif size == 2:
            fmt = "<H" if unsigned else "<h"
        elif size == 4:
            # Per PMX 2.0/2.1 spec, even vertex indices are int32 when size == 4.
            fmt = "<i"
        else:
            raise ValueError(f"Unsupported PMX index size: {size}")
        (v,) = self.unpack(fmt)
        return v

    def read_text(self) -> str:
        length = self.read_i32()
        if length < 0:
            raise ValueError(f"Negative string length {length} at {self.pos}")
        raw = self.read_bytes(length)
        return raw.decode(self.encoding, errors="replace")


def parse_pmx_bytes(data: bytes) -> dict[str, Any]:
    """Parse binary PMX 2.0/2.1 headers, bounds, materials, bones, and morph counts."""
    r = _BinReader(data)
    magic = r.read_bytes(4)
    if magic != b"PMX ":
        raise ValueError(f"Invalid PMX magic: {magic!r}")
    version = r.read_f32()
    globals_count = r.read_u8()
    globals_bytes = r.read_bytes(globals_count)
    if globals_count < 8:
        raise ValueError(f"PMX globals_count too small: {globals_count}")

    text_enc, add_uv_cnt, v_sz, tex_sz, mat_sz, bone_sz, morph_sz, rb_sz = globals_bytes[:8]
    r.encoding = "utf-16-le" if text_enc == 0 else "utf-8"

    name_local = r.read_text()
    name_univ = r.read_text()
    _comment_local = r.read_text()
    _comment_univ = r.read_text()

    # 1. Vertices
    vertex_count = r.read_i32()
    if vertex_count < 0:
        raise ValueError(f"Invalid vertex_count: {vertex_count}")

    xs: list[float] = [0.0] * vertex_count
    ys: list[float] = [0.0] * vertex_count
    zs: list[float] = [0.0] * vertex_count

    extra_uv_bytes = add_uv_cnt * 16
    weight_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    unpack_3f = struct.Struct("<3f").unpack_from

    for i in range(vertex_count):
        px, py, pz = unpack_3f(r.data, r.pos)
        xs[i] = px
        ys[i] = py
        zs[i] = pz
        r.pos += 12 + 12 + 8 + extra_uv_bytes  # pos + norm + uv + add_uv
        wtype = r.data[r.pos]
        r.pos += 1
        if wtype == 0:  # BDEF1
            r.pos += bone_sz
        elif wtype == 1:  # BDEF2
            r.pos += bone_sz * 2 + 4
        elif wtype == 2:  # BDEF4
            r.pos += bone_sz * 4 + 16
        elif wtype == 3:  # SDEF
            r.pos += bone_sz * 2 + 4 + 36
        elif wtype == 4:  # QDEF (PMX 2.1)
            r.pos += bone_sz * 4 + 16
        else:
            raise ValueError(f"Unknown vertex weight type {wtype} at vertex {i}, offset {r.pos}")
        if wtype in weight_counts:
            weight_counts[wtype] += 1
        r.pos += 4  # edge scale

    # 2. Surfaces / Triangle indices
    index_count = r.read_i32()
    if index_count < 0:
        raise ValueError(f"Invalid index_count: {index_count}")
    triangles = index_count // 3

    used_min_x = float("inf")
    used_max_x = float("-inf")
    used_min_y = float("inf")
    used_max_y = float("-inf")
    used_min_z = float("inf")
    used_max_z = float("-inf")
    used_flags = bytearray(vertex_count)

    if v_sz == 1:
        idx_fmt = f"<{index_count}B"
    elif v_sz == 2:
        idx_fmt = f"<{index_count}H"
    elif v_sz == 4:
        idx_fmt = f"<{index_count}i"
    else:
        raise ValueError(f"Unsupported vertex index size: {v_sz}")
    indices = struct.unpack_from(idx_fmt, r.data, r.pos)
    r.pos += index_count * v_sz

    for vi in indices:
        if 0 <= vi < vertex_count and not used_flags[vi]:
            used_flags[vi] = 1
            vx, vy, vz = xs[vi], ys[vi], zs[vi]
            if vx < used_min_x:
                used_min_x = vx
            if vx > used_max_x:
                used_max_x = vx
            if vy < used_min_y:
                used_min_y = vy
            if vy > used_max_y:
                used_max_y = vy
            if vz < used_min_z:
                used_min_z = vz
            if vz > used_max_z:
                used_max_z = vz

    used_vertex_count = sum(used_flags)
    if used_vertex_count == 0 and vertex_count > 0:
        used_min_x, used_max_x = min(xs), max(xs)
        used_min_y, used_max_y = min(ys), max(ys)
        used_min_z, used_max_z = min(zs), max(zs)

    raw_height_units = (max(ys) - min(ys)) if vertex_count else 0.0
    used_height_units = (used_max_y - used_min_y) if vertex_count else 0.0
    used_wingspan_units = (used_max_x - used_min_x) if vertex_count else 0.0
    used_depth_units = (used_max_z - used_min_z) if vertex_count else 0.0

    # 3. Textures
    textures_count = r.read_i32()
    textures: list[str] = []
    for _ in range(textures_count):
        textures.append(r.read_text())

    # 4. Materials
    materials_count = r.read_i32()
    material_surface_sum = 0
    no_cull_materials = 0
    edge_enabled_materials = 0
    for _ in range(materials_count):
        _m_local = r.read_text()
        _m_univ = r.read_text()
        # diffuse(16) + spec(12) + spec_pow(4) + ambient(12) = 44
        r.skip(44)
        draw_flags = r.read_u8()
        if draw_flags & 0x01:
            no_cull_materials += 1
        if draw_flags & 0x10:
            edge_enabled_materials += 1
        # edge_color(16) + edge_size(4) = 20
        r.skip(20)
        # texture_idx + sphere_idx + sphere_mode(1)
        r.skip(tex_sz * 2 + 1)
        toon_share = r.read_u8()
        r.skip(1 if toon_share == 1 else tex_sz)
        _memo = r.read_text()
        material_surface_sum += r.read_i32()

    # 5. Bones
    bones_count = r.read_i32()
    for _ in range(bones_count):
        _b_local = r.read_text()
        _b_univ = r.read_text()
        r.skip(12 + bone_sz + 4)  # position(3f) + parent_idx + transform_layer(i32)
        flags = r.read_u16()
        r.skip(bone_sz if (flags & 0x0001) else 12)  # indexed tail vs vec3 offset
        if flags & (0x0100 | 0x0200):  # inherit rotation or translation
            r.skip(bone_sz + 4)
        if flags & 0x0400:  # fixed axis
            r.skip(12)
        if flags & 0x0800:  # local axis
            r.skip(24)
        if flags & 0x2000:  # external parent deform
            r.skip(4)
        if flags & 0x0020:  # IK
            r.skip(bone_sz + 4 + 4)  # target_idx + loops + limit_rad
            link_count = r.read_i32()
            for _lk in range(link_count):
                r.skip(bone_sz)
                has_limits = r.read_u8()
                if has_limits:
                    r.skip(24)

    # 6. Morphs (fully walk to verify bone/morph byte alignment!)
    morphs_count = r.read_i32()
    morph_type_counts: Counter[int] = Counter()
    for _ in range(morphs_count):
        _mo_local = r.read_text()
        _mo_univ = r.read_text()
        _panel = r.read_u8()
        mtype = r.read_u8()
        morph_type_counts[mtype] += 1
        elem_count = r.read_i32()
        if mtype == 0:  # group
            r.skip(elem_count * (morph_sz + 4))
        elif mtype == 1:  # vertex
            r.skip(elem_count * (v_sz + 12))
        elif mtype == 2:  # bone
            r.skip(elem_count * (bone_sz + 28))
        elif mtype in (3, 4, 5, 6, 7):  # UV / add_uv1..4
            r.skip(elem_count * (v_sz + 16))
        elif mtype == 8:  # material
            # mat_idx + op(1) + diff(16)+spec(12)+specpow(4)+amb(12)+edgecol(16)+edgesz(4)+tex(16)+sph(16)+toon(16)
            r.skip(elem_count * (mat_sz + 1 + 112))
        elif mtype == 9:  # flip (PMX 2.1)
            r.skip(elem_count * (morph_sz + 4))
        elif mtype == 10:  # impulse (PMX 2.1)
            r.skip(elem_count * (rb_sz + 1 + 24))
        else:
            raise ValueError(f"Unknown morph type {mtype} at offset {r.pos}")

    # Peek display frames count as extra alignment sanity check.
    display_frames_count = r.read_i32() if r.pos + 4 <= len(r.data) else -1

    return {
        "pmx_version": round(version, 2),
        "text_encoding": r.encoding,
        "add_uv_count": int(add_uv_cnt),
        "model_name_local": name_local,
        "model_name_universal": name_univ,
        "vertices": vertex_count,
        "used_vertices": used_vertex_count,
        "triangles": triangles,
        "textures_count": textures_count,
        "materials_count": materials_count,
        "material_no_cull_pct": round(100.0 * no_cull_materials / materials_count, 2) if materials_count else 0.0,
        "material_edge_enabled_pct": round(100.0 * edge_enabled_materials / materials_count, 2) if materials_count else 0.0,
        "material_surface_index_match": (material_surface_sum == index_count),
        "bones_count": bones_count,
        "morphs_count": morphs_count,
        "vertex_morphs_count": int(morph_type_counts[1]),
        "group_morphs_count": int(morph_type_counts[0]),
        "display_frames_count": display_frames_count,
        "height_pmx_units": round(used_height_units, 3),
        "height_raw_pmx_units": round(raw_height_units, 3),
        "height_m_est": round(used_height_units * SCALE_M_PER_PMX_UNIT, 3),
        "wingspan_pmx_units": round(used_wingspan_units, 3),
        "wingspan_m_est": round(used_wingspan_units * SCALE_M_PER_PMX_UNIT, 3),
        "depth_m_est": round(used_depth_units * SCALE_M_PER_PMX_UNIT, 3),
    }


def select_primary_pmx(zip_path: Path, zf: zipfile.ZipFile) -> str | None:
    """Pick the main character `.pmx` entry from a zip archive."""
    pmx_entries = [info for info in zf.infolist() if info.filename.lower().endswith(".pmx") and not info.is_dir()]
    if not pmx_entries:
        return None

    target_norm = _norm_key(zip_path.stem)

    def score(info: zipfile.ZipInfo) -> tuple[int, int, int, int]:
        stem = Path(info.filename).stem
        stem_norm = _norm_key(stem)
        stem_low = stem.lower()
        exact_match = 1 if stem_norm == target_norm else 0
        starts_match = 1 if stem_norm.startswith(target_norm) and "(" not in stem_low and "ult" not in stem_low else 0
        is_prop = any(tok in stem_low for tok in PROP_NAME_TOKENS) or "(ult)" in stem_low
        return (exact_match, starts_match, 0 if is_prop else 1, info.file_size)

    best = max(pmx_entries, key=score)
    return best.filename


def build_re_lookup(re_data: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Map normalized model stems to `(re_model_name, model_entry)`."""
    lookup: dict[str, tuple[str, dict[str, Any]]] = {}
    for re_name, entry in re_data.get("models", {}).items():
        lookup[_norm_key(re_name)] = (re_name, entry)
        # Also index prefix before '_' or '(' (e.g., 'Ganyu_gy' -> 'ganyu', 'Caelus (Remembrance)' -> 'caelus').
        base = re.split(r"[_(\s]+", re_name, maxsplit=1)[0]
        if base:
            lookup.setdefault(_norm_key(base), (re_name, entry))
    return lookup


def infer_archetype(height_m: float, gender: str) -> str:
    """Infer one of the 5 canonical HoYoverse body archetypes."""
    if gender == "M":
        return "tall_male" if height_m >= 1.78 else "medium_male"
    if height_m < 1.48:
        return "short_female"
    if height_m < 1.68:
        return "medium_female"
    return "tall_female"


def _dist_stats(values: list[float], ndigits: int = 2) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    s = sorted(values)
    n = len(s)
    p90_idx = min(n - 1, int(round(0.9 * (n - 1))))
    return {
        "n": n,
        "min": round(s[0], ndigits),
        "median": round(statistics.median(s), ndigits),
        "mean": round(statistics.fmean(s), ndigits),
        "p90": round(s[p90_idx], ndigits),
        "max": round(s[-1], ndigits),
    }


def _compact_cohort_block(block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": block.get("n")}
    for metric in COHORT_KEY_METRICS:
        stat = block.get(metric)
        if isinstance(stat, dict) and stat.get("n", 0) > 0:
            out[metric] = {
                "n": stat["n"],
                "mean": stat.get("mean"),
                "median": stat.get("median"),
                "p10": stat.get("p10"),
                "p90": stat.get("p90"),
            }
    return out


def extract_re_summary(re_data: dict[str, Any]) -> dict[str, Any]:
    """Extract role budgets, culling rates, and cohort summaries from cloth RE dataset."""
    meta = re_data.get("metadata", {})
    models = re_data.get("models", {})
    analyzed_models = {k: v for k, v in models.items() if v.get("analyzed")}

    # Role triangle budgets across all analyzed models
    role_values: dict[str, list[float]] = defaultdict(list)
    role_share_values: dict[str, list[float]] = defaultdict(list)
    culling_zones: dict[str, Counter[str]] = defaultdict(Counter)
    cloth_no_cull_vals: list[float] = []

    for m in analyzed_models.values():
        topo = m.get("topology", {})
        total_tris = float(topo.get("total_tris") or 0)
        for role, tris in topo.get("role_tris", {}).items():
            role_values[role].append(float(tris))
            if total_tris > 0:
                role_share_values[role].append(100.0 * float(tris) / total_tris)
        for zone, status in topo.get("skin_culling_status", {}).items():
            culling_zones[zone][str(status)] += 1
        nc = m.get("uv_shader", {}).get("cloth_outer_no_cull_pct")
        if nc is not None:
            cloth_no_cull_vals.append(float(nc))

    checksum_total = float(meta.get("checksum_total_tris") or 0)
    checksum_roles = meta.get("checksum_role_tris", {})
    role_budgets: dict[str, Any] = {}
    for role in sorted(set(checksum_roles) | set(role_values)):
        tot = int(checksum_roles.get(role, sum(role_values[role])))
        role_budgets[role] = {
            "corpus_total_tris": tot,
            "corpus_share_pct": round(100.0 * tot / checksum_total, 2) if checksum_total else 0.0,
            "per_model_tris": _dist_stats(role_values[role], ndigits=1),
            "per_model_share_pct": _dist_stats(role_share_values[role], ndigits=2),
        }

    skin_culling_by_zone: dict[str, Any] = {}
    for zone in sorted(culling_zones):
        counts = culling_zones[zone]
        total_z = sum(counts.values())
        geo_z = total_z - counts.get("NO_GEO", 0)
        skin_culling_by_zone[zone] = {
            "n_models": total_z,
            "fully_culled_count": counts.get("FULLY_CULLED", 0),
            "partial_or_overlap_count": counts.get("PARTIAL_OR_OVERLAP", 0),
            "no_geo_count": counts.get("NO_GEO", 0),
            "fully_culled_pct_of_all": round(100.0 * counts.get("FULLY_CULLED", 0) / total_z, 2) if total_z else 0.0,
            "fully_culled_pct_of_present": round(100.0 * counts.get("FULLY_CULLED", 0) / geo_z, 2) if geo_z else 0.0,
        }

    cs = re_data.get("cohort_summaries", {})
    return {
        "metadata": {
            "generated_at_utc": meta.get("generated_at_utc"),
            "manifest_total_models": meta.get("manifest_total_models"),
            "pmx_analyzed": meta.get("pmx_analyzed"),
            "skipped_non_pmx": meta.get("skipped_non_pmx", []),
            "scale_m_per_mmd_unit": meta.get("scale_m_per_mmd_unit", SCALE_M_PER_PMX_UNIT),
            "checksum_total_tris": meta.get("checksum_total_tris"),
            "canonical_notes": meta.get("canonical_notes", {}),
        },
        "role_triangle_budgets": role_budgets,
        "culling_rates": {
            "skin_culling_by_zone": skin_culling_by_zone,
            "cloth_outer_no_cull_pct": _dist_stats(cloth_no_cull_vals, ndigits=2),
            "skin_boundary_welded_pct": _compact_cohort_block(cs.get("overall", {})).get("skin_boundary_welded_pct"),
            "overall_co_no_cull_pct": _compact_cohort_block(cs.get("overall", {})).get("co_no_cull_pct"),
        },
        "cohort_summaries": {
            "overall": _compact_cohort_block(cs.get("overall", {})),
            "by_era": {era: _compact_cohort_block(blk) for era, blk in sorted(cs.get("by_era", {}).items())},
            "by_gender": {g: _compact_cohort_block(blk) for g, blk in sorted(cs.get("by_gender", {}).items())},
            "by_game_gender": {gg: _compact_cohort_block(blk) for gg, blk in sorted(cs.get("by_game_gender", {}).items())},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmx-dir", type=Path, default=Path("/tmp/anime_assets/pmx"))
    parser.add_argument("--re-json", type=Path, default=Path("/tmp/anime_assets/re/master_cloth_re_dataset.json"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "hoyo_forensic_canon.json",
    )
    args = parser.parse_args()

    if not args.pmx_dir.is_dir():
        raise SystemExit(f"PMX directory not found: {args.pmx_dir}")
    if not args.re_json.is_file():
        raise SystemExit(f"Cloth RE dataset not found: {args.re_json}")

    re_data = json.loads(args.re_json.read_text(encoding="utf-8"))
    re_lookup = build_re_lookup(re_data)

    pmx_forensics: dict[str, Any] = {}
    skipped_non_pmx: dict[str, Any] = {}
    parse_errors: dict[str, str] = {}
    archetype_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for zip_path in sorted(args.pmx_dir.glob("*.zip")):
        model_key = zip_path.stem
        norm = _norm_key(model_key)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                chosen = select_primary_pmx(zip_path, zf)
                if chosen is None:
                    exts = sorted({Path(n).suffix.lower() or "<none>" for n in zf.namelist() if not n.endswith("/")})
                    skipped_non_pmx[model_key] = {
                        "zip_bytes": zip_path.stat().st_size,
                        "entry_count": len(zf.namelist()),
                        "extensions": exts,
                        "reason": "no_pmx_entry_in_archive",
                    }
                    continue
                raw = zf.read(chosen)
                parsed = parse_pmx_bytes(raw)
        except Exception as exc:  # noqa: BLE001
            parse_errors[model_key] = str(exc)
            continue

        re_match = re_lookup.get(norm)
        re_entry = re_match[1] if re_match else None
        gender = (re_entry.get("gender") if re_entry else None) or KNOWN_GENDERS.get(norm, "F")
        archetype = infer_archetype(parsed["height_m_est"], gender)

        record: dict[str, Any] = {
            **parsed,
            "zip_file": zip_path.name,
            "pmx_entry": chosen,
            "gender": gender,
            "inferred_archetype": archetype,
        }
        if re_match:
            record["re_dataset_name"] = re_match[0]
            record["re_game"] = re_entry.get("game")
            record["re_era"] = re_entry.get("cohort_era")
            record["re_dataset_archetype"] = re_entry.get("archetype")

        pmx_forensics[model_key] = record
        archetype_buckets[archetype].append(record)

    archetype_summary: dict[str, Any] = {}
    for arch in ("short_female", "medium_female", "tall_female", "medium_male", "tall_male"):
        items = archetype_buckets.get(arch, [])
        if not items:
            continue
        archetype_summary[arch] = {
            "count": len(items),
            "models": [it["zip_file"].removesuffix(".zip") for it in items],
            "height_m": _dist_stats([it["height_m_est"] for it in items], ndigits=3),
            "wingspan_m": _dist_stats([it["wingspan_m_est"] for it in items], ndigits=3),
            "vertices": _dist_stats([float(it["vertices"]) for it in items], ndigits=1),
            "triangles": _dist_stats([float(it["triangles"]) for it in items], ndigits=1),
            "materials": _dist_stats([float(it["materials_count"]) for it in items], ndigits=1),
            "bones": _dist_stats([float(it["bones_count"]) for it in items], ndigits=1),
            "morphs": _dist_stats([float(it["morphs_count"]) for it in items], ndigits=1),
        }

    re_summary = extract_re_summary(re_data)

    canon = {
        "schema_version": "1.1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": (
            f"Google Drive ANIME/ ({len(pmx_forensics)} official HoYoverse PMX + "
            f"{re_summary['metadata']['pmx_analyzed']}-model 06_Ingenieria_Inversa_Ropa)"
        ),
        "scale_m_per_pmx_unit": SCALE_M_PER_PMX_UNIT,
        "pmx_count": len(pmx_forensics),
        "skipped_non_pmx": skipped_non_pmx,
        "parse_errors": parse_errors,
        "pmx_forensics": pmx_forensics,
        "archetype_summary": archetype_summary,
        "re_dataset_keys": list(re_data.keys()),
        "re_cohort_summary": re_summary,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(canon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Wrote {args.out} | pmx_count={len(pmx_forensics)} "
        f"| skipped_non_pmx={len(skipped_non_pmx)} | parse_errors={len(parse_errors)}"
    )
    if parse_errors:
        for k, err in parse_errors.items():
            print(f"  ERROR {k}: {err}")
    return 0 if not parse_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
