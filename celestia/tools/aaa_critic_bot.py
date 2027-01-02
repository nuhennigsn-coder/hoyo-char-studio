#!/usr/bin/env python3
"""aaa_critic_bot.py — Merciless Triple-AAA HoYoverse Critic Bot for CelestiaDSL (.vrm / .glb).

Scores every generated character on 10 unforgiving pillars (100 points total),
calibrated against the 18-PMX HoYoverse Forensic Canon (celestia/re/hoyoverse_forensic_canon.json)
and the 38-PMX Clothing Reverse-Engineering Bible, plus live contrapposto-pose sleeve clearance
and pixel-level hero card luminance/contrast inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cel_audit  # type: ignore

CANON_JSON = HERE.parent / "re" / "hoyoverse_forensic_canon.json"

_HERO_POSE_ARMS = {
    "leftUpperArm": (6.0, -10.0, -48.0),
    "rightUpperArm": (2.0, 8.0, 54.0),
    "leftLowerArm": (0.0, -34.0, -8.0),
    "rightLowerArm": (0.0, 16.0, 6.0),
}


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_rgb_bytes(path: Path) -> tuple[int, int, bytes] | None:
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = 0
    ctype = 2
    idat = []
    while pos + 8 <= len(data):
        clen, tag = struct.unpack_from(">I4s", data, pos)
        pos += 8
        cdata = data[pos : pos + clen]
        pos += clen + 4
        if tag == b"IHDR":
            w, h, bitd, ctype, _, _, _ = struct.unpack_from(">IIBBBBB", cdata, 0)
            if bitd != 8 or ctype not in (2, 6):
                return None
        elif tag == b"IDAT":
            idat.append(cdata)
        elif tag == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat:
        return None
    raw = zlib.decompress(b"".join(idat))
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    prev = bytearray(stride)
    out = bytearray(w * h * 3)
    rp = 0
    for py in range(h):
        ft = raw[rp]
        rp += 1
        row = bytearray(raw[rp : rp + stride])
        rp += stride
        if ft == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, ul)) & 0xFF
        prev = row
        dst = py * w * 3
        for px in range(w):
            si = px * bpp
            out[dst + px * 3 : dst + px * 3 + 3] = row[si : si + 3]
    return w, h, bytes(out)


def _check_hero_sleeve_poke(gltf: dict, bin_data: bytes, max_y: float) -> tuple[int, float]:
    """Check arm skin vs detached sleeve clearance in the ACTUAL contrapposto _HERO_IDLE_POSE."""
    materials = gltf.get("materials", [])
    prims = gltf.get("meshes", [{}])[0].get("primitives", [])
    body_prim = sleeve_prim = None
    for p in prims:
        mn = materials[p["material"]]["name"]
        if mn == "Mat_Sleeves_DetachedPuff":
            sleeve_prim = p
        elif mn in ("Mat_Body_AnimeSkin", "Mat_Body_ExternalBase"):
            if body_prim is None or mn == "Mat_Body_AnimeSkin":
                body_prim = p
    if body_prim is None or sleeve_prim is None:
        return 0, 0.0
    skin = gltf["skins"][0]
    joints = skin["joints"]
    nodes = gltf["nodes"]
    ibm_rows, _ = cel_audit._read_accessor(gltf, bin_data, skin["inverseBindMatrices"])
    hb = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    b2n = {k: v["node"] for k, v in hb.items() if isinstance(v, dict) and "node" in v}
    parent_of = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni
    rot_ov = {b2n[k]: cel_audit._quat_from_euler_xyz(*v) for k, v in _HERO_POSE_ARMS.items() if k in b2n}
    wcache: dict[int, list[float]] = {}

    def get_w(ni: int) -> list[float]:
        if ni in wcache:
            return wcache[ni]
        nd = nodes[ni]
        t = tuple(float(x) for x in nd.get("translation", (0, 0, 0)))
        q = tuple(float(x) for x in nd.get("rotation", (0, 0, 0, 1)))
        s = tuple(float(x) for x in nd.get("scale", (1, 1, 1)))
        if ni in rot_ov:
            q = cel_audit._quat_mul(q, rot_ov[ni])
        loc = cel_audit._mat4_from_trs(t, q, s)
        par = parent_of.get(ni)
        wm = cel_audit._mat4_mul_col(get_w(par), loc) if par is not None else loc
        wcache[ni] = wm
        return wm

    smats = [cel_audit._mat4_mul_col(get_w(joints[ji]), ibm_rows[ji]) for ji in range(len(joints))]

    def pose_p(prim: dict) -> list[tuple[float, float, float]]:
        at = prim["attributes"]
        pos, _ = cel_audit._read_accessor(gltf, bin_data, at["POSITION"])
        jnt, _ = cel_audit._read_accessor(gltf, bin_data, at["JOINTS_0"])
        wgt, _ = cel_audit._read_accessor(gltf, bin_data, at["WEIGHTS_0"])
        out = []
        nj = len(smats)
        for i in range(len(pos)):
            vx, vy, vz = pos[i]
            ox = oy = oz = 0.0
            for k in range(4):
                w = wgt[i][k]
                if w <= 0.0:
                    continue
                ji = int(jnt[i][k])
                if 0 <= ji < nj:
                    m = smats[ji]
                    ox += w * (m[0] * vx + m[4] * vy + m[8] * vz + m[12])
                    oy += w * (m[1] * vx + m[5] * vy + m[9] * vz + m[13])
                    oz += w * (m[2] * vx + m[6] * vy + m[10] * vz + m[14])
            out.append((ox, oy, oz))
        return out

    def proj(pt, a, b, c):
        ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        l0 = math.sqrt(ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2 + 1e-12)
        t0 = max(0.0, min(1.0, ((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1] + (pt[2] - a[2]) * ab[2]) / (l0 * l0)))
        r0 = math.sqrt((pt[0] - a[0] - t0 * ab[0]) ** 2 + (pt[1] - a[1] - t0 * ab[1]) ** 2 + (pt[2] - a[2] - t0 * ab[2]) ** 2)
        bc = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
        l1 = math.sqrt(bc[0] ** 2 + bc[1] ** 2 + bc[2] ** 2 + 1e-12)
        t1 = max(0.0, min(1.0, ((pt[0] - b[0]) * bc[0] + (pt[1] - b[1]) * bc[1] + (pt[2] - b[2]) * bc[2]) / (l1 * l1)))
        r1 = math.sqrt((pt[0] - b[0] - t1 * bc[0]) ** 2 + (pt[1] - b[1] - t1 * bc[1]) ** 2 + (pt[2] - b[2] - t1 * bc[2]) ** 2)
        tot = max(l0 + l1, 1e-6)
        return ((t0 * l0) / tot, r0) if r0 <= r1 else ((l0 + t1 * l1) / tot, r1)

    bp = pose_p(body_prim)
    sp = pose_p(sleeve_prim)
    poke_bins = 0
    worst_mm = 0.0
    for side, pref in ((1.0, "left"), (-1.0, "right")):
        if f"{pref}UpperArm" not in b2n or f"{pref}LowerArm" not in b2n or f"{pref}Hand" not in b2n:
            continue
        pu = tuple(get_w(b2n[f"{pref}UpperArm"])[12:15])
        pl = tuple(get_w(b2n[f"{pref}LowerArm"])[12:15])
        ph = tuple(get_w(b2n[f"{pref}Hand"])[12:15])
        spts = [proj(pt, pu, pl, ph) for pt in sp if pt[0] * side > 0.05 * max_y]
        if not spts:
            continue
        smin, smax = min(s for s, _ in spts), max(s for s, _ in spts)
        span = max(smax - smin, 1e-4)
        lo, hi = smin + 0.08 * span, smax - 0.08 * span
        nb = 6
        br, sr = [-1.0] * nb, [-1.0] * nb
        for s, r in spts:
            if lo <= s <= hi:
                bi = min(nb - 1, int(((s - lo) / max(hi - lo, 1e-6)) * nb))
                sr[bi] = max(sr[bi], r)
        for pt in bp:
            if pt[0] * side <= 0.08 * max_y:
                continue
            s, r = proj(pt, pu, pl, ph)
            if lo <= s <= hi and r < 0.11 * max_y:
                bi = min(nb - 1, int(((s - lo) / max(hi - lo, 1e-6)) * nb))
                br[bi] = max(br[bi], r)
        for bi in range(nb):
            if br[bi] >= 0.0 and sr[bi] >= 0.0:
                pen = (br[bi] - sr[bi]) * 1000.0
                worst_mm = max(worst_mm, pen)
                if pen > 1.5:
                    poke_bins += 1
    return poke_bins, worst_mm


def evaluate_critic(vrm_path: Path, hero_png: Path | None = None, arch_arg: str = "auto") -> tuple[int, list[dict]]:
    raw = vrm_path.read_bytes()
    jlen, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_data = raw[20 + jlen + 8 :]

    _, audit_rows = cel_audit.audit_vrm(vrm_path)
    gates = {nm: (ok, msg) for nm, ok, msg in audit_rows}

    canon = json.loads(CANON_JSON.read_text(encoding="utf-8")) if CANON_JSON.exists() else {}
    mats = gltf.get("materials", [])
    prims = gltf["meshes"][0]["primitives"]

    vrm_name = gltf.get("extensions", {}).get("VRMC_vrm", {}).get("meta", {}).get("name", vrm_path.stem)
    is_male = (arch_arg.endswith("male")) or (arch_arg == "auto" and ("male" in vrm_name.lower() or "ronin" in vrm_name.lower()))
    arch = ("tall_male" if is_male else "tall_female") if arch_arg == "auto" else arch_arg
    arch_med = canon.get("archetype_medians", {}).get(arch, {})

    by_mat_pos: dict[str, list[tuple[float, float, float]]] = {}
    role_tris = {"cloth_hw": 0, "hair": 0, "face_eye": 0, "skin": 0}
    max_y = -1e9
    min_y = 1e9
    layer_cnt = 0
    metal_cnt = 0
    gem_cnt = 0
    lining_cnt = 0
    for p in prims:
        mn = mats[p["material"]]["name"]
        pos, _ = cel_audit._read_accessor(gltf, bin_data, p["attributes"]["POSITION"])
        idx_r, _ = cel_audit._read_accessor(gltf, bin_data, p["indices"])
        tc = len(idx_r) // 3
        by_mat_pos[mn] = pos
        for _, vy, _ in pos:
            if vy > max_y: max_y = vy
            if vy < min_y: min_y = vy
        if "Hair_" in mn:
            role_tris["hair"] += tc
        elif mn.startswith("Mat_Face_") or mn == "Mat_Head_AnimeFace":
            role_tris["face_eye"] += tc
        elif mn == "Mat_Body_AnimeSkin":
            role_tris["skin"] += tc
        else:
            role_tris["cloth_hw"] += tc
        if "_Garment" in mn or "Swallowtails" in mn or "DrapedCape" in mn:
            layer_cnt += 1
        if "GoldTrim" in mn or "CutoutTrim" in mn or "VisionFrame" in mn or "HeadwearCrown" in mn:
            metal_cnt += 1
        if "Gem" in mn:
            gem_cnt += 1
        if "Lining" in mn:
            lining_cnt += 1

    H = max(max_y - min_y, 0.1)
    tot_t = max(1, sum(role_tris.values()))
    pillars: list[dict] = []

    def add_p(name: str, pts: int, max_pts: int, note: str, roast: str = ""):
        pillars.append({"name": name, "pts": max(0, min(max_pts, pts)), "max": max_pts, "note": note, "roast": roast})

    # 1. Craniofacial vs 18-PMX Canon (12)
    p1, r1 = 12, []
    if not gates["GATE_CRANIAL_DEPTH"][0]:
        p1 -= 4; r1.append("Profundidad craneal fuera de canon (nuca plana o cráneo melón).")
    if not gates["GATE_EYE_PROPORTION"][0]:
        p1 -= 4; r1.append("Ojos mal espaciados (tocándose o demasiado separados).")
    hd = by_mat_pos.get("Mat_Head_AnimeFace", [])
    if hd:
        h_h = max(v[1] for v in hd) - min(v[1] for v in hd)
        h_w = max(v[0] for v in hd) - min(v[0] for v in hd)
        h_ratio = h_h / H
        if not (0.115 <= h_ratio <= 0.165):
            p1 -= 2; r1.append(f"Proporción cabeza/altura={h_ratio:.3f} fuera de canon [0.115..0.165].")
        neck_y_min = min(v[1] for v in hd)
        body = by_mat_pos.get("Mat_Body_AnimeSkin", [])
        npts = [
            abs(v[0])
            for v in body
            if (neck_y_min - 0.006 * H) <= v[1] <= (neck_y_min + 0.012 * H) and abs(v[0]) < 0.068 * H
        ]
        if npts and h_w > 0.05:
            nr = (2.0 * max(npts)) / h_w
            lim = 0.44 if is_male else 0.37
            if nr > lim:
                p1 -= 2; r1.append(f"Cuello demasiado grueso (ratio={nr:.2f} > {lim:.2f}).")
    add_p("1. Craneofacial vs 18-PMX", p1, 12, f"canon={arch_med.get('head_d_over_h', 'n/a')}", " ".join(r1))

    # 2. Hair Silhouette: No Bowling Ball, No Square Root Shoulders (12)
    p2, r2 = 12, []
    hair = by_mat_pos.get("Mat_Hair_StrandField", [])
    max_ledge = 0.0
    crown_rx_ratio = 0.0
    if hd and hair:
        hy0, hy1 = min(v[1] for v in hd), max(v[1] for v in hd)
        hh = max(hy1 - hy0, 0.1)
        hrx = max(abs(v[0]) for v in hd)
        # 8 upper slices from 0.35*hh to 1.0*hh
        slices = []
        for si in range(8):
            lo = hy0 + (0.35 + si * 0.08) * hh
            hi = lo + 0.085 * hh
            xs = [abs(v[0]) for v in hair if lo <= v[1] <= hi]
            slices.append(max(xs) if xs else 0.0)
        crown_rx_ratio = max(slices[3:]) / max(hrx, 1e-4)
        if crown_rx_ratio > 1.44:
            p2 -= 4; r2.append(f"Casco boliche inflado (crown_hair/head={crown_rx_ratio:.2f} > 1.44).")
        for si in range(1, 7):
            jump = (slices[si] - slices[si + 1]) / max(hrx, 1e-4)
            if jump > max_ledge:
                max_ledge = jump
        if max_ledge > 0.34:
            p2 -= 6; r2.append(f"HOMBRES/RAÍCES CUADRADAS en el pelo (salto lateral={max_ledge:.2f}×head_rx > 0.34).")
        elif max_ledge > 0.26:
            p2 -= 2; r2.append(f"Transición superior de raíces un poco angulosa (salto={max_ledge:.2f}×head_rx).")
    add_p("2. Silueta de Cabello (0 Casco)", p2, 12, f"crown={crown_rx_ratio:.2f}x, ledge={max_ledge:.2f}x", " ".join(r2))

    # 3. Hero Contrapposto Sleeve Clearance (12)
    poke_bins, worst_mm = _check_hero_sleeve_poke(gltf, bin_data, max_y)
    p3 = max(0, 12 - poke_bins * 4)
    r3 = f"DEFECTO CRÍTICO: PIEL ATRAVESANDO MANGAS en pose heroica ({poke_bins} bins, +{worst_mm:.2f}mm)." if poke_bins else ""
    add_p("3. Mangas 0-Clip Pose Heroica", p3, 12, f"poke_bins={poke_bins}, worst={worst_mm:.2f}mm", r3)

    # 4. Anatomy, Silhouette & Gender Rule (10)
    p4, r4 = 10, []
    if not gates["GATE_SILHOUETTE_SYMMETRY"][0]:
        p4 -= 3; r4.append("Asimetría bilateral fuera de tolerancia.")
    if is_male:
        stk = by_mat_pos.get("Mat_Legwear_Stockings", [])
        top_leg_n = (max(v[1] for v in stk) - min_y) / H if stk else 0.0
        if top_leg_n < 0.44:
            p4 -= 6; r4.append(f"Personaje masculino con muslos desnudos tipo medias (top={top_leg_n:.3f}H < 0.44H) — ¡necesita pantalones!")
    else:
        body = by_mat_pos.get("Mat_Body_AnimeSkin", [])
        w_xs = [abs(v[0]) for v in body if 0.59 * H <= v[1] - min_y <= 0.64 * H]
        h_xs = [abs(v[0]) for v in body if 0.49 * H <= v[1] - min_y <= 0.54 * H]
        if w_xs and h_xs and max(w_xs) > max(h_xs) * 0.90:
            p4 -= 3; r4.append("Cintura sin silueta reloj de arena HoYoverse.")
    add_p("4. Anatomía y Regla Género", p4, 10, f"arch={arch}", " ".join(r4))

    # 5. Stratified Triangle Budget vs 38-PMX Bible (10)
    p5, r5 = 10, []
    c_pct = 100.0 * role_tris["cloth_hw"] / tot_t
    h_pct = 100.0 * role_tris["hair"] / tot_t
    f_pct = 100.0 * role_tris["face_eye"] / tot_t
    s_pct = 100.0 * role_tris["skin"] / tot_t
    if not gates["GATE_LOD0_BUDGET"][0]:
        p5 -= 4; r5.append(f"Presupuesto total fuera de [35k..55k] ({tot_t}).")
    if c_pct < 38.0:
        p5 -= 2; r5.append(f"Ropa+HW sub-detallada ({c_pct:.1f}% < 38%).")
    if h_pct < 10.0:
        p5 -= 2; r5.append(f"Cabello pobre en geometría ({h_pct:.1f}% < 10%).")
    if s_pct > 28.0:
        p5 -= 2; r5.append(f"Demasiada piel sin culling ({s_pct:.1f}% > 28%).")
    add_p("5. Presupuesto 38-PMX Bible", p5, 10, f"cloth={c_pct:.1f}%, hair={h_pct:.1f}%, face={f_pct:.1f}%, skin={s_pct:.1f}%", " ".join(r5))

    # 6. Multi-layer Tailoring & Stratum-4 Rigid Hardware (10)
    p6, r6 = 10, []
    if layer_cnt < 3:
        p6 -= 2; r6.append(f"Pocas capas textiles ({layer_cnt} < 3).")
    if metal_cnt < 2:
        p6 -= 2; r6.append(f"Faltan herrajes metálicos ({metal_cnt} < 2).")
    if gem_cnt < 1:
        p6 -= 2; r6.append("Sin gemas emisivas focales (Visión/broche/tiara).")
    if not gates["GATE_DIFF_SKINNING"][0]:
        p6 -= 4; r6.append("Herrajes rígidos deformándose como goma (violación skinning 1.0).")
    add_p("6. Sastrería y Herrajes", p6, 10, f"layers={layer_cnt}, metal={metal_cnt}, gems={gem_cnt}, lining={lining_cnt}", " ".join(r6))

    # 7. 7-Part Eye Rig, Oral Box, Expressions, Embedded 16-bit Face SDF & DNA Channels (10)
    p7, r7 = 10, []
    if not gates["GATE_ORAL_7EYE"][0]:
        p7 -= 4; r7.append("Aparato ocular 7 piezas / caja bucal incompleto.")
    if not gates["GATE_VRM_EXPRESSIONS"][0]:
        p7 -= 3; r7.append("Expresiones VRM 1.0 incompletas.")
    imgs = gltf.get("images", [])
    has_sdf = len(imgs) >= 2 and imgs[1].get("name") == "CelestiaFaceSDF"
    if not has_sdf:
        p7 -= 3; r7.append("Sin mapa Face SDF lineal 16-bit embebido en images[1].")
    dna_mats = [m for m in mats if (m.get("extras") or {}).get("celestiaDna")]
    has_dna_ch = len(imgs) >= 4 and imgs[2].get("name") == "CelestiaILM" and imgs[3].get("name") == "CelestiaNormal"
    if dna_mats and (not has_dna_ch or not gates.get("GATE_DNA_MULTICHANNEL", (True, ""))[0]):
        p7 -= 2; r7.append("Canales DNA multi-textura (ILM RGBA8 / Normal RGB8) incompletos o planos.")
    add_p("7. Ojos 7p / SDF16 / DNA", p7, 10, f"sdf16={has_sdf}, dna_mats={len(dna_mats)}, dna_ch={has_dna_ch}", " ".join(r7))

    # 8. OKLab Colorimetry & Hero PNG Pixel Audit (8)
    p8, r8 = 8, []
    if not gates["GATE_NO_BLACK_OUTLINE"][0]:
        p8 -= 3; r8.append("Outline #000000 puro detectado (prohibido en HoYoverse).")
    px_note = "no_png"
    if hero_png and hero_png.exists():
        dec = _decode_png_rgb_bytes(hero_png)
        if dec:
            pw, ph, pbuf = dec
            # Sample pixels that differ from studio pearl background
            lums = []
            port_lums = []
            for py in range(16, ph - 16, 4):
                for px in range(0, pw, 4):
                    si = (py * pw + px) * 3
                    r, g, b = pbuf[si], pbuf[si + 1], pbuf[si + 2]
                    if r > 215 and g > 218 and b > 226 and abs(r - g) < 12:
                        continue
                    lm = 0.299 * r + 0.587 * g + 0.114 * b
                    lums.append(lm)
                    if px >= pw // 2:
                        port_lums.append(lm)
            if len(lums) >= 200:
                lums.sort()
                port_lums.sort()
                dr = lums[int(len(lums) * 0.95)] - lums[int(len(lums) * 0.05)]
                mean_l = sum(lums) / len(lums)
                std_l = math.sqrt(sum((x - mean_l) ** 2 for x in lums) / len(lums))
                p05_port = port_lums[int(len(port_lums) * 0.05)] if port_lums else 255.0
                px_note = f"std={std_l:.1f}, dr={dr:.0f}, port_p05={p05_port:.0f}"
                if std_l < 32.0:
                    p8 -= 2; r8.append(f"Render plano/lavado (std lum={std_l:.1f} < 32).")
                if dr < 105.0:
                    p8 -= 2; r8.append(f"Rango dinámico pobre ({dr:.0f} < 105).")
                if p05_port > 105.0:
                    p8 -= 1; r8.append(f"Retrato sin negros/pestañas nítidos (p05={p05_port:.0f} > 105).")
    add_p("8. Color OKLab & Contraste PNG", p8, 8, px_note, " ".join(r8))

    # 9. Topology 2-Manifold, UV Atlas & Gate 20 DNA (8)
    p9, r9 = 8, []
    for gnm, pen, msg in (
        ("GATE_DEGEN_TRIS", 2, "Triángulos degenerados detectados."),
        ("GATE_2MANIFOLD", 2, "Aristas non-manifold detectadas."),
        ("GATE_UNIT_NORMALS", 1, "Normales no unitarias."),
        ("GATE_UV_ATLAS_PACKED", 2, "Solapamiento o UV fuera de [0,1]."),
        ("GATE_UV_STRETCH_L2", 1, "Padding UV <8px o ratio facial <2x."),
        ("GATE_DNA_MULTICHANNEL", 1, "Gate 20 DNA multi-canal falló."),
    ):
        if gnm in gates and not gates[gnm][0]:
            p9 -= pen; r9.append(msg)
    add_p("9. Topología & Atlas UV", p9, 8, "6 gates (incl. G20 DNA)", " ".join(r9))

    # 10. Rigging VRM 1.0, SpringBones & ROM 6-Pose (8)
    p10, r10 = 8, []
    for gnm, pen, msg in (
        ("GATE_SKIN_WEIGHTS", 2, "Pesos de skinning sin normalizar."),
        ("GATE_VRM1_SCHEMA", 1, "Esquema VRM 1.0 incompleto."),
        ("GATE_SPRING_CHAINS", 1, "Menos de 4 cadenas SpringBone."),
        ("GATE_HUMANOID_52", 2, "Menos de 52 humanBones VRM 1.0."),
        ("GATE_ROM_6POSE", 2, "Vértices explotados en ROM 6-pose."),
    ):
        if not gates[gnm][0]:
            p10 -= pen; r10.append(msg)
    add_p("10. Rig VRM1 & ROM 6-Pose", p10, 8, "5 gates", " ".join(r10))

    total = sum(p["pts"] for p in pillars)
    return total, pillars


def _verdict(score: int) -> str:
    if score < 55:
        return "VEREDICTO: BASURA INACEPTABLE"
    if score < 75:
        return "VEREDICTO: PROTOTIPO AMATEUR (NO PUBLICABLE)"
    if score < 85:
        return "VEREDICTO: INDIE DECENTE (LEJOS DE HOYOVERSE AAA)"
    if score < 93:
        return "VEREDICTO: ESTUDIO AA+ (MUY CERCA DE HOYOVERSE AAA)"
    return "VEREDICTO: OBRA DE ARTE HOYOVERSE TRIPLE AAA"


def main() -> None:
    ap = argparse.ArgumentParser(description="Merciless Triple-AAA HoYoverse Critic Bot")
    ap.add_argument("--vrm", type=Path, required=True)
    ap.add_argument("--hero-png", type=Path, default=None)
    ap.add_argument("--archetype", type=str, default="auto")
    ap.add_argument("--min-score", type=int, default=85)
    args = ap.parse_args()

    score, pillars = evaluate_critic(args.vrm, args.hero_png, args.archetype)
    print(f"\n=== AAA CRITIC BOT: {args.vrm.name} ===")
    for p in pillars:
        tag = "OK " if p["pts"] == p["max"] else ("WRN" if p["pts"] >= p["max"] - 2 else "BAD")
        print(f"  [{tag}] {p['name']:30s} {p['pts']:2d}/{p['max']:2d}  ({p['note']})")
        if p["roast"]:
            print(f"        -> {p['roast']}")
    print(f"SCORE TOTAL: {score}/100  |  {_verdict(score)}")
    worst = sorted([p for p in pillars if p["roast"]], key=lambda x: x["pts"] - x["max"])[:5]
    if worst:
        print("LO MÁS FLOJO — CORREGIR YA:")
        for i, p in enumerate(worst, 1):
            print(f"  {i}. [-{p['max'] - p['pts']} pts] {p['name']}: {p['roast']}")
    sys.exit(0 if score >= args.min_score else 1)


if __name__ == "__main__":
    main()
