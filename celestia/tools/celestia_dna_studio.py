#!/usr/bin/env python3
"""celestia_dna_studio.py — Unified Nano Banana Fabric DNA & Eye DNA Extractor + .cdna Compiler.

1. Decomposes new Nano Banana fabric sheets into 7 calibrated Non-Color channels +
   `_shader_contract.json` using `hoyo-fabric-dna/server/pattern_dna_engine.py`.
2. Reuses the 5 existing verified HoYo Fabric DNA v3.0 bundles.
3. Decomposes Nano Banana anime jewel iris sheets into 5 calibrated Non-Color channels
   (`value`, `caustic`, `limbal_ink`, `height`, `ilm`) + `_eye_contract.json`,
   suppressing accidental upper-hemisphere baked white catchlights so 3D L4 catchlights pop.
4. Compiles all 7 Fabric DNA + 3 Eye DNA into the deterministic, O(1)-loadable binary pack
   `celestia/data/celestia_dna_pack.cdna` (~1.1 MB, CRC32 verified).
5. Emits `celestia/re/dna_extraction_report.json` and an inspection sheet PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CELESTIA_DIR = REPO_ROOT / "celestia"
FABRIC_DNA_SERVER = Path("/home/antigravity/nuhennigsn-coder/hoyo-fabric-dna/server")
FABRIC_BUNDLES_ROOT = Path("/home/antigravity/nuhennigsn-coder/hoyo-fabric-dna/assets/bundles")

if str(FABRIC_DNA_SERVER) not in sys.path:
    sys.path.insert(0, str(FABRIC_DNA_SERVER))

import pattern_dna_engine as pde  # type: ignore

OUT_CDNA = CELESTIA_DIR / "data" / "celestia_dna_pack.cdna"
OUT_REPORT = CELESTIA_DIR / "re" / "dna_extraction_report.json"

TILE_SZ = 128

FABRIC_CLASS_ID = {
    "silk_satin": 0,
    "velvet_matte": 1,
    "brocade_gold": 2,
    "lace_sheer": 3,
    "leather_gloss": 4,
    "knit_wool": 5,
    "cyber_tech": 6,
    "organza_iridescent": 7,
}


def _save_gray(arr01: np.ndarray, path: Path) -> None:
    u8 = np.clip(arr01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="L").save(path)


def _save_rgba(arr01: np.ndarray, path: Path) -> None:
    u8 = np.clip(arr01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="RGBA").save(path)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resample_gray(path: Path, sz: int = TILE_SZ) -> np.ndarray:
    img = Image.open(path).convert("L").resize((sz, sz), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _resample_rgba(path: Path, sz: int = TILE_SZ) -> np.ndarray:
    img = Image.open(path).convert("RGBA").resize((sz, sz), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _resample_rgb(path: Path, sz: int = TILE_SZ) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def decompose_eye_dna(input_path: Path, out_dir: Path, name: str) -> dict:
    """Decompose a Nano Banana monochrome circular iris sheet into 5 Non-Color DNA channels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(input_path).convert("RGB")
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    h, w = lum.shape
    mask_nz = lum > 0.06
    ys, xs = np.nonzero(mask_nz)
    if xs.size < 100:
        raise ValueError(f"Eye DNA image {input_path} has insufficient iris pixels")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half = 0.5 * max(x1 - x0, y1 - y0) * 1.03  # 3% margin -> iris fills ~94% of UV

    crop_x0 = int(round(cx - half))
    crop_y0 = int(round(cy - half))
    crop_sz = max(64, int(round(half * 2.0)))

    canvas = Image.new("L", (crop_sz, crop_sz), 0)
    lum_u8 = Image.fromarray(np.clip(lum * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L")
    src_x0 = max(0, crop_x0)
    src_y0 = max(0, crop_y0)
    src_x1 = min(w, crop_x0 + crop_sz)
    src_y1 = min(h, crop_y0 + crop_sz)
    patch = lum_u8.crop((src_x0, src_y0, src_x1, src_y1))
    canvas.paste(patch, (src_x0 - crop_x0, src_y0 - crop_y0))
    canvas = canvas.resize((512, 512), Image.Resampling.LANCZOS)

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    nx = (xx + 0.5) / 512.0 * 2.0 - 1.0
    ny = (yy + 0.5) / 512.0 * 2.0 - 1.0  # -1 = top, +1 = bottom
    rad = np.sqrt(nx * nx + ny * ny)
    iris_mask = 1.0 - _smoothstep(0.91, 0.96, rad)

    # Anti-catchlight filter in upper hemisphere: replace accidental bright blobs > 0.92 with local median
    med_img = canvas.filter(ImageFilter.MedianFilter(size=15))
    med = np.asarray(med_img, dtype=np.float32) / 255.0
    upper_zone = (ny < 0.04) & (rad < 0.88)
    upper_blob_mask = upper_zone & (arr > 0.92)
    upper_blob_ratio = float(upper_blob_mask.sum()) / float(max(1, upper_zone.sum()))
    arr_clean = np.where(upper_blob_mask, med, arr)

    # Normalize iris value to [0..1] inside iris mask
    inside = rad < 0.88
    lo = float(np.percentile(arr_clean[inside], 2))
    hi = float(np.percentile(arr_clean[inside], 99))
    val = np.clip((arr_clean - lo) / max(0.05, hi - lo), 0.0, 1.0) * iris_mask

    # Lower caustic crescent energy (for _EyeAlwaysLit & crystal bottom glow)
    lower_w = _smoothstep(-0.10, 0.45, ny)
    ring_w = _smoothstep(0.24, 0.42, rad) * (1.0 - _smoothstep(0.76, 0.89, rad))
    caustic = np.clip((val - 0.36) / 0.56, 0.0, 1.0) * ring_w * (0.20 + 0.80 * lower_w)
    # Enhance upper star/lotus/diamond collarette facets gently
    collarette = _smoothstep(0.18, 0.30, rad) * (1.0 - _smoothstep(0.42, 0.58, rad)) * np.clip(val - 0.42, 0.0, 1.0) * 0.65
    caustic = np.clip(np.maximum(caustic, collarette), 0.0, 1.0) * iris_mask

    # Limbal dark outer ring + DoG radial crypt ink
    blur_s = np.asarray(Image.fromarray(np.clip(val * 255.0, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    blur_l = np.asarray(Image.fromarray(np.clip(val * 255.0, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(4.2)), dtype=np.float32) / 255.0
    dog_dark = np.clip((blur_l - blur_s) * 2.4, 0.0, 1.0)
    limbal_ring = _smoothstep(0.77, 0.89, rad) * iris_mask * (0.68 + 0.32 * (1.0 - val))
    # Subtle pupil border ring (without crushing center totally black)
    pupil_edge = np.exp(-((rad - 0.21) / 0.055) ** 2) * 0.30
    limbal_ink = np.clip(np.maximum(limbal_ring, dog_dark * 0.65 + pupil_edge), 0.0, 1.0) * iris_mask

    # Concave radial dish height map (1 at center rim? No: inverted dome depth, 0.0 at deepest center, 1.0 at limbal rim)
    concave_base = np.clip(rad * rad, 0.0, 1.0)
    height = np.clip(concave_base * 0.82 + val * 0.18, 0.0, 1.0) * iris_mask

    # Facet glitter channel
    glitter = np.clip((val - 0.72) / 0.28, 0.0, 1.0) * ring_w * iris_mask

    ilm = np.stack([caustic, iris_mask, glitter, np.clip(limbal_ink, 0.0, 1.0)], axis=-1)

    p_val = out_dir / f"{name}_iris_value.png"
    p_cau = out_dir / f"{name}_iris_caustic.png"
    p_lim = out_dir / f"{name}_iris_limbal_ink.png"
    p_hgt = out_dir / f"{name}_iris_height.png"
    p_ilm = out_dir / f"{name}_iris_ilm.png"

    _save_gray(val, p_val)
    _save_gray(caustic, p_cau)
    _save_gray(limbal_ink, p_lim)
    _save_gray(height, p_hgt)
    _save_rgba(ilm, p_ilm)

    # Quantitative QA metrics
    dyn_range = float((np.percentile(val[inside], 98) - np.percentile(val[inside], 2)) * 255.0)
    circular_fill = float(iris_mask.mean())
    limbal_zone = (rad >= 0.80) & (rad <= 0.90)
    limbal_dark_edge = float(val[limbal_zone].mean())
    lower_c_mean = float(caustic[(ny > 0.25) & inside].mean())
    upper_c_mean = float(caustic[(ny < -0.25) & inside].mean())
    qa_pass = (
        dyn_range >= 75.0
        and circular_fill >= 0.55
        and limbal_dark_edge <= 0.55
        and lower_c_mean > upper_c_mean
        and upper_blob_ratio < 0.04
    )
    contract = {
        "name": name,
        "source": str(input_path),
        "channels": {
            "value": p_val.name,
            "caustic": p_cau.name,
            "limbal_ink": p_lim.name,
            "height": p_hgt.name,
            "ilm": p_ilm.name,
        },
        "colorspace": "Non-Color",
        "qa": {
            "qa_pass": qa_pass,
            "dynamic_range_255": round(dyn_range, 2),
            "circular_fill_ratio": round(circular_fill, 3),
            "limbal_dark_edge": round(limbal_dark_edge, 3),
            "lower_caustic_mean": round(lower_c_mean, 4),
            "upper_caustic_mean": round(upper_c_mean, 4),
            "upper_white_blob_ratio": round(upper_blob_ratio, 4),
        },
    }
    (out_dir / f"{name}_eye_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return {
        "name": name,
        "dir": out_dir,
        "files": {"val": p_val, "cau": p_cau, "lim": p_lim, "hgt": p_hgt, "ilm": p_ilm},
        "contract": contract,
        "raw_crop": canvas,
    }


def _recolor_fabric_preview(bundle_dir: Path, prefix: str, shadow_rgb, mid_rgb, high_rgb, ink_rgb, gold_rgb, fabric_class: str, sz: int = 192) -> Image.Image:
    val = _resample_gray(bundle_dir / f"{prefix}_neutral_value.png", sz).astype(np.float32) / 255.0
    ink_rgba = _resample_rgba(bundle_dir / f"{prefix}_ink_lineart.png", sz).astype(np.float32) / 255.0
    ink = ink_rgba[..., 3]
    ilm = _resample_rgba(bundle_dir / f"{prefix}_ilm_mask.png", sz).astype(np.float32) / 255.0
    sh = np.array(shadow_rgb, dtype=np.float32)
    md = np.array(mid_rgb, dtype=np.float32)
    hi = np.array(high_rgb, dtype=np.float32)
    ik = np.array(ink_rgb, dtype=np.float32)
    gd = np.array(gold_rgb, dtype=np.float32)

    low_t = np.clip(val * 2.0, 0.0, 1.0)[..., None]
    hi_t = np.clip((val - 0.5) * 2.0, 0.0, 1.0)[..., None]
    rgb = np.where(val[..., None] < 0.5, sh * (1.0 - low_t) + md * low_t, md * (1.0 - hi_t) + hi * hi_t)
    if fabric_class in ("brocade_gold", "lace_sheer"):
        met = _smoothstep(0.42, 0.72, ilm[..., 2])[..., None]
        rgb = rgb * (1.0 - met) + gd * met
    iw = (ink * 0.48)[..., None]
    rgb = rgb * (1.0 - iw) + ik * iw
    return Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), mode="RGB")


def _recolor_eye_preview(eye_info: dict, top_rgb, bot_rgb, sz: int = 192) -> Image.Image:
    val = _resample_gray(eye_info["files"]["val"], sz).astype(np.float32) / 255.0
    cau = _resample_gray(eye_info["files"]["cau"], sz).astype(np.float32) / 255.0
    lim = _resample_gray(eye_info["files"]["lim"], sz).astype(np.float32) / 255.0
    yy = np.linspace(0.0, 1.0, sz, dtype=np.float32)[:, None]
    top = np.array(top_rgb, dtype=np.float32)
    bot = np.array(bot_rgb, dtype=np.float32)
    base = top * (1.0 - yy[..., None]) + bot * yy[..., None]
    rgb = base * (0.48 + 0.85 * val[..., None])
    rgb += np.array([62.0, 74.0, 88.0], dtype=np.float32) * cau[..., None]
    rgb *= (1.0 - 0.68 * lim[..., None])
    # Geometric circle mask (avoids PIL LANCZOS alpha-premultiplication artifacts on RGBA ILM)
    gy, gx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    rn = np.sqrt(((gx + 0.5) / sz * 2.0 - 1.0) ** 2 + ((gy + 0.5) / sz * 2.0 - 1.0) ** 2)
    mask = (1.0 - _smoothstep(0.91, 0.96, rn))[..., None]
    bg = np.array([232.0, 236.0, 244.0], dtype=np.float32)
    out = bg * (1.0 - mask) + np.clip(rgb, 0.0, 255.0) * mask
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), mode="RGB")


def build_pack_and_report(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decompose the 2 NEW Nano Banana fabric DNA sheets
    new_fabrics = []
    if args.sumeru_raw:
        res_sumeru = pde.decompose_pattern_dna(
            input_path=str(args.sumeru_raw),
            out_dir=str(work_dir / "dendro_botanical"),
            name="dendro_botanical",
            mode="brocade",
            fabric_class="brocade_gold",
            blend_u=True,
            blend_v=True,
            alpha_from_dark=False,
            upscale=1,
        )
        assert res_sumeru["qa"]["qa_pass"], f"dendro_botanical QA failed: {res_sumeru['qa']}"
        new_fabrics.append(("dendro_botanical", work_dir / "dendro_botanical", "dendro_botanical", "brocade_gold", 2, 2, 0.30))

    if args.hydro_raw:
        res_hydro = pde.decompose_pattern_dna(
            input_path=str(args.hydro_raw),
            out_dir=str(work_dir / "hydro_wave_silk"),
            name="hydro_wave_silk",
            mode="brocade",
            fabric_class="silk_satin",
            blend_u=True,
            blend_v=True,
            alpha_from_dark=False,
            upscale=1,
        )
        assert res_hydro["qa"]["qa_pass"], f"hydro_wave_silk QA failed: {res_hydro['qa']}"
        new_fabrics.append(("hydro_wave_silk", work_dir / "hydro_wave_silk", "hydro_wave_silk", "silk_satin", 2, 2, 0.24))

    # 7 ordered Fabric DNA slots (IDs 1..7 in celc.c)
    fabric_specs = [
        ("celestial_brocade", FABRIC_BUNDLES_ROOT / "celestial_brocade", "celestial", "brocade_gold", 2, 2, 0.28),
        ("inazuma_brocade", FABRIC_BUNDLES_ROOT / "test_inazuma_brocade_gold", "inazuma_brocade_gold", "brocade_gold", 2, 2, 0.28),
        ("amphoreus_silk", FABRIC_BUNDLES_ROOT / "test_amphoreus_flow_silk", "amphoreus_flow_silk", "silk_satin", 1, 1, 0.22),
        ("baroque_brocade", FABRIC_BUNDLES_ROOT / "baroque_atlas" / "baroque_brocade", "baroque_brocade", "brocade_gold", 2, 2, 0.28),
        ("gothic_lace", FABRIC_BUNDLES_ROOT / "test_gothic_lace_sheer", "gothic_lace_sheer", "lace_sheer", 3, 1, 0.22),
    ] + new_fabrics

    # 2. Decompose the 3 NEW Nano Banana Eye DNA iris sheets (IDs 1..3 in celc.c)
    eye_specs = [
        ("celestial_star", Path(args.eye_star)),
        ("dendro_lotus", Path(args.eye_lotus)),
        ("electro_diamond", Path(args.eye_electro)),
    ]
    eye_infos = []
    for ename, epath in eye_specs:
        info = decompose_eye_dna(epath, work_dir / f"eye_{ename}", ename)
        assert info["contract"]["qa"]["qa_pass"], f"Eye DNA QA failed for {ename}: {info['contract']['qa']}"
        eye_infos.append(info)

    # 3. Compile deterministic binary pack celestia_dna_pack.cdna
    fabric_meta_blob = bytearray()
    fabric_pix_blob = bytearray()
    fabric_report = []

    for fname, bdir, prefix, fclass, rep_u, rep_v, norm_str in fabric_specs:
        contract_p = bdir / f"{prefix}_shader_contract.json"
        contract = json.loads(contract_p.read_text(encoding="utf-8")) if contract_p.exists() else {}
        sdef = contract.get("shader_defaults", {})
        ink_w = float(sdef.get("ink_weight", 0.45))
        metal_w = float(sdef.get("metallic_strength", 0.85 if fclass == "brocade_gold" else 0.0))
        sheen_w = float(sdef.get("sheen_intensity", 0.78 if fclass == "silk_satin" else 0.45))
        cid = FABRIC_CLASS_ID.get(fclass, 2)

        val = _resample_gray(bdir / f"{prefix}_neutral_value.png", TILE_SZ)
        ink_rgba = _resample_rgba(bdir / f"{prefix}_ink_lineart.png", TILE_SZ)
        ink = ink_rgba[..., 3]
        ilm = _resample_rgba(bdir / f"{prefix}_ilm_mask.png", TILE_SZ)
        nrm = _resample_rgb(bdir / f"{prefix}_normal_gl.png", TILE_SZ)

        # Soften normal XY around 128 per HoYo Lab 10-12 rule (zero harsh canvas noise)
        nx_f = (nrm[..., 0].astype(np.float32) - 128.0) * min(0.35, norm_str) + 128.0
        ny_f = (nrm[..., 1].astype(np.float32) - 128.0) * min(0.35, norm_str) + 128.0
        nx_u8 = np.clip(nx_f + 0.5, 0, 255).astype(np.uint8)
        ny_u8 = np.clip(ny_f + 0.5, 0, 255).astype(np.uint8)

        # Pack [val, ink, ilm_r, ilm_g, ilm_b, ilm_a, nx, ny] (8 bytes/pixel)
        packed = np.stack([val, ink, ilm[..., 0], ilm[..., 1], ilm[..., 2], ilm[..., 3], nx_u8, ny_u8], axis=-1)
        fabric_pix_blob.extend(packed.tobytes())

        name_b = fname.encode("ascii")[:31].ljust(32, b"\x00")
        fabric_meta_blob.extend(
            struct.pack(
                "<32sBBBBffffIII",
                name_b, cid, rep_u, rep_v, 0,
                ink_w, metal_w, sheen_w, norm_str,
                0, 0, 0,
            )
        )
        fabric_report.append({
            "id": len(fabric_report) + 1,
            "name": fname,
            "fabric_class": fclass,
            "uv_repeat": [rep_u, rep_v],
            "ink_weight": round(ink_w, 3),
            "metal_weight": round(metal_w, 3),
            "sheen_weight": round(sheen_w, 3),
            "normal_strength": round(norm_str, 3),
            "qa": contract.get("qa", {}),
        })

    eye_meta_blob = bytearray()
    eye_pix_blob = bytearray()
    eye_report = []
    for ei in eye_infos:
        ename = ei["name"]
        val = _resample_gray(ei["files"]["val"], TILE_SZ)
        cau = _resample_gray(ei["files"]["cau"], TILE_SZ)
        lim = _resample_gray(ei["files"]["lim"], TILE_SZ)
        hgt = _resample_gray(ei["files"]["hgt"], TILE_SZ)
        packed = np.stack([val, cau, lim, hgt], axis=-1)  # 4 bytes/pixel
        eye_pix_blob.extend(packed.tobytes())
        name_b = ename.encode("ascii")[:23].ljust(24, b"\x00")
        eye_meta_blob.extend(struct.pack("<24sff", name_b, 1.0, 1.0))
        eye_report.append({
            "id": len(eye_report) + 1,
            "name": ename,
            "qa": ei["contract"]["qa"],
        })

    payload = bytes(fabric_meta_blob) + bytes(fabric_pix_blob) + bytes(eye_meta_blob) + bytes(eye_pix_blob)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<4sIIIIIII",
        b"CDNA", 1, TILE_SZ, len(fabric_specs), len(eye_infos), crc, 0, 0,
    )
    OUT_CDNA.parent.mkdir(parents=True, exist_ok=True)
    OUT_CDNA.write_bytes(header + payload)

    report = {
        "version": "2.1",
        "pack_file": str(OUT_CDNA.relative_to(REPO_ROOT)),
        "pack_bytes": len(header) + len(payload),
        "crc32": f"0x{crc:08X}",
        "tile_size": TILE_SZ,
        "fabric_dna_count": len(fabric_specs),
        "eye_dna_count": len(eye_infos),
        "fabrics": fabric_report,
        "eyes": eye_report,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 4. Build visual extraction & instant Tri-Tone recolor proof sheet
    if args.sheet:
        sheet = Image.new("RGB", (1024, 680), (22, 25, 34))
        dr = ImageDraw.Draw(sheet)
        dr.text((18, 12), "CELESTIA v2.1 - NANO BANANA FABRIC DNA & EYE DNA EXTRACTION SHEET", fill=(242, 201, 107))

        # Row 1: 2 new Fabric DNA bundles + 3 Tri-Tone recolors each
        row1_specs = [
            ("dendro_botanical", work_dir / "dendro_botanical", "dendro_botanical", "brocade_gold"),
            ("hydro_wave_silk", work_dir / "hydro_wave_silk", "hydro_wave_silk", "silk_satin"),
        ]
        # Only draw present new fabrics
        for ri, (fname, bdir, pref, fc) in enumerate([r for r in row1_specs if r[1].exists()]):
            y0 = 38 + ri * 204
            val_img = Image.open(bdir / f"{pref}_neutral_value.png").convert("RGB").resize((168, 168), Image.Resampling.LANCZOS)
            ilm_img = Image.open(bdir / f"{pref}_ilm_mask.png").convert("RGB").resize((168, 168), Image.Resampling.LANCZOS)
            nrm_img = Image.open(bdir / f"{pref}_normal_gl.png").convert("RGB").resize((168, 168), Image.Resampling.LANCZOS)
            rec1 = _recolor_fabric_preview(bdir, pref, (20, 56, 36), (46, 118, 72), (126, 208, 146), (12, 28, 18), (244, 196, 101), fc, 168)
            rec2 = _recolor_fabric_preview(bdir, pref, (18, 30, 62), (44, 102, 198), (132, 198, 252), (10, 18, 36), (242, 208, 132), fc, 168)
            tiles = [("Value", val_img), ("ILM", ilm_img), ("Normal", nrm_img), ("Recolor A", rec1), ("Recolor B", rec2)]
            for ci, (lbl, im) in enumerate(tiles):
                x0 = 18 + ci * 198
                sheet.paste(im, (x0, y0))
                dr.text((x0 + 4, y0 + 172), f"{fname} | {lbl}", fill=(210, 218, 232))

        # Row 3: 3 Eye DNA raw -> caustic -> limbal -> Tri-Tone recolored preview
        y_eye = 452
        eye_pals = [
            ((18, 61, 122), (108, 229, 255)),
            ((22, 92, 58), (128, 248, 168)),
            ((48, 22, 92), (192, 124, 255)),
        ]
        for ei_idx, ei in enumerate(eye_infos):
            bx = 18 + ei_idx * 334
            raw_im = ei["raw_crop"].convert("RGB").resize((98, 98), Image.Resampling.LANCZOS)
            cau_im = Image.open(ei["files"]["cau"]).convert("RGB").resize((98, 98), Image.Resampling.LANCZOS)
            rec_im = _recolor_eye_preview(ei, eye_pals[ei_idx][0], eye_pals[ei_idx][1], 118)
            sheet.paste(raw_im, (bx, y_eye))
            sheet.paste(cau_im, (bx + 104, y_eye))
            sheet.paste(rec_im, (bx + 208, y_eye - 10))
            dr.text((bx, y_eye + 106), f"EYE: {ei['name']} (raw | caustic | recolor)", fill=(160, 224, 255))
            qa = ei["contract"]["qa"]
            dr.text((bx, y_eye + 122), f"dr={qa['dynamic_range_255']} blob={qa['upper_white_blob_ratio']} ok={qa['qa_pass']}", fill=(160, 232, 170))

        sheet_p = Path(args.sheet)
        sheet_p.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(sheet_p)
        print(f"[DNA-SHEET] Saved -> {sheet_p}")

    print(
        f"[CELESTIA DNA OK] Packed {len(fabric_specs)} fabric + {len(eye_infos)} eye DNA -> "
        f"{OUT_CDNA} ({len(header) + len(payload)} bytes, crc32=0x{crc:08X})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Nano Banana Fabric + Eye DNA Extractor & .cdna Compiler")
    ap.add_argument("--work-dir", default="/tmp/celestia_dna_work")
    ap.add_argument("--sumeru-raw", required=True)
    ap.add_argument("--hydro-raw", required=True)
    ap.add_argument("--eye-star", required=True)
    ap.add_argument("--eye-lotus", required=True)
    ap.add_argument("--eye-electro", required=True)
    ap.add_argument("--sheet", default="")
    args = ap.parse_args()
    build_pack_and_report(args)


if __name__ == "__main__":
    main()
