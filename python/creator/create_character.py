"""1-Click Genshin / HoYoverse Character Creator (`create_character.py`).

Lets humans or AI agents spin up a ready-to-use `.vlad` character in one command:
- Picks one of the 5 canonical Genshin archetypes (`tall_female`, `medium_female`,
  `short_female`, `tall_male`, `medium_male`) with exact real-scale height.
- Applies a curated Genshin Element/Style Tri-Tone palette (`pyro_crimson`, `hydro_azure`,
  `anemo_mint`, `electro_violet`, `cryo_ice`, `geo_gold`, `dendro_emerald`, `sakura_pastel`,
  `gothic_noir`).
- Automatically bakes a fresh 16-bit linear Face SDF via `blood/sdf-baker` and embeds it
  into the `.vlad` `TXTR` chunk.
- Optionally clones & restyles an existing base `.vlad` (`--base`) or builds a clean
  procedural starter silhouette (Body + Head + Hair strands) ready for kitbashing.
- Runs `blood/vlad-audit` automatically and prints a holistic JSON summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "blender_bridge"))
from vlad_codec import (
    VladDocument,
    VladMesh,
    VladTexture,
    compute_smooth_normals,
    read_vlad,
    write_vlad,
)

BLOOD_BIN = Path(os.environ.get("BLOOD_BIN", str(Path.home() / ".blood" / "blood")))

ARCHETYPE_HEIGHTS = {
    "tall_female": 1.68,
    "medium_female": 1.58,
    "short_female": 1.35,
    "tall_male": 1.80,
    "medium_male": 1.66,
}

GENSHIN_PALETTES: dict[str, dict[str, Any]] = {
    "pyro_crimson": {
        "lit_hex": "#FFE6DC",
        "sss_hex": "#F05A48",
        "shadow_hex": "#A85E6C",
        "outline_color": [0.22, 0.08, 0.10, 1.0],
        "angel_ring_intensity": 0.78,
    },
    "hydro_azure": {
        "lit_hex": "#E6F4FF",
        "sss_hex": "#5BA8E6",
        "shadow_hex": "#6E82B8",
        "outline_color": [0.09, 0.13, 0.24, 1.0],
        "angel_ring_intensity": 0.85,
    },
    "anemo_mint": {
        "lit_hex": "#E8FFF6",
        "sss_hex": "#5CD6B2",
        "shadow_hex": "#6B9E9A",
        "outline_color": [0.09, 0.18, 0.18, 1.0],
        "angel_ring_intensity": 0.75,
    },
    "electro_violet": {
        "lit_hex": "#F4EAFF",
        "sss_hex": "#A86BF0",
        "shadow_hex": "#7D68A8",
        "outline_color": [0.16, 0.09, 0.22, 1.0],
        "angel_ring_intensity": 0.82,
    },
    "cryo_ice": {
        "lit_hex": "#F0FAFF",
        "sss_hex": "#8ED6F5",
        "shadow_hex": "#869AC2",
        "outline_color": [0.12, 0.16, 0.24, 1.0],
        "angel_ring_intensity": 0.90,
    },
    "geo_gold": {
        "lit_hex": "#FFF5DF",
        "sss_hex": "#E6A84C",
        "shadow_hex": "#A68462",
        "outline_color": [0.22, 0.14, 0.08, 1.0],
        "angel_ring_intensity": 0.80,
    },
    "dendro_emerald": {
        "lit_hex": "#EEFFE6",
        "sss_hex": "#78CC58",
        "shadow_hex": "#6E9A68",
        "outline_color": [0.10, 0.18, 0.10, 1.0],
        "angel_ring_intensity": 0.72,
    },
    "sakura_pastel": {
        "lit_hex": "#FFF0F5",
        "sss_hex": "#F28AA8",
        "shadow_hex": "#C294AE",
        "outline_color": [0.22, 0.11, 0.17, 1.0],
        "angel_ring_intensity": 0.76,
    },
    "gothic_noir": {
        "lit_hex": "#EFEAF2",
        "sss_hex": "#B86B88",
        "shadow_hex": "#5C4E68",
        "outline_color": [0.08, 0.06, 0.10, 1.0],
        "angel_ring_intensity": 0.70,
    },
}


def _make_ellipsoid(
    name: str,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    segs: int = 20,
    rings: int = 14,
) -> VladMesh:
    cx, cy, cz = center
    rx, ry, rz = radii
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    for y in range(rings + 1):
        v = y / rings
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for x in range(segs + 1):
            u = x / segs
            phi = u * math.tau
            sp, cp = math.sin(phi), math.cos(phi)
            nx, ny, nz = st * cp, ct, st * sp
            positions.append((cx + nx * rx, cy + ny * ry, cz + nz * rz))
            normals.append((nx, ny, nz))
            uvs.append((u, v))

    stride = segs + 1
    for y in range(rings):
        for x in range(segs):
            i0 = y * stride + x
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            indices.extend([i0, i2, i1, i1, i2, i3])

    smooth = compute_smooth_normals(positions, normals)
    verts = [(*p, *n, *sn, *uv, 1.0, 1.0, 1.0, 1.0) for p, n, sn, uv in zip(positions, normals, smooth, uvs)]
    return VladMesh(name=name, vertices=verts, indices=indices)


def _build_starter_meshes(height: float) -> list[VladMesh]:
    """Builds a clean, lightweight 3-part Genshin starter silhouette (Body, Head, Hair)."""
    s = height / 1.68
    head = _make_ellipsoid("Starter_Head", (0.0, 1.54 * s, 0.0), (0.088 * s, 0.112 * s, 0.092 * s))
    hair = _make_ellipsoid("Starter_Hair", (0.0, 1.57 * s, -0.015 * s), (0.105 * s, 0.125 * s, 0.110 * s))
    body = _make_ellipsoid("Starter_Body", (0.0, 0.72 * s, 0.0), (0.17 * s, 0.72 * s, 0.11 * s))
    return [body, head, hair]


def _bake_face_sdf(size: int = 128, steps: int = 8) -> VladTexture | None:
    if not BLOOD_BIN.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="hcs_sdf_") as tmpdir:
        out_pgm = Path(tmpdir) / "Face_SDF_16bit.pgm"
        subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(out_pgm), str(size), str(steps)],
            cwd=str(REPO_ROOT / "blood" / "sdf-baker"),
            capture_output=True,
            text=True,
            check=True,
        )
        return VladTexture(
            name="Face_SDF_16bit.pgm",
            role="face_sdf",
            mime="image/x-portable-graymap",
            color_space=2,  # Linear16
            width=size,
            height=size,
            data=out_pgm.read_bytes(),
        )


def create_character(
    name: str,
    out_path: Path,
    archetype: str = "tall_female",
    palette_name: str = "sakura_pastel",
    base_vlad: Path | None = None,
    bake_sdf: bool = True,
) -> dict[str, Any]:
    height = ARCHETYPE_HEIGHTS.get(archetype, 1.68)
    pal = GENSHIN_PALETTES.get(palette_name, GENSHIN_PALETTES["sakura_pastel"])

    if base_vlad is not None:
        doc = read_vlad(base_vlad)
        meshes = doc.meshes
        morphs = doc.morphs
        textures = list(doc.textures)
    else:
        meshes = _build_starter_meshes(height)
        morphs = []
        textures = []

    if bake_sdf and not any(t.role == "face_sdf" for t in textures):
        sdf_tex = _bake_face_sdf(128, 8)
        if sdf_tex is not None:
            textures.append(sdf_tex)

    manifest = {
        "schema_version": "0.1.0",
        "name": name,
        "archetype": archetype,
        "scale_meters": height,
        "slots": {},
        "npr": {
            "outline_width": 0.002,
            "outline_color": pal["outline_color"],
            "angel_ring_intensity": pal["angel_ring_intensity"],
            "through_hair_stencil": True,
            "palette": {
                "preset": palette_name,
                "lit_hex": pal["lit_hex"],
                "sss_hex": pal["sss_hex"],
                "shadow_hex": pal["shadow_hex"],
            },
        },
    }

    write_vlad(
        out_path,
        VladDocument(manifest=manifest, meshes=meshes, morphs=morphs, textures=textures),
    )

    audit_output = None
    if BLOOD_BIN.exists():
        proc = subprocess.run(
            [str(BLOOD_BIN), "run", "--", str(out_path)],
            cwd=str(REPO_ROOT / "blood" / "vlad-audit"),
            capture_output=True,
            text=True,
            check=True,
        )
        audit_output = proc.stdout.strip()

    return {
        "status": "OK",
        "name": name,
        "output": str(out_path),
        "archetype": archetype,
        "scale_meters": height,
        "palette": palette_name,
        "meshes": len(meshes),
        "shape_keys": len(morphs),
        "textures": len(textures),
        "blood_audit": audit_output,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="1-Click Genshin/HoYoverse Character Creator (.vlad)")
    p.add_argument("--name", required=True, help="Character name")
    p.add_argument("--out", type=Path, required=True, help="Output .vlad path")
    p.add_argument(
        "--archetype",
        default="tall_female",
        choices=list(ARCHETYPE_HEIGHTS.keys()),
    )
    p.add_argument(
        "--palette",
        default="sakura_pastel",
        choices=list(GENSHIN_PALETTES.keys()),
    )
    p.add_argument("--base", type=Path, default=None, help="Optional existing base .vlad to clone & restyle")
    p.add_argument("--no-sdf", action="store_true", help="Skip automatic Blood 16-bit Face SDF bake")
    args = p.parse_args()

    res = create_character(
        name=args.name,
        out_path=args.out,
        archetype=args.archetype,
        palette_name=args.palette,
        base_vlad=args.base,
        bake_sdf=not args.no_sdf,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
