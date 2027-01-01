"""AI-first `.vtex` (Vlad Texture Stack) CLI tool.

Commands:
    unpack   <file.vlad> <out_dir.vtex>
    pack     <in_dir.vtex> <file.vlad> [--out <out.vlad>]
    set-tier <dir.vtex> <preview_512|game_1k|game_2k|hero_4k|cinema_8k>
    recolor  <dir.vtex> --lit #F8E5D8 --sss #F27A6B --shadow #C29EAD
    validate <dir.vtex>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender_bridge"))
from vlad_codec import VladTexture, read_vlad, write_vlad

TIER_SIZES = {
    "preview_512": 512,
    "game_1k": 1024,
    "game_2k": 2048,
    "hero_4k": 4096,
    "cinema_8k": 8192,
}

CS_INT_TO_STR = {0: "srgb", 1: "linear_8", 2: "linear_16"}
CS_STR_TO_INT = {"srgb": 0, "linear_8": 1, "linear_16": 2}


def _infer_tier(max_dim: int) -> str:
    if max_dim <= 512:
        return "preview_512"
    if max_dim <= 1024:
        return "game_1k"
    if max_dim <= 2048:
        return "game_2k"
    if max_dim <= 4096:
        return "hero_4k"
    return "cinema_8k"


def cmd_unpack(vlad_path: Path, out_dir: Path) -> None:
    doc = read_vlad(vlad_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    max_dim = 512

    for tex in doc.textures:
        ext = ".pgm" if "graymap" in tex.mime else ".png"
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in tex.name)
        if not safe.lower().endswith(ext):
            safe = f"{safe}{ext}"
        (out_dir / safe).write_bytes(tex.data)
        max_dim = max(max_dim, tex.width, tex.height)
        entries.append(
            {
                "name": tex.name,
                "role": tex.role,
                "file": safe,
                "mime": tex.mime,
                "color_space": CS_INT_TO_STR.get(tex.color_space, "srgb"),
                "width": tex.width,
                "height": tex.height,
            }
        )

    vtex_manifest = {
        "schema_version": "0.1.0",
        "name": (doc.manifest or {}).get("name", vlad_path.stem),
        "quality_tier": _infer_tier(max_dim),
        "palette": {
            "lit_hex": "#FAE3D6",
            "sss_hex": "#F27A6B",
            "shadow_hex": "#C29EAD",
        },
        "textures": entries,
    }
    (out_dir / "vtex.json").write_text(json.dumps(vtex_manifest, indent=2), encoding="utf-8")
    print(f"[vtex] Unpacked {len(entries)} texture(s) -> {out_dir} (tier={vtex_manifest['quality_tier']})")


def cmd_pack(vtex_dir: Path, vlad_path: Path, out_path: Path | None) -> None:
    manifest = json.loads((vtex_dir / "vtex.json").read_text(encoding="utf-8"))
    doc = read_vlad(vlad_path)
    new_textures: list[VladTexture] = []

    for entry in manifest["textures"]:
        fpath = vtex_dir / entry["file"]
        raw = fpath.read_bytes()
        new_textures.append(
            VladTexture(
                name=entry["name"],
                role=entry["role"],
                mime=entry["mime"],
                color_space=CS_STR_TO_INT.get(entry["color_space"], 0),
                width=int(entry["width"]),
                height=int(entry["height"]),
                data=raw,
            )
        )

    doc.textures = new_textures
    dest = out_path or vlad_path
    write_vlad(dest, doc)
    print(f"[vtex] Packed {len(new_textures)} texture(s) -> {dest}")


def cmd_set_tier(vtex_dir: Path, tier: str) -> None:
    from PIL import Image  # type: ignore

    target = TIER_SIZES[tier]
    mpath = vtex_dir / "vtex.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    resized = 0

    for entry in manifest["textures"]:
        # Never destructively resample 16-bit linear Face SDF maps
        if entry["role"] == "face_sdf" or entry["color_space"] == "linear_16":
            continue
        fpath = vtex_dir / entry["file"]
        with Image.open(fpath) as im:
            w, h = im.size
            if max(w, h) == target:
                continue
            scale = target / float(max(w, h))
            nw = max(1, round(w * scale))
            nh = max(1, round(h * scale))
            im.resize((nw, nh), Image.Resampling.LANCZOS).save(fpath)
            entry["width"] = nw
            entry["height"] = nh
            resized += 1

    manifest["quality_tier"] = tier
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[vtex] Set tier={tier} ({target}px): resized {resized} texture(s) in {vtex_dir}")


def cmd_recolor(vtex_dir: Path, lit: str, sss: str, shadow: str) -> None:
    mpath = vtex_dir / "vtex.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["palette"] = {"lit_hex": lit, "sss_hex": sss, "shadow_hex": shadow}
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[vtex] Updated non-destructive palette: lit={lit}, sss={sss}, shadow={shadow}")


def cmd_validate(vtex_dir: Path) -> None:
    mpath = vtex_dir / "vtex.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in manifest.get("textures", []):
        fpath = vtex_dir / entry["file"]
        if not fpath.exists():
            errors.append(f"missing file: {entry['file']}")
        if entry["role"] == "face_sdf" and entry["color_space"] != "linear_16":
            errors.append(f"face_sdf '{entry['name']}' must be linear_16")
    if errors:
        print(f"[vtex] FAIL ({len(errors)} error(s)): " + "; ".join(errors))
        sys.exit(1)
    print(
        f"[vtex] PASS '{manifest['name']}' — tier={manifest['quality_tier']}, "
        f"{len(manifest['textures'])} texture(s)"
    )


def cmd_merge_atlas(vtex_dir: Path, out_png: Path, tile_size: int = 1024) -> dict:
    """Combines separate per-part albedo PNGs from a `.vtex` folder into one grid atlas PNG
    plus a companion `atlas_layout.json` with exact UV offsets/scales."""
    import math
    from PIL import Image  # type: ignore

    manifest = json.loads((vtex_dir / "vtex.json").read_text(encoding="utf-8"))
    albedos = [e for e in manifest.get("textures", []) if e.get("role") == "albedo"]
    if not albedos:
        raise ValueError("No albedo textures found in .vtex folder")

    grid = math.ceil(math.sqrt(len(albedos)))
    atlas_size = grid * tile_size
    atlas = Image.new("RGBA", (atlas_size, atlas_size), (0, 0, 0, 255))
    layout = []

    for idx, entry in enumerate(albedos):
        gx = idx % grid
        gy = idx // grid
        fpath = vtex_dir / entry["file"]
        with Image.open(fpath) as im:
            tile = im.convert("RGBA").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            atlas.paste(tile, (gx * tile_size, gy * tile_size))
        layout.append(
            {
                "name": entry["name"],
                "file": entry["file"],
                "grid": [gx, gy],
                "uv_offset": [gx / grid, gy / grid],
                "uv_scale": [1.0 / grid, 1.0 / grid],
            }
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(out_png)
    layout_path = out_png.with_suffix(".layout.json")
    info = {
        "atlas": str(out_png),
        "grid": grid,
        "tile_size": tile_size,
        "atlas_size": atlas_size,
        "tiles": layout,
    }
    layout_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[vtex] Merged {len(albedos)} albedo(s) into {atlas_size}x{atlas_size} atlas -> {out_png}")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description="AI-first .vtex (Vlad Texture Stack) CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("unpack")
    u.add_argument("vlad", type=Path)
    u.add_argument("out_dir", type=Path)

    pk = sub.add_parser("pack")
    pk.add_argument("vtex_dir", type=Path)
    pk.add_argument("vlad", type=Path)
    pk.add_argument("--out", type=Path, default=None)

    st = sub.add_parser("set-tier")
    st.add_argument("vtex_dir", type=Path)
    st.add_argument("tier", choices=list(TIER_SIZES.keys()))

    rc = sub.add_parser("recolor")
    rc.add_argument("vtex_dir", type=Path)
    rc.add_argument("--lit", required=True)
    rc.add_argument("--sss", required=True)
    rc.add_argument("--shadow", required=True)

    vl = sub.add_parser("validate")
    vl.add_argument("vtex_dir", type=Path)

    ma = sub.add_parser("merge-atlas")
    ma.add_argument("vtex_dir", type=Path)
    ma.add_argument("--out", type=Path, required=True)
    ma.add_argument("--tile-size", type=int, default=1024)

    args = p.parse_args()
    if args.cmd == "unpack":
        cmd_unpack(args.vlad, args.out_dir)
    elif args.cmd == "pack":
        cmd_pack(args.vtex_dir, args.vlad, args.out)
    elif args.cmd == "set-tier":
        cmd_set_tier(args.vtex_dir, args.tier)
    elif args.cmd == "recolor":
        cmd_recolor(args.vtex_dir, args.lit, args.sss, args.shadow)
    elif args.cmd == "validate":
        cmd_validate(args.vtex_dir)
    elif args.cmd == "merge-atlas":
        cmd_merge_atlas(args.vtex_dir, args.out, tile_size=args.tile_size)


if __name__ == "__main__":
    main()
