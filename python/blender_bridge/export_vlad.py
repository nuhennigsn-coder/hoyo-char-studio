"""Blender headless bridge to export `.blend` characters directly to `.vlad` v1.

Usage inside Blender:
    blender --background character.blend --python python/blender_bridge/export_vlad.py -- out.vlad

Usage standalone (inspect an existing .vlad file):
    python3 python/blender_bridge/export_vlad.py --inspect out.vlad
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlad_codec import (
    VladDocument,
    VladMesh,
    VladMorph,
    VladTexture,
    compute_smooth_normals,
    read_vlad,
    write_vlad,
)


def _infer_role(name: str) -> tuple[str, int]:
    low = name.lower()
    if "sdf" in low:
        return ("face_sdf", 2)
    if "ramp" in low:
        return ("ramp", 0)
    if "outline" in low or "line" in low:
        return ("outline_mask", 1)
    if "ao" in low or "occl" in low:
        return ("ao", 1)
    if "norm" in low or "nrm" in low:
        return ("normal", 1)
    if "mask" in low or "pattern" in low:
        return ("pattern_mask", 1)
    return ("albedo", 0)


def _extract_blender_textures() -> list[VladTexture]:
    import tempfile
    import bpy  # type: ignore

    textures: list[VladTexture] = []
    with tempfile.TemporaryDirectory(prefix="hcs_tex_") as tmpdir:
        for img in bpy.data.images:
            if img.size[0] == 0 or img.size[1] == 0:
                continue
            if img.name in {"Render Result", "Viewer Node"}:
                continue
            role, color_space = _infer_role(img.name)
            data: bytes | None = None
            mime = "image/png"
            if img.packed_file is not None and img.packed_file.data:
                raw = bytes(img.packed_file.data)
                if raw.startswith(b"\x89PNG"):
                    data = raw
            if data is None:
                safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in img.name)
                tmp_png = Path(tmpdir) / f"{safe}.png"
                old_fmt = img.file_format
                try:
                    img.file_format = "PNG"
                    img.save_render(str(tmp_png))
                    data = tmp_png.read_bytes()
                except Exception:
                    continue
                finally:
                    img.file_format = old_fmt
            if data:
                textures.append(
                    VladTexture(
                        name=img.name,
                        role=role,
                        mime=mime,
                        color_space=color_space,
                        width=int(img.size[0]),
                        height=int(img.size[1]),
                        data=data,
                    )
                )
    return textures


def export_from_blender(
    out_path: Path,
    archetype: str = "medium_female",
    scale_meters: float = 1.68,
    include_textures: bool = True,
) -> None:
    import bpy  # type: ignore

    depsgraph = bpy.context.evaluated_depsgraph_get()
    vlad_meshes: list[VladMesh] = []
    vlad_morphs: list[VladMorph] = []

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_viewport:
            continue

        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        me.calc_loop_triangles()
        uv_layer = me.uv_layers.active.data if me.uv_layers.active else None
        world = eval_obj.matrix_world
        normal_mat = world.to_3x3().inverted_safe().transposed()
        linear_mat = world.to_3x3()

        positions: list[tuple[float, float, float]] = []
        normals: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        indices: list[int] = []
        vert_map: dict[tuple[int, ...], int] = {}
        orig_to_vlad: dict[int, list[int]] = {}

        for tri in me.loop_triangles:
            for loop_idx in tri.loops:
                loop = me.loops[loop_idx]
                co = world @ me.vertices[loop.vertex_index].co
                no = (normal_mat @ loop.normal).normalized()
                # Convert Blender Z-up to right-handed Y-up: (x, z, -y)
                pos = (float(co.x), float(co.z), float(-co.y))
                nrm = (float(no.x), float(no.z), float(-no.y))
                if uv_layer is not None:
                    uv_raw = uv_layer[loop_idx].uv
                    uv = (float(uv_raw.x), float(1.0 - uv_raw.y))
                else:
                    uv = (0.0, 0.0)

                key = (
                    round(pos[0] * 100_000),
                    round(pos[1] * 100_000),
                    round(pos[2] * 100_000),
                    round(nrm[0] * 10_000),
                    round(nrm[1] * 10_000),
                    round(nrm[2] * 10_000),
                    round(uv[0] * 100_000),
                    round(uv[1] * 100_000),
                )
                existing = vert_map.get(key)
                if existing is not None:
                    indices.append(existing)
                else:
                    new_idx = len(positions)
                    vert_map[key] = new_idx
                    positions.append(pos)
                    normals.append(nrm)
                    uvs.append(uv)
                    indices.append(new_idx)
                    orig_to_vlad.setdefault(loop.vertex_index, []).append(new_idx)

        smooth = compute_smooth_normals(positions, normals)
        vertices = [
            (*p, *n, *sn, *uv, 1.0, 1.0, 1.0, 1.0)
            for p, n, sn, uv in zip(positions, normals, smooth, uvs)
        ]
        vlad_meshes.append(VladMesh(name=obj.name, vertices=vertices, indices=indices))

        sk = obj.data.shape_keys
        if sk is not None and len(sk.key_blocks) > 1 and len(obj.data.vertices) == len(me.vertices):
            basis = sk.key_blocks[0].data
            for kb in sk.key_blocks[1:]:
                deltas: list[tuple[int, float, float, float]] = []
                for vi, vlad_indices in orig_to_vlad.items():
                    diff = kb.data[vi].co - basis[vi].co
                    if diff.length_squared < 1e-10:
                        continue
                    wdiff = linear_mat @ diff
                    dx, dy, dz = float(wdiff.x), float(wdiff.z), float(-wdiff.y)
                    for v_idx in vlad_indices:
                        deltas.append((v_idx, dx, dy, dz))
                if deltas:
                    vlad_morphs.append(
                        VladMorph(
                            mesh_name=obj.name,
                            name=kb.name,
                            weight=float(kb.value),
                            deltas=deltas,
                        )
                    )

        eval_obj.to_mesh_clear()

    vlad_textures = _extract_blender_textures() if include_textures else []

    manifest = {
        "schema_version": "0.1.0",
        "name": out_path.stem,
        "archetype": archetype,
        "scale_meters": scale_meters,
        "slots": {},
        "npr": {
            "outline_width": 0.002,
            "outline_color": [0.14, 0.09, 0.11, 1.0],
            "angel_ring_intensity": 0.65,
            "through_hair_stencil": True,
        },
    }
    write_vlad(
        out_path,
        VladDocument(
            manifest=manifest,
            meshes=vlad_meshes,
            morphs=vlad_morphs,
            textures=vlad_textures,
        ),
    )
    print(
        f"[blender_bridge] Exported {len(vlad_meshes)} mesh(es), "
        f"{len(vlad_morphs)} shape key(s), {len(vlad_textures)} texture(s) -> {out_path}"
    )


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="HoYo Character Studio Blender <-> .vlad bridge")
    parser.add_argument("output", type=Path, help="Path to .vlad file")
    parser.add_argument("--inspect", action="store_true", help="Inspect an existing .vlad file")
    parser.add_argument("--archetype", default="medium_female")
    parser.add_argument("--scale", type=float, default=1.68)
    args = parser.parse_args(argv)

    if args.inspect:
        doc = read_vlad(args.output)
        name = doc.manifest.get("name", "<none>") if doc.manifest else "<none>"
        print(f".vlad '{name}' — {len(doc.meshes)} mesh(es):")
        for m in doc.meshes:
            print(f"  - {m.name}: {len(m.vertices)} verts, {len(m.indices) // 3} tris")
        return

    export_from_blender(args.output, archetype=args.archetype, scale_meters=args.scale)


if __name__ == "__main__":
    main()
