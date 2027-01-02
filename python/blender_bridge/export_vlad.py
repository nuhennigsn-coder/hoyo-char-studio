"""Blender headless bridge to export `.blend` characters directly to `.vlad` v1.

Fixes for Blender 4.0+:
  - Uses `me.corner_normals` (fallback `loop.normal`) so split/custom normals are never zeroed.
  - Temporarily mutes `SOLIDIFY` outline modifiers (`*Outline*` or `use_flip_normals`) so flipped
    hull shells are not baked into `.vlad` geometry (preventing double outlines & face masking,
    and preserving vertex count so Shape Keys export cleanly).
  - Resolves external relative texture paths (`bpy.path.abspath`) and records per-mesh primary
    albedo texture bindings in `manifest["slots"]`.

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


def _is_outline_solidify(mod) -> bool:
    if mod.type != "SOLIDIFY":
        return False
    if "outline" in mod.name.lower():
        return True
    if getattr(mod, "use_flip_normals", False):
        return True
    return False


def _find_primary_albedo_for_obj(obj) -> str | None:
    for ms in obj.material_slots:
        mat = ms.material
        if not mat or "outline" in mat.name.lower() or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                role, _ = _infer_role(node.image.name)
                if role == "albedo":
                    return node.image.name
    return None


def _extract_blender_textures() -> list[VladTexture]:
    import tempfile
    import bpy  # type: ignore

    textures: list[VladTexture] = []
    with tempfile.TemporaryDirectory(prefix="hcs_tex_") as tmpdir:
        for img in bpy.data.images:
            if img.name in {"Render Result", "Viewer Node"}:
                continue
            role, color_space = _infer_role(img.name)
            data: bytes | None = None
            mime = "image/png"

            # 1. Try packed PNG bytes
            if img.packed_file is not None and img.packed_file.data:
                raw = bytes(img.packed_file.data)
                if raw.startswith(b"\x89PNG"):
                    data = raw

            # 2. Try external file on disk via bpy.path.abspath
            if data is None and img.filepath:
                ext_path = Path(bpy.path.abspath(img.filepath)).resolve()
                if ext_path.is_file() and ext_path.suffix.lower() == ".png":
                    data = ext_path.read_bytes()

            # 3. Fallback to Blender save_render
            if data is None and img.size[0] > 0 and img.size[1] > 0:
                safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in img.name)
                tmp_png = Path(tmpdir) / f"{safe}.png"
                old_fmt = img.file_format
                try:
                    img.file_format = "PNG"
                    img.save_render(str(tmp_png))
                    data = tmp_png.read_bytes()
                except Exception:
                    data = None
                finally:
                    img.file_format = old_fmt

            if data:
                w = int(img.size[0]) if img.size[0] > 0 else 0
                h = int(img.size[1]) if img.size[1] > 0 else 0
                textures.append(
                    VladTexture(
                        name=img.name,
                        role=role,
                        mime=mime,
                        color_space=color_space,
                        width=w,
                        height=h,
                        data=data,
                    )
                )
    return textures


def _ensure_outward_assembly_orientation(meshes: list[VladMesh]) -> list[VladMesh]:
    """Detects left-handed PMX imports whose exterior signed volume is negative and flips winding + normals."""
    if not meshes:
        return meshes
    all_x = [v[0] for m in meshes for v in m.vertices]
    all_y = [v[1] for m in meshes for v in m.vertices]
    all_z = [v[2] for m in meshes for v in m.vertices]
    if not all_x:
        return meshes
    cx = 0.5 * (min(all_x) + max(all_x))
    cy = 0.5 * (min(all_y) + max(all_y))
    cz = 0.5 * (min(all_z) + max(all_z))
    total_vol = 0.0
    for m in meshes:
        if "内" in m.name or "inner" in m.name.lower():
            continue
        for k in range(0, len(m.indices), 3):
            a = m.vertices[m.indices[k]]
            b = m.vertices[m.indices[k + 1]]
            c = m.vertices[m.indices[k + 2]]
            ax, ay, az = a[0] - cx, a[1] - cy, a[2] - cz
            bx, by, bz = b[0] - cx, b[1] - cy, b[2] - cz
            cx2, cy2, cz2 = c[0] - cx, c[1] - cy, c[2] - cz
            total_vol += (
                ax * (by * cz2 - bz * cy2)
                - ay * (bx * cz2 - bz * cx2)
                + az * (bx * cy2 - by * cx2)
            ) / 6.0
    if total_vol >= -1e-5:
        return meshes

    fixed: list[VladMesh] = []
    for m in meshes:
        new_verts = [
            (
                v[0], v[1], v[2],
                -v[3], -v[4], -v[5],
                -v[6], -v[7], -v[8],
                v[9], v[10],
                v[11], v[12], v[13], v[14],
            )
            for v in m.vertices
        ]
        new_idx = list(m.indices)
        for k in range(0, len(new_idx), 3):
            new_idx[k + 1], new_idx[k + 2] = new_idx[k + 2], new_idx[k + 1]
        fixed.append(VladMesh(name=m.name, vertices=new_verts, indices=new_idx))
    return fixed


def export_from_blender(
    out_path: Path,
    archetype: str = "medium_female",
    scale_meters: float = 1.68,
    include_textures: bool = True,
    disable_subsurf: bool = False,
) -> None:
    import bpy  # type: ignore

    # Temporarily disable SOLIDIFY outline modifiers (and optionally SUBSURF for game-ready LOD0)
    saved_mod_states: list[tuple[object, bool]] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for mod in obj.modifiers:
            if _is_outline_solidify(mod) or (disable_subsurf and mod.type == "SUBSURF"):
                saved_mod_states.append((mod, mod.show_viewport))
                mod.show_viewport = False

    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        vlad_meshes: list[VladMesh] = []
        vlad_morphs: list[VladMorph] = []
        slots: dict[str, dict[str, str]] = {}

        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_viewport:
                continue
            # Skip helper normal-transfer proxy spheres
            if "normaltransfer" in obj.name.lower():
                continue

            eval_obj = obj.evaluated_get(depsgraph)
            me = eval_obj.to_mesh()
            me.calc_loop_triangles()
            has_corner_normals = hasattr(me, "corner_normals") and len(me.corner_normals) == len(me.loops)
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
                    raw_no = (
                        me.corner_normals[loop_idx].vector
                        if has_corner_normals
                        else loop.normal
                    )
                    if raw_no.length_squared < 1e-10:
                        raw_no = me.vertices[loop.vertex_index].normal
                    no = (normal_mat @ raw_no).normalized()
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

            primary_albedo = _find_primary_albedo_for_obj(obj)
            if primary_albedo:
                slots[obj.name] = {"mesh": obj.name, "albedo": primary_albedo}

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
    finally:
        for mod, prev_state in saved_mod_states:
            mod.show_viewport = prev_state

    vlad_meshes = _ensure_outward_assembly_orientation(vlad_meshes)
    vlad_textures = _extract_blender_textures() if include_textures else []

    manifest = {
        "schema_version": "1.0.0",
        "name": out_path.stem,
        "archetype": archetype,
        "scale_meters": scale_meters,
        "slots": {},
        "mesh_textures": {k: v["albedo"] for k, v in slots.items()},
        "npr": {
            "outline_width": 0.002,
            "outline_color": [0.14, 0.09, 0.11, 1.0],
            "angel_ring_intensity": 0.65,
            "through_hair_stencil": True,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--lod0", action="store_true", help="Disable SUBSURF modifiers for game-ready LOD0 export")
    parser.add_argument("--no-textures", action="store_true", help="Skip embedding textures")
    args = parser.parse_args(argv)

    if args.inspect:
        doc = read_vlad(args.output)
        name = doc.manifest.get("name", "<none>") if doc.manifest else "<none>"
        print(f".vlad '{name}' — {len(doc.meshes)} mesh(es), {len(doc.morphs)} morph(s), {len(doc.textures)} tex(s):")
        for m in doc.meshes:
            print(f"  - {m.name}: {len(m.vertices)} verts, {len(m.indices) // 3} tris")
        return

    export_from_blender(
        args.output,
        archetype=args.archetype,
        scale_meters=args.scale,
        include_textures=not args.no_textures,
        disable_subsurf=args.lod0,
    )


if __name__ == "__main__":
    main()
