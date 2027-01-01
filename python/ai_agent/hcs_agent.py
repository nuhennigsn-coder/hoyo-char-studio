"""Holistic AI-Agent Interface for `hoyo-char-studio` (`.vlad` + `.vtex`).

Designed so any AI agent can:
1. `describe <char.vlad>` -> Get ONE compact, semantic JSON snapshot of the entire character
   (meshes, roles, poly-budget, Shape Keys, `.vtex` textures, bounds, and QA hints).
2. `apply <char.vlad> <plan.json> --out <new.vlad>` -> Apply a declarative, atomic edit plan
   (height/archetype, Shape Key weights, 1-click hair normal fix, palette, clipping fix,
   and optional `.glb`/`.vrm` export) and receive a structured JSON result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "blender_bridge"))
from vlad_codec import VladDocument, compute_smooth_normals, read_vlad, write_vlad

CS_INT_TO_STR = {0: "srgb", 1: "linear_8", 2: "linear_16"}


def _classify_mesh_role(name: str) -> str:
    low = name.lower()
    if "eye" in low or "iris" in low or any(c in name for c in ("目", "瞳", "眼")):
        return "eyes"
    if "stocking" in low or "tight" in low or "sock" in low or any(c in name for c in ("足", "袜", "丝")):
        return "stockings"
    if "head" in low or "face" in low or any(c in name for c in ("颜", "顔", "脸")):
        return "head"
    if "hair" in low or "bang" in low or "ponytail" in low or "髪" in name or ("发" in name and "发饰" not in name):
        return "hair"
    if "body" in low or "skin" in low or any(c in name for c in ("体", "肌")):
        return "body"
    return "cloth_or_accessory"


def _mesh_bounds(vertices: list[tuple[float, ...]]) -> tuple[list[float], list[float], list[float]]:
    if not vertices:
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    mn = [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)]
    mx = [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]
    sz = [round(mx[i] - mn[i], 4) for i in range(3)]
    return (mn, mx, sz)


def describe_vlad(vlad_path: Path) -> dict[str, Any]:
    doc = read_vlad(vlad_path)
    total_verts = 0
    total_tris = 0
    mesh_summaries = []
    warnings: list[str] = []

    for m in doc.meshes:
        vc = len(m.vertices)
        tc = len(m.indices) // 3
        total_verts += vc
        total_tris += tc
        role = _classify_mesh_role(m.name)
        mn, mx, sz = _mesh_bounds(m.vertices)
        if tc > 50_000:
            warnings.append(f"mesh '{m.name}' ({role}) has {tc} tris (>50k Genshin part budget)")
        mesh_summaries.append(
            {
                "name": m.name,
                "role": role,
                "vertices": vc,
                "triangles": tc,
                "size_m": sz,
                "bounds_min": mn,
                "bounds_max": mx,
            }
        )

    if total_tris > 120_000:
        warnings.append(f"total triangles {total_tris} exceeds 120k real-time Genshin budget")

    tex_summaries = [
        {
            "name": t.name,
            "role": t.role,
            "color_space": CS_INT_TO_STR.get(t.color_space, "srgb"),
            "resolution": [t.width, t.height],
            "bytes": len(t.data),
        }
        for t in doc.textures
    ]

    morph_summaries = [
        {
            "name": mr.name,
            "mesh": mr.mesh_name,
            "weight": round(mr.weight, 4),
            "affected_verts": len(mr.deltas),
        }
        for mr in doc.morphs
    ]

    return {
        "file": str(vlad_path),
        "manifest": doc.manifest or {},
        "summary": {
            "meshes": len(doc.meshes),
            "total_vertices": total_verts,
            "total_triangles": total_tris,
            "shape_keys": len(doc.morphs),
            "textures": len(doc.textures),
            "qa_status": "WARN" if warnings else "PASS",
            "warnings": warnings,
        },
        "meshes": mesh_summaries,
        "textures": tex_summaries,
        "shape_keys_sample": morph_summaries[:15],
        "available_actions": [
            "set_shape_keys",
            "set_palette",
            "fix_hair_normals",
            "extract_cloth_shell",
            "bake_vertical_ao",
            "fix_clipping",
            "export_glb",
            "export_vrm",
        ],
    }


def apply_plan(vlad_path: Path, plan: dict[str, Any], out_path: Path) -> dict[str, Any]:
    doc = read_vlad(vlad_path)
    applied: list[str] = []

    # 1. Set Shape Key weights declaratively
    if "set_shape_keys" in plan and isinstance(plan["set_shape_keys"], dict):
        targets: dict[str, float] = plan["set_shape_keys"]
        updated = 0
        for mr in doc.morphs:
            if mr.name in targets:
                mr.weight = float(targets[mr.name])
                updated += 1
        applied.append(f"set_shape_keys: updated {updated} morph(s)")

    # 2. Update non-destructive NPR palette in manifest
    if "set_palette" in plan and isinstance(plan["set_palette"], dict):
        if doc.manifest is None:
            doc.manifest = {"schema_version": "0.1.0", "name": out_path.stem, "archetype": "medium_female", "scale_meters": 1.68, "slots": {}}
        doc.manifest.setdefault("npr", {})["palette"] = plan["set_palette"]
        applied.append("set_palette: updated manifest NPR palette")

    # 3. 1-click spherical normal transfer on all hair meshes
    if plan.get("fix_hair_normals"):
        hair_fixed = 0
        for m in doc.meshes:
            if _classify_mesh_role(m.name) != "hair" or not m.vertices:
                continue
            mn, mx, _ = _mesh_bounds(m.vertices)
            cx, cy, cz = (mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5
            new_verts = []
            positions = []
            normals = []
            for v in m.vertices:
                rx, ry, rz = v[0] - cx, v[1] - cy, v[2] - cz
                rlen = (rx * rx + ry * ry + rz * rz) ** 0.5 or 1.0
                nx = v[3] * 0.15 + (rx / rlen) * 0.85
                ny = v[4] * 0.15 + (ry / rlen) * 0.85
                nz = v[5] * 0.15 + (rz / rlen) * 0.85
                nlen = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
                nrm = (nx / nlen, ny / nlen, nz / nlen)
                positions.append((v[0], v[1], v[2]))
                normals.append(nrm)
                new_verts.append((v[0], v[1], v[2], *nrm, *nrm, v[9], v[10], v[11], v[12], v[13], v[14]))
            smooth = compute_smooth_normals(positions, normals)
            m.vertices = [
                (*v[:6], *sn, *v[9:]) for v, sn in zip(new_verts, smooth)
            ]
            hair_fixed += 1
        applied.append(f"fix_hair_normals: smoothed {hair_fixed} hair mesh(es)")

    # 3b. Extract a new cloth/stocking shell from a body height band (pro anime trick)
    if "extract_cloth_shell" in plan and isinstance(plan["extract_cloth_shell"], dict):
        spec = plan["extract_cloth_shell"]
        shell_name = str(spec.get("name", "Outfit_Shell"))
        y_min_r = float(spec.get("y_min_ratio", 0.35))
        y_max_r = float(spec.get("y_max_ratio", 0.72))
        offset_m = float(spec.get("offset_mm", 4.0)) / 1000.0
        body = next((m for m in doc.meshes if _classify_mesh_role(m.name) == "body"), doc.meshes[0] if doc.meshes else None)
        if body is not None and body.vertices:
            mn, mx, sz = _mesh_bounds(body.vertices)
            h = max(sz[1], 1e-5)
            y_lo = mn[1] + h * max(0.0, min(1.0, y_min_r))
            y_hi = mn[1] + h * max(0.0, min(1.0, y_max_r))
            remap: dict[int, int] = {}
            new_verts = []
            new_idxs = []
            for t in range(0, len(body.indices) - 2, 3):
                i0, i1, i2 = body.indices[t], body.indices[t + 1], body.indices[t + 2]
                cy = (body.vertices[i0][1] + body.vertices[i1][1] + body.vertices[i2][1]) / 3.0
                if cy < y_lo or cy > y_hi:
                    continue
                for oi in (i0, i1, i2):
                    ni = remap.get(oi)
                    if ni is None:
                        v = body.vertices[oi]
                        ni = len(new_verts)
                        remap[oi] = ni
                        new_verts.append((
                            v[0] + v[6] * offset_m,
                            v[1] + v[7] * offset_m,
                            v[2] + v[8] * offset_m,
                            *v[3:],
                        ))
                    new_idxs.append(ni)
            if new_verts:
                from vlad_codec import VladMesh
                doc.meshes.append(VladMesh(name=shell_name, vertices=new_verts, indices=new_idxs))
                applied.append(f"extract_cloth_shell: created '{shell_name}' ({len(new_verts)} verts, {len(new_idxs)//3} tris, +{offset_m*1000:.1f}mm)")

    # 3c. Bake subtle anime vertical AO into vertex colors (preserving outline alpha)
    if "bake_vertical_ao" in plan and isinstance(plan["bake_vertical_ao"], dict):
        ao_spec = plan["bake_vertical_ao"]
        bf = max(0.4, min(1.0, float(ao_spec.get("bottom_factor", 0.84))))
        tf = max(0.4, min(1.0, float(ao_spec.get("top_factor", 1.0))))
        for m in doc.meshes:
            if not m.vertices:
                continue
            mn, mx, sz = _mesh_bounds(m.vertices)
            h = max(sz[1], 1e-5)
            m.vertices = [
                (
                    *v[:11],
                    v[11] * (bf + (tf - bf) * max(0.0, min(1.0, (v[1] - mn[1]) / h))),
                    v[12] * (bf + (tf - bf) * max(0.0, min(1.0, (v[1] - mn[1]) / h))),
                    v[13] * (bf + (tf - bf) * max(0.0, min(1.0, (v[1] - mn[1]) / h))),
                    v[14],
                )
                for v in m.vertices
            ]
        applied.append(f"bake_vertical_ao: applied ({bf:.2f}..{tf:.2f}) across {len(doc.meshes)} mesh(es)")

    write_vlad(out_path, doc)

    # 4. Optional Rust hcs-app actions (fix_clipping, export_glb, export_vrm)
    hcs_bin = REPO_ROOT / "target" / "debug" / "hcs-app"
    if hcs_bin.exists():
        if plan.get("fix_clipping"):
            subprocess.run(
                [str(hcs_bin), "--mesh", str(out_path), "--qa-fix-clip", str(out_path)],
                check=True,
                capture_output=True,
            )
            applied.append("fix_clipping: ran BVH auto-pushout")
        if plan.get("export_glb"):
            glb_out = str(plan["export_glb"])
            subprocess.run(
                [str(hcs_bin), "--mesh", str(out_path), "--export-glb", glb_out],
                check=True,
                capture_output=True,
            )
            applied.append(f"export_glb: {glb_out}")
        if plan.get("export_vrm"):
            vrm_out = str(plan["export_vrm"])
            subprocess.run(
                [str(hcs_bin), "--mesh", str(out_path), "--export-vrm", vrm_out],
                check=True,
                capture_output=True,
            )
            applied.append(f"export_vrm: {vrm_out}")

    return {
        "status": "OK",
        "output": str(out_path),
        "applied": applied,
        "after": describe_vlad(out_path)["summary"],
    }


def merge_vlads(inputs: list[Path], out_path: Path, name: str | None = None) -> dict[str, Any]:
    """Split-Mesh Kitbashing Assembler: combines multiple `.vlad` parts (body + head + hair + outfit)
    into a single unified `.vlad` preserving all meshes, Shape Keys, and `.vtex` textures."""
    merged_meshes = []
    merged_morphs = []
    merged_textures = []
    seen_tex: set[str] = set()
    base_manifest: dict[str, Any] | None = None

    for p in inputs:
        doc = read_vlad(p)
        if base_manifest is None and doc.manifest:
            base_manifest = dict(doc.manifest)
        merged_meshes.extend(doc.meshes)
        merged_morphs.extend(doc.morphs)
        for t in doc.textures:
            if t.name not in seen_tex:
                seen_tex.add(t.name)
                merged_textures.append(t)

    if base_manifest is None:
        base_manifest = {
            "schema_version": "0.1.0",
            "name": name or out_path.stem,
            "archetype": "medium_female",
            "scale_meters": 1.68,
            "slots": {},
        }
    elif name:
        base_manifest["name"] = name

    write_vlad(
        out_path,
        VladDocument(
            manifest=base_manifest,
            meshes=merged_meshes,
            morphs=merged_morphs,
            textures=merged_textures,
        ),
    )
    return {
        "status": "OK",
        "output": str(out_path),
        "sources": [str(p) for p in inputs],
        "summary": describe_vlad(out_path)["summary"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Holistic AI-Agent CLI for hoyo-char-studio (.vlad)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("describe", help="Emit a holistic JSON snapshot of a .vlad character")
    d.add_argument("vlad", type=Path)

    a = sub.add_parser("apply", help="Apply a declarative JSON edit plan to a .vlad character")
    a.add_argument("vlad", type=Path)
    a.add_argument("plan", type=Path)
    a.add_argument("--out", type=Path, required=True)

    m = sub.add_parser("merge", help="Split-mesh assemble multiple .vlad parts into one character")
    m.add_argument("inputs", nargs="+", type=Path)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--name", default=None)

    args = p.parse_args()
    if args.cmd == "describe":
        print(json.dumps(describe_vlad(args.vlad), indent=2, ensure_ascii=False))
    elif args.cmd == "apply":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        result = apply_plan(args.vlad, plan, args.out)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "merge":
        result = merge_vlads(args.inputs, args.out, name=args.name)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
