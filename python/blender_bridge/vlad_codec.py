"""Pure-Python reader/writer for the `.vlad` v1 binary character format.

Matches `docs/vlad_format.md` and `crates/hcs-io/src/vlad.rs` byte-for-byte so
Blender (`bpy`), Python pipelines, Rust (`hcs-io`), and Blood CLIs interoperate seamlessly.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VLAD_MAGIC = b"VLAD"
VLAD_VERSION = 1
TAG_MFST = b"MFST"
TAG_MESH = b"MESH"
TAG_MRPH = b"MRPH"
TAG_TXTR = b"TXTR"

# 15 f32s = 60 bytes per vertex: pos(3), normal(3), smooth_normal(3), uv(2), color(4)
VERTEX_STRUCT = struct.Struct("<3f3f3f2f4f")
MORPH_DELTA_STRUCT = struct.Struct("<I3f")


@dataclass
class VladMesh:
    name: str
    # Each vertex is a 15-float tuple: (px,py,pz, nx,ny,nz, snx,sny,snz, u,v, r,g,b,a)
    vertices: list[tuple[float, ...]]
    indices: list[int]


@dataclass
class VladMorph:
    mesh_name: str
    name: str
    weight: float
    # Each delta is (vertex_index, dx, dy, dz)
    deltas: list[tuple[int, float, float, float]]


@dataclass
class VladTexture:
    name: str
    role: str
    mime: str
    color_space: int  # 0 = sRGB, 1 = Linear8, 2 = Linear16
    width: int
    height: int
    data: bytes


@dataclass
class VladDocument:
    manifest: dict[str, Any] | None = None
    meshes: list[VladMesh] = field(default_factory=list)
    morphs: list[VladMorph] = field(default_factory=list)
    textures: list[VladTexture] = field(default_factory=list)


def compute_smooth_normals(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Welds normals by quantized position for crack-free Inverted Hull outlines."""
    accum: dict[tuple[int, int, int], list[float]] = {}
    keys: list[tuple[int, int, int]] = []
    for (px, py, pz), (nx, ny, nz) in zip(positions, normals):
        key = (round(px * 10_000), round(py * 10_000), round(pz * 10_000))
        keys.append(key)
        bucket = accum.get(key)
        if bucket is None:
            accum[key] = [nx, ny, nz]
        else:
            bucket[0] += nx
            bucket[1] += ny
            bucket[2] += nz

    out: list[tuple[float, float, float]] = []
    for key, orig in zip(keys, normals):
        sx, sy, sz = accum[key]
        length = math.sqrt(sx * sx + sy * sy + sz * sz)
        if length > 1e-8:
            out.append((sx / length, sy / length, sz / length))
        else:
            out.append(orig)
    return out


def _encode_mesh_chunk(mesh: VladMesh) -> bytes:
    name_bytes = mesh.name.encode("utf-8")
    parts = [
        struct.pack("<I", len(name_bytes)),
        name_bytes,
        struct.pack("<I", len(mesh.vertices)),
    ]
    for v in mesh.vertices:
        parts.append(VERTEX_STRUCT.pack(*v))
    parts.append(struct.pack("<I", len(mesh.indices)))
    if mesh.indices:
        parts.append(struct.pack(f"<{len(mesh.indices)}I", *mesh.indices))
    return b"".join(parts)


def _decode_mesh_chunk(payload: bytes) -> VladMesh:
    offset = 0
    (name_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    name = payload[offset : offset + name_len].decode("utf-8")
    offset += name_len

    (vert_count,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    vertices = []
    for _ in range(vert_count):
        vertices.append(VERTEX_STRUCT.unpack_from(payload, offset))
        offset += VERTEX_STRUCT.size

    (idx_count,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    indices = list(struct.unpack_from(f"<{idx_count}I", payload, offset)) if idx_count else []
    return VladMesh(name=name, vertices=vertices, indices=indices)


def _encode_texture_chunk(tex: VladTexture) -> bytes:
    name_b = tex.name.encode("utf-8")
    role_b = tex.role.encode("utf-8")
    mime_b = tex.mime.encode("utf-8")
    return b"".join(
        [
            struct.pack("<I", len(name_b)),
            name_b,
            struct.pack("<I", len(role_b)),
            role_b,
            struct.pack("<I", len(mime_b)),
            mime_b,
            struct.pack("<BIII", tex.color_space, tex.width, tex.height, len(tex.data)),
            tex.data,
        ]
    )


def _decode_texture_chunk(payload: bytes) -> VladTexture:
    off = 0
    (nlen,) = struct.unpack_from("<I", payload, off)
    off += 4
    name = payload[off : off + nlen].decode("utf-8")
    off += nlen
    (rlen,) = struct.unpack_from("<I", payload, off)
    off += 4
    role = payload[off : off + rlen].decode("utf-8")
    off += rlen
    (mlen,) = struct.unpack_from("<I", payload, off)
    off += 4
    mime = payload[off : off + mlen].decode("utf-8")
    off += mlen
    color_space, width, height, dlen = struct.unpack_from("<BIII", payload, off)
    off += 13
    data = payload[off : off + dlen]
    return VladTexture(
        name=name,
        role=role,
        mime=mime,
        color_space=color_space,
        width=width,
        height=height,
        data=data,
    )


def _encode_morph_chunk(morph: VladMorph) -> bytes:
    mesh_b = morph.mesh_name.encode("utf-8")
    name_b = morph.name.encode("utf-8")
    parts = [
        struct.pack("<I", len(mesh_b)),
        mesh_b,
        struct.pack("<I", len(name_b)),
        name_b,
        struct.pack("<fI", morph.weight, len(morph.deltas)),
    ]
    for d in morph.deltas:
        parts.append(MORPH_DELTA_STRUCT.pack(*d))
    return b"".join(parts)


def _decode_morph_chunk(payload: bytes) -> VladMorph:
    off = 0
    (mlen,) = struct.unpack_from("<I", payload, off)
    off += 4
    mesh_name = payload[off : off + mlen].decode("utf-8")
    off += mlen
    (nlen,) = struct.unpack_from("<I", payload, off)
    off += 4
    name = payload[off : off + nlen].decode("utf-8")
    off += nlen
    weight, dcount = struct.unpack_from("<fI", payload, off)
    off += 8
    deltas = []
    for _ in range(dcount):
        deltas.append(MORPH_DELTA_STRUCT.unpack_from(payload, off))
        off += MORPH_DELTA_STRUCT.size
    return VladMorph(mesh_name=mesh_name, name=name, weight=weight, deltas=deltas)


def write_vlad(path: str | Path, doc: VladDocument) -> None:
    chunks: list[tuple[bytes, bytes]] = []
    if doc.manifest is not None:
        chunks.append((TAG_MFST, json.dumps(doc.manifest).encode("utf-8")))
    for mesh in doc.meshes:
        chunks.append((TAG_MESH, _encode_mesh_chunk(mesh)))
    for morph in doc.morphs:
        chunks.append((TAG_MRPH, _encode_morph_chunk(morph)))
    for tex in doc.textures:
        chunks.append((TAG_TXTR, _encode_texture_chunk(tex)))

    with open(path, "wb") as f:
        f.write(struct.pack("<4sHHII", VLAD_MAGIC, VLAD_VERSION, 0, len(chunks), 0))
        for tag, payload in chunks:
            f.write(struct.pack("<4sI", tag, len(payload)))
            f.write(payload)


def read_vlad(path: str | Path) -> VladDocument:
    with open(path, "rb") as f:
        header = f.read(16)
        magic, version, _flags, chunk_count, _reserved = struct.unpack("<4sHHII", header)
        if magic != VLAD_MAGIC:
            raise ValueError(f"Invalid .vlad magic: {magic!r}")
        if version != VLAD_VERSION:
            raise ValueError(f"Unsupported .vlad version: {version}")

        doc = VladDocument()
        for _ in range(chunk_count):
            tag, length = struct.unpack("<4sI", f.read(8))
            payload = f.read(length)
            if tag == TAG_MFST:
                doc.manifest = json.loads(payload.decode("utf-8"))
            elif tag == TAG_MESH:
                doc.meshes.append(_decode_mesh_chunk(payload))
            elif tag == TAG_MRPH:
                doc.morphs.append(_decode_morph_chunk(payload))
            elif tag == TAG_TXTR:
                doc.textures.append(_decode_texture_chunk(payload))
        return doc
