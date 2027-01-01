# Especificación del formato binario `.vlad` (v1)

`.vlad` es el formato nativo de personajes de **hoyo-char-studio** (nombrado en guiño a *Blood*). Está diseñado para almacenar en un único archivo binario, rápido y extensible todo lo que requiere un personaje estilo Genshin Impact / HoYoverse.

## Estructura general (Little-Endian)

```text
Offset  Tamaño   Campo
0       4 bytes  Magic: "VLAD" (0x56, 0x4C, 0x41, 0x44)
4       2 bytes  Version: u16 = 1
6       2 bytes  Flags: u16 (reservado, 0 en v1)
8       4 bytes  ChunkCount: u32
12      4 bytes  Reserved: u32 = 0
----------------------------------------------------
[Chunk 0 .. Chunk N-1]
  +0    4 bytes  Tag (FourCC ASCII)
  +4    4 bytes  PayloadLength (u32, bytes)
  +8    L bytes  Payload
```

## Chunks estándar (FourCC)

| Tag | Nombre | Contenido | Estado |
| :--- | :--- | :--- | :--- |
| `MFST` | Manifest | JSON UTF-8 del `CharacterManifest` (`schemas/character_manifest.schema.json`) | v1 (activo) |
| `MESH` | Mesh Block | Malla GPU-ready (`name`, `vertices` con `position`, `normal`, `smooth_normal`, `uv`, `color`, e `indices` `u32`). Puede haber múltiples chunks `MESH`. | v1 (activo) |
| `MRPH` | Morphs | Shape Keys dispersos y Lattice 5×5×5 | Reservado (Fase 2) |
| `TXTR` | Textures | Face SDF 16-bit lineal, Shadow Ramp y canales Fabric DNA | Reservado (Fase 2–3) |
| `RIGP` | Rig & Physics | Esqueleto, twist bones, SpringBones y colisionadores | Reservado (Fase 5) |
| `QAMT` | QA Metadata | Último reporte de clipping/UVs y hash de integridad | Reservado (Fase 4) |

## Layout binario del chunk `MESH`

```text
u32         name_len
[u8; N]     name_utf8
u32         vertex_count
[Vertex; V] packed 60 bytes/vert:
              position:      [f32; 3] (12 B)
              normal:        [f32; 3] (12 B)
              smooth_normal: [f32; 3] (12 B)
              uv:            [f32; 2] ( 8 B)
              color:         [f32; 4] (16 B)
u32         index_count
[u32; I]    triangle indices
```

## Compatibilidad hacia adelante

Los lectores deben saltar cualquier chunk cuyo `Tag` no reconozcan usando `PayloadLength`. Así, herramientas ligeras en **Blood** o **Python** pueden leer únicamente `MFST` o `MESH` sin necesidad de entender física o texturas.
