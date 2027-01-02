# CelestiaDSL — Rastreador de los 16 Desafíos de Ingeniería

- [x] **Desafío 01** — Generador Dual de Esquemas (`./celc --emit-schemas` -> `.gbnf` + `JSON Schema`, ampliado v1.3 + entrada `CelJSON`)
- [x] **Desafío 02** — Motor Cromático `OKLab` + `OKLabContrastPass` + sombras cálidas MToon 1.0
- [x] **Desafío 03** — Diagnósticos Deterministas `AI-Repair` en 1 línea + suite de 50 scripts ASan/UBSan
- [x] **Desafío 04** — Cuerpo Completo en Pose T Ortogonal con Uniones $C^1$ y simetría bilateral verificada
- [x] **Desafío 05** — Manos Estilizadas Anime Articulables (5 dedos + `Hand_L`/`Hand_R` en VRM 1.0)
- [x] **Desafío 06** — Rostro Anime 3D (esclerótica + iris coloreado por `iris_primary` + `eye_shape`)
- [x] **Desafío 07** — Sastrería de Extremidades (`detached_puff_cuff`, `thigh_high_stockings`, `heeled_boots`)
- [x] **Desafío 08** — Recortes Internos Geodésicos (`cutout(chest.sternum): diamond` + bisel dorado en inglete)
- [x] **Desafío 09** — Eliminación Analítica de Geometría Oculta (*Topological Occlusion Culling* + `--no-cull`)
- [x] **Desafío 10** — Empaquetado de *Vertex Colors* NPR (`COLOR_0` 16-bit normalizado: `R=AO`, `G=Thresh`, `B=Outline`, `A=Spec`)
- [x] **Desafío 11** — Horneador Procedural de Mapa SDF Facial de 16 Bits (`./celc --bake-sdf out/face_sdf_16bit.pgm`)
- [x] **Desafío 12** — Empaquetador de Atlas UV Rectificado multi-prioridad (`pack_uv_atlas_soa`, padding ≥8 px, 0% solapamiento + hoja de inspección `--uv-atlas`)
- [x] **Desafío 13** — Auto-Rigging Humanoide 52 Huesos y *Skinning* Diferencial por Material (hardware rígido Stratum-4 `1.0` + transiciones suaves multi-hueso `smoothstepf`)
- [x] **Desafío 14** — Exportador Nativo `VRM 1.0` Completo (`SpringBones` en trenzas/faldones/capas + Morph Targets faciales reales `blink`/`aa`/`happy` en `VRMC_vrm.expressions.preset`)
- [ ] **Desafío 15** — Fusión de Kernels SIMD (`AVX2`/`AVX-512`) y Backend `Vulkan Compute`
- [x] **Desafío 16** — Renderizador Ortogonal Headless de 4 Vistas con sombreado Phong toon por píxel + AO `COLOR_0` + `--uv-atlas` (`render_turnaround.py`) + MCP `celestia_render_turnaround`

## Hitos de QA e Integración v1.3
- **`cel-audit` de 12 Compuertas Cuantitativas (`tools/cel_audit.py`)**: mantiene las 9 compuertas base (`GATE_DEGEN_TRIS`, `GATE_2MANIFOLD`, `GATE_LOD0_BUDGET`, `GATE_UNIT_NORMALS`, `GATE_CRANIAL_DEPTH` con fallback `[0.80..1.05]` usando `y > 0.84*max_y` para `--base-mesh` sin `Mat_Head_AnimeFace`, `GATE_NO_BLACK_OUTLINE`, `GATE_SKIN_WEIGHTS`, `GATE_VRM1_SCHEMA`, `GATE_SPRING_CHAINS`) y añade:
  - `GATE_UV_ATLAS_PACKED` (Desafío 12): UVs finitas en `[0.0, 1.0]` y `0` solapamientos de bounding-box entre submeshes.
  - `GATE_DIFF_SKINNING` (Desafío 13): hardware Stratum-4 (`Vision`/`CutoutTrim`) 100% rígido a 1 hueso (`max(w) >= 0.99999`) + `>= 200` vértices orgánicos/ropa con transición suave multi-hueso (`>= 2` pesos `> 0.01`).
  - `GATE_VRM_EXPRESSIONS` (Desafío 14): presets `blink`, `aa` y `happy` con `morphTargetBinds` no vacíos, `targets` en `meshes[0].primitives[0]` y deltas `POSITION` no nulos en al menos una primitiva facial.
- **Pipeline `--base-mesh <mesh.obj>`**: perfil radial cilíndrico `ObjBodyProfile` para ajuste conforme sin clipping, occlusion culling sobre torso OBJ y ensamblaje completo de rostro/cabello/mangas/medias/botas.
- **Perfilado de Rendimiento (`--bench`)**: temporización por fase en milisegundos con `clock_gettime(CLOCK_MONOTONIC)` (`[CEL-BENCH]`).
- **Showcase masculino**: `examples/electro_ronin_male.cel` (`tall_male`, `1.76m`, `high_ponytail`, 4 capas con `draped_cape` + `lining_color` + `rigid_metal_brooch`).
