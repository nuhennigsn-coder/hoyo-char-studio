# CelestiaDSL — Rastreador de los 16 Desafíos de Ingeniería (16/16 COMPLETADOS)

- [x] **Desafío 01** — Generador Dual de Esquemas (`./celc --emit-schemas` -> `.gbnf` + `JSON Schema`, ampliado v1.4 + `--emit-json` round-trip bit-exacto con `BLAKE3`)
- [x] **Desafío 02** — Motor Cromático `OKLab` + `OKLabContrastPass` + sombras cálidas MToon 1.0
- [x] **Desafío 03** — Diagnósticos Deterministas `AI-Repair` en 1 línea + suite de 50 scripts ASan/UBSan (`crashes=0`)
- [x] **Desafío 04** — Cuerpo Completo en Pose T Ortogonal con Uniones $C^1$ y simetría bilateral verificada (`mean_x=-0.000000`)
- [x] **Desafío 05** — Manos Estilizadas Anime Articulables (5 dedos con 3 falanges cada uno + 30 huesos de dedos en VRM 1.0)
- [x] **Desafío 06** — Rostro Anime 3D con aparato ocular de 7 piezas (iris cóncavo, pupila flotante `diamond`/`star`/`slit`/`round` con paralaje, destellos duales, sombra palpebral, pestañas 3D, cejas) + caja bucal 3D (`Face_OralCavity` + `Face_Teeth` + colmillo opcional `fang`)
- [x] **Desafío 07** — Sastrería de Extremidades (`detached_puff_cuff`, `thigh_high_stockings`, `heeled_boots`, tapas cerradas de puño)
- [x] **Desafío 08** — Recortes Internos Geodésicos (`diamond`, `teardrop`, `heart_stylized`, `keyhole` + bisel dorado en inglete) + forro interior contrastante (`Layer%u_SwallowtailLining`)
- [x] **Desafío 09** — Eliminación Analítica de Geometría Oculta (*Topological Occlusion Culling* + `--no-cull`)
- [x] **Desafío 10** — Empaquetado de *Vertex Colors* NPR (`COLOR_0` 16-bit normalizado: `R=AO`, `G=Thresh`, `B=Outline`, `A=Spec`)
- [x] **Desafío 11** — Horneador Procedural de Mapa SDF Facial de 16 Bits (`./celc --bake-sdf out/face_sdf_16bit.pgm`)
- [x] **Desafío 12** — Empaquetador de Atlas UV Rectificado multi-prioridad (`pack_uv_atlas_soa`, padding ≥8 px, 0% solapamiento + hoja de inspección `--uv-atlas`)
- [x] **Desafío 13** — Auto-Rigging Humanoide 52 Huesos Oficiales VRM 1.0 + 4 *twist bones* + 8 *SpringBones* (64 joints totales) y *Skinning* Diferencial por Material (hardware rígido Stratum-4 `1.0` + transiciones suaves multi-hueso)
- [x] **Desafío 14** — Exportador Nativo `VRM 1.0` Completo (`SpringBones` en trenzas/faldones/capas + 5 Morph Targets faciales reales `blink`/`aa`/`ih`/`ou`/`happy` en `VRMC_vrm.expressions.preset`)
- [x] **Desafío 15** — Fusión de Kernels SIMD (`AVX2+FMA`: LUT `TorsoAzimuthCache`, remapeo UV 8-wide, auditoría de normales 8-wide) y Backend `Vulkan Compute` (`libvulkan.so.1` probe dinámico con fallback limpio, shader GLSL 450 `celestia/shaders/celestia_eval.comp` y emisor binario SPIR-V 1.3 `./celc --emit-spirv`)
- [x] **Desafío 16** — Renderizador Ortogonal Headless de 4 Vistas (`render_turnaround.py`) con sombreado Phong toon por píxel, AO `COLOR_0`, `--uv-atlas`, `--expression`/`--expr-sheet` 2×2, registro de cámara `celestiaBounds` con deriva `0 px`, y MCP `celestia_render_turnaround` / `celestia_audit`

## Hitos de QA e Integración v1.4 (16/16 Desafíos + 15 Compuertas)
- **`cel-audit` de 15 Compuertas Cuantitativas (`tools/cel_audit.py`)**: mantiene las 12 compuertas v1.3 (con Gate 12 ampliado a `blink`, `aa`, `ih`, `ou`, `happy`) y añade:
  - `GATE_HUMANOID_52`: `>= 52` `humanBones` oficiales VRM 1.0 y `>= 60` joints en el esqueleto (`64` emitidos).
  - `GATE_ORAL_7EYE`: presencia verificada del aparato ocular de 7 piezas, boca, `Mat_Face_OralCavity` y `Mat_Face_Teeth`.
  - `GATE_ROM_6POSE`: prueba de tortura FK+LBS en stdlib puro sobre 6 poses extremas (`A_Pose_40deg`, `Arms_Overhead_135deg`, `Elbow_Knee_110deg`, `Spine_Twist_35deg`, `Deep_Stride_75deg`, `Head_Turn_Pitch`) con `0` vértices no finitos o explotados.
- **Showcase estrella v1.4**: `examples/astral_hydro_sovereign_v14.cel` (`tall_female`, `1.74m`, pupila `star`, caja bucal 3D + colmillo `fang`, recorte `teardrop`, falda plisada, faldones `split_swallowtail` con forro contrastante, broche rígido Vision, `100` líneas -> `53,019` triángulos).
- **Suite de los 7 Goals (`tests/run_v14_goals_qa.py`)**: **7/7 PASS**, incluyendo **15/15** en los 6 modelos de prueba (`emerald_pyro_alchemist`, `cryo_archon_duelist`, `aaa_alchemist_v12`, `electro_ronin_male`, `astral_hydro_sovereign_v14` y `aaa_alchemist_v12 --base-mesh`).
- **Pipeline `--base-mesh <mesh.obj>`**: perfil radial cilíndrico `ObjBodyProfile` para ajuste conforme sin clipping, occlusion culling sobre torso OBJ y ensamblaje completo de rostro/cabello/mangas/medias/botas.
- **Perfilado de Rendimiento (`--bench`)**: temporización por fase en milisegundos con `clock_gettime(CLOCK_MONOTONIC)` (`[CEL-BENCH]`, backends `--backend=auto|avx2|scalar|vulkan`).
- **Exportación Modular (`--export-layer=all|bald_body|hair_only|outfit_only`)**: `0.000000 m` de deriva en vértices y `celestiaBounds` idénticos.

## Overhaul Visual y Anatómico v1.5 (Estilo HoYoverse + Render 2×2 SSAA)
- **Anatomía y Silueta**: repisa clavicular/hombro sin cuernos en Pose T, transición cadera→muslo continua (sin escalón horizontal) y proyección glútea proporcional manteniendo la LUT `az_*` de 65 entradas (`avx2+fma=21.73 ms`).
- **Rostro y Ojos Joya**: mandíbula en V estilizada, orejas anime, normales SDF frontales, iris cóncavo de 3 anillos con gradiente joya (`COLOR_0.R/A`), rubor en mejillas/nariz (`COLOR_0.G`), pestañas con ala y morph `HAPPY` sin sangrado oscuro de la cavidad bucal.
- **Sastrería y Cabello**: escotes semánticos (`sweetheart`, `high_mandarin`, `off_shoulder`, `v_plunge`, `halter`), bodysuit completo en V con ribete dorado inferior (`Layer%u_HemGoldTrim`) cuando no hay falda/shorts, falda plisada en línea A anclada a cintura `t=0.35` con envolvente anti-clipping glútea, faldones `split_swallowtail` con envolvente consciente de falda, broche Vision octagonal ajustado y mangas `detached_puff_cuff` estilizadas.
- **Renderizador `render_turnaround.py` 2×2 SSAA**: fondo degradado de estudio (`#ECEFF6 -> #D8DDEA`), SSS coral en terminador de piel, *Angel-Ring* anisotrópico de cabello, especular MatCap dorado, gema Vision emisiva y umbral de contorno interno calibrado (`z_thresh >= 0.042`).
- **Suite v1.5 verificada**: **50/50** ASan+UBSan, Level 2 PASS, Level 3 PASS y **7/7 Goals QA** con **15/15** compuertas en los 6 objetivos (`45,039` tris en `astral_hydro_sovereign_v14.cel`).

## Atlas Procedural PNG 512×512, Ojos Joya Anulares y Hero Card v1.6
- **Ojos joya anulares sin clipping**: `Face_EyeSclera` reemplazado por anillo cuádruple abierto de 24 segmentos alrededor del iris cóncavo de 3 anillos (`Face_EyeIris`), pupila tintada con paralaje, *futae* (doble párpado), acento de pestaña inferior externa y boca curva `Face_OralCavity` + dientes superiores (`Face_Teeth` + colmillo) con morphs `BLINK`, `AA` y `HAPPY` limpios (`◠ ◠`).
- **Cabello y hardware**: `base_cap` con línea frontal retrasada y nuca metida, flequillo descentrado en capas con puntas afiladas (`tip_k >= 0.018`), mechones laterales curvados hacia el mentón, y ribetes dorados contiguos (`Sleeves_GoldTrim`, `Footwear_GoldTrim`, ribete de dobladillo siguiendo pliegues de falda).
- **Atlas PNG 512×512 embebido en C23 puro** (`encode_rgb8_png_stored` + `bake_celestia_atlas_rgb8`): estrías radiales y cáustica de iris, fibras verticales y ombré de cabello, rubor facial, gradiente *sheer-tulle* y encaje en medias, ombré textil con líneas doradas y lengua coral-rosa; `bufferView` compartido para morphs cero no-faciales reduciendo `astral_hydro_sovereign_v14.vrm` de `3.96 MB` a **`3.30 MB`** y reset selectivo de BSS (`base=1.46 ms`).
- **Renderizador `render_turnaround.py` v1.6**: decodificador PNG stdlib (filtros `0..4`), muestreo UV por píxel con `shadeMultiplyTexture` y modo **`--hero`** (`960×540` 2×2 SSAA: vista completa 3/4 `26°` + retrato 3/4 `16°`).
- **Suite v1.6 verificada**: **50/50** ASan+UBSan, Level 2 PASS, Level 3 PASS y **7/7 Goals QA** con **15/15** compuertas en los 6 objetivos (`avx2+fma=23.59 ms`).

## Ojos Simétricos, Cabello Crown-Origin, Arenas Estáticas y Hero Card Posada FK+LBS v1.7
- **Simetría ocular y expresiones limpias**: corregido el signo invertido de `slant` en el ojo/ceja derecho (`side = -1`) en `Face_EyeShadow`, `Face_Eyelashes` y `Face_Eyebrows`; sub-etiquetado `uv_v` (`0.55..1.00` pestaña/ceja principal vs `0.00..0.25` pestaña inferior/*futae*) y coordenada horizontal local `ex_rel` por ojo para que `BLINK` (`◡ ◡`) y `HAPPY` (`◠ ◠`) oculten las líneas fantasma detrás de `Head_AnimeFace`.
- **Cabello Crown-Origin sedoso y rubor malar**: `fringe`, `temple_bridge` y `side_locks` nacen dentro del domo `base_cap` (`v = 0.83..0.90`, `off = 0.60..0.62 * cap_thick`, `root_pinch = 0.12..0.14`) y emergen tangencialmente sin cortes planos; añadidos 6 mechones laterales traseros de enmarcado de hombros en personajes con trenza; suavizado el contraste de fibra en `bake_celestia_atlas_rgb8` (`kind == 2`, `±1.4%`); rubor desplazado a los pómulos externos (`du = 0.078`, `nv = 0.375`).
- **Arenas estáticas BSS y hebilla 3D**: `encode_rgb8_png_stored` (`s_png_raw`/`s_png_out`) y `write_glb_binary` (`s_glb_bin`/`s_glb_json`) eliminan los `malloc`/`calloc`/`free` multimillonarios manteniendo determinismo bit a bit (`export=13.04 ms`, `-31.4%` vs v1.6); `waist_p[65]`/`waist_n[65]` precomputados en `build_pleated_skirt_mesh` y hebilla romboidal dorada 3D de 16 segmentos contigua en `Layer%u_GoldTrim`.
- **Hero Card posada en vivo (`render_turnaround.py` v1.7)**: `_pose_prims_lbs` aplica FK+LBS real de 64 huesos VRM 1.0 (`_HERO_IDLE_POSE`, A-pose contrapposto con codos flexionados hacia adelante, dedos relajados y giro suave de cabeza) únicamente en `--hero`, manteniendo las láminas ortogonales de 4 vistas en T-pose canónica.
- **Suite v1.7 verificada**: **50/50** ASan+UBSan, Level 2 PASS, Level 3 PASS y **7/7 Goals QA** con **15/15** compuertas en los 6 objetivos (`avx2+fma=22.91 ms`).
