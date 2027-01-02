# CelestiaDSL — Los 7 Goals Fundacionales (Constitución del Lenguaje)

1. **Compresión Semántica Extrema**: 80–160 líneas `.cel` (~600–1,200 tokens) → personaje jugable completo de 35k–55k triángulos, sin exponer vértices ni topología cruda.
2. **Inmunidad Estructural por Construcción (*Zero-Garbage Output*)**: operadores cerrados sobre variedades limpias, apilamiento físico `layer 1..8`, `OKLab` sin sombras grises ni `#000000`, y bloqueo automático vía `celc --strict-qa` + `cel-audit` (15 compuertas).
3. **Determinismo Bit a Bit Multiplataforma**: aritmética entera exacta (`QLength64`, `QUnit16`, `QAngle32`) con conversión a `float32` solo al serializar el binario `.glb`/`.vrm`, verificado por hash `BLAKE3-256`.
4. **Velocidad de Compilación Sub-Fotograma**: arenas lineales estáticas + `CelMeshSoA` alineado a 64 bytes + kernels `AVX2+FMA` → `< 25 ms` por personaje completo en CPU.
5. **Universalidad Agnóstica de IA**: isomorfismo `.cel` ↔ `celestia.schema.json` ↔ `celestia.gbnf` + diagnósticos `AI-Repair` de 1 línea.
6. **Autenticidad Visual NPR "Engine-Ready"**: normales esferizadas + `SDF` facial 16-bit + `COLOR_0` NPR + `MToon 1.0` + `VRMC_springBone` + `VRMC_vrm.expressions` (5 presets) + SPIR-V 1.3 `celestia_eval.comp`.
7. **Desacoplamiento Modular 2D/3D**: pases ortogonales alineados al píxel (`--export-layer=all|bald_body|hair_only|outfit_only`, `--bald-pass`, `--hair-only-pass`, `celestiaBounds`) vía `render_turnaround.py` y MCP `celestia_render_turnaround`.

## Métricas Verificadas en CelestiaDSL v2.1 (`tests/run_v14_goals_qa.py` — 7/7 PASS)

| Goal | Verificación Cuantitativa | Resultado Exacto Medido (v2.1) | Estado |
| --- | --- | --- | --- |
| **1. Compresión Semántica** | Líneas `.cel` `< 160` → `35k–55k` tris | `emerald=73L`, `cryo=83L`, `aaa_v12=97L`, `electro_ronin=95L`, `astral_hydro_v14=103L` | **PASS** |
| **2. Inmunidad Estructural** | `celc --strict-qa` + `cel-audit` (**20 compuertas**) en 6 targets | **20/20** en los 6: `44,992` / `45,136` / `43,917` / `46,812` / `47,897` / `49,489` tris (`--base-mesh`) | **PASS** |
| **3. Determinismo `BLAKE3`** | Round-trip `.cel` → `--emit-json` → `.vrm` (`0` bytes diff) | `ir_blake3=636bb4f260a4dd7c...`, `out_blake3=cd8f6e62a48a7d58...`, `bytes_eq=True` | **PASS** |
| **4. Velocidad Sub-Fotograma** | Mínimo de 3 corridas `--bench` (`astral_hydro_sovereign_v14.cel`) | `avx2+fma=23.13 ms`, `scalar=23.38 ms`, `vulkan_fallback=23.30 ms` | **PASS** |
| **5. Universalidad IA** | `0`-diff de esquemas + `AI-Repair` de 1 línea | `gbnf_0diff=True`, `schema_0diff=True`, `err_lines=1` (`[CEL-ERR ...]`) | **PASS** |
| **6. NPR Engine-Ready + DNA** | Emisión SPIR-V 1.3 + 4 texturas embebidas (Atlas, SDF 16-bit, ILM RGBA8, Normal RGB8) | `spv_magic=0x07230203` (`164 B`), `emb_sdf16_ok=True`, `emb_ilm_ok=True`, `emb_nrm_ok=True` | **PASS** |
| **7. Capas Modulares 2D/3D** | `--export-layer=bald_body` y `hair_only` vs `all` | `bounds_eq=True`, `max_drift=0.000000 m`, `bald_prims=12`, `hair_prims=4` | **PASS** |
