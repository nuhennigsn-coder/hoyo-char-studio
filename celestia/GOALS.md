# CelestiaDSL — Los 7 Goals Fundacionales (Constitución del Lenguaje)

1. **Compresión Semántica Extrema**: 80–160 líneas `.cel` (~600–1,200 tokens) → personaje jugable completo de 35k–55k triángulos, sin exponer vértices ni topología cruda.
2. **Inmunidad Estructural por Construcción (*Zero-Garbage Output*)**: operadores cerrados sobre variedades limpias, apilamiento físico `layer 1..8`, `OKLab` sin sombras grises ni `#000000`, y bloqueo automático vía `celc --strict-qa` + `cel-audit` (15 compuertas).
3. **Determinismo Bit a Bit Multiplataforma**: aritmética entera exacta (`QLength64`, `QUnit16`, `QAngle32`) con conversión a `float32` solo al serializar el binario `.glb`/`.vrm`, verificado por hash `BLAKE3-256`.
4. **Velocidad de Compilación Sub-Fotograma**: arenas lineales estáticas + `CelMeshSoA` alineado a 64 bytes + kernels `AVX2+FMA` → `< 25 ms` por personaje completo en CPU.
5. **Universalidad Agnóstica de IA**: isomorfismo `.cel` ↔ `celestia.schema.json` ↔ `celestia.gbnf` + diagnósticos `AI-Repair` de 1 línea.
6. **Autenticidad Visual NPR "Engine-Ready"**: normales esferizadas + `SDF` facial 16-bit + `COLOR_0` NPR + `MToon 1.0` + `VRMC_springBone` + `VRMC_vrm.expressions` (5 presets) + SPIR-V 1.3 `celestia_eval.comp`.
7. **Desacoplamiento Modular 2D/3D**: pases ortogonales alineados al píxel (`--export-layer=all|bald_body|hair_only|outfit_only`, `--bald-pass`, `--hair-only-pass`, `celestiaBounds`) vía `render_turnaround.py` y MCP `celestia_render_turnaround`.

## Métricas Verificadas en CelestiaDSL v1.6 (`tests/run_v14_goals_qa.py` — 7/7 PASS)

| Goal | Verificación Cuantitativa | Resultado Exacto Medido (v1.6) | Estado |
| --- | --- | --- | --- |
| **1. Compresión Semántica** | Líneas `.cel` `< 160` → `35k–55k` tris | `emerald=73L`, `cryo=75L`, `aaa_v12=94L`, `electro_ronin=88L`, `astral_hydro_v14=100L` | **PASS** |
| **2. Inmunidad Estructural** | `celc --strict-qa` + `cel-audit` (15 compuertas) en 6 targets | **15/15** en los 6: `42,964` / `43,788` / `41,537` / `43,704` / `45,545` / `48,069` tris (`--base-mesh`) | **PASS** |
| **3. Determinismo `BLAKE3`** | Round-trip `.cel` → `--emit-json` → `.vrm` (`0` bytes diff) | `ir_blake3=382455026e69ea0cb08290e636743a9ab63c5a9af55bd295631e9ecdea350c36`, `out_blake3=bc8de67a0c68ae95bfbef98a4a34074d93904c3b818daee6360ae82d793886eb`, `bytes_eq=True` (`3,295,512 B` incl. PNG 512×512) | **PASS** |
| **4. Velocidad Sub-Fotograma** | Mínimo de 3 corridas `--bench` (`astral_hydro_sovereign_v14.cel`) | `avx2+fma=23.59 ms`, `scalar=23.91 ms`, `vulkan_fallback=22.87 ms` (`avx2+fma`; `base=1.46 ms`) | **PASS** |
| **5. Universalidad IA** | `0`-diff de esquemas + `AI-Repair` de 1 línea | `gbnf_0diff=True`, `schema_0diff=True`, `err_lines=1` (`[CEL-ERR ...]`) | **PASS** |
| **6. NPR Engine-Ready** | Emisión SPIR-V 1.3 + mapa SDF facial 16-bit lineal + atlas PNG 512×512 | `spv_magic=0x07230203` (`164 B`), `P5 512x512 65535` OK, `CelestiaAtlas` embebido | **PASS** |
| **7. Capas Modulares 2D/3D** | `--export-layer=bald_body` y `hair_only` vs `all` | `bounds_eq=True`, `max_drift=0.000000 m`, `bald_prims=12`, `hair_prims=2` | **PASS** |
