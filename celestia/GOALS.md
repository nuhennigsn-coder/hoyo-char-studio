# CelestiaDSL — Los 7 Goals Fundacionales (Constitución del Lenguaje)

1. **Compresión Semántica Extrema**: 80–160 líneas `.cel` (~600–1,200 tokens) → personaje jugable completo de 35k–55k triángulos, sin exponer vértices ni topología cruda.
2. **Inmunidad Estructural por Construcción (*Zero-Garbage Output*)**: operadores cerrados sobre variedades limpias, apilamiento físico `layer 1..8`, `OKLab` sin sombras grises ni `#000000`, y bloqueo automático vía `celc --strict-qa`.
3. **Determinismo Bit a Bit Multiplataforma**: aritmética entera exacta (`QLength64`, `QUnit16`, `QAngle32`) con conversión a `float32` solo al serializar el binario `.glb`/`.vrm`.
4. **Velocidad de Compilación Sub-Fotograma**: arenas lineales estáticas + `CelMeshSoA` alineado a 64 bytes → `< 25 ms` por personaje completo en CPU (`~20 ms` medidos actualmente).
5. **Universalidad Agnóstica de IA**: isomorfismo `.cel` ↔ `celestia.schema.json` ↔ `celestia.gbnf` + diagnósticos `AI-Repair` de 1 línea.
6. **Autenticidad Visual NPR "Engine-Ready"**: normales esferizadas + `SDF` facial 16-bit + `COLOR_0` NPR + `MToon 1.0` + `VRMC_springBone` + `VRMC_vrm.expressions`.
7. **Desacoplamiento Modular 2D/3D**: pases ortogonales alineados al píxel (`full`, `--bald-pass`, `--hair-only-pass`) vía `render_turnaround.py` y MCP `celestia_render_turnaround`.
