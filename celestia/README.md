# CelestiaDSL v1.0

**CelestiaDSL** (`.cel`) es un lenguaje de programación declarativo y compilador AOT en C23 orientado a datos (SoA + punto fijo sub-nanométrico `QLength64`) diseñado para que **cualquier IA** (desde modelos en la nube hasta modelos locales compactos) genere personajes 3D estilo anime / HoYoverse (Genshin Impact) con topología limpia, cero clipping entre capas y rigging humanoide listo para motor gráfico.

## Características (M1–M4)
- **Parser LL(1) Zero-Copy & Tipos Físicos Exactos**: `QLength64` (1 unidad = 2^-32 m) y `QUnit16` (`[0.0, 1.0]`), con solver ascendente de capas anti-clipping (`layer 1..8`).
- **Cuerpo Anime Completo en Pose T**: torso parametrizado, cráneo anime, brazos, manos, piernas, pies, `sleeves` (`detached_puff_cuff`) y `footwear` (`heeled_boots`).
- **Cabello StrandField**: casquete base, flequillo, mechones laterales, trenza de 3 cabos entrelazados y lazo con repulsión SDF, transporte paralelo de Bishop y perfil diamante de 6 caras.
- **Sastrería Geodésica**: `wrap_bodice`, `structured_vest`, `pleated_skirt`, `gold_piping` y `split_swallowtail` con bordes sellados.
- **Exportador Binario Directo**:
  - `.glb` (glTF 2.0 con `SKIN`, `JOINTS_0`, `WEIGHTS_0` y 15 huesos humanoides).
  - `.vrm` (VRM 1.0 con `VRMC_vrm` + `VRMC_materials_mtoon` cel-shading y outlines).
- **Puente Universal para IA**: incluye gramática [`grammar/celestia_v1.gbnf`](grammar/celestia_v1.gbnf), [`grammar/celestia.schema.json`](grammar/celestia.schema.json) y [`PROMPT_KIT.md`](PROMPT_KIT.md).

## Compilación y Uso

```bash
make
./celc examples/emerald_pyro_alchemist.cel -o out/emerald_pyro_alchemist.glb
./celc examples/emerald_pyro_alchemist.cel -o out/emerald_pyro_alchemist.vrm
```
