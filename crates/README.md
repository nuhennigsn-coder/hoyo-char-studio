# `crates/` — Core y App nativa (Rust)

Aquí vivirá el workspace de Cargo a partir de la **Fase 1**:

- `hcs-core`: Mallas, morphs (Shape Keys / Lattice 5×5×5), normales personalizadas y lectura/escritura de `character.json`.
- `hcs-io`: Importación/exportación de `OBJ`, `glTF`/`GLB`, `VRM 1.0` y `PMX`.
- `hcs-npr`: Renderizador `wgpu` + gestión de shaders WGSL estilo Genshin/HoYoverse.
- `hcs-physics`: Solver SpringBones (Verlet/XPBD), colisionadores y banco de poses de estrés.
- `hcs-qa`: BVH espacial y detector de clipping piel ↔ ropa en reposo y pose.
- `hcs-app`: Aplicación de escritorio (`winit` + `egui`) y orquestador de herramientas Blood/Python.
