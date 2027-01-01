# Arquitectura Técnica — `hoyo-char-studio`

## Principios de diseño

1. **Un solo contrato de personaje (`character.json`)**: todo módulo (Rust, Blood o Python) lee y valida contra `schemas/character_manifest.schema.json`.
2. **Aislamiento de Blood**: Blood se ejecuta como binarios CLI/kernels deterministas (entrada archivo/stdin → salida archivo/JSON/binario) o módulos WASM. Así, cualquier cambio *breaking* en Blood pre-alpha no bloquea la compilación del estudio en Rust.
3. **GPU-first para NPR**: el visor se construye sobre `wgpu` + `WGSL`, lo que permite ejecutarse de forma nativa en Linux/Windows/macOS y compilarse a WebAssembly en el navegador.
4. **Interoperabilidad total con Blender**: el puente Python (`bpy`) permite importar y exportar sin perder datos hacia los kits ya existentes.

## Flujo de datos

```text
  [Assets: PMX / glTF / OBJ / PNG / .blend]
                   │
                   ▼
     (Python: blender_bridge / fabric_dna)
                   │  normaliza texturas + manifest JSON
                   ▼
        ┌─────────────────────┐
        │   character.json    │ ◄── schemas/character_manifest.schema.json
        └──────────┬──────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
 [Rust: hcs-core/npr]   [Blood: CLIs rápidos]
  - Visor wgpu + WGSL    - sdf-baker (16-bit)
  - Morphs / Lattice     - mesh-audit (UV/topo)
  - BVH / Clip detect    - palette-check
  - SpringBones / Poses
        │
        ▼
 [Export: GLB / VRM 1.0 / PMX / QA Report]
```

## Crates Rust planificados (`crates/`)

- `hcs-core`: estructuras de malla, transformaciones (`glam`), morphs, normales personalizadas, manifiesto `character.json`.
- `hcs-io`: parsers y exportadores (`obj`, `gltf`/`glb`, `pmx`, `vrm`).
- `hcs-npr`: pipelines `wgpu`, gestión de texturas, rampas y uniforms de shaders Genshin/HoYoverse.
- `hcs-physics`: SpringBones (Verlet/XPBD), colisionadores esféricos/cápsula y poses de estrés.
- `hcs-qa`: BVH espacial, detección de clipping en reposo y pose, reporte JSON.
- `hcs-app`: ventana nativa (`winit` + `egui`), cámara orbital, paneles de edición y bridge a herramientas Blood/Python.

## Contratos de shaders WGSL (`shaders/`)

Todos los shaders NPR comparten un grupo de uniforms coherente:
- `dir_light`: dirección e intensidad de la luz principal (controla Face SDF y sombras cel).
- `shadow_ramp_tex`: textura 1D/2D de rampa con transición suave SSS cálida.
- `outline_width`, `outline_color`: parámetros de Inverted Hull con normales suavizadas.
- `rim_color`, `rim_power`: silhouette rim light dependiente de ángulo/profundidad.
- `angel_ring_params` (cabello): posición, ancho, intensidad y tinte del brillo anisotrópico.
