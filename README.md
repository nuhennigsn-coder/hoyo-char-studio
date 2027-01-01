# hoyo-char-studio

Estudio 3D híbrido (**Rust + Blood + Python**) diseñado **específicamente** para crear, personalizar, auditar y exportar personajes estilo **Genshin Impact / HoYoverse**.

En lugar de replicar todo Blender (millones de líneas genéricas), **hoyo-char-studio** se enfoca al 100% en lo que define el pipeline de personajes anime AAA:
- **Look NPR nativo en GPU** (Face SDF, Ramp Shadows con SSS cálido, Angel Ring en cabello, ojos con parallax/stencil, Inverted Hull Outlines con normales suavizadas).
- **Herramientas dedicadas** para cara, cuerpo, cabello 2.5D/3D, ropa por capas, Fabric DNA y física secundaria.
- **QA automática** (detección de clipping piel/ropa, continuidad de UVs, normales anormales, contratos de shaders).
- **Interoperabilidad** con `.pmx`, `.gltf`/`.glb`, `.vrm` y puente directo con Blender y tus kits existentes.

## Arquitectura híbrida

```text
┌────────────────────────────────────────────────────────────────┐
│                  hoyo-char-studio (Desktop / WASM)             │
├────────────────────────────────────────────────────────────────┤
│  Rust (Core & GPU)                                             │
│  ├─ Visor 3D en tiempo real (wgpu + shaders WGSL NPR)          │
│  ├─ Mallas, morphs (Shape Keys / Lattice), normal transfer     │
│  ├─ Parsers/exportadores (PMX, glTF/GLB, VRM, OBJ)             │
│  ├─ Física secundaria (SpringBones / XPBD) & BVH               │
│  └─ UI nativa (egui / iced)                                    │
├────────────────────────────────────────────────────────────────┤
│  Blood (Compute rápido y verificado — aislado en módulos)      │
│  ├─ Baker paralelo de Face SDF (16-bit lineal)                 │
│  ├─ Auditores rápidos de topología/UV/contratos                │
│  ├─ Verificación basada en propiedades (property testing)      │
│  └─ Herramientas CLI / WASM experimentales de alto rendimiento │
├────────────────────────────────────────────────────────────────┤
│  Python (Automatización, IA & Blender Bridge)                  │
│  ├─ Puente headless con Blender (bpy) para kits heredados      │
│  ├─ Orquestación de Fabric DNA / texturas / paletas            │
│  ├─ API de scripting y macros para creación por lotes          │
│  └─ Integración con herramientas de agentes y QA visual        │
└────────────────────────────────────────────────────────────────┘
```

> **Por qué híbrido:** Rust aporta estabilidad de producción, ecosistema gráfico maduro (`wgpu`) y rendimiento nativo. Blood (actualmente en pre-alpha) se usa donde brilla —kernels deterministas, CLIs rápidos y pruebas por propiedades— sin poner en riesgo la estabilidad del estudio. Python conecta el estudio con IA, automatización y Blender.

## Estructura del repositorio

```text
hoyo-char-studio/
├── PLAN.md                 # Plan maestro y hoja de ruta por fases
├── docs/
│   └── architecture.md     # Arquitectura técnica y contratos de datos
├── schemas/
│   └── character_manifest.schema.json
├── crates/                 # Core y app nativa en Rust (Fase 1+)
├── blood/                  # Kernels/CLIs rápidos en Blood (Fase 2+)
├── python/                 # Scripts, Blender bridge y pipelines de IA
└── shaders/                # Librería de shaders WGSL estilo Genshin/HoYoverse
```

## Ecosistema relacionado

Este estudio aprovecha los estándares y contratos de los repositorios existentes:
- `genshin-face-mastery-kit` — Topología facial sagrada, Face SDF, morphs y ojos.
- `hoyo-body-mastery-kit` — Proporciones canónicas, escala 1.68 m y deformación.
- `hoyo-astral-hair-25d` / `hoyoverse-hair-mastery-skill` — Cabello 2.5D/3D, Angel Ring y transferencia de normales.
- `hoyo-fabric-dna` — Contratos de 7 canales para telas y paletas multi-rampa.
- `hoyoverse-cloth-re` — Detección de errores/clipping y contratos de ropa.

## Estado actual

- **Fase 0 (en curso):** Definición de arquitectura, plan maestro y esquema de manifiesto de personaje.
- Ver detalles completos en [PLAN.md](./PLAN.md) y [docs/architecture.md](./docs/architecture.md).
