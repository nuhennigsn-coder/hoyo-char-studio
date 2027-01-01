# Plan Maestro — `hoyo-char-studio`

## 1. Objetivo

Construir un estudio 3D especializado en **personajes estilo Genshin Impact / HoYoverse**, combinando **Rust + Blood + Python** para obtener:
1. Un **visor/editor rápido y ligero** con look NPR nativo (sin depender de Blender para cada ajuste).
2. Una **suite amplia de herramientas dedicadas** (cara, cuerpo, cabello, ropa, telas/paletas, rigging ligero y QA automática).
3. **Exportación limpia** hacia Blender, Unity (HoyoToon/URP), VRChat/VRM y MMD/PMX.

No buscamos clonar el 100% de Blender (ni fluidos, ni path tracing Cycles, ni escultura libre genérica). Todo módulo debe servir directamente al pipeline de personajes estilo Genshin.

---

## 2. Rol de cada lenguaje

| Lenguaje | Rol principal | Dónde vive | Por qué |
| :--- | :--- | :--- | :--- |
| **Rust** | Motor principal, GPU viewport (`wgpu` + WGSL), UI nativa (`egui`), parsers I/O, BVH, física SpringBone, estado del proyecto | `crates/` | Maduro, memoria segura sin GC, ecosistema 3D/GPU sólido, excelente velocidad. |
| **Blood** | Kernels de cómputo rápidos y herramientas CLI/WASM verificadas (baker de SDF, auditores deterministas de geometría/contratos) | `blood/` | Aprovecha compilación incremental y *property-based testing* de Blood, aislado en procesos/contratos para que su estado *pre-alpha* nunca rompa la app principal. |
| **Python** | Puente con Blender (`bpy`), pipelines de texturas/IA (Fabric DNA, paletas, sheets), scripting de usuario y automatización de QA | `python/` | Conecta de inmediato con tus 6 repos existentes, scripts de Blender y flujos con agentes de IA. |

---

## 3. Suite de herramientas objetivo (orientadas a Genshin)

### A. Face Studio (Rostro y Ojos)
- **Base Mesh Sagrada + Shape Keys / Morphs**: sliders para arquetipos faciales y expresiones (parpadeo, vocales, emociones, compatibilidad ARKit/PMX).
- **Lattice 5×5×5 no destructivo** para ajustar identidad facial sin romper topología ni normales.
- **Face SDF Studio**: generación/edición de mapas SDF 16-bit lineales (horizontalmente simétricos) con preview instantáneo girando la luz solar.
- **Eye Stack & Through-Hair**: control de iris parallax/caustics, dilatación de pupila y render por stencil para ver ojos y cejas a través del flequillo.
- **Perfil y E-Line**: guías visuales de nariz y perfil 3/4.

### B. Body Studio (Cuerpo y Proporciones)
- **5 arquetipos canónicos** (escala normalizada, ej. 1.68 m base y variantes).
- **Sliders paramétricos** seguros (altura, cintura, busto, piernas, hombros) que respetan loops de deformación.
- **Skinning/Culling map**: máscaras para ocultar piel cubierta por ropa (evita clipping invisible y ahorra polígonos).
- **Abnormal Normals Editor**: suavizado/redirección de normales para evitar sombras sucias en clavículas, rodillas y rostro.

### C. Hair Studio (Cabello 2.5D y 3D)
- **Capas modulares**: `ScalpCap`, flequillo (`Bangs`), mechones laterales (`SideLocks`), volumen trasero y colas/accesorios.
- **Herramienta de curvas/paneles 2.5D** con control de ancho, grosor y caída.
- **Normal Transfer esférico/radial** automático desde un volumen craneal para sombreado anime limpio.
- **Shader Angel Ring** en tiempo real con ancho, offset, inclinación y color de brillo configurables.
- **Generador de cartas/UV continuas** con feathering alfa horizontal.

### D. Cloth & Fabric DNA Studio (Ropa y Materiales)
- **Capas por encima del cuerpo** con offset radial y detección automática de penetración.
- **Integración Fabric DNA (7 canales)**: base, normal/weave, metallic/smoothness, máscara de borde, ramp ID, AO, emisión.
- **Recoloreador multi-rampa (Tri-Tone Ramp)**: cambio instantáneo de paletas completas por material.
- **Generador de bordes / Inverted Hull Outlines** con grosor dependiente de cámara y vertex color.
- **Stocking Fresnel Shader** para medias/telas translúcidas.

### E. Rigging & Physics Studio (Movimiento y Poses)
- **Esqueleto base humanoide + Twist Bones** (hombros, antebrazos, muslos).
- **Transferencia de pesos** robusta (incluyendo aislamiento entre piernas para evitar *cross-thigh bleed*).
- **SpringBones (estilo VRM)** + colisionadores esféricos/cápsula para cabello, faldas, cintas y capas.
- **Banco de poses de estrés** (T-pose, A-pose, sentada, salto, brazos arriba, giro extremo) para probar clipping en 1 clic.

### F. QA Gatekeeper (Control de calidad automático)
- **Clip Detector (rest + poses)**: detecta qué vértices de piel o capa interna atraviesan la ropa y reporta zona exacta y coordenadas 3D.
- **UV & Topology Auditor**: quads/tris, UVs colapsadas o invertidas, islas flotantes o enterradas.
- **Shader/Material Contract Checker**: valida que todo material cumpla el contrato NPR (rampas, outlines, culling, rangos de color).
- **Auto-turntable QA**: render automático de 4/8 ángulos (frente, 3/4, perfil, espalda) para inspección visual.

### G. I/O & Blender Bridge
- Import/Export nativo en Rust: **OBJ**, **glTF/GLB**, **VRM 1.0**, **PMX** (lectura primero, luego escritura).
- **Puente headless con Blender** (`python/blender_bridge/`): importa/exporta `.blend` desde `genshin-face-mastery-kit`, `hoyo-body-mastery-kit`, `hoyoverse-cloth-re`, etc.

---

## 4. Hoja de ruta por fases

### Fase 0 — Fundación y contratos (ACTUAL)
- [x] Crear repositorio `hoyo-char-studio` en GitHub.
- [x] Definir arquitectura híbrida (`Rust + Blood + Python`) y plan maestro.
- [x] Crear esquema base `schemas/character_manifest.schema.json`.
- [ ] Configurar CI básica (GitHub Actions para `cargo check/test` y `pytest`).

### Fase 1 — Visor NPR mínimo viable (Rust + `wgpu`)
- [ ] Crear workspace Cargo (`hcs-core`, `hcs-io`, `hcs-npr`, `hcs-app`).
- [ ] Carga de `.obj` y `.gltf`/`.glb` + cámara orbital + luz direccional giratoria.
- [ ] Shaders WGSL iniciales:
  - `ramp_cel.wgsl` (cel-shading + SSS cálido)
  - `face_sdf.wgsl` (Face SDF con espejo horizontal en UV)
  - `inverted_hull.wgsl` (outlines con normales suavizadas)
  - `hair_angel_ring.wgsl` (brillo anisotrópico de cabello)
- [ ] Panel UI (`egui`) para ajustar luz, rampa, grosor de outline y materiales en vivo.

### Fase 2 — Core de personaje y primer módulo en Blood
- [ ] Soporte de **Shape Keys / morphs** + Lattice 5×5×5 + sliders por categoría.
- [ ] Transferencia de normales esféricas (cabello) y suavizado de normales (outlines).
- [ ] Importador `.pmx` nativo en Rust (geometría, UVs, materiales, morphs básicos).
- [ ] **Primer módulo en Blood (`blood/sdf-baker`)**: generador rápido de Face SDF 16-bit vía CLI + pruebas por propiedades, invocado desde Rust/Python.

### Fase 3 — Herramientas de Cabello, Ropa y Fabric DNA
- [ ] Biblioteca de **Fabric DNA** (contratos de 7 canales + editor de paletas Tri-Tone).
- [ ] Shader `eye_parallax.wgsl` (ojos + stencil through-hair) y `stocking_fresnel.wgsl`.
- [ ] Constructor paramétrico básico de mechones/paneles de cabello 2.5D.
- [ ] Integración con `python/fabric_dna/` y `python/blender_bridge/` para traer assets de tus kits existentes.

### Fase 4 — QA Gatekeeper y segundo módulo en Blood
- [ ] BVH en Rust para raycast/colisiones y detección de clipping piel ↔ ropa.
- [ ] **Módulo en Blood (`blood/mesh-audit`)**: verificador ultrarrápido de contratos de topología, UVs y manifiesto.
- [ ] Banco automático de 4/8 ángulos (*turntable QA*) con reporte JSON.
- [ ] Auto-sugerencias de offset anti-clipping.

### Fase 5 — Rigging, SpringBones y Exportación completa
- [ ] Esqueleto base con twist bones y skinning/poses de estrés.
- [ ] Solver **SpringBones** (Verlet/XPBD) con colisionadores esféricos/cápsula para falda y cabello.
- [ ] Exportador completo `.glb` / `.vrm 1.0` (con MToon) y puente de exportación `.pmx` / `.blend`.
- [ ] Modo CLI headless para batch-build y validación en CI.

### Fase 6 — Pulido, WebAssembly y scripting
- [ ] Compilación del visor NPR a **WebAssembly** (preview en navegador).
- [ ] API de scripting en Python (`hcs`) para automatizar creación de variantes, recoloreos y QA por lotes.
- [ ] Presets listos para empezar personajes nuevos en segundos.

---

## 5. Estrategia de integración con los repos existentes

| Repo existente | Qué aporta a `hoyo-char-studio` |
| :--- | :--- |
| `genshin-face-mastery-kit` | Reglas de topología facial, specs de Face SDF, morphs y ojos. |
| `hoyo-body-mastery-kit` | Arquetipos canónicos, escala 1.68 m y base meshes de referencia. |
| `hoyo-astral-hair-25d` | Flujo de paneles 2.5D, cartas pintadas y normal transfer. |
| `hoyoverse-hair-mastery-skill` | Parámetros de Angel Ring, capas y validación de cabello. |
| `hoyo-fabric-dna` | Especificación de 7 canales y paletas de materiales. |
| `hoyoverse-cloth-re` | Reglas del detector de errores/clipping y contratos de ropa. |

---

## 6. Riesgos y mitigaciones

- **Blood está en pre-alpha (`v0.0.30`)**: No acoplar el visor ni el modelo de datos principal a Blood. Cada herramienta Blood vive como CLI/kernel aislado con contrato JSON/binario estable y fallback opcional en Rust.
- **Scope creep (querer ser Blender)**: Si una función no ayuda directamente a crear/auditar/exportar personajes estilo Genshin, no entra al roadmap principal.
- **Diferencias entre shaders (`WGSL` vs `Cycles` vs `HoyoToon`)**: Documentar un único conjunto de parámetros normalizados en `schemas/character_manifest.schema.json` para que el mismo personaje se vea consistente en todas partes.
