# Hoja de Ruta UX — Creación Fácil de Personajes Estilo Genshin

Objetivo: que crear un personaje estilo Genshin Impact / HoYoverse tome minutos en lugar de semanas, con flujos de **1 clic** respaldados por `.vlad`, `.vtex`, Rust, Blood y Python.

## 1. Biblioteca de Bases Listas ("1-Clic Start")
- [x] 5 cuerpos base canónicos en `.vlad` + 7 presets paramétricos 18-zonas (`Tall/Medium/Short Female`, `Short/Tall Curvy`, `Tall Slender`, `Athletic Slim`, escala real 1.38–1.80 m).
- [x] 5 cabezas sagradas AAA con 78–154 Shape Keys PMX en vivo + Face SDF 16-bit + ojos joya + cabello 3D pre-conectados.
- [x] Ensamblaje modular en 1 comando (`--graft-head`, `--outfit-preset`, MCP `vlad_assemble_character` y `director.py`).

## 2. Editor Visual Simple (Cero Modelado Manual)
- [x] Sliders y presets de identidad corporal (`BodyProportions` 12 controles) y facial (`FaceProportions` 8 controles + Shape Keys en `egui`).
- [ ] Selector visual interactivo drag-and-drop de piezas en el viewport `egui`.
- [x] Editor de paleta NPR en vivo (luz, SSS, sombra, *Angel Ring*, *Inverted Hull* y 4 paletas elementales de vestuario).

## 3. Cabello Anime Automático
- [x] Transferencia esférica de normales (`apply_spherical_normal_transfer`) en 1 clic (`hcs-app`).
- [x] Shader **Angel Ring** de doble banda en tiempo real.
- [x] Generador de mechones 2.5D/3D por curva con UVs continuos (`HairStrandSpec` en `hcs-core`) + soporte de tarjetas 2.5D alpha-cutout (`hair_astral_25d.vlad`).

## 4. Ropa, Medias y Telas AI-First (`.vtex`)
- [x] Detección de clipping piel ↔ ropa (BVH `hcs-qa`), auto-reparación (`--qa-fix-clip`), ocultamiento de piel bajo ropa (`--qa-cull-skin`) y sastrería A-line plisada 0.00 mm (`tailor_outfit_for_body`).
- [x] Shader **Stocking Fresnel** (`stocking_fresnel.wgsl`) lineal + ACES con translucidez *sheer* cálida y liga superior opaca.
- [x] Formato `.vtex` (`unpack` / `set-tier` / `recolor` / `pack` / `bake_maps`) para edición y upscale con IA.

## 5. Ojos y Expresiones en 1 Clic
- [x] Shader **Eye Parallax** (`eye_parallax.wgsl`) con profundidad de iris y brillos anime.
- [x] Presets de expresiones en 1 clic (*Neutral*, *Happy*, *Wink*, *Surprised*) + lip-sync automático (`vlad_lipsync`).
- [x] Pase *through-hair* (`Depth24PlusStencil8` + `fs_through_hair`) para ojos, pestañas y cejas a través del flequillo.

## 6. Poses, Física y Exportación en 1 Clic
- [x] Solver **SpringBones** (`hcs-physics`) con colisionadores esfera/cápsula.
- [x] Exportador nativo `.vlad` → `.glb` (`--export-glb`), `.vrm 1.0` auto-riggeado de 21 huesos (`--export-vrm`) y auditoría Blood (`vlad-audit`).
- [x] Suite QA de 6 poses anatómicas de estrés (`--qa-stress-poses`); pendiente preview interactivo de viento SpringBones en vivo.
