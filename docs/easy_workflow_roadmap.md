# Hoja de Ruta UX — Creación Fácil de Personajes Estilo Genshin

Objetivo: que crear un personaje estilo Genshin Impact / HoYoverse tome minutos en lugar de semanas, con flujos de **1 clic** respaldados por `.vlad`, `.vtex`, Rust, Blood y Python.

## 1. Biblioteca de Bases Listas ("1-Clic Start")
- [ ] 5 cuerpos base canónicos en `.vlad` (`Tall/Medium/Short Female`, `Tall/Medium Male`, escala 1.68 m).
- [ ] Cabeza sagrada base con 60 Shape Keys estándar + Face SDF 16-bit pre-conectado.
- [ ] Kit modular drag-and-drop (flequillos, coletas, ojos, vestidos, faldas plisadas, medias, botas).

## 2. Editor Visual Simple (Cero Modelado Manual)
- [ ] Sliders de identidad corporal y facial sobre `Lattice5x5x5` + Shape Keys.
- [ ] Selector visual de piezas (Dress-Up / Kitbashing en vivo).
- [ ] Editor de paleta Tri-Tone (3 colores: luz, SSS, sombra) por parte.

## 3. Cabello Anime Automático
- [x] Transferencia esférica de normales (`apply_spherical_normal_transfer`) en 1 clic (`hcs-app`).
- [x] Shader **Angel Ring** de doble banda en tiempo real.
- [x] Generador de mechones 2.5D/3D por curva con UVs continuos (`HairStrandSpec` en `hcs-core`).

## 4. Ropa, Medias y Telas AI-First (`.vtex`)
- [x] Detección de clipping piel ↔ ropa (BVH `hcs-qa`) + auto-reparación (`--qa-fix-clip`).
- [x] Shader **Stocking Fresnel** (`stocking_fresnel.wgsl`) para medias/telas translúcidas.
- [x] Formato `.vtex` (`unpack` / `set-tier` / `recolor` / `pack`) para edición y upscale con IA.

## 5. Ojos y Expresiones en 1 Clic
- [x] Shader **Eye Parallax** (`eye_parallax.wgsl`) con profundidad de iris y brillos anime.
- [x] Presets de expresiones en 1 clic (*Neutral*, *Happy*, *Wink*, *Surprised*) en `hcs-app`.
- [x] Pase *through-hair* (`Depth24PlusStencil8` + `fs_through_hair`) para ojos a través del flequillo.

## 6. Poses, Física y Exportación en 1 Clic
- [x] Solver **SpringBones** (`hcs-physics`) con colisionadores esfera/cápsula.
- [x] Exportador nativo `.vlad` → `.glb` (`--export-glb`), `.vrm 1.0` (`--export-vrm`) y auditoría Blood (`vlad-audit`).
- [ ] Banco de 6 poses de estrés y preview de viento SpringBones en vivo.
