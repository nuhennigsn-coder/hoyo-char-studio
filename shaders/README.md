# `shaders/` — Librería de Shaders NPR (WGSL)

Shaders estilo Genshin Impact / HoYoverse para `wgpu` (nativo y WebAssembly):

- `ramp_cel.wgsl`: Cel-shading base con rampa de sombra y SSS cálido.
- `face_sdf.wgsl`: Iluminación facial por Face SDF con espejo UV horizontal.
- `inverted_hull.wgsl`: Outlines limpios usando normales suavizadas (*smooth normals*).
- `hair_angel_ring.wgsl`: Brillo anisotrópico Angel Ring para cabello anime.
- `eye_parallax.wgsl`: Parallax/caustics de iris y soporte stencil *through-hair* (Fase 3).
- `stocking_fresnel.wgsl`: Translucidez Fresnel para medias y telas finas (Fase 3).
