# Especificación `.vtex` (Vlad Texture Stack — AI-First)

`.vtex` es el formato de texturas de **hoyo-char-studio** diseñado para que cualquier IA (modelos de visión, generadores de imagen, scripts Python/PIL o agentes) pueda **inspeccionar, editar, cambiar la calidad (`512` → `1K` → `2K` → `4K` → `8K`) y recolorear** texturas estilo Genshin/HoYoverse sin corromper canales.

## Principios

1. **Canales semánticos separados** (nunca mapas RGB "arcoíris" empaquetados para edición):
   - `albedo` (sRGB PNG): color plano sin sombras horneadas.
   - `pattern_mask` (grayscale PNG): máscara de patrón de tela (Fabric DNA).
   - `ao` (grayscale PNG): oclusión ambiental.
   - `outline_mask` (grayscale PNG): grosor de línea Inverted Hull (`255`=normal, `0`=sin línea).
   - `face_sdf` (16-bit linear PGM `P5`): mapa Face SDF generado por `blood/sdf-baker`.
   - `ramp` (sRGB PNG 256×1 o paleta de 3 colores en `vtex.json`).
2. **Calidad declarativa (`quality_tier`)**:
   - `preview_512` (512px) — inspección rápida por agentes de visión.
   - `game_1k` (1024px) / `game_2k` (2048px) — tiempo real estándar.
   - `hero_4k` (4096px) — calidad 4K AAA.
   - `cinema_8k` (8192px) — ultra alta resolución.
3. **Recoloreo no destructivo**: cambiar `palette` (`lit_hex`, `sss_hex`, `shadow_hex`) en `vtex.json` actualiza el look sin regenerar píxeles.

## Estructura en disco (carpeta `.vtex/`)

```text
character_textures.vtex/
├── vtex.json
├── Head_albedo.png
├── Head_face_sdf.pgm
├── Body_albedo.png
└── Hair_albedo.png
```

## Layout binario del chunk `TXTR` dentro de `.vlad` (v1)

Cada textura empaquetada en un `.vlad` se guarda en un chunk FourCC `TXTR`:

```text
u32       name_len
[u8; N]   name_utf8        (ej. "Head_albedo")
u32       role_len
[u8; R]   role_utf8        (ej. "albedo", "face_sdf", "ao", "outline_mask", "pattern_mask", "ramp")
u32       mime_len
[u8; M]   mime_utf8        (ej. "image/png", "image/x-portable-graymap")
u8        color_space      (0 = sRGB, 1 = Linear8, 2 = Linear16)
u32       width
u32       height
u32       data_len
[u8; D]   raw_file_bytes   (PNG o PGM 16-bit intacto)
```

Guardar los bytes PNG/PGM intactos dentro del chunk `TXTR` permite `unpack` y `pack` sin pérdida de calidad y en milisegundos.
