# AGENTS.md — Guía AI-Native para `hoyo-char-studio`

`hoyo-char-studio` está diseñado desde cero para que **agentes de IA puedan entender, auditar y modificar personajes 3D estilo Genshin Impact de forma holística**, sin depender de operadores modales frágiles como los de Blender.

## Ciclo Holístico en 3 pasos para cualquier IA

### 1. Entender el personaje completo en 1 JSON (`describe`)
```bash
python3 python/ai_agent/hcs_agent.py describe personaje.vlad
```
Devuelve un único JSON con:
- Todas las mallas, sus roles semánticos (`head`, `hair`, `body`, `eyes`, `stockings`, `cloth_or_accessory`), tamaño en metros y conteo de triángulos.
- Alertas automáticas de presupuesto Genshin (`<=50k/parte`, `<=120k total`).
- Todas las **Shape Keys** (`MRPH`) con sus pesos actuales.
- Todas las texturas **`.vtex`** (`TXTR`) con su rol (`albedo`, `face_sdf`, `ao`, `outline_mask`), resolución y espacio de color.

### 2. Modificar holísticamente con un plan declarativo (`apply`)
Escribe un archivo `plan.json`:
```json
{
  "set_shape_keys": { "笑い": 0.85, "ウィンク": 0.4 },
  "set_palette": { "lit_hex": "#FFE8DC", "sss_hex": "#F07060", "shadow_hex": "#A688A0" },
  "fix_hair_normals": true,
  "fix_clipping": true,
  "export_vrm": "personaje_editado.vrm"
}
```
Y aplícalo en una sola transacción atómica:
```bash
python3 python/ai_agent/hcs_agent.py apply personaje.vlad plan.json --out personaje_editado.vlad
```

### 3. Editar/escalar texturas sin corromper canales (`.vtex`)
```bash
python3 python/vtex/vtex_tool.py unpack personaje.vlad ./tex.vtex
python3 python/vtex/vtex_tool.py set-tier ./tex.vtex hero_4k
python3 python/vtex/vtex_tool.py validate ./tex.vtex
python3 python/vtex/vtex_tool.py pack ./tex.vtex personaje.vlad --out personaje_4k.vlad
```

## Herramientas adicionales (Rust + Blood)
- **Auditoría binaria rápida (Blood)**: `(cd blood/vlad-audit && blood run -- personaje.vlad)`
- **Baker de Face SDF 16-bit lineal (Blood)**: `(cd blood/sdf-baker && blood run -- face_sdf.pgm 512 12)`
- **QA de clipping piel ↔ ropa (Rust BVH)**: `cargo run -p hcs-app -- --mesh personaje.vlad --qa-clip`
- **Exportar desde Blender (`.blend` → `.vlad`)**: `blender --background char.blend --python python/blender_bridge/export_vlad.py -- char.vlad`

## CelestiaDSL (`.cel` → `.vrm` / `.glb` en C23)
- **Compilar desde CLI**: `(cd celestia && make && ./celc examples/emerald_pyro_alchemist.cel -o out/emerald_pyro_alchemist.vrm)`
- **Compilar desde MCP**: invocar la herramienta `celestia_compile` en `python/mcp_server/hcs_mcp.py` pasando `cel_code` (o `cel_path`) y `out_path` (`.vrm` para VRM 1.0 + MToon 1.0, o `.glb` para glTF 2.0).
- **Gramática y Prompt Kit**: `celestia/grammar/celestia_v1.gbnf`, `celestia/grammar/celestia.schema.json`, `celestia/PROMPT_KIT.md`.
