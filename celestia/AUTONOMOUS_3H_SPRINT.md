# CelestiaDSL — Sprint Autónomo de 3 Horas (`v1.8` → `v2.6`)

> Ventana activa: **2027-01-02 11:15 UTC → 2027-01-02 14:15 UTC** (cron cada 20 min, `resume_current_conversation=true`).
> Regla de ejecución por turno: leer este archivo, tomar la **primera wave `[ ]`**, implementarla de punta a punta, verificar compilación + QA + renders PNG vía `view_file`, marcarla `[x]` con métricas reales, hacer `git commit` + `git push origin main`, y reportar en español.
> **Restricciones permanentes:** No borrar `/tmp/anime_assets/`. No intercalar llamadas `begin_submesh` en `celc.c`. No commitear binarios `.vrm`/`.glb`/`.spv` ni `celestia/out/`. Preservar determinismo `BLAKE3` (`GOAL_3`).

---

## Backlog de Waves

- [x] **Wave 1 (`v1.8`) — Headwear + Neckwear + Fresnel Rim + Sleeve/Swallowtail Fixes**
  - `headwear` (`archon_tiara`, `star_hairclip`) anclado rígidamente a `J_HEAD`.
  - `neckwear` (`silk_choker`, `alchemist_cravat`) anclado rígidamente a `J_NECK`.
  - Fix de poke-through en `Sleeves` (A-pose bicep blend idéntico a `Body_AnimeSkin`, radio base `0.0246f`).
  - Fix de continuidad en `swallowtail_back_envelope_z` (`smoothstepf` desde `s_sk = 0`).
  - Fresnel silhouette rim light en `render_turnaround.py` + `64×64` iris LUT + sombra de flequillo en atlas.
  - Sincronizado en `.cel`, `.json`, `celestia_gen.gbnf`, `celestia_gen.schema.json` y `PROMPT_KIT.md`.
  - **QA verificado:** `50/50` ASan+UBSan (`crashes=0`), `7/7 Goals`, `15/15` en 6 targets (`43900` / `44044` / `42825` / `43704` / `46789` / `49357` tris), `ir_blake3=cef05922d7531022...`, `out_blake3=bb48c1c219834ee7...`, `avx2+fma=23.32ms`, 6 PNGs `v18_*.png` inspeccionados.

- [x] **Wave 2 (`v1.9`) — Auditoría Expandida: 15 → 18 Gates Cuantitativos**
  - Añadir a `celestia/tools/cel_audit.py`:
    1. `GATE_POSE_SLEEVE_CLEARANCE` (clearances reales en pose A/idle entre `Body_AnimeSkin` y `Sleeves_*`).
    2. `GATE_UV_STRETCH_L2` (distorsión areal/angular UV `< 8%` en ropa visible).
    3. `GATE_SILHOUETTE_SYMMETRY` (simetría bilateral X dentro de tolerancia en partes marcadas como simétricas).
  - Verificar y ajustar la holgura de `swallowtail_back_envelope_z` detrás de faldas plisadas con `flare >= 0.60` en vista de perfil lateral (`±90°`).
  - Actualizar `run_v14_goals_qa.py` y verificar `18/18` en todos los targets.
  - **QA verificado (`v1.9`):** `50/50` ASan+UBSan (`crashes=0`), `7/7 Goals`, **`18/18`** en los 6 targets (`43900` / `44044` / `42825` / `43704` / `46789` / `49357` tris), `GATE_POSE_SLEEVE_CLEARANCE` (`worst_delta=0.00mm`, `poke_bins=0`), `GATE_UV_STRETCH_L2` (`min_gap_px2048=16.00`, `face_area_ratio=2.53x`, `pos_uv_ratio=100.00%`), `GATE_SILHOUETTE_SYMMETRY` (`worst_mean_x=2.175mm`, `worst_bbox_asym=2.832mm`), `ir_blake3=cef05922d7531022...`, `out_blake3=bfb0ecf1c9db78f6...`, `avx2+fma=23.44ms`.

- [x] **Wave 3 (`v2.0`) — Canon Forense 18-PMX + Bot Crítico AAA + SDF Facial 16-bit + Overhaul Visual**
  - Extractor forense `celestia/tools/pmx_forensic_re.py` sobre **18 modelos PMX oficiales de HoYoverse** (`/tmp/anime_assets/pmx/`) + biblia RE de 38 PMX → `celestia/re/hoyoverse_forensic_canon.json`.
  - Bot crítico despiadado `celestia/tools/aaa_critic_bot.py` (10 categorías / 100 pts) con puerta `--min-score`.
  - **16-bit Linear Face SDF** embebido (`images[1]`, `CelestiaFaceSDF`, `128×128`) acoplado en `render_turnaround.py` + `--sdf-turntable` (`-60°..+60°`).
  - Fixes visuales post-crítica: mangas `Sleeves_DetachedPuff` / `Sleeves_GoldTrim` (`poke_bins=0`, `worst=0.00mm` en pose contrapposto real en `GATE_POSE_SLEEVE_CLEARANCE`), raíces superiores de `BACKMASS_TWIN_TAILS` y 6 mechones laterales suavizadas, pantalones sastre completos para arquetipos masculinos (`Electro_Ronin_Male`), y Hair Angel-Ring reforzado (`0.16` → `0.22`).
  - **QA verificado (`v2.0`):** `50/50` ASan+UBSan (`crashes=0`), `7/7 Goals`, **`19/19`** gates en los 6 targets (`44992` / `45136` / `43917` / `46812` / `47897` / `49489` tris), `ir_blake3=cef05922d7531022...`, `out_blake3=0ade29de4b481df6...`, `avx2+fma=24.57ms`, `emb_sdf16_ok=True`.
  - **Scores Critic Bot:** `Hydro` **95 → 97/100**, `Cryo` **95/100**, `Alchemist` **98/100**, `Ronin` **90 → 96/100**.


- [x] **Wave 3.5 (`v2.1`) — Nano Banana Fabric & Eye DNA Multi-Canal (`celestia_dna_pack.cdna`) + 20 Compuertas**
  - 5 hojas maestras Nano Banana (`dendro_botanical`, `hydro_wave_silk`, `celestial_star`, `dendro_lotus`, `electro_diamond`) + 5 bundles existentes de `hoyo-fabric-dna` empaquetados en `celestia/data/celestia_dna_pack.cdna` (`1,114,688 B`, CRC32 `0xDC03B863`, **7/7** telas y **3/3** ojos `qa_pass=True`).
  - Exportación multi-canal directa a `bin` (`Atlas 512² RGB8` + `FaceSDF 128² Gray16` + `ILM 256² RGBA8` + `Normal 256² RGB8`), Slice-by-8 CRC32, cacheo de `eval_torso` en `build_wrap_layer_mesh`, factorización 1D SDF128 y pulido OKLab `silk_satin`.
  - **QA verificado (`v2.1`):** `50/50` ASan+UBSan (`crashes=0`), `7/7 Goals`, **`20/20`** (`GATE_DNA_MULTICHANNEL`) en los 6 targets, `ir_blake3=636bb4f260a4dd7c...`, `out_blake3=cd8f6e62a48a7d58...`, `avx2+fma=23.13ms`, `vulkan_fallback=23.30ms`.
  - **Scores Critic Bot:** `Alchemist` **100/100**, `Hydro` **99/100**, `Ronin` **98/100**, `Cryo` **97/100**.

- [ ] **Wave 4 (`v2.2`) — Nuevas Primitivas de Sastrería AAA (`layered_ruffle_skirt`, `epaulet_pauldrons`, `waist_corset_belt`)**
  - Implementar los 3 bloques nuevos en `celc.c` (parser `.cel`, parser JSON, emisor canónico, constructores 3D sin intercalar submeshes, auto-skinning rígido/elástico).
  - Sincronizar en `emit_dual_schemas` (`.gbnf` + `.schema.json`) y `PROMPT_KIT.md`.
  - Verificar `20/20` gates y `7/7 Goals` + renders PNG de showcase.

- [ ] **Wave 5 (`v2.2`) — 2 Nuevos Personajes Insignia (8 Targets Verificados)**
  - Crear `celestia/examples/pyro_valkyrie_lancer.cel` (usando `epaulet_pauldrons`, `waist_corset_belt`, `archon_tiara`, `silk_choker`).
  - Crear `celestia/examples/anemo_wandering_bard.cel` (usando `layered_ruffle_skirt`, `alchemist_cravat`, `star_hairclip`).
  - Verificar `18/18` gates en los 8 targets y renderizar sus Hero Cards + Turnaround.

- [ ] **Wave 6 (`v2.3`) — Presets de Poses de Acción + Drapeado `VRMC_springBone`**
  - Añadir `--pose=idle|combat_ready|casting_ult|wind_stride` en `render_turnaround.py` sobre FK+LBS de 64 huesos.
  - Añadir desplazamiento secundario determinista por gravedad/viento para cadenas `VRMC_springBone` (trenza, twin-tails, swallowtails, capa).
  - Renderizar lámina comparativa de 4 poses y verificar `0` clipping severo.

- [ ] **Wave 7 (`v2.4`) — Aceleración Sub-12ms (AVX2 + Serializador JSON Rápido)**
  - Optimizar cuantización de posiciones/normales con AVX2/FMA donde aplique y reemplazar formateo lento en `write_glb_binary` por escritor entero-a-ASCII rápido.
  - Medir antes/después con `--bench` (5 corridas medianas) preservando `BLAKE3` idéntico (`0` bits de diferencia).

- [ ] **Wave 8 (`v2.5`) — Bucle Autónomo `AI-Repair` + MCP Self-Healing QA**
  - Crear `celestia/tests/run_ai_repair_loop_qa.py` con 25 borradores `.cel` rotos a propósito.
  - Verificar que el diagnóstico de 1 línea `[CEL-ERR ...]` permita reparar 25/25 borradores hacia VRM válido con `18/18` gates aprobados.

- [ ] **Wave 9 (`v2.6`) — Guía Maestra `GUIDE_AAA.md` + Galería Final y Cierre 100% Verde**
  - Consolidar documentación técnica en `celestia/GUIDE_AAA.md`.
  - Crear artifact final en español con galería de renders, tabla evolutiva `v1.4` → `v2.6` y checklist 100% verde.
  - Limpiar temporales y dejar `origin/main` completamente limpio.
