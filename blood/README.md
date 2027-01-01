# `blood/` — Módulos rápidos y verificados (Blood)

Herramientas CLI / kernels deterministas aislados (por contrato archivo/JSON/binario) para aprovechar el compilador incremental y el *property-based testing* de Blood sin acoplar el estudio principal a un lenguaje en pre-alpha:

- `sdf-baker/`: Baker paralelo de mapas **Face SDF 16-bit lineal** (Fase 2).
- `mesh-audit/`: Verificador rápido de contratos de topología, UVs y manifiesto (Fase 4).
- `palette-check/`: Validador de rangos lineales/sRGB y paletas Tri-Tone Ramp.
- `pmx-verify/`: Pruebas de integridad y propiedades para parsers PMX.
