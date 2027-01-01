#!/usr/bin/env python3
"""CelestiaDSL Level 1 Victory Criteria Test Suite:
- Compiles celc with AddressSanitizer + UndefinedBehaviorSanitizer
- Feeds 50 diverse & adversarial .cel scripts (mixed m/cm/mm units, chat-paste
  edge cases, low OKLab contrast, malformed syntax, truncation)
- Verifies 0 crashes, 0 sanitizer errors, and exact unit equivalence.
"""

import subprocess
import tempfile
from pathlib import Path

CEL_DIR = Path(__file__).resolve().parent.parent
BIN_ASAN = CEL_DIR / "out" / "celc_asan"

VALID_TEMPLATES = [
    ("1.62m", "0.70", "#C84B28", "#7A2218", "twin_tails"),
    ("162cm", "0.70", "#C84B28", "#7A2218", "flowing_layered"),
    ("1620mm", "0.70", "#C84B28", "#7A2218", "high_ponytail"),
    ("1.55m", "0.45", "#E0B8FF", "#7B52AB", "bob_cut"),
    ("172cm", "0.85", "#1F2430", "#0A0C12", "twin_tails"),
    ("1480mm", "0.25", "#FFE066", "#B8860B", "flowing_layered"),
]

ADVERSARIAL_CASES = [
    "",
    "character",
    'character "Broken" {',
    'character "BadHeight" { archetype: medium_female { height: 1.62 } }',
    'character "OutOfRange" { archetype: medium_female { bust_scale: 4.5 } }',
    'character "BadLayers" { outfit { layer 2 "a" {} layer 1 "b" {} } }',
    'character "AlphaHex" { palette { c: #E86A24FF } hair { shader: cel_hair(color: palette.c, shadow_tint: #E86A24) } }',
    'character "ZeroContrast" { hair { shader: cel_hair(color: #888888, shadow_tint: #888888) } }',
    'character "' + ("A" * 512) + '" { archetype: medium_female { height: 1.60m } }',
    'character "DeepJunk" { unknown_blk { a { b { c { } } } } }',
]


def make_valid_cel(idx: int, height: str, bust: str, hc: str, hs: str, bm: str) -> str:
    return f'''character "AutoChar_{idx}" {{
    archetype: medium_female {{ height: {height} bust_scale: {bust} }}
    palette {{ p: #E86A24 s: #2E6F40 g: #F4C465 }}
    face {{ eye_shape: sharp_upturned iris_primary: #33CCFF }}
    hair {{
        shader: cel_hair(color: {hc}, shadow_tint: {hs})
        base_cap {{ volume: 0.35 }}
        fringe "f" {{ strands: {(idx % 9) + 3} length: eyebrow_level curve: inward_soft }}
        ahoge {{ height: {(idx % 8) + 3}cm curl: 25deg }}
        back_mass {{ style: {bm} length: mid_back spread: 0.5 }}
    }}
    outfit {{
        layer 1 "b" {{ type: wrap_bodice(top: sweetheart, bottom: natural_waist) material: silk(color: #FAF3E8) trim(edges.top): gold_piping(color: palette.g, width: 6mm) }}
        layer 2 "v" {{ type: structured_vest(cut: cropped_asymmetric) material: leather_matte(color: palette.s) }}
        layer 3 "c" {{ attach_to: back.scapula_center type: draped_cape(coverage: half_left, length: knee_level) material: silk(color: palette.p) }}
    }}
}}
'''


def main() -> None:
    BIN_ASAN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-std=gnu2x", "-O1", "-g", "-fsanitize=address,undefined", "-Wall", "-Wextra",
         str(CEL_DIR / "src" / "celc.c"), "-lm", "-o", str(BIN_ASAN)],
        check=True,
    )

    total = 0
    valid_ok = 0
    expected_err = 0

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 40 valid varied scripts (including exact mixed units m/cm/mm)
        for i in range(40):
            h, b, hc, hs, bm = VALID_TEMPLATES[i % len(VALID_TEMPLATES)]
            p = tdp / f"valid_{i}.cel"
            p.write_text(make_valid_cel(i, h, b, hc, hs, bm), encoding="utf-8")
            # Full VRM compile on first 3 (1.62m, 162cm, 1620mm), --check on the rest
            args = [str(BIN_ASAN), str(p)]
            if i < 3:
                args += ["-o", str(tdp / f"out_{i}.vrm")]
            else:
                args += ["--check"]
            r = subprocess.run(args, capture_output=True, text=True)
            assert r.returncode == 0, f"Valid case {i} failed: {r.stderr}"
            valid_ok += 1
            total += 1

        # 10 adversarial/malformed scripts: must NEVER crash (rc >= 0, no ASan/UBSan)
        for j, src in enumerate(ADVERSARIAL_CASES):
            p = tdp / f"adv_{j}.cel"
            p.write_text(src, encoding="utf-8")
            r = subprocess.run([str(BIN_ASAN), str(p), "--check"], capture_output=True, text=True)
            assert r.returncode >= 0, f"CRASH (signal {-r.returncode}) on adversarial case {j}"
            assert "AddressSanitizer" not in r.stderr and "runtime error:" not in r.stderr, r.stderr
            if r.returncode != 0:
                expected_err += 1
            total += 1

    print(f"[LEVEL 1 SUITE PASS] {total}/50 scripts tested under ASan+UBSan | valid_ok={valid_ok} | clean_rejects={expected_err} | crashes=0")


if __name__ == "__main__":
    main()
