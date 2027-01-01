#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Rust Workspace Tests (7 crates) ==="
cargo test --workspace -q

echo "=== 2. Blood 0.0.30 Tests (vlad-audit + sdf-baker) ==="
BLOOD_BIN="${BLOOD_BIN:-$HOME/.blood/blood}"
if [ -x "$BLOOD_BIN" ]; then
  (cd blood/vlad-audit && "$BLOOD_BIN" test)
  (cd blood/sdf-baker && "$BLOOD_BIN" test)
else
  echo "SKIP: Blood binary not found at $BLOOD_BIN"
fi

echo "=== 3. Python Modules & MCP Server (22 tools) ==="
python3 -m py_compile \
  python/blender_bridge/vlad_codec.py \
  python/vtex/vtex_tool.py \
  python/vtex/bake_maps.py \
  python/creator/organic_body.py \
  python/creator/corpus_learn.py \
  python/ai_agent/hcs_agent.py \
  python/ai_agent/lipsync.py \
  python/ai_agent/style_extractor.py \
  python/ai_agent/director.py \
  python/mcp_server/hcs_mcp.py

python3 -c "import sys; sys.path.insert(0,'python/mcp_server'); import hcs_mcp; assert len(hcs_mcp.TOOLS) >= 22, f'Expected >=22 tools, got {len(hcs_mcp.TOOLS)}'; print('MCP tools verified:', len(hcs_mcp.TOOLS))"

echo "=== 4. Live E2E Body Studio + Blood vlad-audit ==="
python3 python/creator/organic_body.py --preset short_curvy --out /tmp/verify_short_curvy.vlad > /dev/null
if [ -x "$BLOOD_BIN" ]; then
  (cd blood/vlad-audit && "$BLOOD_BIN" run -- /tmp/verify_short_curvy.vlad)
fi

echo "ALL CHECKS PASSED!"
