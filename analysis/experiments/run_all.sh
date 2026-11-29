#!/usr/bin/env bash
# Follow-up experiments of docs/protocols/followup_protocol.md (PAID, total hard caps $20).
# Order: E5+E4 (cheap) -> E1 -> E2 -> E3 -> E6 (only if E3 meets the pre-declared criterion).
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=artifacts/followup; mkdir -p "$OUT"
run() { echo "== $1 $(date -u +%FT%TZ)"; uv run python "analysis/experiments/$1.py" > "$OUT/$1.log" 2>&1 || echo "!! $1 exited $?"; }
run e4_e5
run e1_trajectory
run e2_knockout
run e3_patch
run e6_patch_test
echo "done $(date -u +%FT%TZ)"
