#!/usr/bin/env bash
# Section 4.5: the six pre-registered GEPA runs over the grading rubric (docs/protocols/selection_rule.md):
# three seeds with w_pos = 1 and the same three seeds with w_pos = 2; max_metric_calls = 24,000 and a
# hard cap of $20 each. Candidates are logged to artifacts/gepa_runs/<run>/candidates.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/gepa_runs
for k in 0 1 2; do
  uv run python -c "from mcp_evaluation import optimize as O; print(O.run($k, max_metric_calls=24000, cap_usd=20.0))" \
    > "artifacts/gepa_runs/run$k.stdout.log" 2>&1 &
  uv run python -c "from mcp_evaluation import optimize as O; print(O.run($k, max_metric_calls=24000, w_pos=2.0, cap_usd=20.0))" \
    > "artifacts/gepa_runs/run${k}_wpos2.stdout.log" 2>&1 &
done
wait
