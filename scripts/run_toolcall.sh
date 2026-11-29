#!/usr/bin/env bash
# Tool-call vs. prose study (docs/toolcall-study.md). For each method, time the 48
# tool-call prompts and then a same-session prose control (the first 4 prompts per
# Spec-Bench category, a prefix of the main run's 8). One process per method and suite.
set -euo pipefail
MAX_NEW=${MAX_NEW:-256}
OUT=${OUT:-results/toolcall}
METHODS=${METHODS:-"baseline draft-k2 draft-k4 draft-k6 pld-k2 adaptive baseline-repeat"}
for m in $METHODS; do
  echo "== $m tool-call $(date +%T)"
  uv run specdec-bench run --suite toolcall --method "$m" --max-new-tokens "$MAX_NEW" \
    --out "$OUT/raw" || echo "!! $m tool-call failed"
  echo "== $m prose $(date +%T)"
  uv run specdec-bench run --method "$m" --n-per-category 4 --max-new-tokens "$MAX_NEW" \
    --out "$OUT/prose-raw" || echo "!! $m prose failed"
done
