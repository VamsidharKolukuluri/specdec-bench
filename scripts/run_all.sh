#!/usr/bin/env bash
# Run every method sequentially. Each method is a separate process (fresh
# model load + warmup). If BENCH_LOCK is set, a mkdir-lock is held only while
# a method is being timed, so other GPU jobs on the machine can interleave.
set -euo pipefail
N=${N:-8}
MAX_NEW=${MAX_NEW:-256}
METHODS=${METHODS:-"baseline draft-k2 draft-k4 draft-k6 draft1.5b-k4 mlxlm-draft-k4 pld pld-k2 hybrid-k4 adaptive hybrid-adaptive ar-engine baseline-repeat"}
for m in $METHODS; do
  if [[ -n "${BENCH_LOCK:-}" ]]; then
    until mkdir "$BENCH_LOCK" 2>/dev/null; do sleep 20; done
  fi
  echo "== $m $(date +%T)"
  uv run specdec-bench run --method "$m" --n-per-category "$N" --max-new-tokens "$MAX_NEW" \
    || echo "!! $m failed"
  if [[ -n "${BENCH_LOCK:-}" ]]; then rmdir "$BENCH_LOCK"; fi
done
