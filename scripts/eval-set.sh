#!/usr/bin/env bash
# Scores a use case on a set, with every log kept, and packs it into one file to share.
#
#   scripts/eval-set.sh sets/mot17-v1/cases.yaml
#
# 1. true events only (no model): the busiest candidate lines per case and the truth counts
# 2. the full run (detector, tracker, rules) matched against the truth
# Starts a maia-infer broker + RF-DETR worker unless one answers already, stops what it
# started. Output: runs/eval-<time>/ and runs/eval-<time>.tar.gz (send that).
# Settings: INFER (default tcp://localhost:5555), SIZE (RF-DETR size, default medium).
set -uo pipefail
CASES=${1:?usage: scripts/eval-set.sh <cases.yaml>}
INFER=${INFER:-tcp://localhost:5555}
SIZE=${SIZE:-medium}
OUT="runs/eval-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
PIDS=()
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
finish() {
    for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null; done
    wait 2>/dev/null
    tar -czf "$OUT.tar.gz" --exclude='*.mp4' -C runs "$(basename "$OUT")"
    say "send: $OUT.tar.gz"
}
trap finish EXIT

[ -f "$CASES" ] || { say "STOP: no $CASES"; exit 1; }
cp "$CASES" "$OUT/"
{ echo "maia-usecases $(python -c 'import maia_usecases as m; print(m.__version__)')"
  python -c 'import maia_infer as m; print("maia-infer", m.__version__)'
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null; } >>"$OUT/run.log" 2>&1

say "1. truth only: candidate lines and true events"
maia-usecases eval "$CASES" --lines 2>&1 | tee -a "$OUT/run.log" | tee "$OUT/lines.txt"
maia-usecases eval "$CASES" --truth-only --out "$OUT" 2>&1 | tee -a "$OUT/run.log"

if maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"'; then
    say "2. maia-infer with an rfdetr worker already running at $INFER: using it"
else
    say "2. starting maia-infer broker + rfdetr worker ($SIZE)"
    maia-infer broker >"$OUT/infer-broker.log" 2>&1 & PIDS+=($!)
    sleep 2
    maia-infer worker rfdetr --opt size="$SIZE" >"$OUT/infer-worker.log" 2>&1 & PIDS+=($!)
    for _ in $(seq 1 90); do
        maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' && break
        sleep 2
    done
    maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' || { say "STOP: worker did not start"; exit 1; }
fi
say "   scoring (detector + tracker + rules vs truth)"
maia-usecases eval "$CASES" --infer "$INFER" --out "$OUT" 2>&1 | tee -a "$OUT/run.log"
