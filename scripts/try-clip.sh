#!/usr/bin/env bash
# Run one clip through a use case, with every log kept, and pack it into one file to share.
#
#   scripts/try-clip.sh <usecase> <clip> [scene.yaml]
#   scripts/try-clip.sh entry-exit ~/clips/mall.mp4 scenes/mall.yaml
#
# Starts a maia-infer broker + RF-DETR worker unless one answers already, and stops what it
# started. Output: runs/try-<time>/ (annotated.mp4, events.jsonl, summary.json, logs) and
# runs/try-<time>.tar.gz (the same without the clip, to send back).
# Settings: INFER (default tcp://localhost:5555), FPS, SIZE (RF-DETR size, default medium).
set -uo pipefail
UC=${1:?usage: scripts/try-clip.sh <usecase> <clip> [scene.yaml]}
CLIP=${2:?usage: scripts/try-clip.sh <usecase> <clip> [scene.yaml]}
SCENE=${3:-}
INFER=${INFER:-tcp://localhost:5555}
SIZE=${SIZE:-medium}
OUT="runs/try-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
PIDS=()
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
finish() {
    for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null; done
    wait 2>/dev/null
    tar -czf "$OUT.tar.gz" --exclude='*.mp4' -C runs "$(basename "$OUT")"
    say "send: $OUT.tar.gz   (watch: $(ls "$OUT"/*/annotated.mp4 2>/dev/null | head -1))"
}
trap finish EXIT

[ -f "$CLIP" ] || { say "STOP: no clip at $CLIP"; exit 1; }
{ echo "maia-usecases $(python -c 'import maia_usecases as m; print(m.__version__)')";
  python -c 'import maia_infer as m; print("maia-infer", m.__version__)'; } >>"$OUT/run.log" 2>&1
if maia-infer ping --endpoint "$INFER" >/dev/null 2>&1 && maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"'; then
    say "maia-infer with an rfdetr worker already running at $INFER: using it"
else
    say "starting maia-infer broker + rfdetr worker ($SIZE)"
    maia-infer broker >"$OUT/infer-broker.log" 2>&1 & PIDS+=($!)
    sleep 2
    maia-infer worker rfdetr --opt size="$SIZE" >"$OUT/infer-worker.log" 2>&1 & PIDS+=($!)
    for _ in $(seq 1 90); do
        maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' && break
        sleep 2
    done
    maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' || { say "STOP: worker did not start (infer-worker.log)"; exit 1; }
fi
ARGS=(run "$UC" --source "$CLIP" --infer "$INFER" --out "$OUT")
[ -n "$SCENE" ] && ARGS+=(--scene "$SCENE") && cp "$SCENE" "$OUT/"
[ -n "${FPS:-}" ] && ARGS+=(--fps "$FPS")
say "maia-usecases ${ARGS[*]}"
maia-usecases "${ARGS[@]}" 2>&1 | tee -a "$OUT/run.log"
