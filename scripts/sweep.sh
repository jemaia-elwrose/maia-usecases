#!/usr/bin/env bash
# Scores a use case on a set under several settings, and packs everything into one file.
#
#   scripts/sweep.sh sets/mot17-v1/cases.yaml
#
# Each line of SETTINGS below is one run (--set options); the first is the use case as is.
# Run 2 is the settings before the first sweep (0.1.0-wip), for comparison.
# Output: runs/sweep-<time>/ with one folder per run, sweep.md (one row per run) and
# runs/sweep-<time>.tar.gz (send that). Starts maia-infer (RF-DETR) if none is running.
set -uo pipefail
CASES=${1:?usage: scripts/sweep.sh <cases.yaml>}
INFER=${INFER:-tcp://localhost:5555}
SIZE=${SIZE:-medium}
SETTINGS=(
    ""
    "detector.conf=0.4 tracker.activation=0.5 tracker.lost_s=1.5"
    "rules.0.confirm_s=0.5"
    "rules.0.confirm_s=2"
    "tracker.anchor=center"
)
OUT="runs/sweep-$(date +%Y%m%d-%H%M%S)"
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
cp "$CASES" "$OUT/"

if ! maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"'; then
    say "starting maia-infer broker + rfdetr worker ($SIZE)"
    maia-infer broker >"$OUT/infer-broker.log" 2>&1 & PIDS+=($!)
    sleep 2
    maia-infer worker rfdetr --opt size="$SIZE" >"$OUT/infer-worker.log" 2>&1 & PIDS+=($!)
    for _ in $(seq 1 90); do
        maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' && break
        sleep 2
    done
fi
maia-infer stats --endpoint "$INFER" 2>/dev/null | grep -q '"rfdetr"' || { say "STOP: no rfdetr worker"; exit 1; }

i=0
for s in "${SETTINGS[@]}"; do
    i=$((i + 1))
    args=()
    for kv in $s; do args+=(--set "$kv"); done
    say "run $i/${#SETTINGS[@]}: ${s:-as is}"
    maia-usecases eval "$CASES" --infer "$INFER" --out "$OUT/run-$i" "${args[@]}" >>"$OUT/run.log" 2>&1 \
        || say "   run $i failed (run.log)"
done

python - "$OUT" <<'PY' | tee "$OUT/sweep.md"
import glob, json, sys
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/run-*/*/results.jsonl"), key=lambda p: int(p.split("run-")[1].split("/")[0])):
    md = open(f.replace("results.jsonl", "results.md")).read()
    tot = json.loads(md.split("```json")[1].split("```")[0])
    run = f.split("run-")[1].split("/")[0]
    s = ", ".join(f"{k}={v}" for k, v in tot.get("settings", {}).items()) or "as is"
    rows.append(f"| {run} | {s} | {tot['matched']} | {tot['extra']} | {tot['missed']} ({tot['missed_hidden']}) "
                f"| {tot['precision']} | {tot['recall']} | {tot['recall_visible']} |")
print("| run | settings | matched | extra | missed (hidden) | precision | recall | recall (visible) |")
print("|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
PY
