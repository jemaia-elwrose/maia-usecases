# maia-usecases

Video analytics use cases on one engine. A use case is a folder with a `usecase.yaml`:
which objects to detect, how to track them, the lines and zones of the scene, and the rules
that turn tracks into events. The same file runs offline on a clip, giving an annotated clip,
events and counts, and (from the next release) live on
[maia-gateway](https://github.com/jemaia-elwrose/maia-gateway), with
[maia-vlm](https://github.com/jemaia-elwrose/maia-vlm) checking the events that need judgement.

```
frames ──> detector ──> tracker ──> rules ──> events ──> (live) clip + maia-vlm verdict
           maia-infer   ByteTrack   lines, zones,
           RF-DETR                  dwell, counts
```

Part of the maia stack: [maia-ring](https://github.com/jemaia-elwrose/maia-ring) (frames in
shared memory), [maia-infer](https://github.com/jemaia-elwrose/maia-infer) (model serving),
maia-gateway (cameras, clips, events), maia-vlm (VLM verification).

## Quick start

```bash
pip install "maia-usecases @ git+https://github.com/jemaia-elwrose/maia-usecases"
pip install "maia-infer[rfdetr] @ git+https://github.com/jemaia-elwrose/maia-infer@v0.5.0"

maia-infer broker &
maia-infer worker rfdetr &
maia-usecases list
maia-usecases run entry-exit --source entrance.mp4 --scene my-door.yaml
```

Or, from a clone, one command that starts maia-infer if needed and packs the logs:

```bash
scripts/try-clip.sh entry-exit entrance.mp4 my-door.yaml
```

Each run writes `runs/<time>-<usecase>-<clip>/`: `annotated.mp4`, `events.jsonl` (one row
per event), `tracks.jsonl` (every track's box, per frame), `summary.json` (final counts per
rule, frames, detector latency). A source can also be a folder of frames.

To place a line or zone, `maia-usecases frame clip.mp4 --scene my-door.yaml` saves a frame
with a 0.1 grid and the scene drawn on it.

## Scoring

A use case is scored against labelled tracks: the same rules run on the true tracks give the
true events, so any line or zone can be scored without labelling events by hand. Our events
are matched to the true ones (same rule and direction, within 1.5 s): precision, recall,
and counts against the truth.

```bash
scripts/get-mot17.sh                              # MOT17 static-camera sequences, 5.5 GB download
maia-usecases eval sets/mot17-v1/cases.yaml --lines        # where people actually cross (no model)
scripts/eval-set.sh sets/mot17-v1/cases.yaml      # the full run, logs packed
scripts/sweep.sh sets/mot17-v1/cases.yaml         # the same under several tracker/detector settings
```

Misses of people who were mostly hidden when they crossed (MOT's visibility label below 0.3)
are counted apart: `recall` counts every true event, `recall (visible)` only those a camera
could see. `--set key=value` changes one setting for a run, e.g. `--set tracker.lost_s=3`.

## Use cases

| Use case | What it does | Rules | Scored |
|---|---|---|---|
| [entry-exit](usecases/entry-exit/) | people crossing a line, each way | `line_count` | MOT17 (3 sequences): precision 0.95, recall 0.76 (0.93 for people visible when crossing) |

More follow, from rules on a person or vehicle detector (dwell, queues, crowding, intrusion,
abandoned objects, traffic) to ones with a dedicated model (PPE, fire) and ones that maia-vlm
verifies (shoplifting, falls, fights, smoking). See the roadmap.

## The use case file

```yaml
id: entry-exit
fps: 10                        # frames processed per second of video
detector: {service: rfdetr, conf: 0.4, classes: [person]}
tracker: {lost_s: 1.5, anchor: bottom}
lines:
  - {id: door, a: [0.05, 0.55], b: [0.95, 0.55], inside: [0.5, 0.9]}
zones: []
rules:
  - {id: door, type: line_count, line: door}
```

- **Coordinates** are fractions of the frame (0..1 from the top-left), so one file fits any
  resolution of a view. A camera's own lines and zones go in a scene file (`--scene`) with
  the same ids.
- **Rules:** `line_count` (crossings toward the line's `inside` point count as in, the other
  way out, once the person has stayed on the new side for `confirm_s`), `zone_count` (tracks inside a zone; an event when more than `max`), `dwell`
  (time each track spends in a zone; an event at `min_s`).
- **The anchor** is the point of a box that crosses lines and enters zones: the feet
  (`bottom`, for people seen from above) or the `center`.
- Mistakes are caught on load: a rule naming a missing line, a point outside 0..1, a line
  whose `inside` point lies on it.

## Licences

Apache-2.0. Dependencies: Roboflow `trackers` (ByteTrack, Apache-2.0), `supervision` (MIT),
RF-DETR through maia-infer (Apache-2.0). Ultralytics YOLO (AGPL-3.0) is not needed; if you
point a use case at a maia-infer `yolo` worker, its licence applies to your deployment.

## Roadmap

- **0.1** engine, offline runner, three use cases end to end: entry/exit counting (rules),
  hard hat (a PPE model + maia-vlm), shoplifting (maia-vlm); live mode on maia-gateway;
  scored tests on public clips.
- **0.2** most of the rest: dwell and loitering, crowd density and heatmaps, queues,
  intrusion, abandoned objects, traffic counting and speed, rider helmets, forklift
  proximity, falls, fights, smoking, phone use.
- **0.3** fire and smoke, kitchen hygiene, camera tampering, multi-camera tracking.

## Development

```bash
pip install -e ".[dev]"
scripts/check.sh      # lint, format, tests: what CI runs
```

The tests run the whole pipeline on a synthetic clip with a colour "detector", so they need
no model or GPU.
