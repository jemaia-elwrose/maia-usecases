# Changelog

## 0.1.0 (in progress)
- One engine for every use case: detections (maia-infer, RF-DETR by default) -> ByteTrack
  (Roboflow `trackers`, Apache-2.0) -> rules -> events. Rules: `line_count` (crossings each
  way, jitter-proof), `zone_count` (occupancy, alert over a maximum), `dwell` (time in a zone,
  alert after a minimum).
- `usecase.yaml`: detector, tracker, lines and zones in frame-relative coordinates, rules,
  maia-vlm checks; validated with errors that name the problem. `--scene` sets one camera's
  lines and zones.
- Offline runner: `maia-usecases run <usecase> --source clip.mp4` writes `annotated.mp4`
  (H.264), `events.jsonl`, `tracks.jsonl` (every track's box, per frame) and `summary.json`.
- `maia-usecases frame <clip> --scene scene.yaml` draws a scene's lines and zones on their own.
- `trackers` pinned below 2.7, which conflicts with RF-DETR over pyDeprecate.
- Use case `entry-exit` (line counting); detector conf 0.25, tracker activation 0.4 and
  `lost_s` 3, chosen by a sweep on mot17-v1. A crossing counts once the person has stayed on the
  new side for `confirm_s` (1 s): touching the line and turning back counts nothing; a track
  that leaves the view while waiting still counts.
- Scoring: `maia-usecases eval cases.yaml` runs each case and matches its events to the true
  ones, which come from the labelled tracks (MOT-style `gt.txt`) run through the same rules,
  so any line or zone can be scored. `--lines` ranks candidate lines by true crossings;
  `--truth-only` needs no model. Image-sequence folders (MOT `img1/` + `seqinfo.ini`) work
  as sources everywhere.
  Misses of people mostly hidden at the moment of the event (MOT's visibility label below
  `min_visibility`) are reported apart: `recall_visible` leaves them out.
- `--set key=value` (run, eval) changes a setting for one run, e.g. `tracker.lost_s=3` or `rules.0.confirm_s=2`;
  `scripts/sweep.sh` scores a set under several settings into one table.
- `frame --scene` takes a cases file too (the case is picked by the clip's name or `--case`).
- Set `mot17-v1`: MOT17-02, -04, -09 (static cameras); entry-exit scores precision 0.95,
  recall 0.76, 0.93 for visible people ([RESULTS.md](sets/mot17-v1/RESULTS.md)); `scripts/get-mot17.sh`,
  `scripts/eval-set.sh` (both steps, logs packed).
- `scripts/try-clip.sh`: one clip end to end (starts maia-infer if needed), logs packed.
