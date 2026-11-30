# mot17-v1 results: entry-exit

Three MOT17 training sequences filmed from a still camera, one counting line each. The true
crossings come from MOT17's labelled tracks run through the same rule; ours come from the
full pipeline: RF-DETR medium (maia-infer) at 10 fps, then ByteTrack, then the line rule.
A crossing matches when the direction agrees and the time is within 1.5 s. Tesla T4,
2026-12-01. Raw results: [results/](results/).

| | true crossings | ours | matched | extra | missed (hidden) | precision | recall | recall (visible) |
|---|---|---|---|---|---|---|---|---|
| MOT17-02, a square | 21 | 11 | 10 | 1 | 11 (8) | 0.91 | 0.48 | 0.75 |
| MOT17-04, a street from above | 17 | 17 | 17 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| MOT17-09, a shop entrance | 16 | 15 | 14 | 1 | 2 (2) | 0.93 | 0.88 | 1.00 |
| **all** | **54** | **43** | **41** | **2** | **13 (10)** | **0.95** | **0.76** | **0.93** |

**Hidden** misses are crossings made while the person was less than 30% visible according to
MOT17's occlusion labels: people walking behind others or at the back of the crowd. No
camera sees those; `recall (visible)` leaves them out, `recall` does not. The counts come out
low rather than high (in 31 vs 39 true, out 12 vs 15): almost every error is a person the
camera could not see, and 2 of 43 counts were wrong. Detector p50: 50 ms per 1920x1080
frame; median timing error of a matched crossing: 0.1 s.

## How the settings were chosen

These are development numbers: the line placement and the settings were chosen on these
same three sequences.

| run | settings | precision | recall | recall (visible) |
|---|---|---|---|---|
| first | conf 0.4, activation 0.5, `lost_s` 1.5; lines placed by guess | 0.83 | 0.62 | n/a |
| sweep 1 | the same, on the lines with the most true crossings | 0.88 | 0.54 | 0.66 |
| sweep 1 | detector conf 0.25, tracker activation 0.4 | 0.79 | 0.63 | 0.79 |
| sweep 1 | `lost_s` 3 / 15 fps / `min_frames` 1 | 0.86 / 0.80 / 0.88 | 0.57 / 0.57 / 0.54 | 0.69 / 0.69 / 0.66 |
| sweep 2 | **conf 0.25, activation 0.4, `lost_s` 3 (now the default)** | **0.95** | **0.76** | **0.93** |
| sweep 2 | the old settings on the same lines | 0.95 | 0.65 | 0.85 |
| sweep 2 | `confirm_s` 0.5 / 2 | 0.95 / 0.93 | 0.75 / 0.76 | 0.93 / 0.93 |
| sweep 2 | anchor at the box centre | 1.00 | 0.73 | 0.91 |

What changed the numbers:

- **The detection threshold.** At 0.25 instead of 0.4, half-hidden people stay detected and
  the tracker keeps them through the crowd: recall for visible people 0.85 -> 0.93 on the
  same lines.
- **Where the line is.** The line that the most true crossings pass through on MOT17-04
  (y=0.3) runs under a group standing and talking; their box bottoms jitter across it and
  one person was counted out, in, out within a second. A counting line goes where people
  walk through, not where they stand; at mid-frame the same sequence scores 17 of 17.
- **`confirm_s`** (time on the new side before a crossing counts) barely matters between 0.5
  and 2 s; 1 s stays the default. Counting at the box centre removes the last extra counts
  but misses more people, and the true crossings shift with it, so it is not comparable
  one to one; the feet stay the default.
