# entry-exit: counting people through a line

Counts people crossing a line in each direction: a door, a gate, a shop entrance.

**How it decides.** RF-DETR finds people, ByteTrack follows each one, and the rule watches
each person's feet (the bottom centre of the box). A move that passes through the line
toward its `inside` point counts as **in**, the other way as **out**.

- A crossing counts once the person has stayed on the new side for `confirm_s` (1 s).
  Touching the line and turning back, or wobbling on it, counts nothing; walking out and
  coming back later counts both. The event keeps the moment of the crossing.
- A person who crosses and leaves the view before `confirm_s` is counted when the track
  ends.
- Feet, not the box centre: from a high camera, the head can be past the line while the
  person has not crossed it yet.

**Results** on three MOT17 sequences ([mot17-v1](../../sets/mot17-v1/RESULTS.md)):
precision 0.95, recall 0.76, recall 0.93 for people who were visible when they crossed
(41 of 54 true crossings matched, 2 wrong counts). Development numbers: the settings were
chosen on the same sequences.

**Setting the line for a camera.** Coordinates are fractions of the frame (0..1 from the
top-left), so a scene file fits any resolution of that view:

```yaml
# scene.yaml: same ids as usecase.yaml
lines:
  - id: door
    a: [0.10, 0.62]     # one end
    b: [0.90, 0.58]     # the other end
    inside: [0.5, 0.9]  # any point on the "in" side
```

```bash
maia-usecases run entry-exit --source mall.mp4 --scene scene.yaml
```

The annotated clip draws the line with an arrow toward "in", so a wrong side is obvious on
the first crossing.

**Output.** `events.jsonl` (one row per crossing: time, track, direction, box),
`summary.json` (in/out totals per label), `annotated.mp4`.
