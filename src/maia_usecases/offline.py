"""Offline: one clip through a use case. Writes, in ``out``:

- ``annotated.mp4``  what the engine saw and decided, frame by frame
- ``events.jsonl``   one row per event
- ``tracks.jsonl``   one row per frame: every track's id and box, to check what the rules saw
- ``summary.json``   final counts per rule, frames, timing
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .annotate import Annotator
from .config import UseCase
from .detect import DetectFn
from .engine import Engine
from .video import Writer, frames, probe


def run(
    uc: UseCase,
    source: str | Path,
    detect: DetectFn,
    out: str | Path,
    video: bool = True,
    echo=print,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(source)
    size = (info["width"], info["height"])
    engine = Engine(uc, size)
    annot = Annotator(uc, size) if video else None
    writer = Writer(out / "annotated.mp4", uc.fps, *size) if video else None
    det_ms: list[float] = []
    n_events, n, t0 = 0, 0, time.perf_counter()
    with (out / "events.jsonl").open("w") as ev, (out / "tracks.jsonl").open("w") as tk:
        for t, bgr in frames(source, uc.fps):
            s = time.perf_counter()
            dets = detect(bgr)
            det_ms.append((time.perf_counter() - s) * 1000)
            res = engine.step(t, dets)
            tk.write(json.dumps({"t": round(t, 3), "tracks": [[tr.id, tr.label, *(round(v, 1) for v in tr.box)]
                                                               for tr in res.tracks]}) + "\n")  # fmt: skip
            for e in res.events:
                ev.write(json.dumps(e.as_dict()) + "\n")
                n_events += 1
                echo(f"  {t:7.2f}s  {e.rule}: {e.data.get('direction') or e.kind}"
                     + (f"  #{e.track} {e.label}" if e.track is not None else ""))  # fmt: skip
            if writer:
                writer.write(annot.draw(bgr, res))
            n += 1
    if writer:
        writer.close()
    summary = {
        "usecase": uc.id,
        "usecase_version": uc.version,
        "source": str(source),
        "video": info,
        "frames_processed": n,
        "fps_processed": uc.fps,
        "events": n_events,
        "rules": engine.state(),
        "detector": {"service": uc.detector.service, "conf": uc.detector.conf, "classes": uc.detector.classes},
        "detect_ms_p50": round(statistics.median(det_ms), 1) if det_ms else None,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
