"""Scoring a use case against ground truth.

The truth comes from labelled tracks (MOT-style ``gt/gt.txt``): the same rules run on the
true tracks give the true events, so any line or zone can be scored without labelling
crossings by hand. Our events are then matched to the true ones: same rule, same kind and
direction, within ``tolerance_s``.

A cases file::

    usecase: entry-exit
    root: media/MOT17/train          # relative to the cases file
    tolerance_s: 1.5
    cases:
      - id: mot17-04
        source: MOT17-04-FRCNN       # a clip or a frame folder under root
        lines:                       # this camera's lines (same ids as the use case)
          - {id: door, a: [0.0, 0.5], b: [1.0, 0.5], inside: [0.5, 1.0]}
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import UseCase, load
from .detect import DetectFn
from .engine import Engine, Event, Track
from .video import frames, probe


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    source: str
    lines: list[dict] = []
    zones: list[dict] = []
    gt: str | None = None  # default: <source>/gt/gt.txt
    note: str = ""


class Cases(BaseModel):
    model_config = ConfigDict(extra="forbid")
    usecase: str
    root: str = "."
    tolerance_s: float = Field(1.5, gt=0)
    gt_classes: list[int] = [1]  # MOT17: 1 pedestrian (7 static person, 2 on a vehicle: left out)
    # true events of people less visible than this (MOT: share of the body not occluded) are
    # reported apart: "recall_visible" leaves them out, "recall" counts everything
    min_visibility: float = Field(0.3, ge=0, le=1)
    cases: list[Case] = Field(min_length=1)


def apply_overrides(uc: UseCase, overrides: dict) -> UseCase:
    """``{"tracker.lost_s": 3, "rules.0.confirm_s": 2}`` -> a validated copy of the use case
    (a number picks an item of a list: rules.0 is the first rule)."""
    data = uc.model_dump()
    for key, value in (overrides or {}).items():
        parts = key.split(".")
        target = data
        for i, part in enumerate(parts):
            if isinstance(target, list):
                if not part.isdigit() or int(part) >= len(target):
                    raise ValueError(f"--set {key}: '{part}' is not an item of that list (0..{len(target) - 1})")
                part = int(part)
            elif not isinstance(target, dict) or part not in target:
                raise ValueError(f"--set {key}: no '{part}' in the use case")
            if i == len(parts) - 1:
                target[part] = value
            else:
                target = target[part]
    return UseCase.model_validate(data)


def load_cases(path: str | Path) -> tuple[Cases, Path]:
    path = Path(path)
    spec = Cases.model_validate(yaml.safe_load(path.read_text()))
    return spec, (path.parent / spec.root).resolve()


def read_mot_gt(
    path: Path, classes: list[int]
) -> dict[int, list[tuple[int, tuple[float, float, float, float], float]]]:
    """frame (1-based) -> [(track id, x1 y1 x2 y2, visibility)], rows marked to evaluate (conf 1)."""
    by_frame: dict[int, list] = defaultdict(list)
    for line in path.read_text().splitlines():
        f = line.split(",")
        if len(f) < 8:
            continue
        frame, tid, x, y, w, h, flag, cls = (
            int(f[0]),
            int(f[1]),
            *map(float, f[2:6]),
            int(float(f[6])),
            int(float(f[7])),
        )
        vis = float(f[8]) if len(f) > 8 else 1.0
        if flag == 1 and cls in classes:
            by_frame[frame].append((tid, (x, y, x + w, y + h), vis))
    return by_frame


def true_events(uc: UseCase, source: Path, gt: Path, classes: list[int]) -> tuple[list[Event], dict]:
    """The use case's rules on the labelled tracks, sampled at the same times as a run."""
    info = probe(source)
    rows = read_mot_gt(gt, classes)
    engine = Engine(uc, (info["width"], info["height"]))
    label = uc.detector.classes[0]
    events, vis = [], {}
    for t, _ in frames(source, uc.fps):
        frame = round(t * info["fps"]) + 1
        tracks = [Track(tid, label, box, 1.0) for tid, box, _ in rows.get(frame, [])]
        vis.update({(round(t, 3), tid): v for tid, _, v in rows.get(frame, [])})
        events += engine.step_tracks(t, tracks).events
    for e in events:  # how much of the person was visible when the event happened (MOT: 0..1)
        e.data["visibility"] = round(vis.get((round(e.t, 3), e.track), 1.0), 2)
    return events, engine.state()


def match(pred: list[dict], truth: list[dict], tolerance_s: float) -> tuple[list, list, list]:
    """Greedy, closest in time first; an event matches one of the same rule, kind and direction."""

    def key(e: dict) -> tuple:
        return e["rule"], e["kind"], e["data"].get("direction")

    pairs = sorted(
        (abs(p["t"] - g["t"]), i, j)
        for i, p in enumerate(pred)
        for j, g in enumerate(truth)
        if key(p) == key(g) and abs(p["t"] - g["t"]) <= tolerance_s
    )
    used_p, used_g, matched = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched.append((pred[i], truth[j]))
    return (
        matched,
        [p for i, p in enumerate(pred) if i not in used_p],
        [g for j, g in enumerate(truth) if j not in used_g],
    )


def _counts(events: list[dict]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for e in events:
        out[f"{e['rule']}:{e['data'].get('direction') or e['kind']}"] += 1
    return dict(out)


def evaluate(
    cases_path: str | Path,
    detect: DetectFn | None,
    out: str | Path,
    only: list[str] | None = None,
    overrides: dict | None = None,
    echo=print,
) -> tuple[Path, dict]:
    """Every case: true events from the labels, then (unless ``detect`` is None: truth only)
    a run through the detector, tracker and rules, matched against them."""
    spec, root = load_cases(cases_path)
    base = apply_overrides(load(spec.usecase), overrides or {})
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(out) / f"{stamp}-{base.id}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in spec.cases:
        if only and case.id not in only:
            continue
        uc = base.with_scene(case.lines or None, case.zones or None)
        source = root / case.source
        gt = Path(case.gt) if case.gt else source / "gt" / "gt.txt"
        if not source.exists() or not gt.exists():
            raise FileNotFoundError(f"{case.id}: missing {source if not source.exists() else gt}")
        truth, _ = true_events(uc, source, gt, spec.gt_classes)
        truth_d = [e.as_dict() for e in truth]
        row = {"case": case.id, "source": case.source, "truth": _counts(truth_d), "truth_events": truth_d}
        if detect is not None:
            from .offline import run

            t0 = time.perf_counter()
            summary = run(uc, source, detect, folder / case.id, video=False, echo=lambda *_: None)
            pred_d = [json.loads(x) for x in (folder / case.id / "events.jsonl").read_text().splitlines()]
            matched, extra, missed = match(pred_d, truth_d, spec.tolerance_s)
            hidden = sum(1 for g in missed if g["data"].get("visibility", 1.0) < spec.min_visibility)
            visible_truth = sum(1 for g in truth_d if g["data"].get("visibility", 1.0) >= spec.min_visibility)
            row |= {
                "missed_hidden": hidden,
                "recall_visible": round((visible_truth - (len(missed) - hidden)) / visible_truth, 3)
                if visible_truth
                else None,
                "pred": _counts(pred_d),
                "matched": len(matched),
                "extra": len(extra),
                "missed": len(missed),
                "precision": round(len(matched) / len(pred_d), 3) if pred_d else None,
                "recall": round(len(matched) / len(truth_d), 3) if truth_d else None,
                "timing_error_s": round(statistics.median([abs(p["t"] - g["t"]) for p, g in matched]), 2)
                if matched
                else None,
                "tracks_seen": summary["rules"]["tracks_seen"],
                "detect_ms_p50": summary["detect_ms_p50"],
                "wall_s": round(time.perf_counter() - t0, 1),
            }
        rows.append(row)
        echo(_line(row))
    totals = _totals(rows, detect is not None)
    if overrides:
        totals["settings"] = overrides
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "results.md").write_text(_report(base, spec, rows, totals, overrides))
    return folder, totals


def _line(r: dict) -> str:
    truth = ", ".join(f"{k} {v}" for k, v in sorted(r["truth"].items())) or "none"
    if "pred" not in r:
        return f"{r['case']:16} truth: {truth}"
    pred = ", ".join(f"{k} {v}" for k, v in sorted(r["pred"].items())) or "none"
    score = f"matched {r['matched']}, extra {r['extra']}, missed {r['missed']}"
    return f"{r['case']:16} truth: {truth} | ours: {pred} | {score}"


def _totals(rows: list[dict], scored: bool) -> dict:
    t = {"cases": len(rows), "true_events": sum(len(r["truth_events"]) for r in rows)}
    if scored:
        m, e, x = (sum(r[k] for r in rows) for k in ("matched", "extra", "missed"))
        hidden = sum(r["missed_hidden"] for r in rows)
        keys = {k for r in rows for k in (*r["truth"], *r["pred"])}
        true_n = {k: sum(r["truth"].get(k, 0) for r in rows) for k in keys}
        pred_n = {k: sum(r["pred"].get(k, 0) for r in rows) for k in keys}
        t |= {
            "matched": m,
            "extra": e,
            "missed": x,
            "precision": round(m / (m + e), 3) if m + e else None,
            "recall": round(m / (m + x), 3) if m + x else None,
            "missed_hidden": hidden,
            "recall_visible": round(m / (m + x - hidden), 3) if m + x - hidden else None,
            "count_error": {k: f"{pred_n[k]} vs {true_n[k]}" for k in sorted(keys)},
        }
    return t


def _report(uc: UseCase, spec: Cases, rows: list[dict], totals: dict, overrides: dict | None = None) -> str:
    lines = [f"# {uc.id} v{uc.version}: {len(rows)} cases", "",
             f"Events match when rule, kind and direction agree within {spec.tolerance_s} s.", "",
             f"\"missed (hidden)\": of the missed, how many happened while the person was less than "
             f"{spec.min_visibility:.0%} visible (MOT's occlusion labels); recall (visible) leaves those out.", "",
             "| case | truth | ours | matched | extra | missed (hidden) | precision | recall | recall (visible) |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        fmt = lambda c: ", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "-"  # noqa: E731
        if "pred" in r:
            lines.append(f"| {r['case']} | {fmt(r['truth'])} | {fmt(r['pred'])} | {r['matched']} | {r['extra']} | "
                         f"{r['missed']} ({r['missed_hidden']}) | {r['precision']} | {r['recall']} | "
                         f"{r['recall_visible']} |")  # fmt: skip
        else:
            lines.append(f"| {r['case']} | {fmt(r['truth'])} | | | | | | | |")
    if overrides:
        lines.insert(1, "\nSettings changed from the use case: " + ", ".join(f"{k}={v}" for k, v in overrides.items()))
    lines += ["", "```json", json.dumps(totals, indent=2), "```", ""]
    return "\n".join(lines)


def candidate_lines(uc: UseCase, source: Path, gt: Path, classes: list[int]) -> list[tuple[str, int]]:
    """True crossings for horizontal and vertical lines across the frame: where to put a line
    that people actually cross."""
    out = []
    for k in np.round(np.arange(0.2, 0.81, 0.1), 2):
        for name, a, b, inside in (
            (f"horizontal y={k}", [0.0, k], [1.0, k], [0.5, 1.0]),
            (f"vertical x={k}", [k, 0.0], [k, 1.0], [1.0, 0.5]),
        ):
            trial = uc.with_scene(lines=[{"id": uc.lines[0].id, "a": a, "b": b, "inside": inside}])
            events, _ = true_events(trial, source, gt, classes)
            out.append((name, len(events)))
    return sorted(out, key=lambda x: -x[1])
