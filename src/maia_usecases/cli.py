"""maia-usecases list | show <usecase> | run <usecase> --source clip.mp4"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import __version__
from .config import builtin_dir, list_builtin, load


def _sets(pairs: list[str] | None) -> dict:
    """``["tracker.lost_s=3", "detector.conf=0.3"]`` -> {"tracker.lost_s": 3, ...} (values as YAML)."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--set wants key=value, got {pair!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def cmd_list(a: argparse.Namespace) -> int:
    for name in list_builtin():
        uc = load(builtin_dir() / name)
        print(f"{uc.id:24} v{uc.version}  {uc.title}")
    return 0


def cmd_show(a: argparse.Namespace) -> int:
    uc = load(a.usecase)
    print(yaml.safe_dump(uc.model_dump(exclude_defaults=False), sort_keys=False, allow_unicode=True))
    return 0


def _scene_spec(scene: Path, source: str | None = None, case: str | None = None) -> dict:
    """A scene file, or one case of a cases file (picked by --case, or by the source's name)."""
    spec = yaml.safe_load(scene.read_text()) or {}
    if "cases" not in spec:
        return spec
    cases = spec["cases"]
    name = Path(source).name if source else None
    hit = [
        c for c in cases if c.get("id") == case or (case is None and name and Path(c.get("source", "")).name == name)
    ]
    if len(hit) != 1:
        ids = ", ".join(c.get("id", "?") for c in cases)
        raise ValueError(f"{scene} is a cases file: pick one with --case ({ids})")
    return hit[0]


def _with_scene(uc, scene: Path | None, source: str | None = None, case: str | None = None):
    if scene is None:
        return uc
    spec = _scene_spec(scene, source, case)
    return uc.with_scene(spec.get("lines"), spec.get("zones"))


def cmd_run(a: argparse.Namespace) -> int:
    from .detect import InferDetector
    from .evaluate import apply_overrides
    from .offline import run

    uc = apply_overrides(_with_scene(load(a.usecase), a.scene), _sets(a.set))
    if a.fps:
        uc = uc.model_copy(update={"fps": a.fps})
    out = a.out / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uc.id}-{Path(a.source).stem}"
    det = InferDetector(a.infer, a.service or uc.detector.service, uc.detector.classes, uc.detector.conf)
    print(f"maia-usecases {__version__}: {uc.id} on {a.source}, {uc.fps:g} fps, detector {det.service} at {a.infer}")
    try:
        summary = run(uc, a.source, det, out, video=not a.no_video)
    finally:
        det.close()
    print(json.dumps(summary["rules"], indent=2))
    print(f"\n{summary['frames_processed']} frames, {summary['events']} events, detector p50 "
          f"{summary['detect_ms_p50']} ms, {summary['wall_s']} s\nsaved: {out}")  # fmt: skip
    return 0


def _scene_only(scene: Path, source: str | None = None, case: str | None = None):
    """A scene file on its own: its lines and zones, drawn without a use case."""
    from .config import UseCase

    spec = _scene_spec(scene, source, case)
    lines, zones = spec.get("lines") or [], spec.get("zones") or []
    rules = [{"id": f"line:{x['id']}", "type": "line_count", "line": x["id"]} for x in lines]
    rules += [{"id": f"zone:{x['id']}", "type": "zone_count", "zone": x["id"], "max": 10**6} for x in zones]
    if not rules:
        raise ValueError(f"{scene} has no lines or zones")
    return UseCase.model_validate({"id": "scene", "title": scene.name, "lines": lines, "zones": zones, "rules": rules})


def cmd_frame(a: argparse.Namespace) -> int:
    """A frame with a 0.1 grid, to read line and zone coordinates for a scene file; with a use
    case, its lines and zones are drawn too."""
    import cv2

    from .video import frames

    t, bgr = next(((t, f) for t, f in frames(a.source, 25) if t >= a.at), (None, None))
    if bgr is None:
        raise ValueError(f"{a.source} is shorter than {a.at} s")
    h, w = bgr.shape[:2]
    for i in range(1, 10):
        x, y = round(w * i / 10), round(h * i / 10)
        cv2.line(bgr, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.line(bgr, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(bgr, f"{i / 10:.1f}", (x + 3, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(bgr, f"{i / 10:.1f}", (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if a.usecase or a.scene:
        from .annotate import Annotator
        from .engine import FrameResult

        uc = (
            _with_scene(load(a.usecase), a.scene, a.source, a.case)
            if a.usecase
            else _scene_only(a.scene, a.source, a.case)
        )
        state = {r.id: {"in": 0, "out": 0, "now": 0, "over": False, "in_zone": 0, "stays": 0} for r in uc.rules}
        bgr = Annotator(uc, (w, h)).draw(bgr, FrameResult(t, [], [], state))
    out = a.out or Path(a.source).with_suffix(f".{t:.1f}s.png")
    cv2.imwrite(str(out), bgr)
    print(f"saved {out} ({w}x{h}, t={t:.2f} s)")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .evaluate import candidate_lines, evaluate, load_cases

    spec, root = load_cases(a.cases)
    from .evaluate import apply_overrides

    overrides = _sets(a.set)
    uc = apply_overrides(load(spec.usecase), overrides)
    if a.lines:
        for case in spec.cases:
            if a.only and case.id not in a.only:
                continue
            source = root / case.source
            print(f"\n{case.id}: true crossings for lines across the frame ({uc.fps:g} fps)")
            for name, n in candidate_lines(uc, source, source / "gt" / "gt.txt", spec.gt_classes)[:6]:
                print(f"  {name:18} {n}")
        return 0
    detect = None
    if not a.truth_only:
        from .detect import InferDetector

        detect = InferDetector(a.infer, a.service or uc.detector.service, uc.detector.classes, uc.detector.conf)
    print(f"maia-usecases {__version__}: {uc.id} on {a.cases}" + ("" if detect else " (truth only)"))
    try:
        folder, totals = evaluate(a.cases, detect, a.out, only=a.only, overrides=overrides)
    finally:
        if detect:
            detect.close()
    print("\n" + json.dumps(totals, indent=2) + f"\nsaved: {folder}/results.md and results.jsonl")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="maia-usecases", description=__doc__)
    ap.add_argument("--version", action="version", version=f"maia-usecases {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="the built-in use cases")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("show", help="a use case with every setting, defaults included")
    p.add_argument("usecase", help="built-in id, folder or usecase.yaml")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("frame", help="save a frame with a 0.1 grid (and a use case's lines/zones) to set a scene")
    p.add_argument("source", help="video file")
    p.add_argument("--at", type=float, default=1.0, help="seconds into the clip")
    p.add_argument("--usecase", help="also draw this use case's lines and zones")
    p.add_argument(
        "--scene",
        type=Path,
        help="this camera's lines/zones (on their own, or over --usecase's); a cases file works too",
    )
    p.add_argument("--case", help="with a cases file as --scene: which case (default: the one whose source is this)")
    p.add_argument("--out", type=Path, help="PNG path (default: next to the clip)")
    p.set_defaults(fn=cmd_frame)

    p = sub.add_parser("run", help="run a clip through a use case: annotated clip, events, counts")
    p.add_argument("usecase", help="built-in id, folder or usecase.yaml")
    p.add_argument("--source", required=True, help="video file")
    p.add_argument("--scene", type=Path, help="this camera's lines/zones (YAML with lines: / zones:, same ids)")
    p.add_argument("--infer", default="tcp://localhost:5555", help="maia-infer endpoint")
    p.add_argument("--service", help="maia-infer worker (default: the use case's, rfdetr)")
    p.add_argument("--fps", type=float, help="frames processed per second (default: the use case's)")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--no-video", action="store_true", help="skip the annotated clip")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="change a setting, e.g. tracker.lost_s=3")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("eval", help="score a use case against labelled tracks (MOT-style gt)")
    p.add_argument("cases", type=Path, help="cases YAML (see maia_usecases.evaluate)")
    p.add_argument("--infer", default="tcp://localhost:5555", help="maia-infer endpoint")
    p.add_argument("--service", help="maia-infer worker (default: the use case's, rfdetr)")
    p.add_argument("--only", nargs="+", help="case ids")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--truth-only", action="store_true", help="only the true events from the labels; no model")
    p.add_argument("--lines", action="store_true", help="true crossings for candidate lines, to place one; no model")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="change a setting, e.g. tracker.lost_s=3")
    p.set_defaults(fn=cmd_eval)

    a = ap.parse_args(argv)
    try:
        sys.exit(a.fn(a))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
