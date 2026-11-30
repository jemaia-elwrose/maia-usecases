import cv2
import numpy as np
import pytest
from conftest import FPS, SECONDS, H, W, boxes_at, color_detector

from maia_usecases import load
from maia_usecases.evaluate import candidate_lines, evaluate, match


@pytest.fixture(scope="module")
def mot(tmp_path_factory):
    """The walkers clip as a MOT sequence: img1/ frames, seqinfo.ini, gt/gt.txt."""
    root = tmp_path_factory.mktemp("mot")
    seq = root / "WALK-01"
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    (seq / "seqinfo.ini").write_text(f"[Sequence]\nname=WALK-01\nframeRate={FPS}\nseqLength={FPS * SECONDS}\n")
    gt = []
    for i in range(FPS * SECONDS):
        img = np.full((H, W, 3), 40, np.uint8)
        for color, (x1, y1, x2, y2) in boxes_at(i / FPS):
            img[max(0, y1) : y2, x1:x2] = color
            tid = 1 if color == (0, 255, 0) else 2
            gt.append(f"{i + 1},{tid},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1.0")
        cv2.imwrite(str(seq / "img1" / f"{i + 1:06d}.png"), img)
    (seq / "gt" / "gt.txt").write_text("\n".join(gt) + "\n")
    cases = root / "cases.yaml"
    cases.write_text(
        "usecase: entry-exit\nroot: .\ncases:\n"
        "  - {id: walk, source: WALK-01, lines: [{id: door, a: [0, 0.55], b: [1, 0.55], inside: [0.5, 1]}]}\n"
    )
    return cases


def test_truth_and_score(mot, tmp_path):
    folder, totals = evaluate(mot, color_detector, tmp_path, echo=lambda *_: None)
    assert totals["true_events"] == 2 and totals["matched"] == 2 and totals["extra"] == totals["missed"] == 0
    assert "| walk |" in (folder / "results.md").read_text()


def test_truth_only_needs_no_detector(mot, tmp_path):
    _, totals = evaluate(mot, None, tmp_path, echo=lambda *_: None)
    assert totals == {"cases": 1, "true_events": 2}


def test_candidate_lines_rank_the_busy_ones(mot):
    seq = mot.parent / "WALK-01"
    ranked = dict(candidate_lines(load("entry-exit"), seq, seq / "gt" / "gt.txt", [1]))
    assert ranked["horizontal y=0.5"] == 2 and ranked["vertical x=0.5"] == 0


def test_match_needs_same_direction_and_time():
    ev = lambda t, d: {"t": t, "rule": "door", "kind": "line_cross", "data": {"direction": d}}  # noqa: E731
    matched, extra, missed = match([ev(1.0, "in"), ev(5.0, "out"), ev(9.0, "in")], [ev(1.4, "in"), ev(5.2, "in")], 1.5)
    assert len(matched) == 1 and len(extra) == 2 and len(missed) == 1


def test_the_mot17_set_loads():
    from pathlib import Path

    from maia_usecases.evaluate import load_cases

    spec, root = load_cases(Path(__file__).parents[1] / "sets" / "mot17-v1" / "cases.yaml")
    uc = load(spec.usecase)
    assert root.name == "train" and len(spec.cases) == 3
    for case in spec.cases:
        uc.with_scene(case.lines)  # every line is valid


def test_settings_can_be_changed_for_a_run(mot, tmp_path):
    from maia_usecases.evaluate import apply_overrides

    uc = apply_overrides(load("entry-exit"), {"tracker.lost_s": 3, "detector.conf": 0.3})
    assert uc.tracker.lost_s == 3 and uc.detector.conf == 0.3
    assert apply_overrides(load("entry-exit"), {"rules.0.confirm_s": 2}).rules[0].confirm_s == 2
    with pytest.raises(ValueError, match="not an item"):
        apply_overrides(load("entry-exit"), {"rules.5.confirm_s": 2})
    with pytest.raises(ValueError, match="no 'nope'"):
        apply_overrides(load("entry-exit"), {"tracker.nope": 1})
    folder, totals = evaluate(mot, color_detector, tmp_path, overrides={"fps": 5}, echo=lambda *_: None)
    assert totals["settings"] == {"fps": 5} and "fps=5" in (folder / "results.md").read_text()


def test_hidden_people_are_reported_apart(mot, tmp_path):
    seq = mot.parent / "WALK-01"
    gt = (seq / "gt" / "gt.txt").read_text()
    try:  # the blue walker (id 2) is 10% visible throughout, and our detector misses it
        (seq / "gt" / "gt.txt").write_text(
            "".join(
                line[: line.rindex(",")] + ",0.1\n" if line.split(",")[1] == "2" else line + "\n"
                for line in gt.splitlines()
            )  # fmt: skip
        )
        green_only = lambda bgr: color_detector(bgr)[:1]  # noqa: E731
        _, totals = evaluate(mot, green_only, tmp_path, echo=lambda *_: None)
    finally:
        (seq / "gt" / "gt.txt").write_text(gt)
    assert totals["missed"] == 1 and totals["missed_hidden"] == 1
    assert totals["recall"] == 0.5 and totals["recall_visible"] == 1.0
