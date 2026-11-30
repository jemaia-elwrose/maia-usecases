import json

from conftest import color_detector

from maia_usecases import load
from maia_usecases.cli import main
from maia_usecases.offline import run
from maia_usecases.video import probe


def test_offline_run_writes_clip_events_and_summary(clip, tmp_path):
    summary = run(load("entry-exit"), clip, color_detector, tmp_path, echo=lambda *_: None)
    assert summary["rules"]["door"]["in"] == 1 and summary["rules"]["door"]["out"] == 1
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["data"]["direction"] for e in events] == ["in", "out"]
    out = probe(tmp_path / "annotated.mp4")
    assert (out["width"], out["height"]) == (640, 360) and out["duration_s"] > 4
    assert json.loads((tmp_path / "summary.json").read_text())["frames_processed"] == 50
    rows = [json.loads(line) for line in (tmp_path / "tracks.jsonl").read_text().splitlines()]
    assert len(rows) == 50 and {tr[0] for r in rows for tr in r["tracks"]} == {0, 1}


def test_cli_lists_and_shows(capsys):
    import pytest

    with pytest.raises(SystemExit):
        main(["list"])
    assert "entry-exit" in capsys.readouterr().out
    with pytest.raises(SystemExit) as done:
        main(["show", "nope"])
    assert done.value.code == 2 and "no use case" in capsys.readouterr().err


def test_frame_with_grid_and_scene(clip, tmp_path):
    import pytest

    out = tmp_path / "f.png"
    with pytest.raises(SystemExit) as done:
        main(["frame", clip, "--at", "2", "--usecase", "entry-exit", "--out", str(out)])
    assert done.value.code == 0 and out.stat().st_size > 1000


def test_frame_draws_a_scene_on_its_own(clip, tmp_path):
    import cv2
    import pytest

    scene = tmp_path / "scene.yaml"
    scene.write_text("lines:\n  - {id: door, a: [0.2, 0.4], b: [0.8, 0.9], inside: [0.7, 0.3]}\n")
    plain, drawn = tmp_path / "plain.png", tmp_path / "drawn.png"
    for args in (["--out", str(plain)], ["--scene", str(scene), "--out", str(drawn)]):
        with pytest.raises(SystemExit):
            main(["frame", clip, "--at", "0.2", *args])
    amber = lambda img: int(((img[..., 2] > 200) & (img[..., 1] > 150) & (img[..., 0] < 60)).sum())  # noqa: E731
    assert amber(cv2.imread(str(drawn))) > amber(cv2.imread(str(plain))) + 200  # the line is there


def test_frame_takes_a_cases_file(clip, tmp_path):
    import pytest

    cases = tmp_path / "cases.yaml"
    cases.write_text(
        "usecase: entry-exit\ncases:\n"
        "  - {id: a, source: walkers.mp4, lines: [{id: door, a: [0.2, 0.4], b: [0.8, 0.9], inside: [0.7, 0.3]}]}\n"
        "  - {id: b, source: other.mp4, lines: [{id: door, a: [0.5, 0], b: [0.5, 1], inside: [1, 0.5]}]}\n"
    )
    out = tmp_path / "f.png"
    with pytest.raises(SystemExit) as done:  # picked by the clip's name
        main(["frame", clip, "--scene", str(cases), "--out", str(out)])
    assert done.value.code == 0 and out.exists()
    with pytest.raises(SystemExit) as done:
        main(["frame", clip, "--scene", str(cases), "--case", "zzz"])
    assert done.value.code == 2
