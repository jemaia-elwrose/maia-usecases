import numpy as np
import pytest
from conftest import boxes_at

from maia_usecases import Engine, UseCase, load
from maia_usecases import geometry as geo


def test_geometry():
    a, b = (0, 100), (200, 100)
    assert geo.side(a, b, (50, 150)) == -geo.side(a, b, (50, 50)) != 0
    assert geo.segments_cross((50, 90), (50, 110), a, b)
    assert not geo.segments_cross((250, 90), (250, 110), a, b)  # beyond the line's end
    assert not geo.segments_cross((50, 80), (50, 95), a, b)
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert geo.inside(square, (5, 5)) and not geo.inside(square, (15, 5))
    assert geo.anchor((10, 20, 30, 60)) == (20, 60) and geo.anchor((10, 20, 30, 60), "center") == (20, 40)


def test_builtin_usecases_load():
    uc = load("entry-exit")
    assert uc.rules[0].type == "line_count" and uc.detector.service == "rfdetr"


@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"lines": [{"id": "l", "a": [0, 0], "b": [1, 1], "inside": [0.5, 0.5]}]}, "inside"),
        ({"lines": [{"id": "l", "a": [0, 0], "b": [2, 1], "inside": [0, 1]}]}, "normalized"),
        ({"rules": [{"id": "r", "type": "line_count", "line": "nope"}]}, "no line"),
        ({"rules": [{"id": "r", "type": "dwell", "zone": "z"}]}, "min_s"),
    ],
)
def test_bad_usecases_say_why(bad, msg):
    base = {"id": "x", "lines": [{"id": "l", "a": [0, 0.5], "b": [1, 0.5], "inside": [0.5, 1]}],
            "rules": [{"id": "r", "type": "line_count", "line": "l"}]}  # fmt: skip
    with pytest.raises(ValueError, match=msg):
        UseCase.model_validate({**base, **bad})


def _feed(uc, seconds=5.0, fps=10):
    eng = Engine(uc, (640, 360))
    events = []
    for i in range(int(seconds * fps)):
        t = i / fps
        dets = np.array([[*box, 0.9, 0] for _, box in boxes_at(t)], np.float32).reshape(-1, 6)
        events += eng.step(t, dets).events
    return eng, events


def test_line_count_in_and_out():
    eng, events = _feed(load("entry-exit"))
    assert [e.data["direction"] for e in events] == ["in", "out"]
    assert eng.state()["door"]["in"] == 1 and eng.state()["door"]["out"] == 1
    assert eng.state()["tracks_seen"] == 2


def test_jitter_on_the_line_counts_once():
    uc = load("entry-exit")
    eng = Engine(uc, (640, 360))
    line_y = 0.55 * 360
    ys = [100, 150, 190, 205, 195, 206, 194, 207, 260] + [300] * 15  # crosses, wobbles across, goes on
    events = []
    for i, y in enumerate(ys):
        events += eng.step(i / 10, np.array([[300, y - 80, 340, y, 0.9, 0]], np.float32)).events
    assert len(events) == 1 and events[0].data["direction"] == "in", (line_y, [e.data for e in events])


def test_zone_count_and_dwell():
    uc = UseCase.model_validate({
        "id": "z", "zones": [{"id": "left", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}],
        "rules": [{"id": "crowd", "type": "zone_count", "zone": "left", "max": 0},
                  {"id": "stay", "type": "dwell", "zone": "left", "min_s": 1.0}],
    })  # fmt: skip
    eng, events = _feed(uc)
    kinds = [e.kind for e in events]
    assert kinds.count("zone_over") == 1 and kinds.count("dwell") == 1  # only the green walker is on the left
    assert eng.state()["stay"]["stays"] == 1 and eng.state()["crowd"]["peak"] == 1


def test_scene_overrides_keep_ids():
    uc = load("entry-exit").with_scene(lines=[{"id": "door", "a": [0.5, 0], "b": [0.5, 1], "inside": [1, 0.5]}])
    assert uc.lines[0].a == (0.5, 0) and len(uc.lines) == 1


def _walk(ys, fps=10):
    eng = Engine(load("entry-exit"), (640, 360))
    events = []
    for i, y in enumerate(ys):
        events += eng.step(i / fps, np.array([[300, y - 80, 340, y, 0.9, 0]], np.float32)).events
    return eng, events


def test_touch_and_turn_back_counts_nothing():
    eng, events = _walk([150, 170, 190, 210, 220, 200, 180, 160] + [150] * 20)  # line at y=198
    assert events == [] and eng.state()["door"] == {"in": 0, "out": 0, "by_label": {"in": {}, "out": {}}}


def test_out_and_back_in_later_counts_both():
    eng, events = _walk([150, 170, 190, 210, 240] + [260] * 15 + [230, 200, 180, 150] + [140] * 15)
    assert [e.data["direction"] for e in events] == ["in", "out"]
    assert abs(events[0].t - 0.3) < 1e-6  # the moment of the crossing, not of the confirmation


def test_crossing_then_leaving_the_view_still_counts():
    uc = load("entry-exit")
    eng = Engine(uc, (640, 360))
    events = []
    for i, y in enumerate([150, 170, 190, 210, 230]):
        events += eng.step(i / 10, np.array([[300, y - 80, 340, y, 0.9, 0]], np.float32)).events
    for i in range(5, 30):  # gone
        events += eng.step(i / 10, np.zeros((0, 6), np.float32)).events
    assert [e.data["direction"] for e in events] == ["in"]


def test_feet_landing_exactly_on_the_line_still_count():
    line_y = 0.55 * 360  # 198.0
    eng, events = _walk([150, 180, line_y, 220, 240] + [260] * 15)
    assert [e.data["direction"] for e in events] == ["in"]
