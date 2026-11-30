"""A synthetic clip and a colour 'detector', so the whole pipeline runs without a model."""

from __future__ import annotations

import av
import numpy as np
import pytest

W, H, FPS, SECONDS = 640, 360, 20, 5
# two 'people' (40x80 boxes): one walks down the frame (crosses the door line inward), one up
WALKERS = [
    {"color": (0, 255, 0), "x": 150, "y0": 20, "y1": 320, "t0": 0.5, "t1": 3.0},
    {"color": (255, 0, 0), "x": 450, "y0": 320, "y1": 20, "t0": 1.5, "t1": 4.5},
]


def boxes_at(t: float) -> list[tuple[tuple[int, int, int], tuple[int, int, int, int]]]:
    out = []
    for w in WALKERS:
        if w["t0"] <= t <= w["t1"]:
            k = (t - w["t0"]) / (w["t1"] - w["t0"])
            feet = w["y0"] + k * (w["y1"] - w["y0"])
            out.append((w["color"], (w["x"] - 20, int(feet) - 80, w["x"] + 20, int(feet))))
    return out


@pytest.fixture(scope="session")
def clip(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("media") / "walkers.mp4"
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"crf": "18"}
        for i in range(FPS * SECONDS):
            img = np.full((H, W, 3), 40, np.uint8)
            for color, (x1, y1, x2, y2) in boxes_at(i / FPS):
                img[max(0, y1) : y2, x1:x2] = color
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return str(path)


def color_detector(bgr: np.ndarray) -> np.ndarray:
    """Finds the coloured boxes: class 0 (person) for both colours."""
    rows = []
    b, g, r = (bgr[..., i].astype(int) for i in range(3))
    for mask in ((g > 180) & (b < 90) & (r < 90), (b > 180) & (g < 90) & (r < 90)):  # green, blue
        ys, xs = np.nonzero(mask)
        if len(xs) > 50:
            rows.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9, 0])
    return np.asarray(rows, np.float32).reshape(-1, 6)
