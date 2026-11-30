"""Reading a clip at a fixed processing rate, and writing the annotated clip (H.264)."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np

IMAGES = (".jpg", ".jpeg", ".png")


def _sequence(path: Path) -> tuple[list[Path], float]:
    """An image sequence: a folder of frames (or a MOT folder with ``img1/`` and ``seqinfo.ini``)."""
    folder = path / "img1" if (path / "img1").is_dir() else path
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGES)
    if not files:
        raise ValueError(f"no frames in {folder}")
    rate = 25.0
    ini = path / "seqinfo.ini"
    if ini.is_file():
        for line in ini.read_text().splitlines():
            if line.lower().startswith("framerate="):
                rate = float(line.split("=", 1)[1])
    return files, rate


def frames(path: str | Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """``(t_seconds, BGR frame)`` about ``fps`` times per second of video, by timestamp, so
    variable-rate files and odd source rates sample evenly. ``path`` may also be a folder of
    frames (a MOT sequence: ``img1/`` and ``seqinfo.ini`` for the rate)."""
    step, next_t = 1.0 / fps, 0.0
    if Path(path).is_dir():
        import cv2

        files, rate = _sequence(Path(path))
        for i, f in enumerate(files):
            t = i / rate
            if t + 1e-6 >= next_t:
                next_t = max(next_t + step, t + step / 2)
                yield t, cv2.imread(str(f))
        return
    import av

    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        for f in c.decode(stream):
            if f.time is None:
                continue
            if f.time + 1e-6 >= next_t:
                next_t = max(next_t + step, f.time + step / 2)
                yield float(f.time), f.to_ndarray(format="bgr24")


def probe(path: str | Path) -> dict:
    if Path(path).is_dir():
        import cv2

        files, rate = _sequence(Path(path))
        h, w = cv2.imread(str(files[0])).shape[:2]
        return {"width": w, "height": h, "fps": rate, "duration_s": round(len(files) / rate, 2)}
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        dur = float(s.duration * s.time_base) if s.duration else (c.duration or 0) / 1e6
        return {"width": s.codec_context.width, "height": s.codec_context.height,
                "fps": float(s.average_rate or 0), "duration_s": round(dur, 2)}  # fmt: skip


class Writer:
    """H.264 MP4 at the processing rate (yuv420p: plays everywhere, needs even sizes)."""

    def __init__(self, path: str | Path, fps: float, width: int, height: int):
        import av

        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        self.stream.width, self.stream.height = width - width % 2, height - height % 2
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "23", "preset": "veryfast"}

    def write(self, bgr: np.ndarray) -> None:
        import av

        h, w = self.stream.height, self.stream.width
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr[:h, :w]), format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
