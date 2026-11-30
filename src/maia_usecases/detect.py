"""Detectors feed the engine ``(N, 6)`` arrays: x1, y1, x2, y2, conf, index into the use
case's classes. ``InferDetector`` asks a maia-infer worker (RF-DETR by default); tests and
custom pipelines can pass any callable with the same shape."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

DetectFn = Callable[[np.ndarray], np.ndarray]  # BGR frame -> (N, 6)


class InferDetector:
    def __init__(self, endpoint: str, service: str, classes: list[str], conf: float, timeout_ms: int = 10000):
        from maia_infer import Client

        self.client = Client(endpoint, timeout_ms=timeout_ms)
        self.service, self.classes, self.conf = service, list(classes), conf
        self.index = {name: i for i, name in enumerate(self.classes)}

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        from maia_infer import detections

        res = self.client.infer(self.service, bgr, meta={"conf": self.conf, "classes": self.classes})
        rows = [
            [*d["box"], d["conf"], self.index[d["name"]]]
            for d in detections(res)
            if d["name"] in self.index and d["conf"] >= self.conf
        ]
        return np.asarray(rows, dtype=np.float32).reshape(-1, 6)

    def close(self) -> None:
        self.client.close()
