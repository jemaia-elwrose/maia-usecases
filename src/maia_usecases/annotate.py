"""Drawing what the engine sees and decides: lines (with their 'in' side), zones, tracks with
their ids, the running counts, and each event for a moment after it happens."""

from __future__ import annotations

import cv2
import numpy as np

from . import geometry as geo
from .config import UseCase
from .engine import Event, FrameResult

GREEN, AMBER, RED, WHITE, CYAN = (80, 200, 120), (0, 191, 255), (60, 60, 230), (255, 255, 255), (230, 200, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _label(img: np.ndarray, text: str, org, color, scale: float = 0.5) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = _ipt(org)
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - base), FONT, scale, (20, 20, 20), 1, cv2.LINE_AA)


class Annotator:
    def __init__(self, uc: UseCase, size: tuple[int, int], hold_s: float = 1.5):
        self.uc, self.size, self.hold_s = uc, size, hold_s
        self.recent: list[Event] = []

    def draw(self, bgr: np.ndarray, res: FrameResult) -> np.ndarray:
        img = bgr.copy()
        w, h = self.size
        scale = max(0.45, min(w, h) / 900)
        overlay = img.copy()
        for z in self.uc.zones:
            pts = np.array([_ipt(p) for p in geo.to_px(z.points, w, h)], np.int32)
            cv2.fillPoly(overlay, [pts], CYAN)
            cv2.polylines(img, [pts], True, CYAN, 2, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.15, img, 0.85, 0)
        for ln in self.uc.lines:
            a, b = geo.to_px([ln.a, ln.b], w, h)
            cv2.line(img, _ipt(a), _ipt(b), AMBER, 3, cv2.LINE_AA)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            nx, ny = -(b[1] - a[1]), b[0] - a[0]  # normal, flipped toward the 'in' side
            norm = (nx * nx + ny * ny) ** 0.5 or 1.0
            ins = geo.to_px([ln.inside], w, h)[0]
            if geo.side(a, b, ins) != geo.side(a, b, (mid[0] + nx, mid[1] + ny)):
                nx, ny = -nx, -ny
            tip = (mid[0] + nx / norm * 90 * scale, mid[1] + ny / norm * 90 * scale)
            cv2.arrowedLine(img, _ipt(mid), _ipt(tip), AMBER, 2, cv2.LINE_AA, tipLength=0.3)
            _label(img, f"{ln.id}: in", (tip[0] + 6, tip[1] + 6), AMBER, scale)
        flagged = {e.track for e in self.recent if e.track is not None}
        for tr in res.tracks:
            color = RED if tr.id in flagged else GREEN
            x1, y1, x2, y2 = (int(v) for v in tr.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            _label(img, f"#{tr.id} {tr.label}", (x1, y1), color, scale)
            cv2.circle(img, _ipt(geo.anchor(tr.box, self.uc.tracker.anchor)), 3, color, -1)
        self.recent = [e for e in self.recent if res.t - e.t < self.hold_s] + res.events
        self._panel(img, res, scale)
        return img

    def _panel(self, img: np.ndarray, res: FrameResult, scale: float) -> None:
        lines = [f"{self.uc.title or self.uc.id}   t={res.t:6.1f}s   tracks {len(res.tracks)}"]
        for rule in self.uc.rules:
            s = res.state[rule.id]
            if rule.type == "line_count":
                lines.append(f"{rule.id}: in {s['in']}  out {s['out']}")
            elif rule.type == "zone_count":
                lines.append(f"{rule.id}: {s['now']} now (max {rule.max}){'  OVER' if s['over'] else ''}")
            else:
                lines.append(f"{rule.id}: {s['in_zone']} in zone, {s['stays']} stays")
        for e in self.recent[-3:]:
            what = e.data.get("direction") or e.kind
            lines.append(f"! {e.rule}: {what}" + (f" #{e.track}" if e.track is not None else ""))
        lh = int(22 * scale / 0.5)
        box_w = int(max(cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in lines)) + 16
        cv2.rectangle(img, (0, 0), (box_w, lh * len(lines) + 10), (20, 20, 20), -1)
        for i, s in enumerate(lines):
            color = RED if s.startswith("!") else WHITE
            cv2.putText(img, s, (8, lh * (i + 1)), FONT, scale, color, 1, cv2.LINE_AA)
