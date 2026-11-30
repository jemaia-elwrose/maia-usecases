"""The engine: detections in, tracks and rule events out, one frame at a time.

It knows nothing about where frames come from (a clip, maia-gateway's ring) or where events
go (a file, the gateway's API): the offline runner and the live service both feed it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import geometry as geo
from .config import Rule, UseCase


@dataclass
class Track:
    id: int
    label: str
    box: tuple[float, float, float, float]
    conf: float


@dataclass
class Event:
    t: float  # seconds into the video (offline) or since the camera started (live)
    rule: str
    kind: str  # line_cross | zone_over | dwell
    track: int | None
    label: str
    box: tuple[float, float, float, float] | None
    data: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box] if self.box else None
        d["t"] = round(self.t, 3)
        return d


@dataclass
class FrameResult:
    t: float
    tracks: list[Track]
    events: list[Event]
    state: dict  # per rule: counts, current occupancy, ...


class _LineCount:
    """Crossings of a line, each way. A crossing counts once the person has stayed on the new
    side for ``confirm_s``: touching the line and turning back, or wobbling on it, counts
    nothing. A track that vanishes while waiting counts (it left on the new side)."""

    def __init__(self, rule: Rule, uc: UseCase, size: tuple[int, int], anchor: str):
        line = next(x for x in uc.lines if x.id == rule.line)
        self.a, self.b = geo.to_px([line.a, line.b], *size)
        self.inside = geo.side(self.a, self.b, geo.to_px([line.inside], *size)[0])
        self.rule, self.anchor = rule, anchor
        self.last: dict[int, tuple[float, float]] = {}  # track -> previous anchor point
        self.settled: dict[int, int] = {}  # track -> the side it is counted on
        self.pending: dict[int, tuple[int, float, Track]] = {}  # track -> (new side, time crossed, track then)
        self.counts: dict[str, dict[str, int]] = {"in": {}, "out": {}}

    def _count(self, tid: int) -> Event:
        new_side, t, tr = self.pending.pop(tid)
        self.settled[tid] = new_side
        direction = "in" if new_side == self.inside else "out"
        self.counts[direction][tr.label] = self.counts[direction].get(tr.label, 0) + 1
        return Event(t, self.rule.id, "line_cross", tid, tr.label, tr.box, {"direction": direction})

    def step(self, t: float, tracks: list[Track]) -> list[Event]:
        events, here = [], set()
        for tr in tracks:
            here.add(tr.id)
            p = geo.anchor(tr.box, self.anchor)
            s = geo.side(self.a, self.b, p)
            if s == 0:
                continue  # exactly on the line: decide from the next point that is off it
            prev, self.last[tr.id] = self.last.get(tr.id), p
            settled = self.settled.setdefault(tr.id, s)
            pend = self.pending.get(tr.id)
            if pend:
                if s != pend[0]:
                    del self.pending[tr.id]  # turned back before it counted
                elif t - pend[1] >= self.rule.confirm_s:
                    events.append(self._count(tr.id))
            elif s != settled:
                if prev is not None and geo.segments_cross(prev, p, self.a, self.b):
                    self.pending[tr.id] = (s, t, tr)
                    if self.rule.confirm_s == 0:
                        events.append(self._count(tr.id))
                else:
                    self.settled[tr.id] = s  # went round the end of the line, not through it
        for gone in [tid for tid in self.pending if tid not in here]:
            events.append(self._count(gone))
        return events

    def state(self) -> dict:
        total = {d: sum(c.values()) for d, c in self.counts.items()}
        return {"in": total["in"], "out": total["out"], "by_label": self.counts}


class _ZoneCount:
    def __init__(self, rule: Rule, uc: UseCase, size: tuple[int, int], anchor: str):
        zone = next(x for x in uc.zones if x.id == rule.zone)
        self.poly = geo.to_px(zone.points, *size)
        self.rule, self.anchor = rule, anchor
        self.now, self.peak, self.over = 0, 0, False

    def step(self, t: float, tracks: list[Track]) -> list[Event]:
        inside = [tr for tr in tracks if geo.inside(self.poly, geo.anchor(tr.box, self.anchor))]
        self.now, self.peak = len(inside), max(self.peak, len(inside))
        if self.now > self.rule.max and not self.over:
            self.over = True
            return [Event(t, self.rule.id, "zone_over", None, "", None, {"count": self.now, "max": self.rule.max})]
        if self.now <= self.rule.max:
            self.over = False
        return []

    def state(self) -> dict:
        return {"now": self.now, "peak": self.peak, "over": self.over}


class _Dwell:
    def __init__(self, rule: Rule, uc: UseCase, size: tuple[int, int], anchor: str):
        zone = next(x for x in uc.zones if x.id == rule.zone)
        self.poly = geo.to_px(zone.points, *size)
        self.rule, self.anchor = rule, anchor
        self.entered: dict[int, float] = {}
        self.alerted: set[int] = set()
        self.done: list[float] = []  # finished stays, seconds

    def step(self, t: float, tracks: list[Track]) -> list[Event]:
        events, here = [], set()
        for tr in tracks:
            if not geo.inside(self.poly, geo.anchor(tr.box, self.anchor)):
                continue
            here.add(tr.id)
            since = self.entered.setdefault(tr.id, t)
            if t - since >= self.rule.min_s and tr.id not in self.alerted:
                self.alerted.add(tr.id)
                events.append(
                    Event(t, self.rule.id, "dwell", tr.id, tr.label, tr.box, {"seconds": round(t - since, 1)})
                )
        for gone in set(self.entered) - here:
            self.done.append(t - self.entered.pop(gone))
            self.alerted.discard(gone)
        return events

    def state(self) -> dict:
        stays = sorted(self.done)
        return {"in_zone": len(self.entered), "stays": len(stays),
                "median_s": round(stays[len(stays) // 2], 1) if stays else None}  # fmt: skip


_RULES = {"line_count": _LineCount, "zone_count": _ZoneCount, "dwell": _Dwell}


class Engine:
    """One camera's use case. ``step`` takes the detector's output for one frame:
    ``(N, 6)`` rows of x1, y1, x2, y2, conf, class index into ``labels``."""

    def __init__(self, uc: UseCase, frame_size: tuple[int, int]):
        from trackers import ByteTrackTracker  # Apache-2.0

        self.uc, self.size = uc, frame_size
        self.labels = list(uc.detector.classes)
        t = uc.tracker
        self.tracker = ByteTrackTracker(
            frame_rate=uc.fps,
            lost_track_buffer=max(1, round(t.lost_s * uc.fps)),
            track_activation_threshold=t.activation,
            high_conf_det_threshold=t.high_conf,
            minimum_consecutive_frames=t.min_frames,
        )
        self.rules = [(r, _RULES[r.type](r, uc, frame_size, t.anchor)) for r in uc.rules]
        self.seen: set[int] = set()

    def step(self, t: float, dets: np.ndarray) -> FrameResult:
        import supervision as sv

        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        found = sv.Detections(xyxy=dets[:, :4], confidence=dets[:, 4], class_id=dets[:, 5].astype(int))
        out = self.tracker.update(found)
        tracks = [
            Track(int(tid), self.labels[int(c)], tuple(float(v) for v in box), float(conf))
            for box, conf, c, tid in zip(out.xyxy, out.confidence, out.class_id, out.tracker_id, strict=True)
            if tid >= 0  # -1: not confirmed yet
        ]
        return self.step_tracks(t, tracks)

    def step_tracks(self, t: float, tracks: list[Track]) -> FrameResult:
        """The rules alone, on tracks from elsewhere (ground truth, another tracker)."""
        self.seen.update(tr.id for tr in tracks)
        events = []
        for rule, impl in self.rules:
            mine = [tr for tr in tracks if tr.label in (rule.classes or self.labels)]
            events += impl.step(t, mine)
        return FrameResult(t, tracks, events, {r.id: impl.state() for r, impl in self.rules})

    def state(self) -> dict:
        return {"tracks_seen": len(self.seen), **{r.id: impl.state() for r, impl in self.rules}}
