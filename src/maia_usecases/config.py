"""The use case file: ``usecase.yaml``.

Coordinates are normalized to the frame, 0..1 from the top-left corner, so one file fits
any resolution of the same camera view. A line has two ends and an ``inside`` point: crossing
toward the inside counts as "in", away from it as "out".
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]


def _normalized(points: list[Point]) -> list[Point]:
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"coordinates are normalized to the frame (0..1), got ({x}, {y})")
    return points


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    a: Point
    b: Point
    inside: Point = Field(description="any point on the 'in' side of the line")

    @model_validator(mode="after")
    def _check(self) -> Line:
        _normalized([self.a, self.b, self.inside])
        if self.a == self.b:
            raise ValueError(f"line {self.id}: a and b are the same point")
        ax, ay = self.a
        bx, by = self.b
        px, py = self.inside
        if abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) < 1e-9:
            raise ValueError(f"line {self.id}: 'inside' lies on the line; put it on the in side")
        return self


class Zone(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    points: list[Point] = Field(min_length=3)

    @field_validator("points")
    @classmethod
    def _check(cls, v: list[Point]) -> list[Point]:
        return _normalized(v)


class Detector(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: str = "rfdetr"  # maia-infer worker
    conf: float = Field(0.4, ge=0, le=1)
    classes: list[str] = ["person"]


class Tracker(BaseModel):
    """ByteTrack settings. ``lost_s``: how long a track survives unseen; ``activation``: the
    confidence a new track needs; ``min_frames``: frames before a track gets an id."""

    model_config = ConfigDict(extra="forbid")
    lost_s: float = Field(1.5, gt=0)
    activation: float = Field(0.5, ge=0, le=1)
    high_conf: float = Field(0.5, ge=0, le=1)
    min_frames: int = Field(2, ge=1)
    anchor: Literal["bottom", "center"] = "bottom"  # the point of a box that crosses lines and enters zones


class Rule(BaseModel):
    """``line_count``: crossings of ``line`` in each direction. ``zone_count``: tracks inside
    ``zone``; an event when more than ``max``. ``dwell``: time each track spends in ``zone``;
    an event when one stays ``min_s`` or longer."""

    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["line_count", "zone_count", "dwell"]
    line: str | None = None
    zone: str | None = None
    classes: list[str] | None = None  # default: the detector's classes
    max: int | None = Field(None, ge=0)
    min_s: float | None = Field(None, gt=0)
    confirm_s: float = Field(1.0, ge=0)  # line_count: time on the new side before a crossing counts

    @model_validator(mode="after")
    def _check(self) -> Rule:
        needs = {"line_count": ("line",), "zone_count": ("zone", "max"), "dwell": ("zone", "min_s")}[self.type]
        missing = [k for k in needs if getattr(self, k) is None]
        if missing:
            raise ValueError(f"rule {self.id} ({self.type}) needs: {', '.join(missing)}")
        return self


class Verify(BaseModel):
    """Events of these rules are checked by maia-vlm with ``check`` (live mode)."""

    model_config = ConfigDict(extra="forbid")
    check: str
    rules: list[str]


class UseCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    version: int = 1
    title: str = ""
    description: str = ""
    fps: float = Field(10.0, gt=0, le=60)  # frames processed per second of video
    detector: Detector = Field(default_factory=Detector)
    tracker: Tracker = Field(default_factory=Tracker)
    lines: list[Line] = []
    zones: list[Zone] = []
    rules: list[Rule] = Field(min_length=1)
    verify: list[Verify] = []

    @model_validator(mode="after")
    def _refs(self) -> UseCase:
        lines, zones, rules = {x.id for x in self.lines}, {x.id for x in self.zones}, {r.id for r in self.rules}
        for kind, ids in (("line", [x.id for x in self.lines]), ("zone", [x.id for x in self.zones]),
                          ("rule", [r.id for r in self.rules])):  # fmt: skip
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                raise ValueError(f"duplicate {kind} ids: {dupes}")
        for r in self.rules:
            if r.line and r.line not in lines:
                raise ValueError(f"rule {r.id}: no line '{r.line}' (lines: {sorted(lines)})")
            if r.zone and r.zone not in zones:
                raise ValueError(f"rule {r.id}: no zone '{r.zone}' (zones: {sorted(zones)})")
        for v in self.verify:
            unknown = sorted(set(v.rules) - rules)
            if unknown:
                raise ValueError(f"verify {v.check}: unknown rules {unknown}")
        return self

    def with_scene(self, lines: list[dict] | None = None, zones: list[dict] | None = None) -> UseCase:
        """A copy with this camera's lines and zones (same ids, new coordinates)."""
        data = self.model_dump()
        for key, new in (("lines", lines), ("zones", zones)):
            if new:
                by_id = {x["id"]: x for x in new}
                data[key] = [by_id.get(x["id"], x) for x in data[key]] + [
                    x for x in new if x["id"] not in {y["id"] for y in data[key]}
                ]
        return UseCase.model_validate(data)


def builtin_dir() -> Path:
    """The use cases shipped with the package (the repo's ``usecases/`` when run from source)."""
    here = Path(__file__).parent
    installed = here / "builtin_usecases"
    return installed if installed.is_dir() else here.parents[1] / "usecases"


def load(path: str | Path) -> UseCase:
    """A use case from its folder, its ``usecase.yaml``, or a built-in id."""
    p = Path(path)
    if not p.exists() and (builtin_dir() / str(path)).is_dir():
        p = builtin_dir() / str(path)
    if p.is_dir():
        p = p / "usecase.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"no use case at {path} (built-in: {', '.join(list_builtin())})")
    return UseCase.model_validate(yaml.safe_load(p.read_text()))


def list_builtin() -> list[str]:
    return sorted(d.name for d in builtin_dir().iterdir() if (d / "usecase.yaml").is_file())
