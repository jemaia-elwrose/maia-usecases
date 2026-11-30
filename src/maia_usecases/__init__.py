"""maia-usecases: video analytics use cases on one engine.

A use case is a folder with a ``usecase.yaml``: which detector and classes, how to track,
the lines and zones of the scene, and the rules that turn tracks into events. The same file
runs offline on a clip (annotated clip, events, counts) and, later, live on maia-gateway.
"""

from .config import Line, Rule, UseCase, Zone, load
from .engine import Engine, Event, FrameResult, Track

__version__ = "0.1.0"  # pyproject.toml reads it from here

__all__ = ["Engine", "Event", "FrameResult", "Line", "Rule", "Track", "UseCase", "Zone", "load", "__version__"]
