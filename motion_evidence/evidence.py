"""Find candidate source frames. A forecast can never establish visual support."""
from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class Frame:
    pts_s: float
    # Image y increases downwards. Left/right are paired in that order.
    shoulder_y: tuple[float, float]
    wrist_y: tuple[float, float]
    ankle_y: tuple[float, float]
    source: Literal["observed", "predicted", "reused"]
    people: int = 1
    all_six_visible_in_image: bool = True


def raised_wrist_candidates(frames):
    """Loose single-person retrieval cue. An empty list means insufficient support."""
    candidates = []
    previous = -1.0
    for f in frames:
        if not isfinite(f.pts_s) or f.pts_s < 0 or f.pts_s <= previous:
            raise ValueError("Frame timestamps must increase")
        previous = f.pts_s
        if f.source != "observed" or f.people != 1 or not f.all_six_visible_in_image:
            continue
        parts = (f.shoulder_y, f.wrist_y, f.ankle_y)
        if any(len(pair) != 2 or not all(map(isfinite, pair)) for pair in parts):
            continue
        if all(w < s for w, s in zip(f.wrist_y, f.shoulder_y)):
            candidates.append(f.pts_s)
    return candidates
