"""Fleet vocabulary refresh: the cloud's answer to firmware that logs lines the shipped vocabulary has never seen.

Trip summaries carry the masked shapes of novel log lines. A shape that most of the active fleet reports within a
week is a new normal (a firmware or app release), not a fault, so the cloud mutes it fleet-wide from the next day.
A shape only a few vehicles report stays novel: that is where faults, and regressions that hit a subset, show up.
"""

from __future__ import annotations

from collections import defaultdict


class FleetVocabulary:
    def __init__(self, prevalence: float, window_days: int, min_vehicles: int):
        self.prevalence, self.window, self.min_vehicles = prevalence, window_days, min_vehicles

    def build(self, reports: list[tuple[int, int, frozenset]]) -> dict[str, int]:
        """reports: (vehicle, day, novel shapes) per trip -> {shape: first day it is muted on every vehicle}."""
        if not reports:
            return {}
        by_day: dict[int, list[tuple[int, frozenset]]] = defaultdict(list)
        for vid, day, shapes in reports:
            by_day[day].append((vid, shapes))
        muted: dict[str, int] = {}
        last = max(by_day)
        for d in range(self.window, last + 1):
            active: set[int] = set()
            seen: dict[str, set[int]] = defaultdict(set)
            for dd in range(d - self.window, d):
                for vid, shapes in by_day.get(dd, ()):
                    active.add(vid)
                    for s in shapes:
                        if s not in muted:
                            seen[s].add(vid)
            if len(active) < self.min_vehicles:
                continue
            for s, vids in seen.items():
                if len(vids) / len(active) >= self.prevalence:
                    muted[s] = d + 1          # pushed overnight, in effect from the next day
        return muted
