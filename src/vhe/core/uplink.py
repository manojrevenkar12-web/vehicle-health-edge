"""What the vehicle uploads, under a cellular budget.

Every trip sends a summary (features and scores, under 100 bytes). Raw snippets (bus-rate CAN plus the trip's logs)
are expensive, so each vehicle spends a token bucket. Policies:

- freeze_frame: the status quo; a small freeze frame when a DTC sets, nothing else.
- random: sample trips at the rate the budget allows.
- threshold: upload any trip whose score clears a floor, until the bucket is empty.
- value: score, plus a bonus for log lines this vehicle has never uploaded, minus a penalty for repeating the subsystem
  it uploaded in the last days; an alerting vehicle may spend faster for two weeks so engineers get the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POLICIES = ("freeze_frame", "random", "threshold", "value")


def snippet_bytes(duration_s: float, log_lines: list[str], raw_bytes_per_s: float) -> int:
    import zlib

    logs = zlib.compress("\n".join(log_lines).encode(), 6)
    return int(duration_s * raw_bytes_per_s + len(logs))


@dataclass
class Uplink:
    policy: str
    cfg: dict
    seed: int = 0
    theta: float = 1.0         # the design's alert threshold; priorities are compared in its units
    tokens: float = field(init=False)
    _rng: np.random.Generator = field(init=False)
    _last_day: float = field(init=False, default=0.0)
    _boost_until: float = field(init=False, default=-1.0)
    _recent: dict = field(init=False, default_factory=dict)
    _seen_novel: set = field(init=False, default_factory=set)
    _offered: float = field(init=False, default=0.0)
    _first_day: float | None = field(init=False, default=None)
    sent_bytes: int = field(init=False, default=0)
    sent_trips: list = field(init=False, default_factory=list)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(self.policy)
        self.budget = self.cfg["budget_mb_per_30d"] * 1e6
        self.rate = self.budget / 30.0
        self.cap = self.cfg["bucket_months"] * self.budget
        self.tokens = self.cap / 2
        self._rng = np.random.default_rng(self.seed)

    def _refill(self, day: float):
        boost = self.cfg["alert_boost"] if day <= self._boost_until else 1.0
        self.tokens = min(self.cap, self.tokens + (day - self._last_day) * self.rate * boost)
        self._last_day = day

    def alerted(self, day: float):
        self._boost_until = day + 14

    def step(self, i: int, day: float, score: float, top_channel: int, novel_shapes: set[str], nbytes: int, dtc: bool = False) -> int:
        """Returns bytes sent for this trip (summary not included)."""
        self._refill(day)
        if self._first_day is None:
            self._first_day = day
        self._offered += nbytes
        offered_per_day = self._offered / max(day - self._first_day, 7.0)
        c = self.cfg
        if self.policy == "freeze_frame":
            send = c["freeze_frame_bytes"] if dtc else 0
        elif self.policy == "random":
            p = min(1.0, self.rate / max(offered_per_day, 1.0))
            send = nbytes if (self._rng.random() < p and self.tokens >= nbytes) else 0
        else:
            prio = score
            if self.policy == "value":
                new = novel_shapes - self._seen_novel
                if new:
                    prio += c["novelty_bonus"] * self.theta
                if day - self._recent.get(top_channel, -1e9) < c["repeat_days"]:
                    prio -= c["repeat_penalty"] * self.theta
            send = nbytes if (prio >= c["min_priority"] * self.theta and self.tokens >= nbytes) else 0
        if send:
            self.tokens -= send
            self.sent_bytes += send
            self.sent_trips.append(i)
            self._recent[top_channel] = day
            self._seen_novel |= novel_shapes
        return send
