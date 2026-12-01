"""From model outputs to alerts: per-channel normalisation, the fused trip score, persistence, refractory, calibration.

Channels are the six signal groups plus the log channel. Each raw value is log-transformed, then expressed as a z-score
either against the fleet (training distribution) or against the vehicle's own history: fleet z during the first trips,
then a robust per-vehicle baseline that updates slowly and only on unremarkable trips, so a slow fault is not absorbed.
A workshop visit resets the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def to_log(raw: np.ndarray, counts: bool = False) -> np.ndarray:
    """Reconstruction errors are log-transformed; log surprise is zero most trips, so it gets log1p."""
    return np.log(np.maximum(raw, 0) + (1.0 if counts else 1e-4))


def _spread(L: np.ndarray, loc: np.ndarray) -> np.ndarray:
    mad = np.median(np.abs(L - loc), axis=0) * 1.4826
    tail = (np.percentile(L, 95, axis=0) - loc) / 1.645   # zero-inflated channels have no MAD; use the upper tail
    return np.maximum(np.maximum(mad, tail), 1e-3)


@dataclass
class FleetNorm:
    loc: np.ndarray
    scale: np.ndarray          # spread across the whole fleet
    within: np.ndarray         # typical spread of one vehicle around its own level (pooled over vehicles)

    @classmethod
    def fit(cls, per_vehicle: list[np.ndarray]) -> FleetNorm:
        L = np.concatenate(per_vehicle)
        loc = np.median(L, axis=0)
        w = [_spread(v, np.median(v, axis=0)) for v in per_vehicle if len(v) >= 20]
        return cls(loc, _spread(L, loc), np.median(np.array(w), axis=0))

    def z(self, L: np.ndarray) -> np.ndarray:
        return (L - self.loc) / self.scale


def vehicle_z(L: np.ndarray, serviced: np.ndarray, fleet: FleetNorm, warmup: int, halflife: float, floor: float, per_vehicle: bool = True) -> np.ndarray:
    """L: log channel values for one vehicle's trips in order -> z[trips, channels].

    Per vehicle, only the level is the vehicle's own (median of its first trips, then a slow update on calm trips);
    the spread is the fleet's pooled within-vehicle spread, which twenty trips could not estimate reliably.
    """
    zf = fleet.z(L)
    if not per_vehicle:
        return zf
    n, c = L.shape
    out = np.empty_like(L)
    alpha = 1 - 0.5 ** (1 / halflife)
    hist: list[np.ndarray] = []
    loc = scale = None
    for i in range(n):
        if serviced[i]:
            hist, loc, scale = [], None, None
        if loc is None:
            out[i] = zf[i]
            hist.append(L[i])
            if len(hist) >= warmup:
                loc = np.median(np.array(hist), axis=0)
                scale = np.maximum(fleet.within, floor * fleet.scale)
            continue
        z = (L[i] - loc) / scale
        out[i] = z
        calm = np.abs(z) < 2.0
        loc = np.where(calm, (1 - alpha) * loc + alpha * L[i], loc)
    return out


def trip_score(Z: np.ndarray) -> np.ndarray:
    """Fused score: the most anomalous channel, counting only excess (a channel below its normal is not a fault sign)."""
    return np.max(np.maximum(Z, 0), axis=1)


def alerts(S: np.ndarray, days: np.ndarray, theta: float, k: int, n: int, refractory_days: float, serviced: np.ndarray | None = None) -> list[int]:
    """Trip indices that raise an alert: k of the last n trips above theta, at most one alert per refractory period."""
    out: list[int] = []
    above = S > theta
    last = -np.inf
    run: list[bool] = []
    for i in range(len(S)):
        if serviced is not None and serviced[i]:
            run = []
        run.append(bool(above[i]))
        run = run[-n:]
        if sum(run) >= k and days[i] - last >= refractory_days:
            out.append(i)
            last = days[i]
            run = []
    return out


def calibrate(healthy: list[tuple[np.ndarray, np.ndarray, np.ndarray]], vehicle_days: float, budget_per_1000: float, k: int, n: int,
              refractory_days: float, lo: float = 0.0, hi: float = 60.0) -> float:
    """Smallest threshold whose alert rate on healthy vehicles (S, days, serviced) stays within budget."""
    allowed = budget_per_1000 * vehicle_days / 1000

    def count(theta):
        return sum(len(alerts(S, d, theta, k, n, refractory_days, sv)) for S, d, sv in healthy)

    if count(hi) > allowed:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        if count(mid) > allowed:
            lo = mid
        else:
            hi = mid
    return hi
