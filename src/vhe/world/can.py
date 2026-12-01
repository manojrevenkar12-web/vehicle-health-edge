"""The ECUs' side of the bus: pack physical values into 8-byte CAN payloads per the DBC.

Written separately from the device's decoder (vhe.core.dbc) on purpose, so the round-trip test compares two implementations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from vhe.paths import CONFIG

_BO = re.compile(r"^BO_\s+(\d+)\s+(\w+)\s*:\s*(\d+)\s+(\w+)")
_SG = re.compile(r"^\s*SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s*\(([^,]+),([^)]+)\)")


@dataclass
class Sig:
    name: str
    start: int
    length: int
    intel: bool
    signed: bool
    scale: float
    offset: float


@dataclass
class Msg:
    can_id: int
    name: str
    signals: list[Sig] = field(default_factory=list)


@cache
def messages() -> dict[str, Msg]:
    out: dict[str, Msg] = {}
    cur = None
    for line in (CONFIG / "vehicle.dbc").read_text().splitlines():
        if m := _BO.match(line):
            cur = Msg(int(m[1]), m[2])
            out[cur.name] = cur
        elif (m := _SG.match(line)) and cur is not None:
            cur.signals.append(Sig(m[1], int(m[2]), int(m[3]), m[4] == "1", m[5] == "-", float(m[6]), float(m[7])))
    return out


def encode(msg: Msg, values: dict[str, np.ndarray]) -> np.ndarray:
    """values[name] is an array of physical values; returns uint8[N, 8]."""
    n = len(next(iter(values.values())))
    le = np.zeros(n, dtype=np.uint64)   # Intel signals, payload read as a little-endian integer
    be = np.zeros(n, dtype=np.uint64)   # Motorola signals, payload read as a big-endian integer
    for s in msg.signals:
        raw = np.rint((np.asarray(values[s.name], dtype=np.float64) - s.offset) / s.scale)
        lo, hi = (-(1 << (s.length - 1)), (1 << (s.length - 1)) - 1) if s.signed else (0, (1 << s.length) - 1)
        raw = np.clip(raw, lo, hi).astype(np.int64)
        mask = np.uint64((1 << s.length) - 1)
        bits = raw.astype(np.uint64) & mask   # two's complement for negatives
        if s.intel:
            le |= bits << np.uint64(s.start)
        else:
            # Motorola start bit names the MSB as (byte, bit); in the big-endian integer the signal is contiguous
            msb = (7 - s.start // 8) * 8 + s.start % 8
            be |= bits << np.uint64(msb - s.length + 1)
    out = le.astype("<u8").view(np.uint8).reshape(n, 8).copy()
    out |= be.astype(">u8").view(np.uint8).reshape(n, 8)
    return out
