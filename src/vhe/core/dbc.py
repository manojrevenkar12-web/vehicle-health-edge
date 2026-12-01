"""DBC parsing and vectorised CAN decoding on the device.

Intel (little-endian) signals are contiguous in the payload read as a little-endian 64-bit integer; Motorola (big-endian)
signals are contiguous in the payload read as a big-endian integer, with the DBC start bit naming the MSB. Decoding a
whole trip is then two views of the payload and a shift-and-mask per signal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BO = re.compile(r"^BO_\s+(\d+)\s+(\w+)\s*:\s*(\d+)\s+(\w+)")
_SG = re.compile(r'^\s*SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s*\(([^,]+),([^)]+)\)\s*\[([^|]+)\|([^\]]+)\]\s*"([^"]*)"')
_CYCLE = re.compile(r'^BA_\s+"GenMsgCycleTime"\s+BO_\s+(\d+)\s+(\d+)\s*;')


@dataclass(frozen=True)
class Signal:
    name: str
    start: int
    length: int
    little_endian: bool
    signed: bool
    scale: float
    offset: float
    minimum: float
    maximum: float
    unit: str

    def bits(self) -> set[tuple[int, int]]:
        """(byte, bit) positions the signal occupies in the payload."""
        out = set()
        for p in range(self.shift, self.shift + self.length):
            out.add((p // 8, p % 8) if self.little_endian else (7 - p // 8, p % 8))
        return out

    @property
    def shift(self) -> int:
        if self.little_endian:
            return self.start
        msb = (7 - self.start // 8) * 8 + self.start % 8
        return msb - self.length + 1


@dataclass
class Message:
    can_id: int
    name: str
    dlc: int
    sender: str
    signals: list[Signal] = field(default_factory=list)
    cycle_ms: int | None = None


class Database:
    def __init__(self, messages: list[Message]):
        self.messages = {m.can_id: m for m in messages}
        self.by_name = {m.name: m for m in messages}

    @classmethod
    def parse(cls, text: str) -> Database:
        msgs: list[Message] = []
        cur = None
        cycles: dict[int, int] = {}
        for raw in text.splitlines():
            if m := _BO.match(raw):
                cur = Message(int(m[1]), m[2], int(m[3]), m[4])
                msgs.append(cur)
            elif m := _SG.match(raw):
                if cur is None:
                    raise ValueError(f"signal before any message: {raw.strip()}")
                sig = Signal(m[1], int(m[2]), int(m[3]), m[4] == "1", m[5] == "-", float(m[6]), float(m[7]), float(m[8]), float(m[9]), m[10])
                if sig.length < 1 or sig.length > 64:
                    raise ValueError(f"bad length for {sig.name}")
                cur.signals.append(sig)
            elif m := _CYCLE.match(raw):
                cycles[int(m[1])] = int(m[2])
        for msg in msgs:
            msg.cycle_ms = cycles.get(msg.can_id)
            used: set[tuple[int, int]] = set()
            for s in msg.signals:
                if s.shift < 0 or s.shift + s.length > 64 or max(b for b, _ in s.bits()) >= msg.dlc:
                    raise ValueError(f"{msg.name}.{s.name} does not fit in {msg.dlc} bytes")
                if used & s.bits():
                    raise ValueError(f"{msg.name}.{s.name} overlaps another signal")
                used |= s.bits()
        return cls(msgs)

    @classmethod
    def load(cls, path: Path) -> Database:
        return cls.parse(Path(path).read_text())

    def decode_message(self, msg: Message, data: np.ndarray) -> dict[str, np.ndarray]:
        """data: uint8[N, 8] for one message id -> physical values per signal (float64[N])."""
        data = np.ascontiguousarray(data, dtype=np.uint8)
        le = data.view("<u8").reshape(-1)
        be = data.view(">u8").reshape(-1).astype(np.uint64)
        out = {}
        for s in msg.signals:
            word = le if s.little_endian else be
            raw = (word >> np.uint64(s.shift)) & np.uint64((1 << s.length) - 1)
            val = raw.astype(np.int64)
            if s.signed:
                val = np.where(val >= (1 << (s.length - 1)), val - (1 << s.length), val)
            out[s.name] = val * s.scale + s.offset
        return out

    def decode(self, t: np.ndarray, ids: np.ndarray, data: np.ndarray) -> Decoded:
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        received: dict[str, int] = {}
        unknown = 0
        for cid in np.unique(ids):
            msg = self.messages.get(int(cid))
            sel = ids == cid
            if msg is None:
                unknown += int(sel.sum())
                continue
            received[msg.name] = int(sel.sum())
            vals = self.decode_message(msg, data[sel])
            for name, v in vals.items():
                series[name] = (t[sel], v)
        return Decoded(series, received, unknown)

    def expected_frames(self, duration_s: float) -> dict[str, float]:
        return {m.name: duration_s * 1000 / m.cycle_ms for m in self.messages.values() if m.cycle_ms}


@dataclass
class Decoded:
    series: dict[str, tuple[np.ndarray, np.ndarray]]
    received: dict[str, int]
    unknown_frames: int

    def values(self, name: str) -> np.ndarray:
        s = self.series.get(name)
        return s[1] if s is not None else np.empty(0)

    def times(self, name: str) -> np.ndarray:
        s = self.series.get(name)
        return s[0] if s is not None else np.empty(0)
