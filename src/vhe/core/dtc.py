"""The OEM's on-board threshold monitors: the status quo this repo is compared against.

Each monitor sets a diagnostic trouble code when a decoded signal crosses a fixed limit. The code names a component,
which is the status quo's root cause.
"""

from __future__ import annotations

import numpy as np

from vhe.core.dbc import Decoded

DTC_KIND = {
    "P0217": "coolant_pump",      # engine over temperature
    "P2600": "coolant_pump",      # coolant pump control circuit
    "P0562": "battery_12v",       # system voltage low
    "C0750": "tire_leak",         # tyre pressure low
    "B1A00": "memory_leak",       # application reset
    "U0100": "can_harness",       # lost communication
}


def monitors(dec: Decoded, duration_s: float, placard_kpa: float, expected: dict[str, float], c: dict) -> list[str]:
    out = []
    ct = dec.values("CoolantTemp")
    run = np.convolve((ct > c["coolant_over_c"]).astype(int), np.ones(c["coolant_over_samples"], int), "valid") if len(ct) else []
    if len(run) and max(run) >= c["coolant_over_samples"]:     # sustained, not a single spike
        out.append("P0217")
    if len(pi := dec.values("PumpCurrent")) and np.median(pi) > c["pump_current_high_a"]:
        out.append("P2600")
    if len(cm := dec.values("CrankMinV")) and np.median(cm) < c["crank_low_v"]:
        out.append("P0562")
    for w in ("FL", "FR", "RL", "RR"):
        p = dec.values(f"Pressure{w}")
        if len(p) > 3 and np.median(p[-3:]) < c["tpms_low_share"] * placard_kpa:
            out.append("C0750")
            break
    fm = dec.values("FreeMemMB")
    if len(fm) and fm.min() < c["free_mem_low_mb"]:
        out.append("B1A00")
    for name, n in expected.items():
        if n and dec.received.get(name, 0) / n < c["rx_ratio_low"]:
            out.append("U0100")
            break
    return out
