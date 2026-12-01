"""Per-trip features the device computes at ignition-off from decoded signals.

Groups are what the anomaly score is reported over (and what root cause starts from). Context features feed the
autoencoder so it can explain heat by load and ambient, but are not scored themselves.
"""

from __future__ import annotations

import numpy as np

from vhe.core.dbc import Database, Decoded

FEATURES: list[tuple[str, str]] = [
    ("ambient_mean", "context"), ("load_mean", "context"), ("load_p95", "context"), ("speed_mean", "context"), ("duration_min", "context"),
    ("coolant_warm_mean", "coolant"), ("coolant_p95", "coolant"), ("fan_mean", "coolant"), ("fan_p95", "coolant"), ("warmup_min", "coolant"),
    ("pump_i_mean", "pump"), ("pump_i_p95", "pump"), ("pump_i_jitter", "pump"),
    ("rest_v", "power"), ("crank_min_v", "power"), ("charge_v_mean", "power"), ("charge_i_early", "power"), ("charge_i_late", "power"),
    ("tyre_mean_rel", "tyres"), ("tyre_dev_fl", "tyres"), ("tyre_dev_fr", "tyres"), ("tyre_dev_rl", "tyres"), ("tyre_dev_rr", "tyres"), ("tyre_temp_rise", "tyres"),
    ("cpu_mean", "software"), ("cpu_p95", "software"), ("mem_min_rel", "software"), ("mem_slope", "software"),
    ("rx_drive", "bus"), ("rx_thermal", "bus"), ("rx_power", "bus"), ("rx_tpms", "bus"), ("rx_hpc", "bus"), ("max_gap_s", "bus"),
]
NAMES = [f for f, _ in FEATURES]
GROUPS = ["coolant", "pump", "power", "tyres", "software", "bus"]
GROUP_INDEX = {g: np.array([i for i, (_, gg) in enumerate(FEATURES) if gg == g]) for g in GROUPS + ["context"]}
RX = {"DRIVE": "rx_drive", "ENG_THERMAL": "rx_thermal", "POWER": "rx_power", "TPMS": "rx_tpms", "HPC_HEALTH": "rx_hpc"}
WHEELS = ("FL", "FR", "RL", "RR")


def _p(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else np.nan


def _m(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else np.nan


def trip_features(db: Database, dec: Decoded, duration_s: float, placard_kpa: float, warm_c: float = 80.0) -> np.ndarray:
    f = dict.fromkeys(NAMES, np.nan)
    v = dec.values
    f["duration_min"] = duration_s / 60
    f["ambient_mean"] = _m(v("AmbientTemp"))
    load = v("EngineLoad")
    f["load_mean"], f["load_p95"] = _m(load), _p(load, 95)
    f["speed_mean"] = _m(v("VehicleSpeed"))

    ct, ctt = v("CoolantTemp"), dec.times("CoolantTemp")
    if len(ct):
        warm = ct >= warm_c
        f["coolant_warm_mean"] = float(ct[warm].mean()) if warm.any() else float(ct.max())
        f["coolant_p95"] = _p(ct, 95)
        f["warmup_min"] = float(ctt[np.argmax(warm)] / 60) if warm.any() else duration_s / 60
    fan = v("FanDuty")
    f["fan_mean"], f["fan_p95"] = _m(fan), _p(fan, 95)
    pi = v("PumpCurrent")
    if len(pi) > 2:
        f["pump_i_mean"], f["pump_i_p95"] = _m(pi), _p(pi, 95)
        f["pump_i_jitter"] = float(np.std(np.diff(pi)))

    bv, bvt = v("BattVoltage"), dec.times("BattVoltage")
    if len(bv):
        f["rest_v"] = float(bv[0]) if bvt[0] < 1.0 else np.nan
        f["charge_v_mean"] = float(bv[bvt >= 30].mean()) if (bvt >= 30).any() else np.nan
    cm = v("CrankMinV")
    f["crank_min_v"] = float(np.median(cm)) if len(cm) else np.nan
    bi, bit = v("BattCurrent"), dec.times("BattCurrent")
    if len(bi):
        early = (bit >= 10) & (bit <= 300)
        late = bit >= duration_s * 2 / 3
        f["charge_i_early"] = float(bi[early].mean()) if early.any() else np.nan
        f["charge_i_late"] = float(bi[late].mean()) if late.any() else np.nan

    starts = [v(f"Pressure{w}")[:3] for w in WHEELS]
    if all(len(s) for s in starts):
        p0 = np.array([float(np.median(s)) for s in starts])
        f["tyre_mean_rel"] = float(p0.mean() / placard_kpa)
        for w, d in zip(WHEELS, p0 - p0.mean(), strict=True):
            f[f"tyre_dev_{w.lower()}"] = float(d)
    tt = v("TireTemp")
    if len(tt) > 3:
        f["tyre_temp_rise"] = float(np.median(tt[-3:]) - np.median(tt[:3]))

    cpu = v("CpuLoad")
    f["cpu_mean"], f["cpu_p95"] = _m(cpu), _p(cpu, 95)
    mem, memt = v("FreeMemMB"), dec.times("FreeMemMB")
    if len(mem) > 6:
        head = float(np.median(mem[:3]))
        f["mem_min_rel"] = float(mem.min() / max(head, 1.0))
        # slope from the first quarter of the trip, before any restart could reset it
        q = max(4, len(mem) // 4)
        tm = memt[:q] / 60
        f["mem_slope"] = float(np.polyfit(tm - tm.mean(), mem[:q], 1)[0]) if np.ptp(tm) > 0 else np.nan

    exp = db.expected_frames(duration_s)
    for name, key in RX.items():
        f[key] = min(1.0, dec.received.get(name, 0) / exp[name]) if exp.get(name) else np.nan
    gaps = [np.diff(s[0]).max() for s in dec.series.values() if len(s[0]) > 1]
    f["max_gap_s"] = float(max(gaps)) if gaps else duration_s
    return np.array([f[n] for n in NAMES], dtype=np.float64)
