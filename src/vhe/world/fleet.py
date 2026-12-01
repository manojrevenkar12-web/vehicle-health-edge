"""A simulated fleet: per vehicle, trips of CAN frames and log lines, with the hidden fault behind them.

What a vehicle hands the device (`Trip`) is observable. `VehicleTruth` is for scoring and the oracle only.
Physics is coarse on purpose (a first-order coolant loop, an internal-resistance battery, ideal-gas tyres), but the
causal links are the ones a field engineer would recognise: a weak pump runs hot under load and draws noisy current,
a drifting coolant sensor drives the fan and pump from a wrong reading, a sulphated battery cranks low on cold mornings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vhe.paths import load
from vhe.world.can import encode, messages
from vhe.world.logs import WHEELS, TripLogContext, trip_logs


@dataclass
class Trip:
    day: int
    hour: float
    duration_s: float
    frames_t: np.ndarray       # float64, seconds since key-on
    frames_id: np.ndarray      # uint32 CAN id
    frames_data: np.ndarray    # uint8[N, 8]
    logs: list[str]
    serviced: bool             # a workshop visit since the previous trip (the service tool resets adaptations)


@dataclass
class TripTruth:
    severity: float
    tow: bool
    ambient: float


@dataclass
class VehicleTruth:
    kind: str | None
    onset: float
    fail: float                # failure time in days; may lie beyond the horizon (censored)
    wheel: int = -1
    message: str = ""
    trips: list[TripTruth] = field(default_factory=list)


@dataclass
class VehicleRun:
    vid: int
    variant: str               # the vehicle's own configuration, known on board
    placard_kpa: float
    trips: list[Trip]
    truth: VehicleTruth


def season(region: dict, doy: np.ndarray) -> np.ndarray:
    return region["mean_c"] - region["season_amp_c"] * np.cos(2 * np.pi * (doy - 20) / 365.0)


class Fleet:
    def __init__(self, split: str, seed: int, vehicles: int | None = None):
        self.w = load("world")
        self.split = split
        self.cfg = self.w["splits"][split]
        self.seed = seed
        self.n = vehicles if vehicles is not None else self.cfg["vehicles"]
        rng = np.random.default_rng([seed, 991])
        h = self.w["horizon_days"]
        e = np.zeros(h)
        sd = self.w["weather_sd_c"]
        for d in range(1, h):
            e[d] = 0.8 * e[d - 1] + rng.normal(0, sd * 0.6)
        self.weather = e

    def __iter__(self):
        return (self.vehicle(i) for i in range(self.n))

    def vehicle(self, vid: int) -> VehicleRun:
        return simulate_vehicle(self, vid)


def _onset_fail(rng, w, cfg, fw_day) -> tuple[str | None, float, float]:
    f = w["faults"]
    if rng.random() >= f["share"]:
        return None, np.inf, np.inf
    kinds = cfg["kinds"]
    wts = np.array([f["kinds"][k]["weight"] for k in kinds], float)
    kind = str(rng.choice(kinds, p=wts / wts.sum()))
    lo, hi = f["kinds"][kind]["days"]
    if kind == "ota_regression":
        onset = fw_day + rng.uniform(0, 8)
    else:
        onset = rng.uniform(*f["onset_days"])
    return kind, onset, onset + rng.uniform(lo, hi)


def simulate_vehicle(fleet: Fleet, vid: int) -> VehicleRun:
    w, cfg = fleet.w, fleet.cfg
    rng = np.random.default_rng([fleet.seed, vid, 7])
    vc, tc = w["vehicles"], w["trips"]
    dt = w["sample_period_s"]
    horizon = w["horizon_days"]
    region = w["regions"][cfg["region"]]

    variant = "B" if rng.random() < vc["variant_b_share"] else "A"
    placard = float(vc["placard_kpa"][variant])
    aggr = float(rng.lognormal(0, 0.22))
    tows = rng.random() < vc["tow_share"]
    garage = rng.random() < vc["garage_share"]
    lam = rng.uniform(*tc["per_day"])
    hwy_pref = rng.uniform(0.5, 1.5)
    krad = 1.8 * (0.86 if variant == "B" else 1.0) * rng.normal(1, 0.03)
    r0 = rng.uniform(0.007, 0.011)
    v0 = rng.normal(12.65, 0.05)
    pump_c0 = rng.normal(2.4, 0.12)
    ect_bias = rng.normal(0, 0.8)
    wheel_off = rng.normal(0, 3.0, 4)
    refill_rate = rng.uniform(*vc["refill_per_day"])
    mem0 = vc["free_mem_mb"][variant] * rng.normal(1, 0.03)
    cpu0 = rng.uniform(22, 38)
    nav_p, media_p = rng.uniform(0.2, 0.8), rng.uniform(0.3, 0.9)
    fw_day = cfg["fw_update_day"] + int(rng.integers(0, 10))
    firmware = cfg["firmware"]

    kind, onset, fail = _onset_fail(rng, w, cfg, fw_day)
    power = w["faults"]["kinds"][kind]["power"] if kind else 1.0
    wheel = int(rng.integers(0, 4)) if kind == "tire_leak" else -1
    bad_msg = str(rng.choice(["TPMS", "ENG_THERMAL", "HPC_HEALTH"])) if kind == "can_harness" else ""
    repaired = fail + 3.0

    # ---- trip schedule
    n_day = rng.poisson(lam, horizon)
    day = np.repeat(np.arange(horizon), n_day)
    mix = rng.random(len(day))
    hour = np.where(mix < 0.35, rng.normal(8, 1.2, len(day)), np.where(mix < 0.7, rng.normal(17.5, 1.5, len(day)), rng.uniform(9, 22, len(day))))
    hour = np.clip(hour, 5, 23.5)
    order = np.lexsort((hour, day))
    day, hour = day[order], hour[order]
    tabs = day + hour / 24
    keep = ~((tabs >= fail) & (tabs < repaired))      # in the workshop
    day, hour, tabs = day[keep], hour[keep], tabs[keep]
    K = len(day)
    minutes = np.clip(rng.lognormal(np.log(tc["minutes_median"]), tc["minutes_sigma"], K), tc["minutes_min"], tc["minutes_max"])
    highway = (minutes > 25) & (rng.random(K) < tc["highway_share"] * hwy_pref)
    T = np.maximum(6, np.rint(minutes * 60 / dt).astype(int))
    Tm = int(T.max())
    jj = np.arange(Tm)
    valid = jj[None, :] < T[:, None]
    tmin = jj * dt / 60.0
    gap_h = np.diff(np.concatenate([[-2.0], tabs])) * 24 - np.concatenate([[0], minutes[:-1] / 60])
    gap_h = np.maximum(gap_h, 0.05)
    serviced = np.zeros(K, bool)
    if np.isfinite(fail):
        after = np.where(tabs >= repaired)[0]
        if len(after):
            serviced[after[0]] = True

    sev = np.zeros(K)
    if kind:
        act = (tabs >= onset) & (tabs < fail)
        sev[act] = ((tabs[act] - onset) / (fail - onset)) ** power
    s_of = {k: (sev if kind == k else np.zeros(K)) for k in w["faults"]["kinds"]}

    doy = cfg["start_doy"] + day
    amb = season(region, doy) + region["diurnal_c"] * np.sin(2 * np.pi * (hour - 9) / 24) + fleet.weather[day] + rng.normal(0, 1.0, K)
    tow = tows & (rng.random(K) < vc["tow_trip_share"])

    # ---- speed and load
    target = np.where(highway, rng.normal(108, 8, K), rng.normal(42, 8, K))
    spd = np.zeros((K, Tm))
    v = np.zeros(K)
    stopc = np.zeros(K, int)
    u_stop = rng.random((K, Tm))
    n_stop = rng.integers(2, 7, (K, Tm))
    z_v = rng.normal(0, 4, (K, Tm))
    for j in range(1, Tm):
        start = (~highway) & (u_stop[:, j] < 0.06) & (stopc == 0)
        stopc = np.where(start, n_stop[:, j], stopc)
        tgt = np.where(stopc > 0, 0.0, target)
        v = np.clip(v + 0.35 * (tgt - v) + z_v[:, j], 0, 170)
        stopc = np.maximum(stopc - 1, 0)
        spd[:, j] = v
    acc = np.diff(spd, axis=1, prepend=0.0)
    load_ = np.clip(0.12 + 0.0035 * spd * aggr + 0.012 * np.maximum(acc, 0) * aggr + 0.28 * tow[:, None] + rng.normal(0, 0.03, (K, Tm)), 0, 1)

    # ---- coolant loop: the ECU drives fan and pump from the *measured* temperature
    sp, ss = s_of["coolant_pump"], s_of["coolant_sensor"]
    eff = 1 - 0.45 * sp
    drift = 16 * ss
    T_true = amb + (85 - amb) * np.exp(-gap_h / 2.0)
    meas = np.zeros((K, Tm))
    fan = np.zeros((K, Tm))
    z_m = rng.normal(0, 0.3, (K, Tm))
    spike = (rng.random((K, Tm)) < 0.02 * ss[:, None]) * rng.uniform(15, 35, (K, Tm))
    for j in range(Tm):
        m = T_true + ect_bias + drift + z_m[:, j] + spike[:, j]
        f = np.clip((m - 95) / 8, 0, 1)
        heat = 0.9 + 3.2 * load_[:, j]
        open_ = np.clip((T_true - 84) / 6, 0, 1)
        cool = eff * krad * (0.15 + 0.85 * open_) * (0.6 + 0.4 * spd[:, j] / 100 + 1.2 * f) * (T_true - amb) / 60
        meas[:, j], fan[:, j] = m, f
        T_true = T_true + (heat - cool)
    duty = np.clip((meas - 60) / 30, 0.25, 1.0)
    pump_i = pump_c0 * duty * (1 + 0.4 * sp[:, None]) + rng.normal(0, 1, (K, Tm)) * 0.04 * (1 + 4 * sp[:, None])

    # ---- 12 V battery
    sb = s_of["battery_12v"]
    v_rest = v0 - 0.55 * sb - 0.004 * np.maximum(0, 15 - amb) + rng.normal(0, 0.03, K)
    r_int = r0 * (1 + 2.8 * sb) * (1 + 0.025 * np.maximum(0, 20 - amb))
    crank = v_rest - 150 * r_int - np.abs(rng.normal(0, 0.08, K))
    batt_v = 14.15 - 0.25 * (1 - np.exp(-tmin / 20))[None, :] - 0.3 * sb[:, None] * np.exp(-tmin / 15)[None, :] + rng.normal(0, 0.02, (K, Tm))
    batt_v[:, 0] = v_rest
    tau = 8 * (1 + 1.5 * sb)
    batt_i = 3 + (25 + 30 * sb[:, None]) * np.exp(-tmin[None, :] / tau[:, None]) - 4 * fan + rng.normal(0, 0.6, (K, Tm))
    batt_i[:, 0] = -2.0

    # ---- tyres: cold pressure tracked day by day (natural seepage, the fault's leak, owner top-ups)
    trip_of_day = {d: np.where(day == d)[0] for d in np.unique(day)}
    p_cold = np.zeros((K, 4))
    state = placard + wheel_off
    day_sev = np.zeros(horizon)
    if kind == "tire_leak":
        dd = np.arange(horizon) + 0.5
        a = (dd >= onset) & (dd < fail)
        day_sev[a] = ((dd[a] - onset) / (fail - onset)) ** power
    warned = False
    for d in range(horizon):
        if rng.random() < refill_rate or (warned and rng.random() < 0.7) or (np.isfinite(fail) and d == int(repaired)):
            state = placard + wheel_off + rng.normal(0, 1.5, 4)
            warned = False
        state = state - 0.15
        if day_sev[d] > 0:
            state[wheel] -= 0.4 + 3.5 * day_sev[d]
        if d in trip_of_day:
            p_cold[trip_of_day[d]] = state
        warned = warned or bool(state.min() < 0.8 * placard)
    t_tire = amb[:, None] + (8 + 0.12 * spd.mean(axis=1, keepdims=True)) * (1 - np.exp(-tmin[None, :] / 12))
    k_amb = (amb + 273.15) / 293.15
    press = p_cold[:, :, None] * ((t_tire[:, None, :] + 273.15) / 293.15) + rng.normal(0, 0.6, (K, 4, Tm))

    # ---- software health
    smem, sota = s_of["memory_leak"], s_of["ota_regression"]
    nav, media = rng.random(K) < nav_p, rng.random(K) < media_p
    cpu = np.clip(cpu0 + 9 * nav[:, None] + 6 * spd / 100 + 4 * media[:, None] + 15 * sota[:, None] + rng.normal(0, 3, (K, Tm)), 0, 100)
    base_mem = mem0 - 180 * nav - 120 * media
    rate = 0.3 + 22 * smem
    mem = np.zeros((K, Tm))
    crashes: list[list[float]] = [[] for _ in range(K)]
    retries: list[list[float]] = [[] for _ in range(K)]
    zm = rng.normal(0, 8, (K, Tm))
    for k in range(K):
        t0 = 0.0
        mk = base_mem[k] - rate[k] * tmin[: T[k]] + zm[k, : T[k]]
        while True:
            bad = np.where(mk < 70)[0]
            if not len(bad):
                break
            i = int(bad[0])
            crashes[k].append(float(i * dt + rng.uniform(0, dt)))
            t0 = tmin[i]
            mk[i:] = base_mem[k] - 250 - rate[k] * (tmin[i: T[k]] - t0) + zm[k, i: T[k]]
        mem[k, : T[k]] = mk
        low = np.where(mk < 400)[0]
        if len(low):
            ts = low[:: max(1, len(low) // 12)] * dt
            retries[k] = [float(x + rng.uniform(0, dt)) for x in ts]

    # ---- bus: which frames arrive
    msgs = messages()
    p_drop = {name: np.full(K, 0.002) for name in msgs}
    if kind == "can_harness":
        p_drop[bad_msg] = 0.002 + 0.35 * s_of["can_harness"]
    values = {
        "DRIVE": {"VehicleSpeed": spd, "EngineLoad": load_ * 100},
        "ENG_THERMAL": {"CoolantTemp": meas, "PumpCurrent": np.clip(pump_i, 0, 10), "FanDuty": fan * 100,
                        "AmbientTemp": np.repeat(amb[:, None], Tm, 1) + rng.normal(0, 0.3, (K, Tm))},
        "POWER": {"BattVoltage": batt_v, "BattCurrent": batt_i, "CrankMinV": np.repeat(crank[:, None], Tm, 1)},
        "TPMS": {"PressureFL": press[:, 0], "PressureFR": press[:, 1], "PressureRL": press[:, 2], "PressureRR": press[:, 3],
                 "TireTemp": t_tire + rng.normal(0, 0.5, (K, Tm))},
        "HPC_HEALTH": {"CpuLoad": cpu, "FreeMemMB": np.clip(mem, 0, None)},
    }
    per_trip: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(K)]
    drop_ratio = np.zeros(K)
    for off, (name, msg) in enumerate(msgs.items()):
        kept = valid & (rng.random((K, Tm)) >= p_drop[name][:, None])
        if name == bad_msg:
            drop_ratio = 1 - kept.sum(1) / T
        data = encode(msg, {s: values[name][s][kept] for s in values[name]})
        t = (jj[None, :] * dt + off * 0.013 + rng.uniform(0, 0.004, (K, Tm)))[kept]
        counts = kept.sum(1)
        idx = np.concatenate([[0], np.cumsum(counts)])
        for k in range(K):
            a, b = idx[k], idx[k + 1]
            per_trip[k].append((t[a:b], np.full(b - a, msg.can_id, np.uint32), data[a:b]))

    # ---- assemble trips and their logs
    trips, truths = [], []
    for k in range(K):
        ts = np.concatenate([p[0] for p in per_trip[k]])
        o = np.argsort(ts, kind="stable")
        dur = float(T[k] * dt)
        start_p = p_cold[k] * k_amb[k]
        lw = int(np.argmin(start_p))
        ctx = TripLogContext(
            duration_s=dur, variant=variant, firmware=firmware, nav=bool(nav[k]), media=bool(media[k]), garage=garage,
            ota_install=bool(day[k] == fw_day and (k == 0 or day[k - 1] != fw_day)), kind=kind if sev[k] > 0 else None, severity=float(sev[k]),
            max_coolant_meas=float(meas[k, : T[k]].max()), pump_deviation=float(100 * (0.25 + 0.45 * sp[k]) * rng.uniform(0.6, 1.2)),
            ect_jumps=int((spike[k, : T[k]] > 0).sum()), crank_min_v=float(crank[k]),
            low_wheel=WHEELS[lw] if start_p[lw] < 0.88 * placard else None, low_wheel_kpa=float(start_p[lw]),
            alloc_retry_t=retries[k], crash_t=crashes[k], drop_ratio=float(drop_ratio[k]),
            benign_can_errors=bool(rng.random() < 0.01), tunnel=bool(rng.random() < 0.1))
        trips.append(Trip(day=int(day[k]), hour=float(hour[k]), duration_s=dur,
                          frames_t=ts[o], frames_id=np.concatenate([p[1] for p in per_trip[k]])[o],
                          frames_data=np.concatenate([p[2] for p in per_trip[k]])[o],
                          logs=trip_logs(rng, ctx), serviced=bool(serviced[k])))
        truths.append(TripTruth(severity=float(sev[k]), tow=bool(tow[k]), ambient=float(amb[k])))
    truth = VehicleTruth(kind=kind, onset=float(onset), fail=float(fail), wheel=wheel, message=bad_msg, trips=truths)
    return VehicleRun(vid=vid, variant=variant, placard_kpa=placard, trips=trips, truth=truth)
