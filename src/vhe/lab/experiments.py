"""Every design on the same fleets, seed by seed."""

from __future__ import annotations

import multiprocessing as mp

from vhe.lab.data import fleet_records
from vhe.lab.designs import DESIGNS, channel_values, run_vehicle, trace
from vhe.lab.train import fleet_muted, load_trained
from vhe.paths import load

_G: dict = {}


def _eval(v) -> tuple[list[dict], dict | None]:
    tr, muted = _G["tr"], _G.get("muted")
    raw = channel_values(tr, v, muted)
    out = []
    for name in DESIGNS:
        r = run_vehicle(tr, name, v, raw, muted)
        r["design"] = name
        out.append(r)
    return out, (trace(tr, v, raw, muted=muted) if v.vid in _G.get("trace_ids", ()) else None)


def _trace_ids(fleet) -> set[int]:
    """One failing vehicle per failure mode, plus one healthy vehicle, from the first fleet."""
    hz = load("world")["horizon_days"]
    picked, seen = set(), set()
    for v in fleet:
        k = v.truth.kind
        if k and k not in seen and v.truth.fail <= hz and v.truth.onset > 25:
            picked.add(v.vid)
            seen.add(k)
    picked.add(next(v.vid for v in fleet if v.truth.kind is None))
    return picked


def run_split(split: str, procs: int = 2, log=print) -> dict:
    tr = load_trained(log, procs)
    _G["tr"] = tr
    seeds = load("world")["splits"][split]["seeds"]
    rows, traces, muted_log = [], [], {}
    for seed in seeds:
        fleet = fleet_records(split, seed, tr.drain, procs=procs)
        _G["trace_ids"] = _trace_ids(fleet) if seed == seeds[0] else set()
        _G["muted"] = fleet_muted(fleet)
        muted_log[seed] = sorted(_G["muted"].items(), key=lambda kv: kv[1])
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_eval, fleet, chunksize=4)
        for vr, tc in res:
            for r in vr:
                r["seed"] = seed
                rows.append(r)
            if tc:
                traces.append(tc)
        log(f"[{split}] seed {seed}: {len(fleet)} vehicles")
    return {"split": split, "seeds": seeds, "rows": rows, "traces": traces, "train_kinds": tr.train_kinds, "muted": muted_log}
