"""Run fleets through the device once and cache the trip records; every design reads the same records."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import pickle
from dataclasses import dataclass

from vhe.core.dbc import Database
from vhe.core.device import Device, TripRecord
from vhe.core.drain import Drain
from vhe.paths import CONFIG, ROOT, load
from vhe.world.fleet import Fleet, VehicleTruth

CACHE = ROOT / "artifacts" / "records"


@dataclass
class VehicleData:
    vid: int
    variant: str
    placard: float
    truth: VehicleTruth
    records: list[TripRecord]


def learn_templates(split: str, seed: int, vehicles: int) -> Drain:
    cfg = load("edge")["logs"]["drain"]
    d = Drain(similarity=cfg["similarity"], max_clusters=cfg["max_clusters"])
    f = Fleet(split, seed)
    for i in range(vehicles):
        for t in f.vehicle(i).trips:
            for line in t.logs:
                d.add(line)
    return d.freeze()


_G: dict = {}


def _work(args) -> VehicleData:
    split, seed, vid = args
    f = Fleet(split, seed)
    run = f.vehicle(vid)
    dev = Device(_G["db"], _G["drain"], run.placard_kpa, _G["cfg"])
    recs = [dev.ingest(t) for t in run.trips]
    return VehicleData(vid, run.variant, run.placard_kpa, run.truth, recs)


def _key(split: str, seed: int, n: int, drain: Drain) -> str:
    h = hashlib.sha256()
    for name in ("world.yaml", "edge.yaml", "vehicle.dbc"):
        h.update((CONFIG / name).read_bytes())
    h.update(drain.to_json().encode())
    for mod in ("world/fleet.py", "world/logs.py", "world/can.py", "core/features.py", "core/device.py", "core/dtc.py", "core/drain.py"):
        h.update((ROOT / "src" / "vhe" / mod).read_bytes())
    return f"{split}_{seed}_{n}_{h.hexdigest()[:12]}"


def fleet_records(split: str, seed: int, drain: Drain, vehicles: int | None = None, procs: int = 2, cache: bool = True) -> list[VehicleData]:
    n = vehicles if vehicles is not None else load("world")["splits"][split]["vehicles"]
    path = CACHE / f"{_key(split, seed, n, drain)}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    _G.update(db=Database.load(CONFIG / load("edge")["dbc"]), drain=drain, cfg=load("edge"))
    jobs = [(split, seed, i) for i in range(n)]
    if procs > 1:
        with mp.get_context("fork").Pool(procs) as pool:
            out = pool.map(_work, jobs, chunksize=4)
    else:
        out = [_work(j) for j in jobs]
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(out))
    return out
