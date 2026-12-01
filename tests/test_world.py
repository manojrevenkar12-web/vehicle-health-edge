"""The simulated faults move the signals a field engineer would expect, and nothing else."""

import numpy as np
import pytest

from vhe.core.device import Device
from vhe.core.features import NAMES
from vhe.paths import load
from vhe.world.fleet import Fleet


def test_deterministic():
    a, b = Fleet("dev", 3).vehicle(5), Fleet("dev", 3).vehicle(5)
    assert len(a.trips) == len(b.trips)
    assert np.array_equal(a.trips[7].frames_data, b.trips[7].frames_data) and a.trips[7].logs == b.trips[7].logs


def test_fleet_has_every_trained_fault_kind(dev_fleet):
    kinds = {v.truth.kind for v in dev_fleet if v.truth.kind}
    assert len(kinds) >= 4
    assert "ota_regression" not in kinds   # only the held-out fleets have it


def test_heldout_differs_from_training():
    w = load("world")["splits"]
    assert w["heldout"]["region"] != w["train"]["region"] and w["heldout"]["firmware"] != w["train"]["firmware"]
    assert set(w["heldout"]["kinds"]) - set(w["train"]["kinds"]) == {"ota_regression"}
    assert not set(w["heldout"]["seeds"]) & (set(w["dev"]["seeds"]) | set(w["train"]["seeds"]))


def _features(db, templates, v):
    dev = Device(db, templates, v.placard_kpa, load("edge"))
    return np.stack([dev.ingest(t).x for t in v.trips]), np.array([t.severity for t in v.truth.trips])


@pytest.mark.parametrize("kind,feature,direction", [
    ("battery_12v", "crank_min_v", -1), ("memory_leak", "mem_slope", -1), ("can_harness", None, -1), ("coolant_sensor", "fan_mean", 1),
])
def test_fault_moves_its_signal(db, templates, dev_fleet, kind, feature, direction):
    v = next((v for v in dev_fleet if v.truth.kind == kind and v.truth.fail < 150), None)
    if v is None:
        pytest.skip(f"no {kind} failure among the first vehicles")
    X, sev = _features(db, templates, v)
    if feature is None:
        rx = X[:, [NAMES.index(n) for n in ("rx_tpms", "rx_thermal", "rx_hpc")]].min(axis=1)
        before, late = rx[sev == 0], rx[sev > 0.5]
    else:
        col = X[:, NAMES.index(feature)]
        before, late = col[sev == 0], col[sev > 0.5]
    assert direction * (np.nanmedian(late) - np.nanmedian(before)) > 0


def test_fault_lines_appear_only_with_the_fault(dev_fleet):
    for v in dev_fleet:
        lines = [line for t in v.trips for line in t.logs]
        if v.truth.kind != "memory_leak":
            assert not any("alloc retry" in line for line in lines)
        if v.truth.kind != "coolant_sensor":
            assert not any("plausibility" in line for line in lines)
