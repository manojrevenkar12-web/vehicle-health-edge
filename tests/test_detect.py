import numpy as np

from vhe.core.detect import FleetNorm, alerts, calibrate, to_log, trip_score, vehicle_z


def test_persistence_and_refractory():
    S = np.array([0, 5, 5, 0, 5, 5, 5, 5, 5, 5, 5, 5], float)
    days = np.arange(len(S), dtype=float)
    assert alerts(S, days, 3.0, 3, 5, 30) == [4]                 # third high trip in five; then quiet for 30 days
    assert alerts(S, days * 10, 3.0, 3, 5, 30) == [4, 7, 10]     # trips 30 days apart may alert again
    assert alerts(S, days, 6.0, 3, 5, 30) == []


def test_service_resets_the_persistence_window():
    S = np.array([5, 5, 0, 5, 5], float)
    sv = np.array([0, 0, 0, 1, 0], bool)
    assert alerts(S, np.arange(5.0), 3.0, 3, 5, 30, sv) == []


def test_calibration_respects_the_budget(rng):
    healthy = [(rng.gamma(2, 1, 200), np.arange(200.0) * 0.6, np.zeros(200, bool)) for _ in range(60)]
    th = calibrate(healthy, vehicle_days=60 * 120, budget_per_1000=1.0, k=3, n=5, refractory_days=30)
    n = sum(len(alerts(S, d, th, 3, 5, 30, sv)) for S, d, sv in healthy)
    assert n <= 7.2 and sum(len(alerts(S, d, th * 0.9, 3, 5, 30, sv)) for S, d, sv in healthy) > n


def test_per_vehicle_baseline_removes_a_vehicles_own_offset(rng):
    per_vehicle = [rng.normal(o, 0.3, (300, 1)) for o in rng.normal(0, 2, 40)]
    norm = FleetNorm.fit(per_vehicle)
    assert norm.within[0] < norm.scale[0] / 3
    L = rng.normal(4.0, 0.3, (100, 1))        # a vehicle that simply runs high
    L[80:] += 2.0                              # then changes
    sv = np.zeros(100, bool)
    zf = vehicle_z(L, sv, norm, 20, 200, 0.25, per_vehicle=False)
    zv = vehicle_z(L, sv, norm, 20, 200, 0.25, per_vehicle=True)
    assert np.median(zf[20:80]) > 1.0 and abs(np.median(zv[20:80])) < 0.5
    assert np.median(zv[80:]) > 4


def test_slow_drift_is_not_absorbed(rng):
    norm = FleetNorm(np.zeros(1), np.ones(1), np.full(1, 0.3))
    L = rng.normal(0, 0.3, (200, 1))
    L[100:, 0] += np.linspace(0, 3, 100)
    z = vehicle_z(L, np.zeros(200, bool), norm, 20, 200, 0.25)
    assert z[-10:].mean() > 6


def test_score_counts_only_excess():
    assert list(trip_score(np.array([[-9, 1.0], [2, -3]]))) == [1.0, 2.0]
    assert to_log(np.array([0.0]), counts=True)[0] == 0.0
