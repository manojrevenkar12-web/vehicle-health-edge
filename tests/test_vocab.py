from vhe.core.vocab import FleetVocabulary


def test_mutes_what_most_of_the_fleet_reports_and_keeps_what_a_few_report():
    reports = []
    for day in range(30):
        for vid in range(50):
            shapes = {"diag: heartbeat seq=<NUM> ok"} if day >= 3 else set()
            if vid < 3 and day >= 10:
                shapes.add("ipc: request to vhal timed out after <NUM> ms")
            reports.append((vid, day, frozenset(shapes)))
    muted = FleetVocabulary(prevalence=0.3, window_days=7, min_vehicles=20).build(reports)
    assert set(muted) == {"diag: heartbeat seq=<NUM> ok"}
    assert 8 <= muted["diag: heartbeat seq=<NUM> ok"] <= 10       # a week of reports, pushed the next day


def test_needs_enough_vehicles():
    reports = [(v, d, frozenset({"x"})) for d in range(20) for v in range(5)]
    assert FleetVocabulary(0.3, 7, 20).build(reports) == {}
