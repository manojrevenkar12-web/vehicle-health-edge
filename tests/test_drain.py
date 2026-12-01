from vhe.core.drain import Drain, family, mask


def test_masking():
    assert mask("[  12.345] can1: rx error count=101 state=error-warning") == "can1: rx error count=<NUM> state=error-warning"
    assert mask("bluetooth: hci0: connected 0a:1b:2c:3d:4e:5f") == "bluetooth: hci0: connected <MAC>"
    assert mask("mediaservice[2201]: alloc retry size=65536 free=88MB") == "mediaservice[<PID>]: alloc retry size=<NUM> free=<NUM>MB"
    assert family("mediaservice[<PID>]: alloc retry") == "mediaservice"


def test_merges_variants_and_keeps_distinct_states_apart():
    # one differing token in seven merges; a differing state word in five does not (similarity 0.85)
    d = Drain(similarity=0.85)
    for rev in ("B1", "B2", "B1"):
        d.add(f"[0.02] kernel: Machine model: Vehicle HPC rev {rev}")
    d.add("[1.0] can1: rx error count=3 state=error-active")
    d.add("[1.0] can1: rx error count=120 state=error-warning")
    t = sorted(c.template for c in d.clusters)
    assert "kernel: Machine model: Vehicle HPC rev <*>" in t
    assert len([x for x in t if x.startswith("can1")]) == 2


def test_frozen_vocabulary_reports_novel_lines(templates):
    cid, _ = templates.match("[ 99.000] gnss: fix sats=11 hdop=0.9")
    assert cid >= 0
    cid, shape = templates.match("[ 99.000] ipc: request to vhal timed out after 1200 ms")
    assert cid == -1 and shape == "ipc: request to vhal timed out after <NUM> ms"
    n = len(templates.clusters)
    templates.add("[1.0] brand new: line")
    assert len(templates.clusters) == n   # frozen


def test_json_round_trip(templates):
    again = Drain.from_json(templates.to_json())
    assert [c.template for c in again.clusters] == [c.template for c in templates.clusters]
