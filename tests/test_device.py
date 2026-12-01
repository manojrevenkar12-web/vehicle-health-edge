"""End to end on fresh vehicles with the committed int8 models: decode, features, templates, scores."""

import numpy as np

from vhe.core.device import Device
from vhe.core.features import GROUPS, NAMES
from vhe.core.models import gru_nll
from vhe.core.quant import load_ae, load_gru
from vhe.paths import MODELS, load


def test_trip_record(db, templates, dev_fleet):
    v = dev_fleet[1]
    dev = Device(db, templates, v.placard_kpa, load("edge"))
    recs = [dev.ingest(t) for t in v.trips[:30]]
    X = np.stack([r.x for r in recs])
    assert X.shape == (30, len(NAMES))
    assert np.isfinite(X[:, NAMES.index("coolant_p95")]).all()
    assert (X[:, NAMES.index("rx_drive")] > 0.9).all()
    assert all(len(r.tokens) == len(t.logs) for r, t in zip(recs, v.trips[:30], strict=True))
    assert all(r.nbytes > 100_000 for r in recs)


def test_committed_models_score_fresh_vehicles(db, templates, dev_fleet):
    ae = load_ae((MODELS / "ae_int8.vhm").read_bytes())
    gru = load_gru((MODELS / "log_gru_int8.vhm").read_bytes())
    healthy, faulty = [], []
    for v in dev_fleet[:25]:
        dev = Device(db, templates, v.placard_kpa, load("edge"))
        recs = [dev.ingest(t) for t in v.trips]
        ge = ae.group_errors(np.stack([r.x for r in recs]))
        assert ge.shape == (len(recs), len(GROUPS)) and np.isfinite(ge).all()
        sev = np.array([t.severity for t in v.truth.trips])
        (faulty if v.truth.kind else healthy).append(ge.max(axis=1)[sev > 0.5] if v.truth.kind else ge.max(axis=1))
        seqs = [np.where(r.tokens < 0, gru.vocab - 2, r.tokens) for r in recs[:5]]
        nll = gru_nll(gru.dequantized(), seqs, gru.vocab - 1, 192)
        assert all(np.isfinite(n).all() for n in nll)
    h = np.concatenate(healthy)
    f = np.concatenate([x for x in faulty if len(x)])
    assert np.median(f) > 2 * np.median(h)
