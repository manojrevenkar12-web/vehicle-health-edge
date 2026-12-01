import pytest

from vhe.core.uplink import Uplink
from vhe.paths import load

CFG = load("edge")["uplink"]


def drive(up, days=120, score=lambda d: 1.0, novel=lambda d: set(), top=lambda d: 0, nbytes=800_000):
    for i in range(days * 2):
        d = i / 2
        up.step(i, d, score(d), top(d), novel(d), nbytes)
    return up


@pytest.mark.parametrize("policy", ["random", "threshold", "value"])
def test_never_spends_more_than_the_bucket_allows(policy):
    up = drive(Uplink(policy, CFG, seed=1, theta=1.0), score=lambda d: 5.0)
    cap = CFG["budget_mb_per_30d"] * 1e6 * (120 / 30) + CFG["bucket_months"] * CFG["budget_mb_per_30d"] * 1e6 / 2
    assert up.sent_bytes <= cap
    assert up.sent_bytes > 0


def test_freeze_frame_only_on_dtc():
    up = Uplink("freeze_frame", CFG)
    assert up.step(0, 0.0, 99.0, 0, set(), 800_000) == 0
    assert up.step(1, 1.0, 0.0, 0, set(), 800_000, dtc=True) == CFG["freeze_frame_bytes"]


def test_value_skips_repeats_and_prefers_novel_lines():
    th = drive(Uplink("threshold", CFG, theta=1.0), score=lambda d: 0.9, nbytes=30_000)   # small snippets: the bucket never binds
    va = drive(Uplink("value", CFG, theta=1.0), score=lambda d: 0.9, nbytes=30_000)
    assert va.sent_bytes < th.sent_bytes                    # same subsystem every trip: value backs off
    nov = drive(Uplink("value", CFG, theta=1.0), score=lambda d: 0.4, novel=lambda d: {f"shape-{int(d)}"})
    assert nov.sent_bytes > 0                               # below the floor, but carrying unseen log lines


def test_nothing_uploaded_below_the_floor():
    assert drive(Uplink("value", CFG, theta=4.0), score=lambda d: 1.0).sent_bytes == 0
