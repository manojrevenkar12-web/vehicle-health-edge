import numpy as np
import pytest

from vhe.core.dbc import Database
from vhe.world.can import encode, messages


def test_parses_every_message_and_cycle_time(db):
    assert {m.name for m in db.messages.values()} == {"DRIVE", "ENG_THERMAL", "POWER", "TPMS", "HPC_HEALTH"}
    assert all(m.cycle_ms == 10000 for m in db.messages.values())
    tpms = db.by_name["TPMS"]
    assert not any(s.little_endian for s in tpms.signals)   # Motorola message
    assert db.by_name["POWER"].signals[1].signed


@pytest.mark.parametrize("name", ["DRIVE", "ENG_THERMAL", "POWER", "TPMS", "HPC_HEALTH"])
def test_round_trip_against_the_ecu_encoder(db, rng, name):
    msg = messages()[name]
    vals = {}
    for s in msg.signals:
        lo = -(1 << (s.length - 1)) if s.signed else 0
        hi = (1 << (s.length - 1)) - 1 if s.signed else (1 << s.length) - 1
        raw = rng.integers(lo, hi + 1, 500)
        vals[s.name] = raw * s.scale + s.offset
    data = encode(msg, vals)
    out = db.decode_message(db.by_name[name], data)
    for s in msg.signals:
        np.testing.assert_allclose(out[s.name], vals[s.name], atol=s.scale * 1e-6, err_msg=s.name)


def test_motorola_bit_layout_by_hand(db):
    # PressureFL: start bit 7 (MSB of byte 0), 10 bits, big-endian -> byte0 holds the top 8 bits, byte1 bits 7..6 the rest
    data = np.zeros((1, 8), np.uint8)
    data[0, 0] = 0b10110011
    data[0, 1] = 0b01000000
    raw = 0b1011001101
    assert db.decode_message(db.by_name["TPMS"], data)["PressureFL"][0] == raw * 0.5


def test_signed_intel(db):
    msg = messages()["POWER"]
    data = encode(msg, {"BattVoltage": np.array([12.0]), "BattCurrent": np.array([-12.34]), "CrankMinV": np.array([9.5])})
    out = db.decode_message(db.by_name["POWER"], data)
    assert out["BattCurrent"][0] == pytest.approx(-12.34)


def test_rejects_overlapping_and_oversized_signals():
    base = 'BO_ 1 M: 8 X\n SG_ A : 0|16@1+ (1,0) [0|1] "" X\n'
    with pytest.raises(ValueError, match="overlaps"):
        Database.parse(base + ' SG_ B : 8|8@1+ (1,0) [0|1] "" X\n')
    with pytest.raises(ValueError, match="does not fit"):
        Database.parse(base + ' SG_ B : 60|8@1+ (1,0) [0|1] "" X\n')
    with pytest.raises(ValueError, match="before any message"):
        Database.parse(' SG_ B : 0|8@1+ (1,0) [0|1] "" X\n')


def test_decode_counts_unknown_ids_and_missing_frames(db, dev_fleet):
    trip = dev_fleet[0].trips[10]
    ids = trip.frames_id.copy()
    ids[:3] = 0x7FF
    dec = db.decode(trip.frames_t, ids, trip.frames_data)
    assert dec.unknown_frames == 3
    exp = db.expected_frames(trip.duration_s)
    assert all(dec.received[n] <= exp[n] + 1 for n in dec.received)
