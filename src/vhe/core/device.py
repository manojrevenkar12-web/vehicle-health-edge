"""What runs on the vehicle at ignition-off: decode the trip, summarise it, tokenise its logs, check the OEM monitors.

The scoring models and the alert/upload state machine consume `TripRecord`s; keeping this step separate lets every
design in the lab share one pass over the raw data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vhe.core.dbc import Database
from vhe.core.drain import Drain, family
from vhe.core.dtc import monitors
from vhe.core.features import trip_features
from vhe.core.rootcause import family_vector
from vhe.core.uplink import snippet_bytes


@dataclass
class TripRecord:
    day: int
    hour: float
    duration_s: float
    serviced: bool
    x: np.ndarray               # trip features
    tokens: np.ndarray          # template ids; a line no known template fits is -1-j, j indexing `novel`
    novel: tuple                # masked shapes of the novel lines, once each
    fam: np.ndarray             # log lines per family, plus novel count
    dtc: tuple
    nbytes: int                 # cost of uploading this trip as a raw snippet

    @property
    def novel_shapes(self) -> frozenset:
        return frozenset(self.novel)


class Device:
    def __init__(self, db: Database, drain: Drain, placard_kpa: float, cfg: dict):
        self.db, self.drain, self.placard, self.cfg = db, drain, placard_kpa, cfg
        self.families = drain.families()

    def ingest(self, trip) -> TripRecord:
        dec = self.db.decode(trip.frames_t, trip.frames_id, trip.frames_data)
        x = trip_features(self.db, dec, trip.duration_s, self.placard, self.cfg["features"]["warm_c"])
        toks, fams, novel = [], [], {}
        for line in trip.logs:
            cid, shape = self.drain.match(line)
            if cid < 0:
                cid = -1 - novel.setdefault(shape, len(novel))
                fams.append(family(shape))
            else:
                fams.append(self.families[cid])
            toks.append(cid)
        n_novel = sum(1 for t in toks if t < 0)
        dtc = monitors(dec, trip.duration_s, self.placard, self.db.expected_frames(trip.duration_s), self.cfg["dtc"])
        return TripRecord(trip.day, trip.hour, trip.duration_s, trip.serviced, x, np.array(toks, np.int64), tuple(novel),
                          family_vector(fams, n_novel), tuple(dtc), snippet_bytes(trip.duration_s, trip.logs, self.cfg["uplink"]["raw_bytes_per_s"]))
