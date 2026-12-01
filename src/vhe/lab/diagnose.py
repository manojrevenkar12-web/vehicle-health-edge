"""Where false alerts come from: by design, by when they fire and by the channel that drove them. Reads one fleet."""

from __future__ import annotations

from collections import Counter

import numpy as np

from vhe.core.detect import alerts
from vhe.core.features import GROUPS
from vhe.lab.data import fleet_records
from vhe.lab.designs import DESIGNS, channel_values, design_scores
from vhe.lab.train import fleet_muted, load_trained
from vhe.paths import load


def false_alerts(split: str, seed: int, designs: list[str]) -> dict:
    tr = load_trained()
    fleet = fleet_records(split, seed, tr.drain)
    muted = fleet_muted(fleet)
    d = load("edge")["detect"]
    out = {}
    for name in designs:
        spec = DESIGNS[name]
        when, chan = Counter(), Counter()
        for v in fleet:
            raw = channel_values(tr, v, muted)
            Zr, S = design_scores(tr, spec, v, raw)
            days = np.array([r.day + r.hour / 24 for r in v.records])
            for i in alerts(S, days, tr.theta[name], d["persistence"]["k"], d["persistence"]["n"], d["refractory_days"],
                            np.array([r.serviced for r in v.records])):
                t = v.truth
                if t.kind and t.onset <= days[i] < t.fail:
                    continue
                when["days 0-7" if days[i] < 8 else "days 8-30" if days[i] < 31 else "day 31 on"] += 1
                names = GROUPS + (["logs"] if spec.get("logs") else [])
                chan[names[int(np.argmax(Zr[i]))] if spec["signal"] != "if" else "isolation forest"] += 1
        out[name] = {"when": dict(when), "channel": dict(chan)}
    return out
