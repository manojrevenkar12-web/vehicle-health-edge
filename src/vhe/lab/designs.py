"""The designs compared, all on the same trip records, and how each vehicle's outcome is scored against the truth.

A design decides on observations only: trip records (features, log tokens, DTCs), its models' outputs and its own
state. Truth (fault kind, onset, failure, severity) is read after the fact in `score_vehicle` and by the oracle.
"""

from __future__ import annotations

import numpy as np

from vhe.core.detect import FleetNorm, alerts, to_log, trip_score, vehicle_z
from vhe.core.dtc import DTC_KIND
from vhe.core.models import ae_forward_fp32, group_errors, gru_nll
from vhe.core.rootcause import UNKNOWN, window_features
from vhe.core.uplink import Uplink
from vhe.paths import load

DESIGNS: dict[str, dict] = {
    "DTC": {"label": "OEM threshold monitors (status quo)", "detector": "dtc", "uplink": "freeze_frame"},
    "IF": {"label": "Isolation Forest, fleet baseline", "signal": "if", "logs": None, "per_vehicle": False, "rca": "signal", "uplink": "threshold"},
    "AE": {"label": "Autoencoder fp32, fleet baseline", "signal": "ae_fp32", "logs": None, "per_vehicle": False, "rca": "signal", "uplink": "threshold"},
    "EDGE": {"label": "This repo: int8 AE + log GRU, per-vehicle baseline, fused root cause, value upload",
             "signal": "ae_int8", "logs": "log_int8", "per_vehicle": True, "rca": "fused", "uplink": "value"},
    "R": {"label": "EDGE + fleet vocabulary refresh (added after the held-out run)", "signal": "ae_int8", "logs": "log_int8_r", "per_vehicle": True,
          "rca": "fused", "uplink": "value"},
    "A1": {"label": "EDGE without logs", "signal": "ae_int8", "logs": None, "per_vehicle": True, "rca": "signal", "uplink": "value"},
    "A2": {"label": "EDGE with fleet baseline only", "signal": "ae_int8", "logs": "log_int8", "per_vehicle": False, "rca": "fused", "uplink": "value"},
    "A3": {"label": "EDGE in fp32 (no quantisation)", "signal": "ae_fp32", "logs": "log_fp32", "per_vehicle": True, "rca": "fused", "uplink": "value"},
    "A4": {"label": "EDGE, root cause from signals only", "signal": "ae_int8", "logs": "log_int8", "per_vehicle": True, "rca": "signal", "uplink": "value"},
    "A5": {"label": "EDGE, threshold upload", "signal": "ae_int8", "logs": "log_int8", "per_vehicle": True, "rca": "fused", "uplink": "threshold"},
    "A6": {"label": "EDGE, random upload", "signal": "ae_int8", "logs": "log_int8", "per_vehicle": True, "rca": "fused", "uplink": "random"},
    "A7": {"label": "EDGE with the distilled student AE", "signal": "ae_student", "logs": "log_int8", "per_vehicle": True, "rca": "fused", "uplink": "value"},
    "ORACLE": {"label": "Oracle: alerts on the first trip after a fault starts, names it, uploads the first trip that shows it", "detector": "oracle"},
}


def _surprise(nll: list[np.ndarray], floor: float) -> np.ndarray:
    return np.array([[float(np.maximum(v - floor, 0).sum())] for v in nll])


def channel_values(tr, v, muted: dict | None = None) -> dict[str, np.ndarray]:
    """Raw per-trip channel values for every model variant (one pass, shared by the designs). `muted` is the fleet
    vocabulary refresh for this fleet; only the `_r` channel uses it."""
    e = load("edge")
    X = np.stack([r.x for r in v.records])
    Z = tr.scaler(X)
    from vhe.lab.train import token_seqs

    seqs = token_seqs(tr, v.records)
    ml, floor = e["models"]["gru"]["max_len"], e["detect"]["log_nll_floor"]
    gz = np.clip(Z, -8, 8)
    log_int8 = _surprise(gru_nll(tr.gru_int8.dequantized(), seqs, tr.bos, ml), floor)
    touched = muted and any(r.novel and any(muted.get(s_, 10**9) <= r.day for s_ in r.novel) for r in v.records)
    log_r = _surprise(gru_nll(tr.gru_int8.dequantized(), token_seqs(tr, v.records, muted), tr.bos, ml), floor) if touched else log_int8
    return {
        "ae_int8": tr.ae_int8.group_errors(X),
        "ae_student": tr.student_int8.group_errors(X),
        "ae_fp32": group_errors(Z, ae_forward_fp32(tr.ae_fp32, Z)),
        "log_int8": log_int8,
        "log_int8_r": log_r,
        "log_fp32": _surprise(gru_nll(tr.gru_fp32, seqs, tr.bos, ml), floor),
        "if": -tr.iforest.score_samples(Z)[:, None],
        "if_profile": _profile(gz),
    }


def _profile(Z: np.ndarray) -> np.ndarray:
    from vhe.core.features import GROUP_INDEX, GROUPS

    return np.stack([np.abs(Z[:, GROUP_INDEX[g]]).mean(axis=1) for g in GROUPS], axis=1)


def design_scores(tr, spec: dict, v, raw: dict) -> tuple[np.ndarray, np.ndarray]:
    """(z used for root cause, fused trip score S)."""
    b = load("edge")["detect"]["baseline"]
    serviced = np.array([r.serviced for r in v.records])
    names = [spec["signal"]] + ([spec["logs"]] if spec.get("logs") else [])
    L = np.concatenate([to_log(raw[n], n.startswith("log")) for n in names], axis=1)
    norm = FleetNorm(*(np.concatenate([getattr(tr.norms[n], a) for n in names]) for a in ("loc", "scale", "within")))
    Z = vehicle_z(L, serviced, norm, b["warmup_trips"], b["halflife_trips"], b["floor"], spec["per_vehicle"])
    S = trip_score(Z)
    if spec["signal"] == "if":
        return tr.norms["if_profile"].z(to_log(raw["if_profile"])), S
    if spec["rca"] == "signal" and spec.get("logs"):
        return Z[:, :-1], S
    return Z, S


def _signed(tr, v) -> np.ndarray:
    from vhe.core.models import SCORED

    return tr.scaler(np.stack([r.x for r in v.records]))[:, SCORED]


def _fam(spec, v, muted: dict | None = None):
    if spec.get("rca") != "fused":
        return None
    fam = np.stack([r.fam for r in v.records]).astype(float)
    if muted and spec.get("logs", "").endswith("_r"):
        from vhe.core.rootcause import FAMILIES

        for i, r in enumerate(v.records):
            gone = sum(1 for x in r.tokens if x < 0 and muted.get(r.novel[-1 - x], 10**9) <= r.day)
            fam[i, FAMILIES.index("other")] -= gone      # muted lines come from processes outside the named families
            fam[i, -1] -= gone
    return fam


def rca_training_windows(tr, spec, fleet, Zs, theta, muted=None) -> tuple[np.ndarray, list[str]]:
    hz = load("world")["horizon_days"]
    w = load("edge")["rootcause"]["window_trips"]
    X, y = [], []
    for v, (Zr, S) in zip(fleet, Zs, strict=True):
        t = v.truth
        if not t.kind or t.fail > hz:
            continue
        days = np.array([r.day + r.hour / 24 for r in v.records])
        # the situations the classifier will face: trips inside the fault window that score like an alert
        cand = np.where((days >= t.onset) & (days < t.fail) & (S > 0.8 * theta))[0]
        if not len(cand):
            continue
        fam, F = _fam(spec, v, muted), _signed(tr, v)
        for i in cand[np.linspace(0, len(cand) - 1, min(12, len(cand))).astype(int)]:
            X.append(window_features(Zr, F, fam, int(i), w))
            y.append(t.kind)
    return np.array(X), y


def run_vehicle(tr, name: str, v, raw: dict, muted: dict | None = None) -> dict:
    """One design on one vehicle -> alerts, root-cause calls and uploads, then scored against the truth."""
    spec = DESIGNS[name]
    e = load("edge")
    d = e["detect"]
    recs = v.records
    days = np.array([r.day + r.hour / 24 for r in recs])
    serviced = np.array([r.serviced for r in recs])
    n = len(recs)
    calls: dict[int, str] = {}
    up = Uplink("value" if spec.get("detector") == "oracle" else spec["uplink"], e["uplink"], seed=v.vid, theta=tr.theta.get(name, 1.0))
    sent = np.zeros(n, dtype=np.int64)

    if spec.get("detector") == "dtc":
        A, last = [], -np.inf
        for i, r in enumerate(recs):
            if r.dtc and days[i] - last >= d["refractory_days"]:
                A.append(i)
                last = days[i]
                calls[i] = DTC_KIND[r.dtc[0]]
        for i, r in enumerate(recs):
            sent[i] = up.step(i, days[i], 0.0, 0, set(), r.nbytes, dtc=bool(r.dtc))
    elif spec.get("detector") == "oracle":
        # truth: alert on the first trip after onset, name it correctly, upload the first trip where it shows
        sev = np.array([t.severity for t in v.truth.trips])
        first = np.where(sev > 0)[0]
        A = [int(first[0])] if len(first) else []
        for i in A:
            calls[i] = v.truth.kind
        inf = np.where(sev >= 0.25)[0]
        if len(inf):
            sent[inf[0]] = recs[inf[0]].nbytes
    else:
        Zr, S = design_scores(tr, spec, v, raw)
        A = alerts(S, days, tr.theta[name], d["persistence"]["k"], d["persistence"]["n"], d["refractory_days"], serviced)
        fam, F = _fam(spec, v, muted), _signed(tr, v)
        aset = set(A)
        top = np.argmax(Zr, axis=1)
        for i, r in enumerate(recs):
            if i in aset:
                calls[i] = tr.rca[name].predict(window_features(Zr, F, fam, i, e["rootcause"]["window_trips"]))[0]
                up.alerted(days[i])
            sent[i] = up.step(i, days[i], float(S[i]), int(top[i]), set(r.novel_shapes), r.nbytes)
    return score_vehicle(tr, v, days, A, calls, sent)


def score_vehicle(tr, v, days, A, calls, sent) -> dict:
    hz = load("world")["horizon_days"]
    min_lead = load("edge")["detect"]["min_lead_days"]
    t = v.truth
    sev = np.array([x.severity for x in t.trips])
    active = (days >= t.onset) & (days < t.fail) if t.kind else np.zeros(len(days), bool)
    hit = [i for i in A if active[i]]
    false = [i for i in A if not active[i]]
    fail_in = bool(t.kind and t.fail <= hz)
    first = hit[0] if hit else None
    lead = float(t.fail - days[first]) if (first is not None and fail_in) else None
    call = calls.get(first) if first is not None else None
    unseen = bool(t.kind and t.kind not in tr.train_kinds)
    rc_ok = None if call is None else (call == t.kind or (unseen and call == UNKNOWN))
    active_days = (min(t.fail, hz) - t.onset) if t.kind else 0.0
    informative = active & (sev >= 0.25)
    return {
        "vid": v.vid, "kind": t.kind, "unseen": unseen, "fail_in": fail_in, "detected": first is not None,
        "caught": bool(fail_in and lead is not None and lead >= min_lead), "lead_days": lead, "call": call, "rc_ok": rc_ok,
        "false_alerts": len(false), "healthy_days": float(hz - max(active_days, 0)), "alerts": len(A),
        "evidence": bool(fail_in and (sent[informative] > 0).any()), "bytes": int(sent.sum()), "bytes_active": int(sent[active].sum()),
        "snippets": int((sent > 0).sum()), "trips": len(days),
    }


def trace(tr, v, raw: dict, names=("AE", "EDGE", "R"), muted: dict | None = None) -> dict:
    """One vehicle's trip scores, alerts and uploads per design, with the truth, for the dashboard."""
    e = load("edge")
    d = e["detect"]
    days = np.array([r.day + r.hour / 24 for r in v.records])
    serviced = np.array([r.serviced for r in v.records])
    out = {"vid": v.vid, "kind": v.truth.kind, "onset": v.truth.onset if v.truth.kind else None,
           "fail": v.truth.fail if v.truth.kind else None, "days": [round(float(x), 2) for x in days], "designs": {}}
    for name in names:
        spec = DESIGNS[name]
        Zr, S = design_scores(tr, spec, v, raw)
        A = alerts(S, days, tr.theta[name], d["persistence"]["k"], d["persistence"]["n"], d["refractory_days"], serviced)
        fam, F = _fam(spec, v, muted), _signed(tr, v)
        calls = {int(i): tr.rca[name].predict(window_features(Zr, F, fam, i, e["rootcause"]["window_trips"]))[0] for i in A}
        out["designs"][name] = {"theta": round(float(tr.theta[name]), 3), "score": [round(float(x), 2) for x in S], "alerts": [int(i) for i in A],
                                "calls": {str(k): c for k, c in calls.items()}}
    return out
