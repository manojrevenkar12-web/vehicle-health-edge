"""Train everything the device ships from the training fleet, quantise it, calibrate every design, export the blobs.

Labels are used in two places only, as an OEM would have them: thresholds are calibrated on training vehicles with no
workshop record, and the root-cause classifier learns from workshop-confirmed repairs in the training fleet.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest

from vhe.core.detect import FleetNorm, calibrate, to_log
from vhe.core.drain import Drain
from vhe.core.models import Scaler, gru_params, train_autoencoder, train_log_model
from vhe.core.quant import QGRU, QAutoencoder, ae_blob, ae_onnx, gru_blob, quantize_autoencoder, quantize_gru
from vhe.core.rootcause import RootCause
from vhe.lab.data import fleet_records, learn_templates
from vhe.paths import MODELS, ROOT, load

ART = ROOT / "artifacts"


@dataclass
class Trained:
    drain: Drain
    scaler: Scaler
    ae_fp32: list
    ae_int8: QAutoencoder
    student_int8: QAutoencoder
    gru_fp32: dict
    gru_int8: QGRU
    iforest: IsolationForest
    vocab: int
    norms: dict = field(default_factory=dict)       # channel variant -> FleetNorm
    theta: dict = field(default_factory=dict)       # design -> threshold
    rca: dict = field(default_factory=dict)         # design -> RootCause
    train_kinds: list = field(default_factory=list)
    log: dict = field(default_factory=dict)

    @property
    def unk(self) -> int:
        return self.vocab - 2

    @property
    def bos(self) -> int:
        return self.vocab - 1


def token_seqs(tr: Trained, recs, muted: dict | None = None) -> list[np.ndarray]:
    """Template ids per trip for the log model; novel lines become UNK, and lines the fleet vocabulary has muted
    by the trip's day are dropped."""
    out = []
    for r in recs:
        t = r.tokens
        if muted:
            t = t[[not (x < 0 and muted.get(r.novel[-1 - x], 10**9) <= r.day) for x in t]]
        out.append(np.where(t < 0, tr.unk, t))
    return out


def fleet_muted(fleet) -> dict[str, int]:
    from vhe.core.vocab import FleetVocabulary

    c = load("edge")["vocab_refresh"]
    reports = [(v.vid, r.day, r.novel_shapes) for v in fleet for r in v.records]
    return FleetVocabulary(c["prevalence"], c["window_days"], c["min_vehicles"]).build(reports)


def train(log=print, procs: int = 2) -> Trained:
    e = load("edge")
    w = load("world")
    m = e["models"]
    seed = m["seed"]
    split = w["splits"]["train"]
    drain = learn_templates("train", split["seeds"][0], 80)
    log(f"[train] {len(drain.clusters)} log templates")
    fleet = fleet_records("train", split["seeds"][0], drain, procs=procs)
    # models learn normal behaviour: drop the two months before each workshop repair, as warranty records allow.
    # Faults still developing at the end of the window stay in, unlabelled, as they would in a real fleet.
    hz = w["horizon_days"]
    recs = [r for v in fleet for r in v.records if not (v.truth.kind and v.truth.fail <= hz and r.day >= v.truth.fail - 60)]
    X = np.stack([r.x for r in recs])
    log(f"[train] {len(fleet)} vehicles, {len(recs)} trips for the models")

    scaler = Scaler.fit(X)
    Z = scaler(X)
    ae = train_autoencoder(Z, m["ae"]["hidden"], m["ae"]["epochs"], m["ae"]["lr"], m["ae"]["batch"], seed, m["ae"]["weight_decay"])
    layers = ae.numpy_layers()
    g = np.random.default_rng(seed)
    cal = Z[g.choice(len(Z), min(m["calibration_vectors"], len(Z)), replace=False)]
    q_ae = quantize_autoencoder(layers, scaler, cal)
    st = train_autoencoder(Z, m["student"]["hidden"], m["student"]["epochs"], m["student"]["lr"], m["ae"]["batch"], seed, teacher=ae)
    q_st = quantize_autoencoder(st.numpy_layers(), scaler, cal)
    log("[train] autoencoder, int8, distilled student")

    vocab = len(drain.clusters) + 2
    tr = Trained(drain, scaler, layers, q_ae, q_st, {}, None, None, vocab)
    seqs = token_seqs(tr, recs)
    pick = g.choice(len(seqs), min(15000, len(seqs)), replace=False)
    gm = m["gru"]
    gru = train_log_model([seqs[i] for i in pick], vocab, gm["embed"], gm["hidden"], gm["epochs"], gm["lr"], gm["batch"], gm["max_len"], seed, tr.bos)
    tr.gru_fp32 = gru_params(gru)
    tr.gru_int8 = quantize_gru(tr.gru_fp32)
    log("[train] log GRU, int8")
    tr.iforest = IsolationForest(n_estimators=100, random_state=seed).fit(Z)
    tr.train_kinds = sorted({v.truth.kind for v in fleet if v.truth.kind})

    from vhe.lab.designs import DESIGNS, channel_values, design_scores, rca_training_windows

    muted = fleet_muted(fleet)
    tr.log["muted_in_training"] = sorted(muted)
    raw = [channel_values(tr, v, muted) for v in fleet]
    for name in raw[0]:
        tr.norms[name] = FleetNorm.fit([to_log(r[name], name.startswith("log")) for r in raw])
    d = e["detect"]
    healthy = [i for i, v in enumerate(fleet) if v.truth.kind is None]
    for name, spec in DESIGNS.items():
        if spec.get("detector") in ("dtc", "oracle"):
            continue
        Zs = [design_scores(tr, spec, v, raw[i]) for i, v in enumerate(fleet)]
        seqs_h = [(Zs[i][1], np.array([r.day for r in fleet[i].records], float), np.array([r.serviced for r in fleet[i].records])) for i in healthy]
        tr.theta[name] = calibrate(seqs_h, len(healthy) * hz, d["false_alerts_per_1000_vehicle_days"], d["persistence"]["k"], d["persistence"]["n"], d["refractory_days"])
        Xr, yr = rca_training_windows(tr, spec, fleet, Zs, tr.theta[name], muted)
        tr.rca[name] = RootCause.fit(Xr, yr, e["rootcause"]["l2"], e["rootcause"]["unknown_below"])
        tr.log[name] = {"theta": round(tr.theta[name], 3), "rca_cases": len(yr)}
        log(f"[train] {name}: threshold {tr.theta[name]:.2f}, {len(yr)} workshop cases for root cause")
    ART.mkdir(exist_ok=True)
    (ART / "trained.pkl").write_bytes(pickle.dumps(tr))
    export(tr, fleet)
    return tr


def load_trained(log=print, procs: int = 2) -> Trained:
    p = ART / "trained.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    return train(log, procs)


def export(tr: Trained, fleet) -> None:
    """Blobs, ONNX, templates and parity vectors under models/; the C++ runtime and its tests read these."""
    MODELS.mkdir(exist_ok=True)
    (MODELS / "parity").mkdir(exist_ok=True)
    files = {"ae_int8.vhm": ae_blob(tr.ae_int8), "ae_student_int8.vhm": ae_blob(tr.student_int8), "log_gru_int8.vhm": gru_blob(tr.gru_int8)}
    for n, b in files.items():
        (MODELS / n).write_bytes(b)
    (MODELS / "ae_int8.onnx").write_bytes(ae_onnx(tr.ae_int8).SerializeToString())
    (MODELS / "templates.json").write_text(json.dumps(json.loads(tr.drain.to_json()), indent=1))
    # parity vectors: raw trip features (with the NaNs a dropped message leaves) and log token sequences
    g = np.random.default_rng(3)
    recs = [r for v in fleet for r in v.records]
    pick = g.choice(len(recs), 256, replace=False)
    X = np.stack([recs[i].x for i in pick]).astype(np.float32)
    X[::17, 13] = np.nan
    X.tofile(MODELS / "parity" / "ae_input.f32")
    tr.ae_int8.group_errors(X).astype("<f4").tofile(MODELS / "parity" / "ae_group_errors.f32")
    tr.ae_int8.forward(X)[1].astype("<f4").tofile(MODELS / "parity" / "ae_recon.f32")
    from vhe.core.models import gru_nll

    seqs = token_seqs(tr, [recs[i] for i in pick[:32]])
    nll = gru_nll(tr.gru_int8.dequantized(), seqs, tr.bos, load("edge")["models"]["gru"]["max_len"])
    with open(MODELS / "parity" / "gru_tokens.txt", "w") as f:
        for s in seqs:
            f.write(" ".join(map(str, [tr.bos, *s[: load('edge')['models']['gru']['max_len'] - 1]])) + "\n")
    with open(MODELS / "parity" / "gru_nll.txt", "w") as f:
        for v in nll:
            f.write(" ".join(f"{x:.7g}" for x in v) + "\n")
    manifest = {n: hashlib.sha256((MODELS / n).read_bytes()).hexdigest() for n in sorted(files) + ["ae_int8.onnx", "templates.json"]}
    manifest["sizes"] = {n: (MODELS / n).stat().st_size for n in files}
    manifest["ae_macs"] = tr.ae_int8.macs()
    manifest["student_macs"] = tr.student_int8.macs()
    manifest["gru_macs_per_line"] = tr.gru_int8.macs_per_line()
    manifest["arena_bytes"] = {"ae": tr.ae_int8.arena_bytes(), "student": tr.student_int8.arena_bytes(), "gru": tr.gru_int8.arena_bytes()}
    manifest["vocab"] = tr.vocab
    manifest["calibration"] = tr.log
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=1))
