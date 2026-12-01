"""Per-vehicle outcomes -> reports/<split>.json, the README dashboard, UI data, and the held-out lock. Never edit reports by hand."""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from datetime import date

import numpy as np

from vhe.lab.designs import DESIGNS
from vhe.lab.lock import check_lock, lock  # noqa: F401  (re-exported)
from vhe.paths import MODELS, REPORTS, ROOT, load

ORDER = ["DTC", "IF", "AE", "EDGE", "R", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "ORACLE"]
KIND_LABEL = {"battery_12v": "12 V battery", "can_harness": "CAN harness", "coolant_pump": "coolant pump", "coolant_sensor": "coolant sensor",
              "memory_leak": "memory leak", "tire_leak": "tyre leak", "ota_regression": "OTA regression (never in training)"}


def _stats(rs: list[dict], months: float) -> dict:
    f = [r for r in rs if r["fail_in"]]
    c = [r for r in f if r["caught"]]
    rc = [r["rc_ok"] for r in c if r["rc_ok"] is not None]
    hd = sum(r["healthy_days"] for r in rs)
    tb = sum(r["bytes"] for r in rs)
    return {
        "vehicles": len(rs), "failures": len(f), "caught": len(c), "recall": len(c) / len(f) if f else None,
        "detected_late": sum(1 for r in f if r["detected"] and not r["caught"]),
        "median_lead_days": float(np.median([r["lead_days"] for r in c])) if c else None,
        "rc_accuracy": float(np.mean(rc)) if rc else None, "rc_n": len(rc),
        "false_alerts": sum(r["false_alerts"] for r in rs), "healthy_vehicle_days": hd,
        "false_per_1000": 1000 * sum(r["false_alerts"] for r in rs) / hd if hd else None,
        "evidence": float(np.mean([r["evidence"] for r in f])) if f else None,
        "mb_per_vehicle_month": tb / 1e6 / (len(rs) * months) if rs else 0.0,
        "active_byte_share": sum(r["bytes_active"] for r in rs) / tb if tb else None,
        "snippets": sum(r["snippets"] for r in rs),
    }


def summarize(raw: dict) -> dict:
    months = load("world")["horizon_days"] / 30
    by = defaultdict(list)
    for r in raw["rows"]:
        by[r["design"]].append(r)
    table, per_seed, by_kind, calls = {}, {}, {}, {}
    for d in DESIGNS:
        rs = by[d]
        table[d] = _stats(rs, months) | {"label": DESIGNS[d]["label"]}
        per_seed[d] = {s: _stats([r for r in rs if r["seed"] == s], months)["recall"] for s in raw["seeds"]}
        kinds = sorted({r["kind"] for r in rs if r["kind"]})
        by_kind[d] = {k: _stats([r for r in rs if r["kind"] == k], months) for k in kinds}
        cm = defaultdict(lambda: defaultdict(int))
        for r in rs:
            if r["caught"]:
                cm[r["kind"]][r["call"] or "none"] += 1
        calls[d] = {k: dict(v) for k, v in cm.items()}
    # paired comparison of the proposed design with the strongest baseline: vehicles caught by one and not the other
    pair = {}
    for base in ("AE", "DTC", "IF"):
        e = {(r["seed"], r["vid"]): r["caught"] for r in by["EDGE"] if r["fail_in"]}
        b = {(r["seed"], r["vid"]): r["caught"] for r in by[base] if r["fail_in"]}
        pair[base] = {"edge_only": sum(1 for k in e if e[k] and not b[k]), "base_only": sum(1 for k in e if b[k] and not e[k])}
    kinds_all = sorted({r["kind"] for r in by["ORACLE"] if r["kind"] and r["fail_in"]})
    return {"split": raw["split"], "seeds": raw["seeds"], "generated": date.today().isoformat(), "train_kinds": raw["train_kinds"],
            "vehicles": table["EDGE"]["vehicles"], "months": months, "designs": {d: DESIGNS[d]["label"] for d in DESIGNS},
            "table": table, "per_seed_recall": per_seed, "by_kind": by_kind, "calls": calls, "paired": pair,
            "failures_by_kind": {k: table_k["failures"] for k, table_k in by_kind["ORACLE"].items()}, "kinds": kinds_all,
            "lead_days": {d: sorted(r["lead_days"] for r in by[d] if r["caught"]) for d in ("DTC", "AE", "EDGE", "ORACLE")},
            "edge": edge_budget(), "traces": raw.get("traces", []), "muted": raw.get("muted", {})}


def edge_budget() -> dict:
    """Model sizes and costs from models/manifest.json, timings from the C++ bench if it has been run."""
    out = {}
    m = MODELS / "manifest.json"
    if m.exists():
        out["manifest"] = json.loads(m.read_text())
    b = REPORTS / "edge_bench.json"
    if b.exists():
        out["bench"] = json.loads(b.read_text())
    out["budgets"] = load("edge")["budgets"]
    return out


def write(summary: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{summary['split']}.json").write_text(json.dumps(summary, indent=1))
    ui = ROOT / "ui" / "public" / "data"
    if ui.parent.exists():
        ui.mkdir(exist_ok=True)
        shutil.copy(REPORTS / f"{summary['split']}.json", ui / f"{summary['split']}.json")


# ------------------------------------------------------------------ README

def _p(x, nd=0):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def _n(x, nd=1):
    return "–" if x is None else f"{x:,.{nd}f}"


def _main_table(s: dict) -> list[str]:
    t = s["table"]
    rows = ["| Design | Failures caught ≥2 days ahead | Median lead | Root cause right | False alerts per 1,000 healthy vehicle-days | "
            "Failures with raw evidence uploaded first | Raw upload, MB per vehicle-month |", "|---|---|---|---|---|---|---|"]
    for d in (d for d in ORDER if d in t):
        r = t[d]
        rows.append(f"| **{d}** {r['label']} | {r['caught']} of {r['failures']} ({_p(r['recall'])}) | {_n(r['median_lead_days'])} d | "
                    f"{_p(r['rc_accuracy'])} | {_n(r['false_per_1000'], 2)} | {_p(r['evidence'])} | {_n(r['mb_per_vehicle_month'], 2)} |")
    return rows


def _kind_table(s: dict, designs=("DTC", "AE", "EDGE", "ORACLE")) -> list[str]:
    kinds = s["kinds"]
    designs = [d for d in designs if d in s["by_kind"]]
    rows = ["| Failure | Failures | " + " | ".join(designs) + " |", "|" + "---|" * (len(designs) + 2)]
    for k in kinds:
        cells = []
        for d in designs:
            r = s["by_kind"][d].get(k)
            cells.append(f"{r['caught']} ({_n(r['median_lead_days'])} d)" if r and r["failures"] else "–")
        rows.append(f"| {KIND_LABEL.get(k, k)} | {s['by_kind']['ORACLE'][k]['failures']} | " + " | ".join(cells) + " |")
    return rows


def _edge_table(s: dict) -> list[str]:
    e = s["edge"]
    m, b, bud = e.get("manifest", {}), e.get("bench", {}), e["budgets"]
    if not m:
        return []
    sz = m["sizes"]
    rows = [f"Budget: {bud['model_flash_kb']} KB of flash for both models, {bud['arena_kb']} KB of activation memory, "
            f"{bud['macs_per_trip'] / 1e6:.0f} M multiply-accumulates per 30-minute trip.", "",
            "| Model | Shipped size | Activation memory | MACs | x86-64, µs per call (C++ runtime) | aarch64 parity under QEMU |", "|---|---|---|---|---|---|"]
    bb = b.get("models", {})
    rows.append(f"| Trip autoencoder, int8 (W8A8) | {sz['ae_int8.vhm'] / 1024:.1f} KB | {m['arena_bytes']['ae']} B | {m['ae_macs']:,} per trip | "
                f"{_n(bb.get('ae', {}).get('us'), 2)} | {b.get('aarch64', {}).get('ae', '–')} |")
    rows.append(f"| Distilled student AE, int8 | {sz['ae_student_int8.vhm'] / 1024:.1f} KB | {m['arena_bytes']['student']} B | {m['student_macs']:,} per trip | "
                f"{_n(bb.get('student', {}).get('us'), 2)} | {b.get('aarch64', {}).get('student', '–')} |")
    rows.append(f"| Log GRU, int8 weights | {sz['log_gru_int8.vhm'] / 1024:.1f} KB | {m['arena_bytes']['gru']} B | {m['gru_macs_per_line']:,} per log line | "
                f"{_n(bb.get('gru', {}).get('us_per_line'), 2)} per line | {b.get('aarch64', {}).get('gru', '–')} |")
    return rows


def _upload_table(s: dict) -> list[str]:
    t = s["table"]
    rows = ["| Upload policy | Failures with raw evidence before failure | MB per vehicle-month | Share of uploaded bytes from vehicles with an active fault |",
            "|---|---|---|---|"]
    for d, name in (("DTC", "freeze frame on a DTC (status quo)"), ("A6", "random, at the budget"), ("A5", "score above a floor"), ("EDGE", "value: score + novelty − repeats")):
        r = t[d]
        rows.append(f"| {name} | {_p(r['evidence'])} | {_n(r['mb_per_vehicle_month'], 2)} | {_p(r['active_byte_share'])} |")
    return rows


def dashboard() -> str:
    dev = json.loads((REPORTS / "dev.json").read_text())
    held = json.loads((REPORTS / "heldout.json").read_text()) if (REPORTS / "heldout.json").exists() else None
    w = load("world")
    out = [f"*Generated by `vhe report` from `reports/dev.json`{' and `reports/heldout.json`' if held else ''}. Every design runs on the same "
           f"{len(dev['seeds'])} simulated fleets of {w['splits']['dev']['vehicles']} vehicles over {w['horizon_days']} days. Thresholds are calibrated on "
           "a separate training fleet to the same false-alert budget; root cause is learned from that fleet's workshop records. "
           "A catch is an alert while the fault is active, at least two days before the failure.*", ""]
    out += ["### Dev fleets", ""] + _main_table(dev)
    if held:
        out += ["", "### Held-out fleets (run once, locked)", "",
                "A warmer region in summer, firmware v2 with three log templates training never saw, and a failure mode training never had "
                "(an OTA regression). For that one, the right root-cause answer is \"unknown\".", ""] + _main_table(held)
    h2 = json.loads((REPORTS / "heldout2.json").read_text()) if (REPORTS / "heldout2.json").exists() else None
    if h2:
        out += ["", "### Fresh held-out fleets, after one fix (run once, locked)", "",
                "The held-out run showed firmware v2's new log lines driving most false alerts (`vhe falsealerts --split heldout`). "
                "**R** adds a fleet vocabulary refresh: the cloud mutes a novel log shape once most of the active fleet reports it. "
                "These are new fleets from the same shifted distribution, so the fix is tested on data it was not tuned on, "
                "but it was chosen after seeing the first held-out run: weaker evidence than that run.", ""] + _main_table(h2)
    out += ["", "### Catches by failure mode, with median lead", "", "Dev fleets:", ""] + _kind_table(dev)
    if held:
        out += ["", "Held-out fleets:", ""] + _kind_table(held)
    if h2:
        out += ["", "Fresh held-out fleets:", ""] + _kind_table(h2, ("DTC", "AE", "EDGE", "R", "A1", "ORACLE"))
    out += ["", "### Upload policies at the same budget (dev)", ""] + _upload_table(dev)
    et = _edge_table(dev)
    if et:
        out += ["", "### On-device cost", ""] + et
    return "\n".join(out)


def headline() -> str:
    dev = json.loads((REPORTS / "dev.json").read_text())
    t = dev["table"]
    e, a, d = t["EDGE"], t["AE"], t["DTC"]
    s = (f"On {len(dev['seeds'])} dev fleets ({dev['vehicles']:,} simulated vehicles, {e['failures']} failures), the on-device monitor caught "
         f"**{_p(e['recall'])}** of failures at least two days ahead (median **{_n(e['median_lead_days'])} days**), named the failing subsystem "
         f"**{_p(e['rc_accuracy'])}** of the time, and raised **{_n(e['false_per_1000'], 2)}** false alerts per 1,000 healthy vehicle-days. "
         f"The OEM's threshold monitors caught {_p(d['recall'])}; a fleet-baseline fp32 autoencoder without logs caught {_p(a['recall'])} "
         f"with {_p(a['rc_accuracy'])} root cause right.")
    m = dev["edge"].get("manifest")
    if m:
        kb = (m["sizes"]["ae_int8.vhm"] + m["sizes"]["log_gru_int8.vhm"]) / 1024
        s += f" Both models ship in **{kb:.0f} KB** as int8."
        b = dev["edge"].get("bench", {})
        if b.get("host", {}).get("ae") == "bit-exact" and b.get("aarch64", {}).get("ae") == "bit-exact":
            s += " The C++17 runtime reproduces the int8 autoencoder bit for bit on x86-64 and on aarch64 (NEON, under QEMU)."
    if (REPORTS / "heldout.json").exists():
        h = json.loads((REPORTS / "heldout.json").read_text())["table"]
        budget = load("edge")["detect"]["false_alerts_per_1000_vehicle_days"]
        s += (f"\n\n**The held-out fleets broke it.** In a warmer region, on firmware v2, with one failure mode training never had (run once, locked), "
              f"it still caught {_p(h['EDGE']['recall'])} and named the subsystem {_p(h['EDGE']['rc_accuracy'])} of the time, but raised "
              f"**{_n(h['EDGE']['false_per_1000'], 2)}** false alerts per 1,000 vehicle-days, {h['EDGE']['false_per_1000'] / budget:.0f}× its budget: "
              f"the new firmware logs lines the shipped vocabulary never saw, and the false alerts' refractory period then hid real faults. "
              f"Without the log model (A1) it stayed near budget ({_n(h['A1']['false_per_1000'], 2)}) and caught {_p(h['A1']['recall'])}; "
              f"the fleet-baseline autoencoder, normalised on winter data, raised {_n(h['AE']['false_per_1000'], 2)}.")
        if (REPORTS / "heldout2.json").exists():
            h2 = json.loads((REPORTS / "heldout2.json").read_text())["table"]
            s += (f" A fleet vocabulary refresh (R), added afterwards and run once on fresh fleets, caught {_p(h2['R']['recall'])} against "
                  f"{_p(h2['EDGE']['recall'])} without it; its false alerts ({_n(h2['R']['false_per_1000'], 2)}) now come almost entirely from the first "
                  f"week, before the fleet has reported enough to mute the new lines (`vhe falsealerts`).")
    return s


def sync_ui() -> None:
    ui = ROOT / "ui" / "public" / "data"
    if ui.parent.exists():
        ui.mkdir(exist_ok=True)
        for f in REPORTS.glob("*.json"):
            if f.name != "edge_bench.json":
                shutil.copy(f, ui / f.name)


def render_readme() -> None:
    sync_ui()
    p = ROOT / "README.md"
    text = p.read_text()
    text = re.sub(r"<!-- headline:start -->.*<!-- headline:end -->", lambda m: "<!-- headline:start -->\n" + headline() + "\n<!-- headline:end -->",
                  text, flags=re.S)
    text = re.sub(r"<!-- results:start -->.*<!-- results:end -->", lambda m: "<!-- results:start -->\n" + dashboard() + "\n<!-- results:end -->",
                  text, flags=re.S)
    p.write_text(text)
