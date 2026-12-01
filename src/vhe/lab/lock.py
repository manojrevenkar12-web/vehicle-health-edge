"""Held-out locks. Standard library only, so CI can check them without installing the ML stack."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORTS, CONFIG, MODELS = ROOT / "reports", ROOT / "config", ROOT / "models"


def _digest(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def lock(split: str = "heldout") -> dict:
    inputs = list(CONFIG.glob("*")) + list((ROOT / "src").rglob("*.py")) + [MODELS / "manifest.json"]
    data = {"report_sha256": _digest([REPORTS / f"{split}.json"]), "inputs_sha256": _digest(inputs), "locked": date.today().isoformat()}
    (REPORTS / f"{split}.lock").write_text(json.dumps(data, indent=1))
    return data


def check_lock() -> tuple[bool, str]:
    locks = sorted(REPORTS.glob("heldout*.lock"))
    if not locks:
        return True, "no held-out run yet"
    msgs = []
    for path in locks:
        data = json.loads(path.read_text())
        rep = path.with_suffix(".json")
        if not rep.exists() or _digest([rep]) != data["report_sha256"]:
            return False, f"reports/{rep.name} was changed after the run it is locked to"
        msgs.append(f"{rep.name} matches the lock from {data['locked']}")
    return True, "; ".join(msgs)


