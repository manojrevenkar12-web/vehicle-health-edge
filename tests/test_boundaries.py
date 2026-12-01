"""The device code (vhe.core) sees only what a vehicle exposes. It never imports the simulated world or the lab."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "vhe"


def imports(path):
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            yield n.module


def test_core_never_imports_the_world_or_the_lab():
    for p in (SRC / "core").glob("*.py"):
        bad = [m for m in imports(p) if m.startswith(("vhe.world", "vhe.lab"))]
        assert not bad, f"{p.name} imports {bad}"


def test_core_never_reads_the_world_config():
    for p in (SRC / "core").glob("*.py"):
        t = p.read_text()
        assert 'load("world")' not in t and "world.yaml" not in t, p.name


def test_world_has_its_own_can_encoder():
    # the round-trip test compares two implementations; the world must not borrow the device's decoder
    for p in (SRC / "world").glob("*.py"):
        assert not [m for m in imports(p) if m.startswith(("vhe.core", "vhe.lab"))], p.name


def test_designs_decide_on_observations_only():
    text = (SRC / "lab" / "designs.py").read_text()
    body = text[text.index("def run_vehicle("): text.index("def score_vehicle(")]
    learned = body[body.index("    else:\n        Zr, S = design_scores"): body.index("    return score_vehicle")]
    for banned in ("truth", "severity", ".kind", "onset", ".fail"):
        assert banned not in learned, banned
    scoring = text[text.index("def design_scores("): text.index("def _signed(")]
    assert "truth" not in scoring
