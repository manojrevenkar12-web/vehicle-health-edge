"""Build the C++ runtime, check parity with the NumPy reference (x86-64, and aarch64 under QEMU when the cross
toolchain is installed), time it, and write reports/edge_bench.json for the README."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from vhe.paths import MODELS, REPORTS, ROOT

CPP = ROOT / "cpp"


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def build(build_dir: Path, toolchain: str | None = None) -> Path:
    args = ["cmake", "-S", str(CPP), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    if toolchain:
        args.append(f"-DCMAKE_TOOLCHAIN_FILE={CPP / 'toolchains' / toolchain}")
    _run(args)
    _run(["cmake", "--build", str(build_dir), "-j", "2"])
    return build_dir


def parity(score: list[str]) -> dict:
    """Run vhe_score (score = argv prefix, e.g. ['qemu-aarch64', ..., 'vhe_score']) and compare with Python."""
    from vhe.core.quant import load_ae

    p = MODELS / "parity"
    x = np.fromfile(p / "ae_input.f32", "<f4")
    ae = load_ae((MODELS / "ae_int8.vhm").read_bytes())
    n = len(x) // ae.n_in
    out = {}
    with tempfile.TemporaryDirectory() as t:
        ge, rec = Path(t) / "ge.f32", Path(t) / "rec.f32"
        _run([*score, "ae", str(MODELS / "ae_int8.vhm"), str(p / "ae_input.f32"), str(n), str(ge), str(rec)])
        same = np.array_equal(np.fromfile(ge, "<f4"), np.fromfile(p / "ae_group_errors.f32", "<f4")) and \
            np.array_equal(np.fromfile(rec, "<f4"), np.fromfile(p / "ae_recon.f32", "<f4"))
        out["ae"] = "bit-exact" if same else "MISMATCH"
        nll = Path(t) / "nll.txt"
        _run([*score, "gru", str(MODELS / "log_gru_int8.vhm"), str(p / "gru_tokens.txt"), str(nll)])
        a = np.concatenate([np.array(line.split(), float) for line in nll.read_text().splitlines() if line.strip()])
        b = np.concatenate([np.array(line.split(), float) for line in (p / "gru_nll.txt").read_text().splitlines() if line.strip()])
        out["gru"] = f"max |Δ| {np.abs(a - b).max():.1e} nats" if len(a) == len(b) else "MISMATCH"
    return out


def run(log=print) -> dict:
    host = build(CPP / "build")
    _run(["ctest", "--output-on-failure"], cwd=host)
    bench = json.loads(_run([str(host / "vhe_bench"), str(MODELS)]).stdout)
    bench["host"] = parity([str(host / "vhe_score")])
    if shutil.which("aarch64-linux-gnu-g++") and shutil.which("qemu-aarch64"):
        arm = build(CPP / "build-arm", "aarch64-linux-gnu.cmake")
        bench["aarch64"] = parity(["qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", str(arm / "vhe_score")]) | {"simd": "neon"}
    bench["measured"] = date.today().isoformat()
    bench["cpu"] = _cpu()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "edge_bench.json").write_text(json.dumps(bench, indent=1))
    log(json.dumps(bench, indent=1))
    return bench


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"
