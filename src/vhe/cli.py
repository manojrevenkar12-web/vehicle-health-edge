"""vhe train | edge | dev | heldout | heldout2 | report | falsealerts | lock check"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vhe", description="In-vehicle health monitoring under edge budgets.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train, quantise and calibrate on the training fleet; export models/")
    t.add_argument("--procs", type=int, default=2)
    for name in ("dev", "heldout", "heldout2"):
        p = sub.add_parser(name, help=f"run every design on the {name} fleets")
        p.add_argument("--procs", type=int, default=2)
    sub.add_parser("report", help="re-render the README dashboard from reports/")
    sub.add_parser("edge", help="build the C++ runtime, check parity (x86-64 and aarch64/QEMU), benchmark")
    fa = sub.add_parser("falsealerts", help="where one fleet's false alerts come from, by design, week and channel")
    fa.add_argument("--split", default="heldout2")
    fa.add_argument("--seed", type=int, default=None)
    fa.add_argument("--designs", default="EDGE,R,A1,AE")
    lk = sub.add_parser("lock", help="held-out lock")
    lk.add_argument("action", choices=["check"])
    a = ap.parse_args(argv)

    if a.cmd == "lock":
        from vhe.lab.lock import check_lock
        ok, msg = check_lock()
        print(msg)
        return 0 if ok else 1
    if a.cmd == "falsealerts":
        from vhe.lab.diagnose import false_alerts
        from vhe.paths import load
        seed = a.seed if a.seed is not None else load("world")["splits"][a.split]["seeds"][0]
        print(json.dumps(false_alerts(a.split, seed, a.designs.split(",")), indent=1))
        return 0
    if a.cmd == "edge":
        from vhe.lab.edge import run
        run()
        return 0
    if a.cmd == "train":
        from vhe.lab.train import train
        train(procs=a.procs)
        return 0
    from vhe.lab import report
    if a.cmd == "report":
        report.render_readme()
        return 0
    from vhe.paths import REPORTS

    if a.cmd.startswith("heldout") and (REPORTS / f"{a.cmd}.lock").exists():
        print(f"The {a.cmd} fleets have been run and locked. They run once; read reports/{a.cmd}.json.")
        return 1
    from vhe.lab.experiments import run_split
    raw = run_split(a.cmd, procs=a.procs)
    s = report.summarize(raw)
    report.write(s)
    if a.cmd.startswith("heldout"):
        report.lock(a.cmd)
    report.render_readme()
    print(json.dumps({d: {k: s["table"][d][k] for k in ("recall", "false_per_1000", "median_lead_days", "rc_accuracy", "evidence")} for d in s["table"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
