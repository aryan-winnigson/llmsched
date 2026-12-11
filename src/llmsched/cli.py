"""Command line: python -m llmsched <gen|run|compare> ...

  gen      write a trace CSV            python -m llmsched gen --seed 0 --rho 0.85 -o traces/x.csv
  run      replay a trace through one scheduler and write the per-request log
           python -m llmsched run traces/x.csv --sched '{"kind":"SGP","r":1}' -o results/log.csv
  compare  FCFS vs PRIO vs SGP on one trace, print a summary table
"""
from __future__ import annotations

import argparse
import json
import sys

from .api import run_one
from .trace import read_trace, write_log, write_trace
from .workload import WorkloadParams, generate


def _workload(a) -> WorkloadParams:
    return WorkloadParams(seed=a.seed, rho=a.rho, duration_s=a.duration, burst_beta=a.burst_beta)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llmsched")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    for p in (g,):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--rho", type=float, default=0.85)
        p.add_argument("--duration", type=float, default=7200)
        p.add_argument("--burst-beta", type=float, default=None)
        p.add_argument("-o", "--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("trace")
    r.add_argument("--sched", default='{"kind":"SGP"}')
    r.add_argument("--window", type=float, default=None)
    r.add_argument("-o", "--out")
    c = sub.add_parser("compare")
    c.add_argument("trace")
    c.add_argument("--window", type=float, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "gen":
        reqs = generate(_workload(a))
        write_trace(reqs, a.out)
        print(f"wrote {len(reqs)} requests to {a.out}")
        return
    trace = read_trace(a.trace)
    window = a.window or max(r.arrival_us for r in trace) / 1e6
    if a.cmd == "run":
        res, summ, _ = run_one(trace, json.loads(a.sched), window)
        if a.out:
            write_log(res.rows, a.out)
        json.dump(summ, sys.stdout, indent=1, default=str)
        print()
        return
    specs = {"FCFS": {"kind": "FCFS"}, "PRIO": {"kind": "PRIO"}, "SGP r=0": {"r": 0}, "SGP r=1": {"r": 1},
             "SGP-oracle r=1": {"r": 1, "estimator": "oracle"}}
    keys = ["ttft_p50", "ttft_p95", "ttft_p99", "met_pct", "met_pct_tight", "busy_usd", "decision_hash"]
    print(f"{'scheduler':16s}" + "".join(f"{k:>15s}" for k in keys))
    for name, spec in specs.items():
        _, s, _ = run_one(trace, spec, window)
        print(f"{name:16s}" + "".join(f"{s[k]:>15.2f}" if isinstance(s[k], float) else f"{str(s[k]):>15s}" for k in keys))


if __name__ == "__main__":
    main()
