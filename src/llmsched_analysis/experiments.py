"""Experiment grid -> results/runs.csv (one row per run).

Seeds: tuning used seeds 0-3 (scratch exploration, see decision log D-12/D-13);
evaluation uses seeds 100-109 only, so no reported number comes from a tuned seed.

Suites
  headline     load sweep (rho 0.5..1.05) + bursts (beta 0.8/1.2/1.6 over rho_bg 0.7)
               x {FCFS, PRIO, SGP r=0, SGP r=1, SGP-oracle r=1}
  ablation     PRIO -> +relegation -> +speed-aware placement -> +reserve (and gap-inflation off)
  sensitivity  q, r, margin, interactive placement, estimator bias, prefill model
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool

from llmsched.api import run_one, workload_from
from llmsched.workload import generate

EVAL_SEEDS = list(range(100, 110))

STEADY = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05]
BURSTS = [0.8, 1.2, 1.6]

HEADLINE = {
    "FCFS": {"kind": "FCFS"},
    "PRIO": {"kind": "PRIO"},
    "SGP r=0": {"kind": "SGP", "r": 0},
    "SGP r=1": {"kind": "SGP", "r": 1},
    "SGP-oracle r=1": {"kind": "SGP", "r": 1, "estimator": "oracle"},
}

ABLATION = {
    "1 PRIO": {"kind": "PRIO"},
    "2 +relegation": {"kind": "SGP", "r": 0, "speed_match": False, "gap_inflation": False, "placement": "fastest"},
    "3 +speed-aware": {"kind": "SGP", "r": 0, "gap_inflation": False},
    "4 +gap-inflation": {"kind": "SGP", "r": 0},
    "5 +reserve r=1 (SGP)": {"kind": "SGP", "r": 1},
    "no relegation": {"kind": "SGP", "r": 1, "relegate": False},
}


def _sens():
    out = {"FCFS": {"kind": "FCFS"}}
    for q in (0.3, 0.5, 0.75, 0.9):
        out[f"q={q}"] = {"kind": "SGP", "q": q}
    for r in (0, 1, 2, 3):
        out[f"r={r}"] = {"kind": "SGP", "r": r}
    for m in (0, 30, 60, 180):
        out[f"M={m}s"] = {"kind": "SGP", "margin_s": m}
    for pl in ("cheapest", "fastest", "length_aware"):
        out[f"placement={pl}"] = {"kind": "SGP", "placement": pl}
    for b in (0.5, 2.0):
        out[f"bias={b}x"] = {"kind": "SGP", "bias": b}
    return out


SENS = _sens()


def scenarios(suite: str):
    if suite == "headline":
        sc = [("steady", rho, None) for rho in STEADY] + [("burst", 0.7, b) for b in BURSTS]
        return sc, HEADLINE
    if suite == "ablation":
        return [("steady", 0.85, None), ("steady", 0.95, None), ("burst", 0.7, 1.6)], ABLATION
    if suite == "sensitivity":
        return [("steady", 0.85, None), ("burst", 0.7, 1.2)], SENS
    raise ValueError(suite)


def _workload(kind, rho, beta, seed):
    d = {"seed": seed, "rho": rho, "duration_s": 7200.0}
    if kind == "burst":
        d.update(burst_beta=beta, burst_at_s=1800.0, duration_s=5400.0)
    return workload_from(d)


def _task(args):
    suite, (kind, rho, beta), seed, specs, prefill_scales = args
    wp = _workload(kind, rho, beta, seed)
    trace = generate(wp)
    rows = []
    for ps in prefill_scales:
        for name, spec in specs.items():
            t0 = time.time()
            _, s, _ = run_one(trace, spec, wp.duration_s, prefill_scale=ps)
            s.update(suite=suite, scenario=kind, rho=rho, beta=beta, seed=seed, scheduler=name,
                     prefill_scale=ps, runtime_s=time.time() - t0)
            rows.append(s)
    return rows


def run_suite(suite: str, seeds=EVAL_SEEDS, processes=None):
    sc, specs = scenarios(suite)
    tasks = [(suite, s, seed, specs, (1.0,)) for s in sc for seed in seeds]
    if suite == "sensitivity":   # prefill model sensitivity: FCFS and default SGP only
        sub = {"FCFS": {"kind": "FCFS"}, "SGP r=1": {"kind": "SGP", "r": 1}}
        tasks += [(suite, s, seed, {f"prefill x{ps} {k}": v for k, v in sub.items()}, (ps,))
                  for s in sc for seed in seeds for ps in (0.0, 2.0)]
    with Pool(processes) as p:
        out = [r for rows in p.imap_unordered(_task, tasks) for r in rows]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="headline,ablation,sensitivity")
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows = []
    for suite in a.suites.split(","):
        t0 = time.time()
        r = run_suite(suite, EVAL_SEEDS[: a.seeds])
        print(f"{suite}: {len(r)} runs in {time.time() - t0:.0f}s")
        rows += r
    keys = sorted({k for r in rows for k in r})
    rows.sort(key=lambda r: (r["suite"], r["scenario"], r["rho"], str(r["beta"]), r["prefill_scale"], r["scheduler"], r["seed"]))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
