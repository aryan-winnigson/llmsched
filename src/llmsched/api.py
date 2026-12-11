"""High-level entry points shared by the CLI, the experiment runner and the browser explorer.

``make_scheduler(spec)`` builds any scheduler from a plain dict, so a JSON config, a CLI flag
and a browser slider all describe schedulers the same way.
"""
from __future__ import annotations

import json

from . import timing
from .metrics_core import summarize
from .model import US
from .schedulers import FCFS, PRIO, SGP
from .sim import simulate
from .trace import decision_hash, read_trace
from .workload import WorkloadParams, burst_stats, generate

SGP_KEYS = ("r", "q", "q_lo", "margin_s", "placement", "relegate", "speed_match",
            "gap_inflation", "estimator", "bias")


def make_scheduler(spec: dict, trace=None):
    kind = spec.get("kind", "SGP")
    if kind == "FCFS":
        return FCFS()
    if kind == "PRIO":
        return PRIO()
    kw = {k: spec[k] for k in SGP_KEYS if k in spec}
    s = SGP(name=spec.get("name", "SGP"), **kw)
    if s.estimator_mode == "oracle":
        s.bind_oracle(trace)
    return s


def workload_from(d: dict) -> WorkloadParams:
    allowed = {k: d[k] for k in ("seed", "rho", "duration_s", "interactive_share", "requester_noise_sigma",
                                 "out_scale", "burst_beta", "burst_at_s", "burst_window_s") if k in d}
    return WorkloadParams(**allowed)


def run_one(trace, spec: dict, window_s: float, prefill_scale: float = 1.0, snapshots: bool = False):
    s = make_scheduler(spec, trace)
    res = simulate(trace, s, prefill_scale=prefill_scale, record_snapshots=snapshots)
    summ = summarize(res.rows, window_s)
    summ["decision_hash"] = decision_hash(res.rows)
    summ["n_events"] = res.n_events
    return res, summ, s


def explorer_run(params_json: str) -> str:
    """Called from the browser worker: generate (or replay) a trace, run FCFS and SGP on it,
    return compact JSON for rendering."""
    p = json.loads(params_json)
    wp = workload_from(p.get("workload", {}))
    trace = read_trace(p["trace_csv"], is_text=True) if p.get("trace_csv") else generate(wp)
    window_s = p.get("window_s", wp.duration_s)
    prefill_scale = p.get("prefill_scale", 1.0)
    out = {"n": len(trace), "burst": burst_stats(trace), "runs": {}}
    for label, spec in p.get("schedulers", {"FCFS": {"kind": "FCFS"}, "SGP": {"kind": "SGP"}}).items():
        res, summ, s = run_one(trace, spec, window_s, prefill_scale, snapshots=True)
        reqs = [[r["id"], r["cls"][0], r["tightness"][:1], r["gpu_id"], r["arrival_us"] // 1000,
                 r["start_us"] // 1000, r["first_token_us"] // 1000, r["finish_us"] // 1000,
                 None if r["met"] is None else int(r["met"]), r["reason"],
                 r["input_tokens"], r["output_tokens"],
                 None if r["deadline_us"] is None else r["deadline_us"] // 1000]
                for r in sorted(res.rows, key=lambda r: r["start_us"])]
        snaps = [[t // 1000, ni, nd, ex.get("relegated", 0) if ex else 0] for t, ni, nd, ex in res.snapshots]
        out["runs"][label] = {"summary": summ, "requests": reqs, "snapshots": snaps,
                              "estimator": s.est.state() if hasattr(s, "est") else None}
    return json.dumps(out)


def timing_table(n_in: int, n_out: int, prefill_scale: float = 1.0) -> str:
    return json.dumps(timing.describe(n_in, n_out, prefill_scale))
