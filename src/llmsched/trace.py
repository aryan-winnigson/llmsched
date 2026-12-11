"""Trace (input) and log (output) files. CSV, stdlib only.

Every experiment replays a trace file, so "same input for both schedulers" holds by
construction and real logs can be replayed the same way as synthetic ones.
"""
from __future__ import annotations

import csv
import hashlib
import io

from .model import Request

TRACE_COLUMNS = ["id", "arrival_us", "cls", "agent_type", "input_tokens", "output_tokens",
                 "deadline_us", "tightness", "requester_estimate_s", "actual_feasible"]


def write_trace(reqs: list[Request], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TRACE_COLUMNS)
        for r in reqs:
            w.writerow([r.id, r.arrival_us, r.cls, r.agent_type, r.input_tokens, r.output_tokens,
                        "" if r.deadline_us is None else r.deadline_us, r.tightness,
                        f"{r.requester_estimate_s:.6f}", int(r.actual_feasible)])


def read_trace(path_or_text: str, is_text: bool = False) -> list[Request]:
    f = io.StringIO(path_or_text) if is_text else open(path_or_text, newline="")
    with f:
        out = []
        for row in csv.DictReader(f):
            out.append(Request(
                id=int(row["id"]), arrival_us=int(row["arrival_us"]), cls=row["cls"],
                agent_type=row["agent_type"], input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                deadline_us=int(row["deadline_us"]) if row["deadline_us"] else None,
                tightness=row["tightness"], requester_estimate_s=float(row["requester_estimate_s"]),
                actual_feasible=bool(int(row["actual_feasible"]))))
    return out


LOG_COLUMNS = ["id", "cls", "agent_type", "tightness", "input_tokens", "output_tokens",
               "arrival_us", "deadline_us", "start_us", "first_token_us", "finish_us", "gpu_id",
               "gpu_type", "ttft_s", "met", "lateness_s", "busy_cost_usd", "actual_feasible",
               "pred_p50", "pred_p90", "reason"]


def write_log(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def decision_hash(rows: list[dict]) -> str:
    """Hash of the scheduling decisions only (ids, GPUs, integer-microsecond times).

    Floats from estimators are excluded so a 1-ULP libm difference between native and WASM
    cannot produce a false parity failure; if decisions differ, this hash differs.
    """
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(f"{r['id']},{r['gpu_id']},{r['start_us']},{r['finish_us']}\n".encode())
    return h.hexdigest()[:16]
