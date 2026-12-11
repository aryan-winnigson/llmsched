"""Golden decision hashes on a committed trace. The browser explorer prints the same hash for
the same trace, which is how native/WASM parity is checked."""
import json
from pathlib import Path

from llmsched.api import run_one
from llmsched.trace import read_trace

ROOT = Path(__file__).resolve().parents[1]
GOLD = json.loads((ROOT / "tests" / "fixtures" / "golden_hashes.json").read_text())


def test_golden_hashes():
    tr = read_trace(str(ROOT / GOLD["trace"]))
    assert run_one(tr, {"kind": "FCFS"}, 1800)[1]["decision_hash"] == GOLD["hashes"]["FCFS"]
    assert run_one(tr, {"kind": "SGP", "r": 1}, 1800)[1]["decision_hash"] == GOLD["hashes"]["SGP_r1"]


def test_trace_roundtrip(tmp_path):
    from llmsched.trace import write_trace
    tr = read_trace(str(ROOT / GOLD["trace"]))
    p = tmp_path / "t.csv"
    write_trace(tr, str(p))
    assert read_trace(str(p)) == tr
