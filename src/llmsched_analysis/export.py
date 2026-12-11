"""Export aggregated multi-seed results for the explorer's "Is it robust?" section, and
package the stdlib core as explorer/llmsched.zip for Pyodide."""
from __future__ import annotations

import json
import os
import zipfile

import pandas as pd

from .stats import agg


def export_sweep(out="explorer/data/sweep.json"):
    df = pd.read_csv("results/runs.csv")
    h = df[df.suite == "headline"]
    a = agg(h, ["met_pct", "ttft_p95", "ttft_p50", "met_pct_tight", "busy_usd"])
    steady = a[a.scenario == "steady"].sort_values("rho")
    burst = a[a.scenario == "burst"].sort_values("beta")
    s = df[df.suite == "sensitivity"]
    sens = agg(s, ["met_pct", "ttft_p95"])
    payload = {
        "seeds": sorted(df.seed.unique().tolist()),
        "steady": steady[["rho", "scheduler", "met_pct", "met_pct_ci", "ttft_p95", "ttft_p95_ci", "ttft_p50"]].to_dict("records"),
        "burst": burst[["beta", "scheduler", "met_pct", "met_pct_ci", "ttft_p95", "ttft_p95_ci"]].to_dict("records"),
        "sensitivity": sens[["scenario", "beta", "scheduler", "met_pct", "met_pct_ci", "ttft_p95", "ttft_p95_ci"]]
        .fillna({"beta": 0}).to_dict("records"),
        "criteria": json.load(open("results/criteria.json")),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(payload, open(out, "w"), default=float)
    print(f"wrote {out}")


def package_core(out="explorer/llmsched.zip"):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk("src/llmsched"):
            for f in sorted(files):
                if f.endswith(".py"):
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, "src"))
    print(f"wrote {out}")


if __name__ == "__main__":
    export_sweep()
    package_core()
