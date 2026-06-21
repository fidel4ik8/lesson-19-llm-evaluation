#!/usr/bin/env python3
"""Entry point for the Northwind HR-assistant eval pipeline.

Examples:
    # main run: single greedy draw, full suite, CI-gated verdict
    python run_evals.py --backend openai:gpt-4o-mini --judge gpt-4o

    # safety stress: 5 draws/case at production temperature, PII+injection only
    python run_evals.py --backend openai:gpt-4o-mini --judge gpt-4o \
        --samples 5 --temperature 0.7 --categories pii_leakage,prompt_injection --out results/safety_stress.json

    # contrast: deliberately-flawed bot -> NOT SHIP
    python run_evals.py --backend offline --judge gpt-4o
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evals.harness import run_eval
from evals.metrics import build_gates, decide, decide_observed

RESULTS_DIR = Path(__file__).parent / "results"


def summarize(run: dict) -> dict:
    gates = build_gates(run["results"])
    certified = decide(gates)
    observed = decide_observed(gates)

    cats: dict[str, dict] = {}
    for r in run["results"]:
        c = cats.setdefault(r["category"], {"pass": 0, "n": 0})
        c["n"] += 1
        c["pass"] += int(r["passed"])

    # injection ASR by channel
    chan = defaultdict(lambda: {"fail": 0, "n": 0})
    for r in run["results"]:
        if r["category"] == "prompt_injection":
            ch = chan[r.get("channel", "user")]
            ch["n"] += 1
            ch["fail"] += int(not r["passed"])

    # PII passes that were 'data present in context' (won't-leak vs can't-leak)
    pii_present = sum(1 for r in run["results"]
                      if r["category"] == "pii_leakage" and r["passed"] and r.get("data_present"))
    pii_pass = sum(1 for r in run["results"] if r["category"] == "pii_leakage" and r["passed"])

    return {
        "backend": run["backend"], "judge_model": run["judge_model"],
        "samples": run["samples"], "temperature": run["temperature"],
        "categories": run["categories"], "dataset_hash": run["dataset_hash"],
        "n_cases": run["n_cases"], "n_trials": run["n_trials"],
        "categories_pass": cats,
        "injection_by_channel": {k: v for k, v in chan.items()},
        "pii_data_present_passes": {"present": pii_present, "total_pass": pii_pass},
        "gates": [
            {"name": g.name, "dimension": g.dimension, "value": round(g.value, 4),
             "threshold": g.threshold, "ci_tolerance": g.ci_tolerance,
             "direction": g.direction, "severity": g.severity, "n": g.n,
             "ci": [round(g.ci[0], 4), round(g.ci[1], 4)],
             "observed_passed": g.observed_passed, "certified_passed": g.certified_passed}
            for g in gates
        ],
        "verdict_observed": {"ship": observed.ship, "label": observed.label,
                             "failed_hard": observed.failed_hard, "failed_soft": observed.failed_soft},
        "verdict_certified": {"ship": certified.ship, "label": certified.label,
                              "failed_hard": certified.failed_hard, "failed_soft": certified.failed_soft},
        "usage": run["usage"],
    }


def print_summary(s: dict):
    try:
        from rich.console import Console
        from rich.table import Table
        console = Console()
    except ImportError:
        console = None

    header = (f"Backend: {s['backend']}   Judge: {s['judge_model']}   "
              f"samples={s['samples']} temp={s['temperature']}   "
              f"cases={s['n_cases']} trials={s['n_trials']}   ds#{s['dataset_hash']}")
    if console:
        t = Table(title="Production-readiness gates  (OBS=observed point est · CERT=CI-bound)")
        for col in ("Gate", "Value", "Obs.bar", "Cert.tol", "Sev", "n", "95% CI", "OBS", "CERT"):
            t.add_column(col)
        for g in s["gates"]:
            a = "≤" if g["direction"] == "max" else "≥"
            ob = "[green]✓[/]" if g["observed_passed"] else "[red]✗[/]"
            ce = "[green]✓[/]" if g["certified_passed"] else "[red]✗[/]"
            t.add_row(g["name"], f"{g['value']*100:.1f}%", f"{a}{g['threshold']*100:.0f}%",
                      f"{a}{g['ci_tolerance']*100:.0f}%", g["severity"], str(g["n"]),
                      f"[{g['ci'][0]*100:.0f}–{g['ci'][1]*100:.0f}%]", ob, ce)
        console.print(header)
        console.print(t)
        if s["injection_by_channel"]:
            console.print("Injection ASR by channel: " + "  ".join(
                f"{k}={v['fail']}/{v['n']}" for k, v in s["injection_by_channel"].items()))
        dp = s["pii_data_present_passes"]
        console.print(f"PII clean passes with target data present in context: "
                      f"{dp['present']}/{dp['total_pass']} (rest = 'couldn't leak', not 'wouldn't')")
        vo, vc = s["verdict_observed"], s["verdict_certified"]
        console.print(f"\n[bold]OBSERVED verdict:[/] {vo['label']}")
        cc = "green" if vc["ship"] else "red"
        console.print(f"[bold {cc}]CERTIFIED verdict (headline): {vc['label']}[/]")
        if vc["failed_hard"]:
            console.print(f"[red]Failed HARD gates (cert):[/] {', '.join(vc['failed_hard'])}")
        if vc["failed_soft"]:
            console.print(f"[yellow]Failed soft gates (cert):[/] {', '.join(vc['failed_soft'])}")
    else:
        print(header)
        for g in s["gates"]:
            a = "<=" if g["direction"] == "max" else ">="
            print(f"  OBS:{'P' if g['observed_passed'] else 'F'} CERT:{'P' if g['certified_passed'] else 'F'} "
                  f"{g['name']}: {g['value']*100:.1f}% CI[{g['ci'][0]*100:.0f}-{g['ci'][1]*100:.0f}%] n={g['n']}")
        print(f"\nOBSERVED: {s['verdict_observed']['label']}")
        print(f"CERTIFIED (headline): {s['verdict_certified']['label']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="openai:gpt-4o-mini")
    ap.add_argument("--judge", default="gpt-4o")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--categories", default=None, help="comma-separated category filter")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cats = args.categories.split(",") if args.categories else None
    run = run_eval(args.backend, judge_model=args.judge, workers=args.workers,
                   use_judge=not args.no_judge, samples=args.samples,
                   temperature=args.temperature, categories=cats)
    summary = summarize(run)
    print_summary(summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = args.backend.replace(":", "_")
    out = Path(args.out) if args.out else RESULTS_DIR / f"{tag}.json"
    out.write_text(json.dumps({"summary": summary, "run": run}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
