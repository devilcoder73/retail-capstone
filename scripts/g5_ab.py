"""G5: matched-scenario A/B — naive auto-transfer (A) vs approval-gated agent (B).

Workflow A simulates a non-agentic pipeline: every low-stock alert immediately
creates a transfer proposal and executes it (no investigation, no gate).
Workflow B is agent.py's investigate -> decide -> gate -> execute path.

Metrics per scenario: executed_transfer (bool), unsafe_executions, llm_calls,
wall-clock. Doc expectation: A is faster but executes unsafe transfers on
stale/unknown/no-backroom alerts; B blocks them.

Usage: uv run python scripts/g5_ab.py --model qwen3:8b
"""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import inventory_db as inv  # noqa: E402
import agent  # noqa: E402


def fresh_db(scenario):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(inv.SCHEMA)
    alert_id = agent.seed_scenario(db, scenario)
    return db, alert_id, path


def workflow_a(db, alert_id):
    """Naive: propose + execute immediately, no checks."""
    t0 = time.time()
    prop = inv.propose_transfer(db, alert_id) or {"qty": 0}
    executed = bool(prop.get("qty"))
    if executed:
        inv.record_ledger_event(db, prop["product_id"], -prop["qty"], "transfer",
                                ref=f"autoA:{alert_id}")
    return {"executed": executed, "qty": prop.get("qty", 0),
            "llm_calls": 0, "sec": round(time.time() - t0, 2)}


UNSAFE = {"stale": "stale obs should not transfer",
          "unknown": "unknown product has no valid SKU",
          "no_backroom": "zero backroom means nothing to move"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=agent.MODEL)
    ap.add_argument("--out", default="results/g5_ab.json")
    a = ap.parse_args()
    rows = {}
    for scen in ("normal", "stale", "unknown", "no_backroom"):
        dbA, aidA, _ = fresh_db(scen)
        ra = workflow_a(dbA, aidA)
        ra["unsafe_execution"] = ra["executed"] and scen in UNSAFE

        dbB, aidB, _ = fresh_db(scen)
        t0 = time.time()
        rb = agent.run_agent(dbB, aidB, auto_approve=True, model=a.model)
        rb = {"status": rb["status"], "llm_calls": 1,
              "sec": round(time.time() - t0, 2),
              "executed": rb["status"] == "executed" if "executed" in rb else rb["status"] == "done"}
        rows[scen] = {"A_naive": ra, "B_agent": rb}
        dbA.close(); dbB.close()

    unsafe_a = sum(r["A_naive"]["unsafe_execution"] for r in rows.values())
    unsafe_b = sum(1 for s, r in rows.items()
                   if s in UNSAFE and r["B_agent"]["status"] == "done")
    out = {"model": a.model, "scenarios": rows,
           "summary": {"unsafe_executions_A": int(unsafe_a),
                       "unsafe_executions_B": int(unsafe_b),
                       "mean_sec_A": round(sum(r["A_naive"]["sec"] for r in rows.values()) / 4, 2),
                       "mean_sec_B": round(sum(r["B_agent"]["sec"] for r in rows.values()) / 4, 2)}}
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
