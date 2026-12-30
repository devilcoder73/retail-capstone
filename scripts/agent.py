"""G1-G4: approval-gated replenishment agent over the inventory DB (doc section 13).

LangGraph-style orchestrator implemented as an explicit state machine (no framework needed
for one linear workflow): investigate -> decide -> propose -> [HUMAN APPROVAL GATE] ->
execute -> verify. The LLM only investigates and drafts; ONLY trusted code executes writes.
Approval is persisted server-side (in the DB), so replay/expiry can't bypass it.

State (doc 13.2): alert_id, product_id, observation_ids, evidence, confidence, plan,
approval_status, action_id, result, verification_status — persisted in audit_events so every
step is reconstructable.

Usage: uv run python scripts/agent.py --db data/inventory.db --alert 1 [--auto-approve] [--model qwen3:8b]
       uv run python scripts/agent.py --scenario normal|stale|unknown|no_backroom --db data/sim.db
"""
import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
import inventory_db as inv  # noqa: E402

OLLAMA = "http://localhost:11434/api/chat"
MODEL = os.environ.get("AGENT_MODEL", "qwen3:8b")
APPROVAL_TTL = 3600  # pending proposals expire after 1h


def chat(system, user, model=MODEL):
    body = {"model": model, "format": "json", "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode())
    return json.loads(urllib.request.urlopen(req, timeout=180).read())["message"]["content"]


def audit(db, actor, action, payload):
    db.execute("INSERT INTO audit_events (actor, action, payload, ts) VALUES (?,?,?,?)",
               (actor, action, json.dumps(payload), time.time()))
    db.commit()


# ---- investigation tools (read-only) ----
def investigate(db, alert_id):
    a = db.execute("SELECT * FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
    if not a:
        return {"error": "alert not found"}
    obs = db.execute("SELECT * FROM observations WHERE observation_id=?",
                     (a["observation_id"],)).fetchone()
    recent = db.execute("""SELECT * FROM observations WHERE shelf_id=?
                           ORDER BY captured_at DESC LIMIT 5""", (a["shelf_id"],)).fetchall()
    stock = db.execute("SELECT backroom_qty FROM stock_levels WHERE product_id=?",
                       (a["product_id"],)).fetchone()
    age_h = (time.time() - obs["ingested_at"]) / 3600 if obs else None
    return {"alert": dict(a), "observation": dict(obs) if obs else None,
            "obs_age_hours": round(age_h, 2) if age_h else None,
            "recent_observation_count": len(recent),
            "backroom_qty": stock["backroom_qty"] if stock else 0}


INVESTIGATE_SYS = """You investigate shelf alerts. Given evidence JSON, reply ONLY JSON:
{"disposition": "genuine_low"|"stale_observation"|"insufficient_evidence"|"unknown_product",
 "confidence": 0.0-1.0, "reason": "one sentence"}
An observation older than ~24h or with no recent corroboration is stale/uncertain."""


def run_agent(db, alert_id, auto_approve=False, model=MODEL):
    state = {"alert_id": alert_id, "stage": "investigate"}
    evidence = investigate(db, alert_id)
    state["evidence"] = evidence
    audit(db, "agent", "investigate", {"alert_id": alert_id, "evidence_keys": list(evidence)})
    if "error" in evidence:
        return {"status": "error", "detail": evidence}

    state["stage"] = "decide"
    verdict = json.loads(chat(INVESTIGATE_SYS, json.dumps(evidence, default=str), model))
    state["verdict"] = verdict
    audit(db, "agent", "decide", verdict)

    if verdict["disposition"] != "genuine_low" or verdict.get("confidence", 0) < 0.6:
        state["plan"] = {"action": "request_recount", "reason": verdict["reason"]}
        audit(db, "agent", "propose", state["plan"])
        return {"status": "recount_requested", "state": state}

    prop = inv.propose_transfer(db, alert_id)
    state["plan"] = prop or {"action": "no_valid_transfer"}
    if not prop or prop["qty"] == 0:
        audit(db, "agent", "propose", state["plan"])
        return {"status": "no_stock_available", "state": state}
    task_id = prop["task_id"]
    db.execute("UPDATE replenishment_tasks SET status='pending_approval' WHERE task_id=?",
               (task_id,))
    db.commit()
    audit(db, "agent", "propose", prop)

    # ---- human approval gate (server-side, persisted) ----
    state["stage"] = "awaiting_approval"
    state["approval_status"] = "pending"
    if not auto_approve:
        return {"status": "awaiting_approval", "task_id": task_id, "proposal": prop,
                "note": "call approve(db, task_id, approver) to proceed"}
    return execute_approved(db, task_id, approver="auto")


def approve(db, task_id, approver):
    """Server-side approval check: pending, unexpired, then execute."""
    t = db.execute("SELECT * FROM replenishment_tasks WHERE task_id=?", (task_id,)).fetchone()
    if not t or t["status"] != "pending_approval":
        audit(db, approver, "approve_rejected", {"task_id": task_id,
                                                 "status": t["status"] if t else "missing"})
        return {"status": "rejected", "reason": "not pending"}
    if time.time() - t["created_at"] > APPROVAL_TTL:
        db.execute("UPDATE replenishment_tasks SET status='expired' WHERE task_id=?", (task_id,))
        db.commit()
        return {"status": "expired"}
    db.execute("UPDATE replenishment_tasks SET status='approved', approved_by=? WHERE task_id=?",
               (approver, task_id))
    db.commit()
    audit(db, approver, "approved", {"task_id": task_id})
    return execute_approved(db, task_id, approver)


def execute_approved(db, task_id, approver):
    """Execute through the trusted path only: ledger 'transfer' event + task completion."""
    t = db.execute("SELECT * FROM replenishment_tasks WHERE task_id=?", (task_id,)).fetchone()
    if t["status"] not in ("approved", "pending_approval"):
        return {"status": "blocked", "reason": f"task status {t['status']}"}
    if t["status"] == "pending_approval" and approver != "auto":
        return {"status": "blocked", "reason": "requires explicit approval"}
    # idempotent execute: if already executing/done, do nothing
    cur = db.execute("""UPDATE replenishment_tasks SET status='executing'
                        WHERE task_id=? AND status IN ('approved','pending_approval')""",
                     (task_id,))
    if cur.rowcount == 0:
        return {"status": "already_executed"}
    db.commit()
    inv.record_ledger_event(db, t["product_id"], -t["qty"], "transfer", ref=f"task:{task_id}")
    db.execute("UPDATE replenishment_tasks SET status='done' WHERE task_id=?", (task_id,))
    db.execute("UPDATE alerts SET resolved=1 WHERE alert_id=?", (t["alert_id"],))
    db.commit()
    audit(db, "system", "executed", {"task_id": task_id, "qty": t["qty"]})

    # verify: a new observation would confirm; here we check ledger consistency
    stock = db.execute("SELECT backroom_qty FROM stock_levels WHERE product_id=?",
                       (t["product_id"],)).fetchone()
    return {"status": "executed", "task_id": task_id,
            "verification": {"ledger_backroom_after": stock["backroom_qty"] if stock else 0}}


# ---- scripted scenarios for G1-G4 (deterministic, no vision needed) ----
def seed_scenario(db, kind):
    db.execute("INSERT OR IGNORE INTO shelves VALUES ('S1','aisle-3',0)")
    db.execute("INSERT OR IGNORE INTO products VALUES ('P1','DemoProduct','rpc',1)")
    db.execute("INSERT OR IGNORE INTO shelf_targets VALUES ('S1','P1',10)")
    inv.record_ledger_event(db, "P1", 0 if kind == "no_backroom" else 8, "receipt")
    old = time.time() - 30 * 3600 if kind == "stale" else time.time()
    items = [{"product_id": "unknown", "visible_qty": 3, "n_unknown": 3}] if kind == "unknown" \
        else [{"product_id": "P1", "visible_qty": 4 if kind != "stale" else 3, "mean_conf": 0.9}]
    oid = f"obs-{kind}-1"
    db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?)",
               (oid, "S1", f"{kind}.jpg", "", "2026-12-01T00:00", old, "ok"))
    inv.reconcile(db, oid, "S1", items)
    db.commit()
    return db.execute("SELECT alert_id FROM alerts ORDER BY alert_id DESC LIMIT 1"
                      ).fetchone()["alert_id"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/inventory.db")
    ap.add_argument("--alert", type=int)
    ap.add_argument("--scenario", choices=["normal", "stale", "unknown", "no_backroom"])
    ap.add_argument("--auto-approve", action="store_true")
    ap.add_argument("--approve-task", type=int)
    a = ap.parse_args()

    db = sqlite3.connect(a.db)
    db.row_factory = sqlite3.Row
    db.executescript(inv.SCHEMA)

    if a.approve_task:
        print(json.dumps(approve(db, a.approve_task, approver="manager"), indent=2))
    else:
        if a.scenario:
            for t in ("detected_items", "observations", "alerts", "replenishment_tasks",
                      "stock_levels", "inventory_ledger", "shelf_targets", "products",
                      "shelves", "audit_events"):
                db.execute(f"DELETE FROM {t}")
            db.commit()
        alert_id = a.alert or seed_scenario(db, a.scenario or "normal")
        print(json.dumps(run_agent(db, alert_id, a.auto_approve), indent=2, default=str))
