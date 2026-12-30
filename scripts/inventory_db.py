"""M1: inventory database + shelf-observation reconciliation (doc section 10).

SQLite backend. Hard rules from the doc:
- A shelf OBSERVATION (what the camera saw) is never a ledger transaction. Ledger stock changes
  only come from verified sales/receipts/transfers/corrections (record_ledger_event).
- Ingestion is idempotent on observation_id — re-uploading the same image must not double-count.
- Proposed transfer Q = min(max(0, target - visible), max(0, backroom)). It's a RECOMMENDATION
  (replenishment_tasks), never an automatic stock adjustment.

Usage: uv run python scripts/inventory_db.py [db_path]     # creates schema + runs selftest
"""
import json
import sqlite3
import sys
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY, name TEXT, catalog_source TEXT, is_known INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS shelves (
    shelf_id TEXT PRIMARY KEY, location TEXT, target_qty_per_product INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS shelf_targets (
    shelf_id TEXT, product_id TEXT, target_qty INTEGER,
    PRIMARY KEY (shelf_id, product_id));
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY, shelf_id TEXT, image_id TEXT, model_versions TEXT,
    captured_at TEXT, ingested_at REAL, status TEXT DEFAULT 'ok');
CREATE TABLE IF NOT EXISTS detected_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT, observation_id TEXT REFERENCES observations,
    product_id TEXT, visible_qty INTEGER, mean_conf REAL, n_unknown INTEGER);
CREATE TABLE IF NOT EXISTS inventory_ledger (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, product_id TEXT, delta INTEGER,
    reason TEXT CHECK(reason IN ('sale','receipt','transfer','correction')),
    ref TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS stock_levels (
    product_id TEXT PRIMARY KEY, backroom_qty INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT, observation_id TEXT, shelf_id TEXT,
    product_id TEXT, kind TEXT, detail TEXT, created_at REAL, resolved INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS replenishment_tasks (
    task_id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id INTEGER, product_id TEXT,
    qty INTEGER, status TEXT DEFAULT 'proposed', approved_by TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT, payload TEXT, ts REAL);
"""


def connect(db_path):
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def ingest_observation(db, observation_id, shelf_id, image_id, captured_at,
                       items, model_versions=""):
    """Idempotent: same observation_id is a no-op, returns False."""
    if db.execute("SELECT 1 FROM observations WHERE observation_id=?", (observation_id,)).fetchone():
        return False
    db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?)",
               (observation_id, shelf_id, image_id, model_versions, captured_at, time.time(), "ok"))
    for it in items:
        db.execute("INSERT INTO detected_items (observation_id, product_id, visible_qty, "
                   "mean_conf, n_unknown) VALUES (?,?,?,?,?)",
                   (observation_id, it["product_id"], it["visible_qty"],
                    it.get("mean_conf"), it.get("n_unknown", 0)))
    reconcile(db, observation_id, shelf_id, items)
    db.commit()
    return True


def reconcile(db, observation_id, shelf_id, items):
    """Compare observed vs target. Emits low_shelf alerts; never touches the ledger."""
    for it in items:
        pid, v = it["product_id"], it["visible_qty"]
        if pid == "unknown":
            db.execute("INSERT INTO alerts (observation_id, shelf_id, product_id, kind, detail, "
                       "created_at) VALUES (?,?,?,?,?,?)",
                       (observation_id, shelf_id, pid, "unknown_product",
                        json.dumps({"visible": v}), time.time()))
            continue
        t = db.execute("SELECT target_qty FROM shelf_targets WHERE shelf_id=? AND product_id=?",
                       (shelf_id, pid)).fetchone()
        if t and v < t["target_qty"]:
            db.execute("INSERT INTO alerts (observation_id, shelf_id, product_id, kind, detail, "
                       "created_at) VALUES (?,?,?,?,?,?)",
                       (observation_id, shelf_id, pid, "low_shelf",
                        json.dumps({"visible": v, "target": t["target_qty"]}), time.time()))


def propose_transfer(db, alert_id):
    """Q_transfer = min(max(0, T - V), max(0, B)) -> a proposed task, not a stock change."""
    a = db.execute("SELECT * FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
    if not a or a["kind"] != "low_shelf":
        return None
    d = json.loads(a["detail"])
    need = max(0, d["target"] - d["visible"])
    b = db.execute("SELECT backroom_qty FROM stock_levels WHERE product_id=?",
                   (a["product_id"],)).fetchone()
    qty = min(need, max(0, b["backroom_qty"] if b else 0))
    cur = db.execute("INSERT INTO replenishment_tasks (alert_id, product_id, qty, status, "
                     "created_at) VALUES (?,?,?,?,?)", (alert_id, a["product_id"], qty,
                     "proposed" if qty else "no_stock", time.time()))
    db.commit()
    return {"task_id": cur.lastrowid, "product_id": a["product_id"], "qty": qty}


def record_ledger_event(db, product_id, delta, reason, ref=""):
    db.execute("INSERT INTO inventory_ledger (product_id, delta, reason, ref, ts) "
               "VALUES (?,?,?,?,?)", (product_id, delta, reason, ref, time.time()))
    db.execute("""INSERT INTO stock_levels (product_id, backroom_qty) VALUES (?,?)
                  ON CONFLICT(product_id) DO UPDATE
                  SET backroom_qty=backroom_qty+excluded.backroom_qty""",
               (product_id, delta))
    db.commit()


def selftest(db_path=":memory:"):
    db = connect(db_path)
    db.execute("INSERT INTO shelves VALUES ('S1','aisle-3',0)")
    db.execute("INSERT INTO shelf_targets VALUES ('S1','P1',10)")
    record_ledger_event(db, "P1", 5, "receipt")

    items = [{"product_id": "P1", "visible_qty": 6, "mean_conf": 0.9},
             {"product_id": "unknown", "visible_qty": 3, "n_unknown": 3}]
    assert ingest_observation(db, "obs-1", "S1", "img1.jpg", "2026-12-31T10:00", items)
    assert not ingest_observation(db, "obs-1", "S1", "img1.jpg", "2026-12-31T10:00", items)
    assert db.execute("SELECT COUNT(*) c FROM alerts").fetchone()["c"] == 2  # low + unknown

    alert = db.execute("SELECT alert_id FROM alerts WHERE kind='low_shelf'").fetchone()
    p = propose_transfer(db, alert["alert_id"])
    assert p == {"task_id": 1, "product_id": "P1", "qty": 4}  # min(10-6, 5)

    # ledger untouched by observation/proposal
    assert db.execute("SELECT backroom_qty FROM stock_levels WHERE product_id='P1'"
                      ).fetchone()["backroom_qty"] == 5
    # stale/contradictory: second observation showing fuller shelf still proposes from its own data
    items2 = [{"product_id": "P1", "visible_qty": 10}]
    ingest_observation(db, "obs-2", "S1", "img2.jpg", "2026-12-31T11:00", items2)
    assert db.execute("SELECT COUNT(*) c FROM alerts WHERE kind='low_shelf'"
                      ).fetchone()["c"] == 1
    print("inventory_db selftest OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        connect(sys.argv[1] if len(sys.argv) > 1 else "data/inventory.db")
        selftest()
        print("schema created")
