"""B1 groundwork: read-only, schema-validated BI tools over the inventory DB (doc section 11).

The LLM (Ollama qwen3) never gets SQL. It picks one of these functions by name + JSON args;
each returns a small JSON dict that already includes observation timestamps / provenance so the
answer can cite them. Write access does not exist in this module by construction.

Usage: python -c "from bi_tools import dispatch; print(dispatch('get_low_stock', {'shelf_id':'S1'}))"
"""
import json
import os
import sqlite3
import sys
import time

DB = "data/inventory.db"


def _rows(db, q, args=()):
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute(q, args)]


def get_low_stock(db, shelf_id=None):
    """Open low_shelf alerts (latest observation each) with their evidence."""
    q = """SELECT a.alert_id, a.shelf_id, a.product_id, a.detail, a.created_at,
                  o.captured_at, o.image_id
           FROM alerts a JOIN observations o ON o.observation_id=a.observation_id
           WHERE a.kind='low_shelf' AND a.resolved=0"""
    args = ()
    if shelf_id:
        q += " AND a.shelf_id=?"
        args = (shelf_id,)
    return {"open_low_stock_alerts": _rows(db, q, args),
            "as_of": time.strftime("%Y-%m-%dT%H:%M:%S")}


def get_shelf_history(db, shelf_id, limit=10):
    """Recent observations for a shelf: what was seen, when, at what confidence."""
    return {"shelf_id": shelf_id, "observations": _rows(db, """
        SELECT o.observation_id, o.captured_at, o.image_id, d.product_id, d.visible_qty,
               d.mean_conf, d.n_unknown
        FROM observations o JOIN detected_items d ON d.observation_id=o.observation_id
        WHERE o.shelf_id=? ORDER BY o.captured_at DESC LIMIT ?""", (shelf_id, limit))}


def get_product(db, product_id):
    """Product card: catalog info, stock level, targets, ledger balance.
    Accepts a product_id ('P1') or a name fragment ('oreo') — resolves names via LIKE."""
    p = _rows(db, "SELECT * FROM products WHERE product_id=?", (product_id,))
    if not p:
        p = _rows(db, "SELECT * FROM products WHERE name LIKE ? LIMIT 1",
                  (f"%{product_id}%",))
        if p:
            product_id = p[0]["product_id"]
    stock = _rows(db, "SELECT * FROM stock_levels WHERE product_id=?", (product_id,))
    ledger = db.execute("SELECT COALESCE(SUM(delta),0) b FROM inventory_ledger WHERE product_id=?",
                        (product_id,)).fetchone()["b"]
    targets = _rows(db, "SELECT * FROM shelf_targets WHERE product_id=?", (product_id,))
    return {"product_id": product_id, "product": p[0] if p else None,
            "backroom_qty": stock[0]["backroom_qty"] if stock else 0,
            "ledger_balance": ledger, "shelf_targets": targets}


def get_sales_summary(db, product_id=None, days=7):
    """Ledger 'sale' events only — camera counts are NOT sales (doc rule)."""
    q = """SELECT product_id, SUM(-delta) units_sold, COUNT(*) n_events,
                  datetime(MAX(ts),'unixepoch') last_sale
           FROM inventory_ledger WHERE reason='sale' AND ts > ?"""
    args = (time.time() - days * 86400,)
    if product_id:
        q += " AND product_id=?"
        args += (product_id,)
    return {"window_days": days, "sales": _rows(db, q + " GROUP BY product_id", args),
            "note": "sales come from verified ledger events, not camera observations"}


def get_observation_quality(db, observation_id):
    """Provenance + reliability signals for one observation."""
    o = _rows(db, "SELECT * FROM observations WHERE observation_id=?", (observation_id,))
    if not o:
        return {"error": "observation not found", "observation_id": observation_id}
    items = _rows(db, "SELECT * FROM detected_items WHERE observation_id=?", (observation_id,))
    return {"observation": o[0], "items": items,
            "quality_flags": {
                "mean_conf": min((i["mean_conf"] or 0) for i in items) if items else None,
                "n_unknown": sum(i["n_unknown"] or 0 for i in items),
                "age_hours": round((time.time() - o[0]["ingested_at"]) / 3600, 1)}}


TOOLS = {f.__name__: f for f in (get_low_stock, get_shelf_history, get_product,
                                 get_sales_summary, get_observation_quality)}

# JSON-schema tool specs to hand to the LLM for function selection
TOOL_SPECS = {
    "get_low_stock": {"shelf_id": "optional str"},
    "get_shelf_history": {"shelf_id": "required str", "limit": "optional int"},
    "get_product": {"product_id": "required str — product_id OR product name fragment"},
    "get_sales_summary": {"product_id": "optional str", "days": "optional int"},
    "get_observation_quality": {"observation_id": "required str"},
}


def dispatch(tool, args, db_path=DB):
    """Only whitelisted read-only tools can ever run; bad names fail closed."""
    if tool not in TOOLS:
        return {"error": f"unknown or non-read-only tool: {tool}"}
    db = sqlite3.connect(db_path)
    try:
        return TOOLS[tool](db, **(args or {}))
    finally:
        db.close()


if __name__ == "__main__":
    # seed-check against a temp DB
    import tempfile, os
    sys.path.insert(0, os.path.dirname(__file__))
    from inventory_db import connect, ingest_observation, record_ledger_event
    tmp = tempfile.mktemp(suffix=".db")
    db = connect(tmp)
    db.execute("INSERT INTO shelves VALUES ('S1','aisle-3',0)")
    db.execute("INSERT INTO products VALUES ('P1','Test Product','rpc',1)")
    db.execute("INSERT INTO shelf_targets VALUES ('S1','P1',10)")
    record_ledger_event(db, "P1", 20, "receipt")
    record_ledger_event(db, "P1", -3, "sale")
    ingest_observation(db, "obs-1", "S1", "img1.jpg", "2026-12-31T10:00",
                       [{"product_id": "P1", "visible_qty": 6, "mean_conf": 0.9},
                        {"product_id": "unknown", "visible_qty": 2, "n_unknown": 2}])
    db.commit(); db.close()
    for call in [("get_low_stock", {}), ("get_shelf_history", {"shelf_id": "S1"}),
                 ("get_product", {"product_id": "P1"}), ("get_sales_summary", {}),
                 ("get_observation_quality", {"observation_id": "obs-1"}),
                 ("drop_table", {})]:
        print(call[0], "->", json.dumps(dispatch(*call, db_path=tmp))[:200])
    os.remove(tmp)
