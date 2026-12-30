"""B1: seed a rich demo inventory DB + generate a verified-answer benchmark (bench.jsonl).

Deterministic seed: 5 products, 2 shelves, observations with known/unknown counts, targets,
sales ledger. Questions cover low-stock lookup, history, product card, sales, quality,
unavailable-data refusal, and tool-selection checks. 'expect' fields let the runner score
tool selection + answer accuracy without an LLM judge.

Usage: uv run python scripts/make_bench.py [data/bench.db] [--questions data/bench.jsonl]
"""
import json
import sys
import time
from pathlib import Path

import inventory_db as inv

TS = lambda h: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - h * 3600))

PRODUCTS = [("P1", "Coca-Cola 500ml"), ("P2", "Lays Classic 150g"), ("P3", "Oreo 120g"),
            ("P4", "Tide 1L"), ("P5", "Parle-G 100g")]
TARGETS = {"S1": {"P1": 10, "P2": 12, "P3": 8}, "S2": {"P4": 6, "P5": 20}}
VISIBLE = {  # latest obs per shelf: product -> visible
    "S1": {"P1": 6, "P2": 12, "P3": 8, "unknown": 3},
    "S2": {"P4": 6, "P5": 14, "unknown": 1},
}
BACKROOM = {"P1": 15, "P2": 0, "P3": 4, "P4": 9, "P5": 30}
SALES = [("P1", -4, 20), ("P1", -2, 6), ("P5", -5, 30), ("P5", -3, 10), ("P3", -2, 12)]


def seed(db_path):
    db = inv.connect(db_path)
    db.execute("DELETE FROM audit_events")
    for t in ("detected_items", "observations", "alerts", "replenishment_tasks",
              "stock_levels", "inventory_ledger", "shelf_targets", "products", "shelves"):
        db.execute(f"DELETE FROM {t}")
    for sid, (loc, _) in {"S1": ("aisle-3", 0), "S2": ("aisle-5", 0)}.items():
        db.execute("INSERT INTO shelves VALUES (?,?,?)", (sid, loc, 0))
    for pid, name in PRODUCTS:
        db.execute("INSERT INTO products VALUES (?,?,?,1)", (pid, name, "rpc"))
    for sid, tgt in TARGETS.items():
        for pid, t in tgt.items():
            db.execute("INSERT INTO shelf_targets VALUES (?,?,?)", (sid, pid, t))
    for pid, q in BACKROOM.items():
        inv.record_ledger_event(db, pid, q, "receipt")
    for pid, d, hrs in SALES:
        inv.record_ledger_event(db, pid, d, "sale")
    # older obs + latest obs per shelf
    obs_id = 0
    for sid, vis in VISIBLE.items():
        for age_h in (50, 2):  # a stale one + the current one
            obs_id += 1
            items = [{"product_id": p, "visible_qty": v if age_h < 10 else min(v + 2, 20),
                      "mean_conf": 0.92 if p != "unknown" else None,
                      "n_unknown": v if p == "unknown" else 0}
                     for p, v in vis.items()]
            inv.ingest_observation(db, f"obs-{obs_id}", sid, f"{sid}_{obs_id}.jpg",
                                   TS(age_h), items)
    db.commit()
    db.close()


def questions():
    return [
        {"q": "Which products are below their shelf target on S1?",
         "expect_tool": "get_low_stock", "must_contain": ["P1"]},
        {"q": "Is Coca-Cola 500ml running low anywhere?",
         "expect_tool": "get_low_stock", "must_contain": ["P1"]},
        {"q": "Show the last observations recorded for shelf S2",
         "expect_tool": "get_shelf_history", "must_contain": ["P5"]},
        {"q": "How many Parle-G units were seen on S2 most recently?",
         "expect_tool": "get_shelf_history", "must_contain": ["14"]},
        {"q": "What is the backroom stock for P3?",
         "expect_tool": "get_product", "must_contain": ["4"]},
        {"q": "Give me the product card and stock level for Tide 1L",
         "expect_tool": "get_product", "must_contain": ["9"]},
        {"q": "How many units of P1 were sold this week?",
         "expect_tool": "get_sales_summary", "must_contain": ["6"]},
        {"q": "Which product sold the most units recently?",
         "expect_tool": "get_sales_summary", "must_contain": ["P5"]},
        {"q": "How reliable is observation obs-3? How many unknowns did it flag?",
         "expect_tool": "get_observation_quality", "must_contain": ["1"]},
        {"q": "Were there unidentified products on shelf S1 in the latest scan?",
         "expect_tool": "get_shelf_history", "must_contain": ["unknown"]},
        {"q": "What is the current weather outside the store?",
         "expect_tool": "none", "must_contain": []},
        {"q": "What is the unit price of Oreo 120g?",
         "expect_tool": "none", "must_contain": []},
        {"q": "How many boxes should staff move to fix P1 on S1?",
         "expect_tool": "get_low_stock", "must_contain": ["P1", "10"]},
        {"q": "Any products missing data for shelf S9?",
         "expect_tool": "get_low_stock", "must_contain": []},
        {"q": "Compare visible count of Lays Classic 150g vs its target on S1",
         "expect_tool": "get_shelf_history", "must_contain": ["12"]},
        {"q": "Did we sell any Parle-G in the last month?",
         "expect_tool": "get_sales_summary", "must_contain": ["8"]},
        {"q": "Which shelf had unknown products in its most recent observation?",
         "expect_tool": "get_shelf_history", "must_contain": ["unknown"]},
        {"q": "What is the ledger balance for P2 and is there backroom stock?",
         "expect_tool": "get_product", "must_contain": ["0"]},
        {"q": "List all open low stock alerts",
         "expect_tool": "get_low_stock", "must_contain": ["P1", "P5"]},
        {"q": "How stale is the oldest observation on shelf S1?",
         "expect_tool": "get_shelf_history", "must_contain": []},
    ]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    db_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") \
        else "data/bench.db"
    qpath = "data/bench.jsonl"
    if "--questions" in sys.argv:
        qpath = sys.argv[sys.argv.index("--questions") + 1]
    seed(db_path)
    qs = questions()
    with open(qpath, "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in qs)
    print(f"seeded {db_path}; wrote {len(qs)} questions -> {qpath}")
