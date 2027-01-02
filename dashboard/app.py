"""Streamlit demo — doc section 17. Workflows A (non-agentic) and B (agentic).

Run: uv run streamlit run dashboard/app.py
Needs: detector weights (runs/*/weights/best.pt), optional emb catalog npz or resnet ckpt,
inventory DB (data/inventory.db). All write paths go through the agent approval gate.
"""
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import agent as ag  # noqa: E402
import inventory_db as inv  # noqa: E402
from ollama_bi import answer as bi_answer  # noqa: E402
from pipeline import detect, recognize_clip, recognize_resnet  # noqa: E402

DB = ROOT / "data/inventory.db"
WEIGHTS = sorted(ROOT.glob("runs/**/weights/best.pt"))
CATALOGS = sorted(ROOT.glob("data/rpc/emb/*_cat.npz"))

st.set_page_config(layout="wide", page_title="Retail Inventory Intelligence")
st.sidebar.title("Controls")
workflow = st.sidebar.radio("Workflow", ["A (non-agentic)", "B (agentic)"])
det = st.sidebar.selectbox("Detector", WEIGHTS, format_func=lambda p: p.parent.parent.name)
rec_choice = st.sidebar.selectbox(
    "Recognizer", ["none"] + [p.name for p in CATALOGS] +
    (["resnet50"] if (ROOT / "runs/resnet50/best.pt").exists() else []))
topk = st.sidebar.slider("top-k candidates shown", 1, 5, 3)
thresh = st.sidebar.slider("unknown reject threshold", 0.0, 0.9, 0.3, 0.05)
shelf = st.sidebar.text_input("shelf_id", "S1")


def db():
    d = sqlite3.connect(DB)
    d.row_factory = sqlite3.Row
    d.executescript(inv.SCHEMA)
    return d


def run_pipeline(img_path):
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    img, boxes, confs = detect(det, img_path, device)
    crops = [img[int(y1):int(y2), int(x1):int(x2)] for x1, y1, x2, y2 in boxes
             if y2 - y1 > 4 and x2 - x1 > 4]
    if rec_choice == "resnet50":
        preds = recognize_resnet(ROOT / "runs/resnet50/best.pt", crops, device)
    elif rec_choice != "none":
        preds = recognize_clip(ROOT / "data/rpc/emb" / rec_choice, crops, device)
    else:
        preds = [(-1, 0.0)] * len(crops)
    items, counts, n_unk = [], {}, 0
    for box, cf, (cls, sim) in zip(boxes.tolist(), confs.tolist(), preds):
        pid = str(cls) if sim >= thresh else "unknown"
        n_unk += pid == "unknown"
        counts[pid] = counts.get(pid, 0) + 1
        items.append({"box": box, "product": pid, "det_conf": float(cf), "sim": float(sim)})
    return img, items, counts, n_unk


def overlay(img, items):
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    for it in items:
        x1, y1, x2, y2 = it["box"]
        c = "red" if it["product"] == "unknown" else "lime"
        dr.rectangle([x1, y1, x2, y2], outline=c, width=2)
        dr.text((x1, y1 - 10), f"{it['product']} {it['sim']:.2f}", fill=c)
    return im


left, right = st.columns([3, 2])

with left:
    st.subheader("Shelf observation")
    up = st.file_uploader("shelf image", type=["jpg", "jpeg", "png"])
    if up:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as t:
            t.write(up.read())
            path = t.name
        if st.button("Run pipeline"):
            img, items, counts, n_unk = run_pipeline(path)
            st.session_state.update(img=img, items=items, counts=counts, n_unk=n_unk,
                                    img_path=path)
        if "img" in st.session_state:
            st.image(overlay(st.session_state["img"], st.session_state["items"]),
                     caption=f"{len(st.session_state['items'])} detections")
            st.json(st.session_state["counts"])
            obs_id = f"ui-{int(time.time())}"
            if st.button("Ingest observation", key="ingest"):
                d = db()
                di = [{"product_id": p, "visible_qty": q, "mean_conf": 0.9,
                       "n_unknown": st.session_state["n_unk"] if p == "unknown" else 0}
                      for p, q in st.session_state["counts"].items()]
                ok = inv.ingest_observation(d, obs_id, shelf, st.session_state["img_path"],
                                            time.strftime("%Y-%m-%dT%H:%M:%S"), di)
                st.success(f"ingested {obs_id}" if ok else "duplicate — skipped")
                d.close()

with right:
    st.subheader("Inventory")
    d = db()
    alerts = d.execute("SELECT * FROM alerts WHERE resolved=0").fetchall()
    st.metric("open alerts", len(alerts))
    for a in alerts[:10]:
        st.caption(f"#{a['alert_id']} {a['kind']} {a['product_id']} @ {a['shelf_id']} — {a['detail']}")

    if workflow.startswith("B"):
        st.subheader("Approval queue")
        pend = d.execute("SELECT * FROM replenishment_tasks WHERE status='pending_approval'"
                         ).fetchall()
        for t in pend:
            c1, c2 = st.columns(2)
            if c1.button(f"approve task {t['task_id']} ({t['product_id']} x{t['qty']})",
                         key=f"ap{t['task_id']}"):
                st.write(ag.approve(d, t["task_id"], "manager"))
            if c2.button("reject", key=f"rj{t['task_id']}"):
                d.execute("UPDATE replenishment_tasks SET status='rejected' WHERE task_id=?",
                          (t["task_id"],))
                d.commit()
        st.subheader("Agent")
        aid = st.number_input("alert_id to investigate", 0, 9999,
                              alerts[0]["alert_id"] if alerts else 0)
        if st.button("Investigate + propose"):
            res = ag.run_agent(d, aid)
            st.session_state["trace"] = res
        if "trace" in st.session_state:
            st.json(st.session_state["trace"])
    d.close()

st.subheader("BI chat (read-only, grounded)")
q = st.chat_input("ask about stock, shelves, sales...")
if q:
    try:
        r = bi_answer(q, db=str(DB))
        st.chat_message("assistant").write(f"**[{r.get('tool')}]** {r['answer']}")
    except Exception as e:
        st.chat_message("assistant").write(f"BI error: {e}")

with st.expander("Evaluation panel"):
    for jf in sorted(ROOT.glob("results/*.json"))[:20]:
        st.caption(jf.name)
        st.json(json.loads(jf.read_text()))
