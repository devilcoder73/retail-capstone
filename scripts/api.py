"""FastAPI service: POST /detect (shelf image -> observation JSON, optional DB ingest),
POST /query (grounded BI via ollama_bi). Models load once at startup.

Run:  uv run uvicorn api:app --app-dir scripts --host 0.0.0.0 --port 8000
Env:  DETECTOR_WEIGHTS, CATALOG_NPZ, RESNET_CKPT, DB_PATH, REJECT_THRESH, OLLAMA_URL, BI_MODEL
"""
import os
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).parent))
from embed_index import load_encoder  # noqa: E402
from inventory_db import connect, ingest_observation  # noqa: E402
from ollama_bi import answer as bi_answer  # noqa: E402
from pipeline import CONF, IOU, MAX_DET  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = os.environ.get("DETECTOR_WEIGHTS",
                         str(ROOT / "runs/detect/runs/yolo11n_640/weights/best.pt"))
CATALOG = os.environ.get("CATALOG_NPZ", str(ROOT / "data/rpc/emb/clip_cat.npz"))
RESNET = os.environ.get("RESNET_CKPT", "")
DB = os.environ.get("DB_PATH", str(ROOT / "data/inventory.db"))
REJECT = float(os.environ.get("REJECT_THRESH", "0.30"))
DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Retail Inventory Intelligence", version="0.1.0")


@app.on_event("startup")
def load_models():
    app.state.yolo = YOLO(WEIGHTS)
    app.state.cat = None
    if CATALOG and Path(CATALOG).exists():
        cat = np.load(CATALOG, allow_pickle=True)
        model, prep, _ = load_encoder(str(cat["encoder"]), DEVICE)
        app.state.cat = {"embs": cat["embs"], "labels": cat["labels"],
                         "model": model, "prep": prep}
    app.state.resnet = None
    if RESNET and Path(RESNET).exists():
        from torchvision import models, transforms
        import torch.nn as nn
        app.state.resnet_prep = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        m = models.resnet50()
        m.fc = nn.Linear(m.fc.in_features, 200)
        m.load_state_dict(torch.load(RESNET, map_location="cpu"))
        app.state.resnet = m.to(DEVICE).eval()
    Path(DB).parent.mkdir(parents=True, exist_ok=True)
    connect(DB).close()


def recognize(crops):
    """(cls, sim) per crop using the preloaded encoder/catalog, resnet, or none."""
    if app.state.cat:
        cat = app.state.cat
        x = torch.stack([cat["prep"](Image.fromarray(c).convert("RGB"))
                         for c in crops]).to(DEVICE)
        with torch.no_grad():
            e = cat["model"].encode_image(x)
            e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
        sims, labels = e @ cat["embs"].T, cat["labels"]
        uniq = np.unique(labels)
        return [max(((int(c), float(sims[i, labels == c].max())) for c in uniq),
                    key=lambda t: t[1]) for i in range(len(crops))]
    if app.state.resnet:
        x = torch.stack([app.state.resnet_prep(Image.fromarray(c).convert("RGB"))
                         for c in crops]).to(DEVICE)
        with torch.no_grad():
            p = app.state.resnet(x).softmax(1)
        return [(int(i), float(s)) for i, s in
                zip(p.argmax(1).tolist(), p.max(1).values.tolist())]
    return [(-1, 0.0)] * len(crops)


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "detector": Path(WEIGHTS).name,
            "catalog": Path(CATALOG).name if app.state.cat else None,
            "resnet": bool(app.state.resnet), "db": DB}


@app.post("/detect")
def detect_endpoint(file: UploadFile = File(...), shelf_id: str = Form("S1"),
                    obs_id: str = Form(""), ingest: bool = Form(False),
                    reject_thresh: float = Form(REJECT)):
    suffix = Path(file.filename or "img.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as t:
        t.write(file.file.read())
        path = t.name
    r = app.state.yolo.predict(source=path, imgsz=640, conf=CONF, iou=IOU,
                               max_det=MAX_DET, verbose=False, device=DEVICE)[0]
    img, boxes, confs = r.orig_img, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    crops = [img[int(y1):int(y2), int(x1):int(x2)] for x1, y1, x2, y2 in boxes
             if y2 - y1 > 4 and x2 - x1 > 4]
    preds = recognize(crops) if crops else []

    items, counts, n_unk = [], {}, 0
    for box, cf, (cls, sim) in zip(boxes.tolist(), confs.tolist(), preds):
        pid = str(cls) if sim >= reject_thresh else "unknown"
        n_unk += pid == "unknown"
        counts[pid] = counts.get(pid, 0) + 1
        items.append({"box": [round(v, 1) for v in box], "product": pid,
                      "det_conf": round(cf, 3), "sim": round(sim, 3)})
    obs = {"observation_id": obs_id or None, "shelf_id": shelf_id,
           "image": file.filename, "n_detections": len(boxes), "counts": counts,
           "unknown_qty": n_unk, "reject_thresh": reject_thresh, "items": items,
           "ingested": False}

    if ingest:
        oid = obs_id or f"api-{int(time.time())}"
        db = connect(DB)
        di = [{"product_id": p, "visible_qty": q,
               "mean_conf": float(np.mean([i["det_conf"] for i in items
                                           if i["product"] == p])),
               "n_unknown": n_unk if p == "unknown" else 0}
              for p, q in counts.items()]
        obs["ingested"] = ingest_observation(
            db, oid, shelf_id, file.filename or path,
            time.strftime("%Y-%m-%dT%H:%M:%S"), di,
            model_versions=f"det:{Path(WEIGHTS).name}")
        obs["observation_id"] = oid
        db.close()
    return obs


class Query(BaseModel):
    question: str
    model: str | None = None


@app.post("/query")
def query(q: Query):
    try:
        return bi_answer(q.question, db=DB,
                         model=q.model or os.environ.get("BI_MODEL", "qwen3:8b"))
    except Exception as e:
        raise HTTPException(502, f"BI backend error: {e}")
