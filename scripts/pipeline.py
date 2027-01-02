"""I1/I2: end-to-end shelf pipeline — detect boxes -> crop -> recognize (embedding index or
ResNet50 head) -> reject unknown -> per-product visible counts -> observation JSON/DB.

Usage:
  uv run python scripts/pipeline.py IMAGE.jpg --weights runs/yolo11n_640/weights/best.pt \
      --catalog data/rpc/emb/clip_train.npz [--resnet runs/resnet50/best.pt] \
      [--reject-thresh 0.30] [--db data/inventory.db --shelf S1 --obs-id obs-42]
Output: JSON observation {image, counts:{product->qty}, unknown_qty, items:[{box,product,conf,sim}]}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from embed_index import load_encoder  # noqa: E402
from inventory_db import ingest_observation  # noqa: E402

CONF, IOU, MAX_DET = 0.25, 0.45, 1000  # conf/IoU frozen by the D4 sweep on val


def detect(weights, image, device):
    model = YOLO(weights)
    imgsz = model.ckpt.get("train_args", {}).get("imgsz", 640)  # run at the size it was trained at
    r = model.predict(source=image, imgsz=imgsz, conf=CONF, iou=IOU,
                      max_det=MAX_DET, verbose=False, device=device)[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    return r.orig_img, boxes, r.boxes.conf.cpu().numpy()


def recognize_clip(encoder_npz, crops, device):
    cat = np.load(encoder_npz, allow_pickle=True)
    model, prep, _ = load_encoder(str(cat["encoder"]), device)
    x = torch.stack([prep(Image.fromarray(c).convert("RGB")) for c in crops]).to(device)
    with torch.no_grad():
        e = model.encode_image(x)
        e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
    sims = e @ cat["embs"].T
    labels = cat["labels"]
    cls_max = {}
    out = []
    for qi in range(len(crops)):
        best, best_sim = -1, -1.0
        for c in np.unique(labels):
            m = sims[qi, labels == c].max()
            if m > best_sim:
                best, best_sim = int(c), float(m)
        out.append((best, best_sim))
    return out


def recognize_resnet(ckpt, crops, device):
    from torchvision import models, transforms
    import torch.nn as nn
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    m = models.resnet50()
    m.fc = nn.Linear(m.fc.in_features, 200)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.to(device).eval()
    x = torch.stack([tf(Image.fromarray(c).convert("RGB")) for c in crops]).to(device)
    with torch.no_grad():
        p = m(x).softmax(1)
    return [(int(i), float(s)) for i, s in zip(p.argmax(1).tolist(), p.max(1).values.tolist())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--catalog", help="embedding npz for CLIP/DINOv2 retrieval")
    ap.add_argument("--resnet", help="resnet50 checkpoint (uses softmax max as score)")
    ap.add_argument("--reject-thresh", type=float, default=0.30)
    ap.add_argument("--shelf", default="S1")
    ap.add_argument("--obs-id")
    ap.add_argument("--db")
    a = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    img, boxes, confs = detect(a.weights, a.image, device)
    crops = [img[int(y1):int(y2), int(x1):int(x2)] for x1, y1, x2, y2 in boxes
             if y2 - y1 > 4 and x2 - x1 > 4]
    if a.resnet:
        preds = recognize_resnet(a.resnet, crops, device)
    elif a.catalog:
        preds = recognize_clip(a.catalog, crops, device)
    else:
        preds = [(-1, 0.0)] * len(crops)

    items, counts, n_unk = [], {}, 0
    for box, cf, (cls, sim) in zip(boxes.tolist(), confs.tolist(), preds):
        pid = str(cls) if sim >= a.reject_thresh else "unknown"
        n_unk += pid == "unknown"
        counts[pid] = counts.get(pid, 0) + 1
        items.append({"box": [round(v, 1) for v in box], "product": pid,
                      "det_conf": round(cf, 3), "sim": round(sim, 3)})
    obs = {"image": a.image, "n_detections": len(boxes), "counts": counts,
           "unknown_qty": n_unk, "reject_thresh": a.reject_thresh, "items": items}
    print(json.dumps({k: v for k, v in obs.items() if k != "items"}, indent=2))

    if a.db and a.obs_id:
        import sqlite3
        db = sqlite3.connect(a.db)
        db.row_factory = sqlite3.Row
        di = [{"product_id": p, "visible_qty": q, "mean_conf":
               float(np.mean([i["det_conf"] for i in items if i["product"] == p])),
               "n_unknown": n_unk if p == "unknown" else 0} for p, q in counts.items()]
        ok = ingest_observation(db, a.obs_id, a.shelf, a.image,
                                __import__("time").strftime("%Y-%m-%dT%H:%M:%S"), di,
                                model_versions=f"det:{Path(a.weights).name}")
        print("ingested:", ok)
        db.commit()


if __name__ == "__main__":
    main()
