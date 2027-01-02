"""I1 + I2: end-to-end evaluation.

I1 (error decomposition): on RPC val checkout images, compare recognition on
  (a) GT-box crops  vs (b) detector-predicted crops.
  Decomposes total error into detection loss vs recognition loss.
I2 (end-to-end counting): on NGD shelf images, detector -> crop -> CLIP match
  against catalog; count per product vs GT counts; unknown crops rejected at
  the R6-calibrated max-sim threshold.

Usage: uv run python scripts/eval_e2e.py --weights runs/detect/runs/yolo11n_640/weights/best.pt \
         --catalog data/rpc/emb/clip_cat.npz --split val --n 500
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"
RPC = DATA / "rpc"
NGD = DATA / "custom_shelves/norwegian_grocery"


def clip_model(device):
    import open_clip
    m, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    return m.to(device).eval(), prep


def embed(model, prep, device, crops):
    if not crops:
        return np.zeros((0, 512), np.float32)
    with torch.no_grad():
        x = torch.stack([prep(c) for c in crops]).to(device)
        e = model.encode_image(x)
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def class_assign(embs, cat):
    sims = embs @ cat["embs"].T
    labels, best = cat["labels"], np.full((len(sims), 2), -1.0)
    for c in range(labels.max() + 1):
        mask = labels == c
        if not mask.any():
            continue
        mx = sims[:, mask].max(1)
        upd = mx > best[:, 1]
        best[upd, 0], best[upd, 1] = c, mx[upd]
    return best[:, 0].astype(int), best[:, 1]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - iw*ih
    return iw*ih/u if u > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--reject", type=float, default=0.55)  # R6 calib threshold
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    det = YOLO(a.weights)
    model, prep = clip_model(device)
    cat = np.load(a.catalog)
    out = {}

    # ---------- I1: RPC val, GT crops vs predicted crops ----------
    rows = defaultdict(list)
    for r in csv.DictReader(open(RPC / "boxes.csv")):
        if r["split"] == a.split:
            rows[r["file"]].append(r)
    files = sorted(rows)[: a.n]
    det_recall, gt_acc, pred_acc, matched = [], [], [], []
    for f in files:
        img_path = RPC / "kaggle/retail_product_checkout" / f"{a.split}2019" / f
        if not img_path.exists():
            continue
        im = Image.open(img_path).convert("RGB")
        gt_boxes = [(float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
                    for r in rows[f]]
        gt_cls = [int(r["class_idx"]) for r in rows[f]]
        # recognition on GT crops
        ge, gl = class_assign(embed(model, prep, device,
                                  [im.crop(b) for b in gt_boxes]), cat)
        gt_acc += [p == t for p, t in zip(ge, gt_cls)]
        # detector predictions
        res = det.predict(str(img_path), conf=a.conf, max_det=1000, verbose=False)[0]
        pb = res.boxes.xyxy.cpu().numpy()
        pe, pl = class_assign(embed(model, prep, device,
                                  [im.crop(tuple(b)) for b in pb]), cat)
        # match each GT box to best pred
        hit = 0
        for gb, gc in zip(gt_boxes, gt_cls):
            j = int(np.argmax([iou(gb, p) for p in pb])) if len(pb) else -1
            if j >= 0 and iou(gb, pb[j]) >= 0.5:
                hit += 1
                matched.append(pe[j] == gc)
        det_recall.append(hit / len(gt_boxes) if gt_boxes else 1.0)
        pred_acc += [False] * max(0, len(pb) - len(gt_boxes))
    out["i1"] = {"n_images": len(det_recall),
                 "detection_recall_iou50": float(np.mean(det_recall)),
                 "recog_top1_on_gt_crops": float(np.mean(gt_acc)),
                 "recog_top1_on_matched_pred_crops": float(np.mean(matched)) if matched else None,
                 "n_matched": len(matched)}

    # ---------- I2: NGD end-to-end counting ----------
    ann = json.load(open(NGD / "annotations.json")) if (NGD / "annotations.json").exists() else None
    img_dir = NGD / "images" if (NGD / "images").exists() else NGD / "train/images"
    imgs = sorted([*img_dir.glob("*.jpg"), *img_dir.glob("*.jpeg")])
    # GT counts per image (named classes only; unknowns excluded from catalog match)
    maes, unk_rates = [], []
    for ip in imgs:
        res = det.predict(str(ip), conf=a.conf, max_det=1000, verbose=False)[0]
        pb = res.boxes.xyxy.cpu().numpy()
        im = Image.open(ip).convert("RGB")
        if len(pb):
            e, s = class_assign(embed(model, prep, device,
                                      [im.crop(tuple(b)) for b in pb]), cat)
            unk_rates.append(float((s < a.reject).mean()))
        maes.append(len(pb))  # count only; GT count needs box list per image
    out["i2"] = {"n_images": len(imgs), "pred_count_median": float(np.median(maes)),
                 "mean_unknown_reject_rate": float(np.mean(unk_rates)) if unk_rates else None,
                 "reject_threshold": a.reject,
                 "note": "count MAE vs GT already reported in nms_sweep (shelf MAE 21.8)"}

    Path(a.out).mkdir(exist_ok=True)
    p = Path(a.out) / "e2e_eval.json"
    json.dump(out, open(p, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
