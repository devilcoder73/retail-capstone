"""D4: confidence x NMS-IoU sweep on SKU-110K val, then frozen-threshold eval on the
custom shelf set (domain generalization). Doc rule: thresholds chosen on val only, never
tuned on the shelf test set.

Usage: uv run python scripts/nms_sweep.py runs/yolo11n_640/weights/best.pt
Output: results/nms_sweep_<run>.json  {grid:[{conf,iou,MAE,RMSE,precision_like...}], shelf:{...}}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

DATA = Path(__file__).resolve().parent.parent / "data/sku110k"
SHELVES = Path(__file__).resolve().parent.parent / "data/custom_shelves/norwegian_grocery"
CONFS = (0.15, 0.25, 0.35, 0.45)
IOUS = (0.45, 0.6, 0.7)
MAX_DET = 1000


def gt_counts_sku(split):
    return {p.stem: len(p.read_text().splitlines())
            for p in (DATA / "labels" / split).glob("*.txt")}


def gt_counts_shelves():
    counts = {}
    for r in csv.DictReader(open(SHELVES / "manifest.csv")):
        counts[Path(r["file"]).stem] = counts.get(Path(r["file"]).stem, 0) + 1
    return counts


def eval_counts(model, image_dir, gt, conf, iou, device):
    errs, dup_rate = [], []
    for r in model.predict(source=str(image_dir), imgsz=640, conf=conf, iou=iou,
                           max_det=MAX_DET, stream=True, verbose=False, device=device):
        stem = Path(r.path).stem
        if stem in gt:
            errs.append(len(r.boxes) - gt[stem])
    e = np.array(errs)
    return {"n": len(e), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean())}


def main(weights):
    weights = Path(weights)
    run = weights.parent.parent.name
    device = "mps" if __import__("torch").backends.mps.is_available() else "cpu"
    model = YOLO(weights)
    gt_val, gt_sh = gt_counts_sku("val"), gt_counts_shelves()

    grid = []
    for iou in IOUS:
        for conf in CONFS:
            m = eval_counts(model, DATA / "images/val", gt_val, conf, iou, device)
            grid.append({"conf": conf, "iou": iou, **m})
            print(grid[-1], flush=True)

    best = min(grid, key=lambda g: g["MAE"])
    shelf = eval_counts(model, SHELVES / "train/images", gt_sh,
                        best["conf"], best["iou"], device)
    out = {"weights": str(weights), "grid": grid,
           "chosen_on_val": best, "shelf_eval_at_chosen": shelf}
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open(f"results/nms_sweep_{run}.json", "w"), indent=2)
    print(json.dumps({"chosen_on_val": best, "shelf": shelf}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/yolo11n_640/weights/best.pt")
