"""D2/D3: train a one-class YOLO detector on SKU-110K, then report mAP, count error and speed.

Usage: python scripts/train_detector.py <run> <out_dir> [--test] [--device mps|0|cpu]
  run      one of RUNS below. Re-running the same command resumes from <out_dir>/<run>/weights/last.pt,
           so a Colab disconnect only costs the current epoch when <out_dir> is on Drive.
  --test   also evaluate the test split. Do this once, after every choice (model, imgsz, conf) is locked on val.
Output: <out_dir>/<run>/ (Ultralytics run: weights, results.csv, plots) + summary_<split>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

DATA = Path(__file__).resolve().parent.parent / "data/sku110k"
MAX_DET = 1000  # SKU-110K images have up to 718 boxes; the Ultralytics default (300) would truncate
COMMON = dict(data=str(DATA / "data.yaml"), max_det=MAX_DET, seed=0)
RUNS = {
    "yolo11n_smoke": dict(model="yolo11n.pt", imgsz=640, epochs=3, fraction=0.05),
    "yolo11n_640": dict(model="yolo11n.pt", imgsz=640, epochs=50, patience=10, save_period=5),  # D2 baseline
    # D3 ablation (Colab GPU): model size x resolution
    "yolo11s_640": dict(model="yolo11s.pt", imgsz=640, epochs=50, patience=10, save_period=5),
    "yolo11n_1280": dict(model="yolo11n.pt", imgsz=1280, epochs=50, patience=10, save_period=5, batch=8),
    "yolo11s_1280": dict(model="yolo11s.pt", imgsz=1280, epochs=50, patience=10, save_period=5, batch=8),
}
CONFS = (0.25, 0.35, 0.45, 0.55)  # count error is reported at each; pick the threshold on val


def train(run, out, device):
    last = out / run / "weights" / "last.pt"
    extra = {"device": device} if device else {}
    if last.exists():
        # A finished run's last.pt is stripped (epoch -1, no optimizer). Resuming it makes Ultralytics silently
        # start a default coco8 training instead, so check the checkpoint ourselves.
        if torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) < 0:
            print(f"{run} already finished, skipping training")
        else:
            YOLO(last).train(resume=True, **extra)
        return
    cfg = {k: v for k, v in RUNS[run].items() if k != "model"}
    YOLO(RUNS[run]["model"]).train(**COMMON, **cfg, **extra, project=str(out), name=run, exist_ok=True)


def count_errors(pred_counts, gt_counts):
    """Signed per-image errors -> MAE / RMSE / bias (bias > 0 means over-counting)."""
    e = np.asarray(pred_counts) - np.asarray(gt_counts)
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())), "bias": float(e.mean())}


def evaluate(run, out, split, device):
    imgsz = RUNS[run]["imgsz"]
    extra = {"device": device} if device else {}
    model = YOLO(out / run / "weights" / "best.pt")
    m = model.val(data=COMMON["data"], split=split, imgsz=imgsz, max_det=MAX_DET, plots=False,
                  project=str(out / run), name=f"val_{split}", exist_ok=True, **extra)
    preds, gts, infer = {c: [] for c in CONFS}, [], []
    for r in model.predict(source=str(DATA / "images" / split), imgsz=imgsz, conf=min(CONFS), max_det=MAX_DET,
                           stream=True, verbose=False, **extra):
        gts.append(len((DATA / "labels" / split / (Path(r.path).stem + ".txt")).read_text().splitlines()))
        conf = r.boxes.conf.cpu().numpy()
        for c in CONFS:
            preds[c].append(int((conf >= c).sum()))
        infer.append(r.speed["inference"])
    summary = {
        "run": run, "split": split, "imgsz": imgsz, "images": len(gts),
        "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "count_error_by_conf": {str(c): count_errors(preds[c], gts) for c in CONFS},
        "inference_ms_per_image_median": float(np.median(infer)),
    }
    (out / run / f"summary_{split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def selftest():
    assert count_errors([10, 12], [10, 10]) == {"MAE": 1.0, "RMSE": float(np.sqrt(2)), "bias": 1.0}
    assert count_errors([8], [10])["bias"] == -2.0


if __name__ == "__main__":
    selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=RUNS)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--device")
    a = ap.parse_args()
    train(a.run, a.out_dir, a.device)
    evaluate(a.run, a.out_dir, "val", a.device)
    if a.test:
        evaluate(a.run, a.out_dir, "test", a.device)
