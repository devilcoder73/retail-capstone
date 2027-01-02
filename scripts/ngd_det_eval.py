"""Detection mAP on NorgesGruppen shelf images (cross-domain test, class-agnostic).

Converts NGD COCO boxes to single-class YOLO labels (class 0 = product), then runs
ultralytics val for each weights file. Nothing here is trained or tuned on NGD.

Usage: uv run python scripts/ngd_det_eval.py runs/.../best.pt [more.pt ...] [--imgsz 640]
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
NGD = ROOT / "data/custom_shelves/norwegian_grocery"
OUT = ROOT / "data/ngd_det"


def build():
    coco = json.load(open(NGD / "train/annotations.json"))
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir()
    boxes = {}
    for a in coco["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    for im in coco["images"]:
        (OUT / "images" / im["file_name"]).symlink_to(NGD / "train/images" / im["file_name"])
        w, h = im["width"], im["height"]
        lines = [f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                 for x, y, bw, bh in boxes.get(im["id"], [])]
        (OUT / "labels" / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images\nval: images\nnames:\n  0: product\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    build()
    res = {}
    for w in a.weights:
        m = YOLO(w).val(data=str(OUT / "data.yaml"), imgsz=a.imgsz, conf=0.001, iou=0.6,
                        max_det=1000, verbose=False, plots=False)
        res[w] = {"imgsz": a.imgsz, "images": 248, "mAP50": float(m.box.map50),
                  "mAP50-95": float(m.box.map), "precision": float(m.box.mp),
                  "recall": float(m.box.mr)}
        print(w, json.dumps(res[w]))
    Path(a.out).mkdir(exist_ok=True)
    json.dump(res, open(Path(a.out) / "ngd_det_eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
