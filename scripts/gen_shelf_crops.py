"""Generate eval crops from the NorgesGruppen custom shelf manifest (for R6 unknown-rejection
and recognizer domain-shift probes). class_idx is set to -1: these are NOT RPC classes and
must never be scored against RPC accuracy — only used as 'unknown' queries or visual checks.

Usage: uv run python scripts/gen_shelf_crops.py data/custom_shelves/norwegian_grocery
Output: <src>/crops/{image_stem}_{box_id}.jpg + <src>/crops_manifest.csv
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def worker(job):
    src_img, box, dst = job
    try:
        with Image.open(src_img) as im:
            im.convert("RGB").crop(tuple(map(int, box))).save(dst, quality=95)
        return None
    except Exception as e:
        return f"{src_img}: {e}"


def main(src):
    src = Path(src)
    out = src / "crops"
    out.mkdir(exist_ok=True)
    jobs, rows = [], []
    for r in csv.DictReader(open(src / "manifest.csv")):
        img = src / "train/images" / r["file"]
        stem = Path(r["file"]).stem
        dst = out / f"{stem}_{r['box_id']}.jpg"
        jobs.append((img, (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])), dst))
        rows.append((f"crops/{dst.name}", "shelf", r["box_id"], -1, r["file"],
                     "unknown" if r["is_unknown"] == "1" else r["product_name"]))
    with ProcessPoolExecutor(max_workers=8) as ex:
        errs = [e for e in ex.map(worker, jobs, chunksize=64) if e]
    with open(src / "crops_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_path", "split", "ann_id", "class_idx", "source_image", "source"])
        w.writerows(rows)
    print(f"{len(rows) - len(errs)} crops, {len(errs)} failed")
    for e in errs[:10]:
        print("ERR", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/custom_shelves/norwegian_grocery")
