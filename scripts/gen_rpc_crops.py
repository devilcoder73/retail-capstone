"""R1 finish: generate RPC crop datasets from the audited box manifest.

Input:  data/rpc/boxes.csv (audit_rpc.py output) + <src>/{split}2019/*.jpg
Output: <out>/catalog/{class_idx:03d}_{sku}/{ann_id}.jpg   train exemplar crops (whole image is 1 product,
        so catalog crops use the full exemplar, not the box)
        <out>/eval_crops/{split}/{image_stem}_{ann_id}.jpg  checkout crops cut on the box
        <out>/crops_manifest.csv  crop_path,split,ann_id,class_idx,source_image,source
Rules: only rows with valid boxes; train exemplars are single-product studio shots so the whole
       frame is the catalog image — checkout val/test crops come from GT boxes (never model boxes,
       so R2-R5 measure recognition, not detection leakage).
Usage: uv run python scripts/gen_rpc_crops.py data/rpc/kaggle/retail_product_checkout data/rpc/crops
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data/rpc"


def worker(job):
    src_img, box, dst = job
    if dst.exists():
        return None
    try:
        with Image.open(src_img) as im:
            im = im.convert("RGB")
            (im.crop(tuple(map(int, box))) if box else im).save(dst, quality=95)
        return None
    except Exception as e:
        return f"{src_img}: {e}"


def main(src, out, splits=None):
    src, out = Path(src), Path(out)
    jobs, rows = [], []
    with open(DATA / "boxes.csv") as f:
        for r in csv.DictReader(f):
            if splits and r["split"] not in splits:
                continue
            img = src / f"{r['split']}2019" / r["file"]
            if not img.exists():
                continue
            box = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            stem = Path(r["file"]).stem
            if r["split"] == "train":
                dst = out / "catalog" / f"{int(r['class_idx']):03d}_{r['sku_name']}" / f"{stem}.jpg"
                crop = None  # full frame
            else:
                dst = out / "eval_crops" / r["split"] / f"{stem}_{r['ann_id']}.jpg"
                crop = box
            dst.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((img, crop, dst))
            rows.append((dst.relative_to(out), r["split"], r["ann_id"], r["class_idx"], r["file"],
                         "exemplar_full" if crop is None else "box"))

    with ProcessPoolExecutor(max_workers=8) as ex:
        errs = [e for e in ex.map(worker, jobs, chunksize=64) if e]

    with open(out / "crops_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_path", "split", "ann_id", "class_idx", "source_image", "source"])
        w.writerows(rows)

    print(f"crops: {len(rows) - len(errs)} ok, {len(errs)} failed")
    for e in errs[:20]:
        print("ERR", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(DATA / "kaggle/retail_product_checkout"),
         sys.argv[2] if len(sys.argv) > 2 else str(DATA / "crops"),
         set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None)
