"""Build the custom-shelf evaluation set (doc section 3.3) from NorgesGruppen Data.

Input:  <src>/train/annotations.json (COCO) + <src>/train/images/* + <src>/NM_NGD_product_images/
Output: <out>/manifest.csv  image_id,file,width,height,box_id,x1,y1,x2,y2,category_id,product_code,
                            product_name,is_unknown
        <out>/catalog.csv   category_id,product_code,product_name,is_unknown,n_boxes
        <out>/audit.json    counts + integrity checks
Notes: 356 categories; id 356 = "unknown_product" (genuine open-set cases for R6/I2). All 248
        images are held out for evaluation ONLY — never used to tune anything.
Usage: uv run python scripts/prepare_shelves.py data/custom_shelves/norwegian_grocery
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

UNKNOWN_NAME = "unknown_product"


def main(src):
    src = Path(src)
    out = src
    ann = json.load(open(src / "train/annotations.json"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    prod_meta = {}
    meta_path = src / "NM_NGD_product_images/metadata.json"
    if meta_path.exists():
        prod_meta = json.load(open(meta_path))

    images = {i["id"]: i for i in ann["images"]}
    audit = {"images_in_json": len(images), "missing_files": [], "bad_boxes": 0,
             "categories": len(cats), "unknown_boxes": 0}

    rows, per_cat = [], Counter()
    for a in ann["annotations"]:
        im = images.get(a["image_id"])
        if im is None:
            audit["bad_boxes"] += 1
            continue
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            audit["bad_boxes"] += 1
            continue
        name = cats.get(a["category_id"], "?")
        is_unk = int(name == UNKNOWN_NAME)
        audit["unknown_boxes"] += is_unk
        rows.append((a["image_id"], im["file_name"], W, H, a["id"], round(x1, 1), round(y1, 1),
                     round(x2, 1), round(y2, 1), a["category_id"], name, is_unk))
        per_cat[name] += 1

    for iid, im in images.items():
        if not (src / "train/images" / im["file_name"]).exists():
            audit["missing_files"].append(im["file_name"])

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "file", "width", "height", "box_id", "x1", "y1", "x2", "y2",
                    "category_id", "product_name", "is_unknown"])
        w.writerows(rows)

    with open(out / "catalog.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category_id", "product_name", "is_unknown", "n_boxes"])
        for cid in sorted(cats):
            w.writerow([cid, cats[cid], int(cats[cid] == UNKNOWN_NAME), per_cat.get(cats[cid], 0)])

    audit["boxes_kept"] = len(rows)
    json.dump(audit, open(out / "audit.json", "w"), indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/custom_shelves/norwegian_grocery")
