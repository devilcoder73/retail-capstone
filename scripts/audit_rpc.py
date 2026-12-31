"""R1: audit the RPC (Retail Product Checkout) dataset and write a box manifest.

Input:  <src>/instances_{train,val,test}2019.json (COCO, bbox = x,y,w,h) and <src>/{split}2019/*.jpg
Output: <out>/audit.json   checks + class/supercategory stats
        <out>/boxes.csv    one row per valid box: split,file,ann_id,x1,y1,x2,y2,category_id,class_idx,sku_name,
                           parent,parent_idx  (input for crops / recognition, R2-R5)
        <out>/catalog.csv  class_idx,category_id,sku_name,parent,parent_idx

Usage: uv run python scripts/audit_rpc.py ~/Downloads/archive data/rpc
"""
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

CLIP_TOL = 16  # px, same rule as SKU-110K


def inspect(path):
    """Full decode. Returns (w, h) or None if missing/corrupt.
    No dHash near-duplicate check here: on RPC's plain white backgrounds dHash collapses
    (1,114 distinct hashes in 2,000 train images; distance-1 val/test pairs are different scenes)."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:
        return None


def clip_box(x, y, w, h, W, H):
    """COCO xywh -> clipped xyxy, or a reason string."""
    x1, y1, x2, y2 = x, y, x + w, y + h
    if min(x1, y1) < -CLIP_TOL or x2 > W + CLIP_TOL or y2 > H + CLIP_TOL:
        return "out_of_bounds"
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return "degenerate"
    return x1, y1, x2, y2


def main(src, out, quick=False):
    src, out = Path(src).expanduser(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = {s: json.load(open(src / f"instances_{s}2019.json")) for s in ("train", "val", "test")}

    cats = data["train"]["categories"]
    assert all(d["categories"] == cats for d in data.values()), "category lists differ between splits"
    cats = sorted(cats, key=lambda c: c["id"])
    parents = sorted({c["supercategory"] for c in cats})
    catalog = {c["id"]: (i, c["name"], c["supercategory"], parents.index(c["supercategory"])) for i, c in enumerate(cats)}
    with open(out / "catalog.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_idx", "category_id", "sku_name", "parent", "parent_idx"])
        w.writerows([v[0], k, v[1], v[2], v[3]] for k, v in catalog.items())

    audit = {"categories": len(cats), "category_ids_contiguous_1_to_n": [c["id"] for c in cats] == list(range(1, len(cats) + 1)),
             "parents": {p: sum(c["supercategory"] == p for c in cats) for p in parents}, "splits": {}}
    bf = open(out / "boxes.csv", "w", newline="")
    bw = csv.writer(bf)
    bw.writerow(["split", "file", "ann_id", "x1", "y1", "x2", "y2", "category_id", "class_idx", "sku_name", "parent", "parent_idx"])

    for split, d in data.items():
        imgs = {im["id"]: im for im in d["images"]}
        files = [imgs[i]["file_name"] for i in imgs]
        if quick:
            res = {im["file_name"]: (im["width"], im["height"]) for im in imgs.values()}
        else:
            with ProcessPoolExecutor() as ex:
                res = dict(zip(files, ex.map(inspect, [src / f"{split}2019" / f for f in files], chunksize=64)))
        on_disk = {p.name for p in (src / f"{split}2019").glob("*.jpg")}
        st = Counter(images_in_json=len(imgs), annotations_in_json=len(d["annotations"]),
                     duplicate_image_ids=len(d["images"]) - len(imgs), duplicate_file_names=len(files) - len(set(files)),
                     files_on_disk_not_in_json=len(on_disk - set(files)))
        bad = {f for f, r in res.items() if r is None}
        st["images_missing_or_corrupt"] = len(bad)
        sizes = {f: r for f, r in res.items() if r}
        for im in imgs.values():
            if im["file_name"] in sizes and sizes[im["file_name"]] != (im["width"], im["height"]):
                st["json_size_mismatch"] += 1

        per_image, per_class, per_parent = Counter(), Counter(), Counter()
        for a in d["annotations"]:
            im = imgs.get(a["image_id"])
            if im is None:
                st["ann_unknown_image"] += 1
                continue
            if a["category_id"] not in catalog:
                st["ann_unknown_category"] += 1
                continue
            if im["file_name"] in bad:
                continue
            W, H = sizes[im["file_name"]]
            box = clip_box(*a["bbox"], W, H)
            if isinstance(box, str):
                st[f"box_{box}"] += 1
                continue
            if box != (a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]):
                st["box_clipped"] += 1
            ci, name, parent, pi = catalog[a["category_id"]]
            bw.writerow([split, im["file_name"], a["id"], *(round(v, 2) for v in box), a["category_id"], ci, name, parent, pi])
            st["boxes_kept"] += 1
            per_image[im["file_name"]] += 1
            per_class[ci] += 1
            per_parent[parent] += 1

        counts = sorted(per_image.values())
        cls = sorted(per_class.get(i, 0) for i in range(len(cats)))
        audit["splits"][split] = dict(
            st,
            images_without_boxes=len(set(sizes) - set(per_image)),
            boxes_per_image={"min": counts[0], "median": counts[len(counts) // 2], "max": counts[-1]},
            images_per_level=dict(Counter(im.get("level", "n/a") for im in imgs.values())),
            classes_present=sum(c > 0 for c in cls),
            boxes_per_class={"min": cls[0], "median": cls[len(cls) // 2], "max": cls[-1]},
            boxes_per_parent=dict(sorted(per_parent.items())),
            image_sizes=dict(Counter(f"{w}x{h}" for w, h in sizes.values()).most_common(5)),
        )
    bf.close()

    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def selftest():
    assert clip_box(0, 0, 50, 100, 100, 100) == (0, 0, 50, 100)
    assert clip_box(-5, 0, 50, 105, 100, 100) == (0, 0, 45, 100)
    assert clip_box(-20, 0, 50, 50, 100, 100) == "out_of_bounds"
    assert clip_box(10, 10, 0, 50, 100, 100) == "degenerate"


if __name__ == "__main__":
    selftest()
    main(*sys.argv[1:3], quick="--quick" in sys.argv)
