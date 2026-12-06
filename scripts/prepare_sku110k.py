"""D1: audit SKU-110K annotations and build a one-class YOLO dataset.

CSV rows: image,x1,y1,x2,y2,class,img_w,img_h
Output:   <out>/images/{train,val,test}/*.jpg  (symlinks, or resized JPEG copies with max_side)
          <out>/labels/{train,val,test}/*.txt  (class xc yc w h, normalized)
          <out>/data.yaml, <out>/audit.json
Images listed in scripts/sku110k_exclude.csv (near-duplicates, partial labels) are skipped.

Usage: uv run python scripts/prepare_sku110k.py ~/Downloads/SKU110K_fixed data/sku110k [max_side]
  max_side (e.g. 1280): write copies resized so the long side is <= max_side. Labels are normalized, so they
  are unchanged. ~6x faster training decode than 3000-4000px originals (Colab has 2 CPUs). 0/omitted = symlinks.
"""
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

EXCLUDE = Path(__file__).with_name("sku110k_exclude.csv")
CLIP_TOL = 16  # px; SKU-110K boxes overshoot edges by <=9px (annotation slop) -> clip; beyond this = real error, drop


def check_image(path):
    """Return (w, h) after a full decode, or None if the file is corrupt/truncated."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:
        return None


def resize_copy(job):
    """Write src as a JPEG whose long side is <= max_side (no EXIF; SKU-110K has no rotation tags)."""
    src, dst, max_side = job
    with Image.open(src) as im:
        im.draft("RGB", (max_side, max_side))  # JPEG DCT downscale during decode: much faster
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.BILINEAR)  # antialiased in Pillow; ~40% faster than LANCZOS
        im.save(dst, quality=90)


def box_to_yolo(x1, y1, x2, y2, w, h):
    """Validate/clip one xyxy box. Returns (xc, yc, bw, bh) normalized, or a reason string."""
    if min(x1, y1) < -CLIP_TOL or x2 > w + CLIP_TOL or y2 > h + CLIP_TOL:
        return "out_of_bounds"
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return "degenerate"
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def roundtrip_err(yolo, xyxy, w, h):
    """Max pixel error after writing with 6 decimals and reconstructing xyxy."""
    xc, yc, bw, bh = (round(v, 6) for v in yolo)
    back = ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)
    return max(abs(a - b) for a, b in zip(back, xyxy))


def main(src, out, max_side=0):
    src, out, max_side = Path(src).expanduser(), Path(out), int(max_side)
    img_dir = src / "images"
    audit = {}
    exclude = {l.split(",")[0] for l in EXCLUDE.read_text().splitlines()[3:] if l}

    for split in ("train", "val", "test"):
        rows = defaultdict(list)
        with open(src / "annotations" / f"annotations_{split}.csv") as f:
            for r in csv.reader(f):
                rows[r[0]].append(r)

        names = sorted(rows)
        with ProcessPoolExecutor() as ex:
            sizes = dict(zip(names, ex.map(check_image, [img_dir / n for n in names], chunksize=32)))

        for sub in ("images", "labels"):  # rebuild from scratch so stale files never survive
            shutil.rmtree(out / sub / split, ignore_errors=True)
            (out / sub / split).mkdir(parents=True)
        (out / "labels" / f"{split}.cache").unlink(missing_ok=True)  # Ultralytics label cache
        kept = []
        stats = Counter()
        max_err = 0.0
        per_image = []

        for name in names:
            if name in exclude:
                stats["images_excluded"] += 1
                continue
            size = sizes[name]
            if size is None:
                stats["images_missing_or_corrupt"] += 1
                continue
            w, h = size
            lines = []
            for r in rows[name]:
                if (int(r[6]), int(r[7])) != (w, h):
                    stats["csv_size_mismatch"] += 1  # trust the real file size
                xyxy = tuple(float(v) for v in r[1:5])
                res = box_to_yolo(*xyxy, w, h)
                if isinstance(res, str):
                    stats[f"box_{res}"] += 1
                    continue
                if xyxy != (max(0, xyxy[0]), max(0, xyxy[1]), min(w, xyxy[2]), min(h, xyxy[3])):
                    stats["box_clipped"] += 1
                else:
                    max_err = max(max_err, roundtrip_err(res, xyxy, w, h))
                lines.append("0 " + " ".join(f"{v:.6f}" for v in res))
            if not lines:
                stats["images_no_valid_boxes"] += 1
                continue
            kept.append(name)
            (out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")
            stats["images_kept"] += 1
            stats["boxes_kept"] += len(lines)
            per_image.append(len(lines))

        if max_side:
            with ProcessPoolExecutor() as ex:
                jobs = [(img_dir / n, out / "images" / split / n, max_side) for n in kept]
                list(ex.map(resize_copy, jobs, chunksize=16))
        else:
            for n in kept:
                (out / "images" / split / n).symlink_to(img_dir / n)

        per_image.sort()
        stats.update(images_in_csv=len(names), boxes_in_csv=sum(map(len, rows.values())))
        audit[split] = dict(
            stats,
            max_roundtrip_px=round(max_err, 4),
            boxes_per_image={"min": per_image[0], "median": per_image[len(per_image) // 2], "max": per_image[-1]},
        )
        assert max_err <= 1.0, f"{split}: round-trip error {max_err}px > 1px"

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: product\n"
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def selftest():
    assert box_to_yolo(0, 0, 50, 100, 100, 100) == (0.25, 0.5, 0.5, 1.0)
    assert box_to_yolo(-1, 0, 50, 101, 100, 100) == (0.25, 0.5, 0.5, 1.0)  # clipped within tolerance
    assert box_to_yolo(-20, 0, 50, 50, 100, 100) == "out_of_bounds"
    assert box_to_yolo(10, 10, 10, 50, 100, 100) == "degenerate"
    assert roundtrip_err(box_to_yolo(13, 7, 2001, 3000, 3024, 3024), (13, 7, 2001, 3000), 3024, 3024) < 0.01


if __name__ == "__main__":
    selftest()
    main(*sys.argv[1:4])
