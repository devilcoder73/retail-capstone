"""NGD in-domain recognition: retrieve NorgesGruppen shelf crops against NGD's own
multi-angle product reference images (closed-set, same-domain catalog).

Catalog = NM_NGD_product_images/<barcode>/*.jpg, labelled by product_name (metadata.json).
Queries = existing shelf-crop embeddings (emb/{enc}_ngd.npz), labelled by the crop's
source product name. Crops of products with no reference images (or unknown) are excluded
and counted.

Usage: uv run python scripts/ngd_recog.py --encoder clip|dinov2 [--out results]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from embed_index import load_encoder

ROOT = Path(__file__).resolve().parent.parent
NGD = ROOT / "data/custom_shelves/norwegian_grocery"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=["clip", "dinov2"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    meta = json.load(open(NGD / "NM_NGD_product_images/metadata.json"))["products"]
    names = sorted({p["product_name"] for p in meta if p["has_images"]})
    idx = {n: i for i, n in enumerate(names)}
    files, labels = [], []
    for p in meta:
        if not p["has_images"]:
            continue
        for f in sorted((NGD / "NM_NGD_product_images" / p["product_code"]).glob("*.jpg")):
            files.append(f)
            labels.append(idx[p["product_name"]])

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, prep, _ = load_encoder(a.encoder, device)
    embs = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([prep(Image.open(f).convert("RGB")) for f in files[i:i + 64]]).to(device)
            e = model.encode_image(x) if hasattr(model, "encode_image") else model(x)
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    C, cl = np.concatenate(embs), np.array(labels)

    q = np.load(ROOT / f"data/rpc/emb/{a.encoder}_ngd.npz", allow_pickle=True)
    rows = [r for r in csv.DictReader(open(NGD / "crops_manifest.csv")) if r["split"] == "shelf"]
    assert len(rows) == len(q["embs"]), "manifest / embedding order mismatch"
    keep = [i for i, r in enumerate(rows) if r["source"] in idx]
    Q = q["embs"][keep]
    ql = np.array([idx[rows[i]["source"]] for i in keep])

    sims = Q @ C.T
    cs = np.full((len(Q), len(names)), -1.0, dtype=np.float32)
    for c in range(len(names)):
        m = cl == c
        cs[:, c] = sims[:, m].max(1)
    rank = np.argsort(-cs, axis=1)
    top1 = float((rank[:, 0] == ql).mean())
    top5 = float((rank[:, :5] == ql[:, None]).any(1).mean())
    from sklearn.metrics import f1_score
    out = {"encoder": a.encoder, "n_catalog_images": len(files), "n_catalog_classes": len(names),
           "n_queries": len(Q), "n_queries_excluded": len(rows) - len(Q),
           "top1": top1, "top5": top5,
           "macro_f1": float(f1_score(ql, rank[:, 0], average="macro", zero_division=0))}
    print(json.dumps(out, indent=2))
    Path(a.out).mkdir(exist_ok=True)
    json.dump(out, open(Path(a.out) / f"ngd_recog_{a.encoder}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
