"""R3/R4/R5: embed RPC crops, build catalog index, evaluate retrieval recognition.

Encoders: clip (OpenCLIP ViT-B-32/laion2b_s34b_b79k), dinov2 (torch.hub dinov2_vits14).
Embeddings are L2-normalized; similarity = cosine (dot product). Catalog = RPC train exemplars
ONLY (doc rule: never index eval images). Class score = max over that class's exemplars, or
mean of its top-m exemplar scores (--agg max|top5).

Commands:
  encode  --encoder clip|dinov2 --manifest crops_manifest.csv --split val|test|train \
          [--text] --out out.npz
  eval    --catalog cat.npz --query q.npz --agg max|top5 [--text-catalog txt.npz --fuse 0.5]
  map     --npz out.npz          # nearest-exemplar + class-aggregated report
Metrics: Top-1, Top-5 (class level), macro-F1, per-class acc on request. model_version +
index_checksum stored in the npz for provenance.
Usage: uv run python scripts/embed_index.py encode --encoder clip --manifest data/rpc/crops/crops_manifest.csv --split val --out data/rpc/emb/clip_val.npz
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def load_encoder(name, device):
    if name == "clip":
        import open_clip
        model, _, prep = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        tok = open_clip.get_tokenizer("ViT-B-32")
        return model.to(device).eval(), prep, tok
    if name == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        from torchvision import transforms
        prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize((0.485, 0.456, 0.406),
                                                        (0.229, 0.224, 0.225))])
        return model.to(device).eval(), prep, None
    raise ValueError(name)


def checksum(paths):
    h = hashlib.sha256()
    for p in sorted(map(str, paths)):
        h.update(p.encode())
    return h.hexdigest()[:16]


def encode(args):
    from PIL import Image
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    model, prep, tok = load_encoder(args.encoder, device)

    rows = [r for r in csv.DictReader(open(args.manifest)) if r["split"] == args.split]
    base = Path(args.manifest).parent
    embs, labels, files = [], [], []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            chunk = rows[i:i + 64]
            if args.text:
                x = tok([(c.get("sku_name") or c.get("product_name") or
                          c["class_idx"]).replace("_", " ") for c in chunk]).to(device)
                e = model.encode_text(x)
            else:
                x = torch.stack([prep(Image.open(base / c["crop_path"]).convert("RGB"))
                                 for c in chunk]).to(device)
                e = model.encode_image(x) if hasattr(model, "encode_image") else model(x)
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
            labels += [int(c["class_idx"]) for c in chunk]
            files += [str(c["crop_path"]) for c in chunk]
            print(f"\r{i + len(chunk)}/{len(rows)}", end="", flush=True)
    np.savez_compressed(args.out, embs=np.concatenate(embs), labels=np.array(labels),
                        files=np.array(files), encoder=args.encoder,
                        index_checksum=checksum(files))
    print(f"\n-> {args.out} ({len(files)} crops)")


def evaluate(args):
    cat, q = np.load(args.catalog, allow_pickle=True), np.load(args.query, allow_pickle=True)
    C, Q = cat["embs"], q["embs"]
    labels = q["labels"]
    if args.max_queries and len(Q) > args.max_queries:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(Q), args.max_queries, replace=False))
        Q, labels = Q[idx], labels[idx]
    sims = Q @ C.T  # normalized -> cosine
    cat_labels = cat["labels"]
    ncat = int(cat_labels.max()) + 1
    m = 5 if args.agg == "top5" else 1

    def per_class_scores(S, clabels):
        cs = np.full((len(S), ncat), -1e9, dtype=np.float32)
        for c in range(ncat):
            block = S[:, clabels == c]
            if block.shape[1] == 0:
                continue
            if m == 1:
                cs[:, c] = block.max(axis=1)
            else:
                part = np.partition(block, -min(m, block.shape[1]), axis=1)
                cs[:, c] = part[:, -m:].mean(axis=1)
        return cs

    # class score: top-m mean of that class's exemplar sims (vectorized per class)
    class_scores = per_class_scores(sims, cat_labels)
    if args.text_catalog:
        t = np.load(args.text_catalog, allow_pickle=True)
        text_cs = per_class_scores(Q @ t["embs"].T, t["labels"])
        class_scores = (1 - args.fuse) * class_scores + args.fuse * text_cs
    top1 = class_scores.argmax(1)
    top5 = np.argsort(-class_scores, axis=1)[:, :5]
    acc1 = float((top1 == labels).mean())
    acc5 = float(np.mean([labels[i] in top5[i] for i in range(len(labels))]))

    from sklearn.metrics import f1_score
    macro_f1 = float(f1_score(labels, top1, average="macro", zero_division=0))
    out = {"n_query": len(Q), "agg": args.agg, "top1": acc1, "top5": acc5,
           "macro_f1": macro_f1, "catalog_checksum": str(cat["index_checksum"]),
           "query_checksum": str(q["index_checksum"]),
           "encoder": str(q["encoder"])}
    print(json.dumps(out, indent=2))
    Path(args.out or "results").mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.query).stem}_{args.agg}"
    json.dump(out, open(Path(args.out or "results") / f"{stem}.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--encoder", choices=["clip", "dinov2"], required=True)
    e.add_argument("--manifest", required=True)
    e.add_argument("--split", required=True)
    e.add_argument("--text", action="store_true", help="encode sku_name via CLIP text tower (R4)")
    e.add_argument("--out", required=True)
    v = sub.add_parser("eval")
    v.add_argument("--catalog", required=True)
    v.add_argument("--query", required=True)
    v.add_argument("--agg", choices=["max", "top5"], default="max")
    v.add_argument("--text-catalog")
    v.add_argument("--fuse", type=float, default=0.5)
    v.add_argument("--max-queries", type=int, default=0)
    v.add_argument("--out")
    a = ap.parse_args()
    encode(a) if a.cmd == "encode" else evaluate(a)
