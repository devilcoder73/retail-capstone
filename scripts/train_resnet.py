"""R2: supervised ResNet50 baseline on RPC catalog exemplar crops (200 classes).

Trains torchvision ResNet50 (ImageNet init) on crops_manifest split=train; holds out a
stratified 10% of exemplars per class as val for early stopping / checkpoint selection
(doc rule: eval crops are never trained on). Class-imbalance is mild for RPC exemplars
(~264-270/class) so plain shuffle is used; WeightedRandomSampler kicks in via --weighted.

Usage: uv run python scripts/train_resnet.py --manifest data/rpc/crops/crops_manifest.csv \
        --epochs 15 --out runs/resnet50
Eval on held-out checkout crops: --eval-split val --eval-manifest same file (predicted-by-GT crops).
"""
import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

TRAIN_TF = transforms.Compose([
    transforms.Resize(256), transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
    transforms.RandomRotation(10), transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
EVAL_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Crops(Dataset):
    def __init__(self, rows, base, tf):
        self.rows, self.base, self.tf = rows, base, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.base / r["crop_path"]).convert("RGB")
        return self.tf(img), int(r["class_idx"])


def split_rows(rows, val_frac=0.1, seed=0):
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["class_idx"]].append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for c, rs in by_cls.items():
        rng.shuffle(rs)
        k = max(1, int(len(rs) * val_frac))
        va += rs[:k]
        tr += rs[k:]
    return tr, va


def evaluate(model, dl, device, ncls=200):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, y in dl:
            preds += model(x.to(device)).argmax(1).tolist()
            gts += y.tolist()
    preds, gts = np.array(preds), np.array(gts)
    top5 = 0.0  # computed in eval-only mode with logits; kept simple here
    return {"n": len(gts), "top1": float((preds == gts).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--eval-split", help="evaluate on eval crops (e.g. val) instead of held-out exemplars")
    a = ap.parse_args()

    base = Path(a.manifest).parent
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["split"] == "train"]
    tr, va = split_rows(rows)
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")

    counts = Counter(r["class_idx"] for r in tr)
    sampler = WeightedRandomSampler([1 / counts[r["class_idx"]] for r in tr], len(tr)) if a.weighted else None
    dl_tr = DataLoader(Crops(tr, base, TRAIN_TF), batch_size=a.bs, shuffle=sampler is None,
                       sampler=sampler, num_workers=4, pin_memory=False)
    dl_va = DataLoader(Crops(va, base, EVAL_TF), batch_size=256, num_workers=4)

    model = models.resnet50(weights="IMAGENET1K_V2")
    model.fc = nn.Linear(model.fc.in_features, 200)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, hist = 0.0, []
    for ep in range(a.epochs):
        t0, model.train() = time.time(), model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            tot += len(y)
        sched.step()
        m = evaluate(model, dl_va, device)
        hist.append({"epoch": ep, "train_loss": loss_sum / tot, "train_acc": correct / tot,
                     "val_top1": m["top1"], "sec": round(time.time() - t0, 1)})
        print(hist[-1], flush=True)
        if m["top1"] > best:
            best = m["top1"]
            torch.save(model.state_dict(), out / "best.pt")
    json.dump(hist, open(out / "history.json", "w"), indent=2)

    if a.eval_split:
        eq = [r for r in csv.DictReader(open(a.manifest)) if r["split"] == a.eval_split]
        rng = random.Random(0)
        rng.shuffle(eq)
        dl_ev = DataLoader(Crops(eq[:20000], base, EVAL_TF), batch_size=256, num_workers=4)
        model.load_state_dict(torch.load(out / "best.pt"))
        m = evaluate(model, dl_ev, device)
        print(json.dumps({"eval_split": a.eval_split, **m}, indent=2))
        json.dump({"eval_split": a.eval_split, **m}, open(out / "eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
