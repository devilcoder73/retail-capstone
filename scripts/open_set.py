"""R6: open-set recognition — reject products absent from the catalog.

Given a catalog index npz (RPC exemplar embeddings) and query npz(s):
  - KNOWN queries: RPC eval crops whose class is in catalog -> should ACCEPT
  - UNKNOWN queries: (a) held-out RPC classes excluded from catalog, (b) NGD shelf crops,
    (c) degraded crops (blur/rotate) -> should REJECT
Score rules compared: max-sim, top1-top2 margin. Threshold frozen on a calibration split;
AUROC + FPR@95%TPR + false-accept rate reported on a disjoint eval split.

Usage: uv run python scripts/open_set.py --catalog emb/clip_train.npz \
         --known emb/clip_val.npz --unknown emb/clip_ngd.npz [--holdout-classes 40]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def class_scores(Q, cat, chunk=4096):
    """Max-sim per query against catalog + margin (top1 - top2 class score)."""
    labels = cat["labels"]
    ncat = int(labels.max()) + 1
    cs = np.empty((len(Q), ncat), dtype=np.float32)
    for i in range(0, len(Q), chunk):
        sims = Q[i:i + chunk] @ cat["embs"].T
        for c in range(ncat):
            mask = labels == c
            cs[i:i + chunk, c] = sims[:, mask].max(1) if mask.any() else -1.0
    srt = np.sort(cs, axis=1)
    return cs, srt[:, -1], srt[:, -1] - srt[:, -2]


def auroc(known_scores, unk_scores):
    """P(random known > random unknown)."""
    k, u = np.sort(known_scores), np.sort(unk_scores)
    return float(np.mean(np.searchsorted(u, k, side="right") / len(u)))


def fpr_at_tpr(known_scores, unk_scores, target_tpr=0.95):
    thr = np.quantile(known_scores, 1 - target_tpr)
    return float((unk_scores >= thr).mean()), float(thr)


def run(cat, known, unknown, seed=0):
    rng = np.random.default_rng(seed)
    K_cs, K_max, K_marg = class_scores(known["embs"], cat)
    U_cs, U_max, U_marg = class_scores(unknown["embs"], cat)
    # split both halves: calibrate / eval
    kidx = rng.permutation(len(K_max)); uidx = rng.permutation(len(U_max))
    kh, uh = len(K_max) // 2, len(U_max) // 2
    cal = (K_max[kidx[:kh]], U_max[uidx[:uh]], K_marg[kidx[:kh]], U_marg[uidx[:uh]])
    ev = (K_max[kidx[kh:]], U_max[uidx[uh:]], K_marg[kidx[kh:]], U_marg[uidx[uh:]])

    out = {}
    for name, ci, ei in [("max_sim", (cal[0], cal[1]), (ev[0], ev[1])),
                         ("margin", (cal[2], cal[3]), (ev[2], ev[3]))]:
        thr = float(np.quantile(ci[0], 0.05))  # TPR=95% on calibration
        out[name] = {"calib_threshold": thr,
                     "eval_AUROC": auroc(ei[0], ei[1]),
                     "eval_FPR_at_95TPR": float((ei[1] >= thr).mean()),
                     "eval_known_acc_at_thr": float((ei[0] >= thr).mean())}
        # also AUROC on calibration for sanity
        out[name]["calib_AUROC"] = auroc(ci[0], ci[1])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--known", required=True)
    ap.add_argument("--unknown", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cat = np.load(a.catalog, allow_pickle=True)
    known = np.load(a.known, allow_pickle=True)
    unk = np.load(a.unknown, allow_pickle=True)
    res = run(cat, known, unk)
    res.update(catalog=a.catalog, known=a.known, unknown=a.unknown,
               encoder=str(cat["encoder"]))
    print(json.dumps(res, indent=2))
    Path(a.out).mkdir(exist_ok=True)
    json.dump(res, open(Path(a.out) / f"open_set_{Path(a.known).stem}_vs_{Path(a.unknown).stem}.json", "w"), indent=2)
