# Retail Automation — Experiment Results

All numbers are from verified runs; artifacts in `results/`, `runs/`, `data/rpc/emb/`.
Datasets: SKU-110K (detection, 8,158 train / 584 val / 2,936 test), RPC (200 SKUs;
53,739 exemplars, 73,602 val / 294,333 test crops), NorgesGruppen (248 shelf images,
356 categories + unknown class; domain-eval set).

## Detection (D-series)

| Run | mAP50 | mAP50-95 | P | R | Notes |
|---|---|---|---|---|---|
| D2 yolo11n @640 (test) | 0.909 | 0.561 | 0.905 | 0.846 | 50 ep MPS, count MAE 14.85 @conf .25, ~4.3 ms/img |
| D3 yolo11s @640 (val) | 0.924 | 0.581 | 0.912 | 0.872 | MAE 15.2 @conf .25, 12.6 ms/img T4 |
| D3 yolo11n @1280 (val) | 0.935 | 0.596 | 0.908 | 0.882 | MAE 15.2, 13.3 ms/img — near-zero cost |
| D3 yolo11s @1280 (val) | **0.943** | **0.607** | 0.912 | **0.895** | best quality; 24.1 ms/img (~2× latency) |

**D4 — threshold sweep (chosen on val only):** conf 0.25 / IoU 0.45 → VAL count
MAE 15.7, bias −1.05 (test MAE at conf .25 is 14.85) (near-unbiased; conf .15 → +14.0, conf .45 → −21.0).
Domain eval on NGD shelves at chosen thresholds: **MAE 21.8, bias +17.2**.
NGD detection (yolo11n@640, 248 imgs, 22,731 boxes, class-agnostic, conf .001):
**mAP50 0.827, mAP50-95 0.395, P 0.80, R 0.80** vs 0.909/0.561 in-domain, so
detection transfers moderately; the count bias is mostly threshold/annotation
effects (false positives vs unlabeled items not separated).
D3 weights on NGD mAP50: 11s@640 .842, 11n@1280 .856, 11s@1280 **.862** (same ordering as in-domain).

## Recognition (R-series)

| Method | top1 | top5 | Eval |
|---|---|---|---|
| R2b ResNet50 (trained on checkout-style crops) | **0.996** | — | 20K GT test crops from separate scenes; closed set, RPC capture setup |
| R2 ResNet50 (trained on exemplars only) | 0.032 | — | 20K GT val checkout crops; 99.7% on training exemplars, 45/200 classes ever predicted |
| R3 CLIP ViT-B/32 retrieval | 0.258 | 0.474 | 10K val queries vs 53.7K exemplars |
| R5 DINOv2-S/14 retrieval | 0.199 | 0.372 | same protocol |
| R4 text-only (names) | 0.020 | 0.101 | 200 text prompts |
| R4 image⊕text fusion 0.5 | 0.229 | 0.454 | fusion hurts vs image-only |

**R6 open-set (CLIP, NGD unknowns):** max-sim rule — AUROC **0.962**,
FPR@95%TPR 18.1%, calib threshold 0.550. Top1−top2 margin: useless (0.557).

**NGD in-domain retrieval** (NGD's own 1,582 reference images, 322 products; 21,481
queries): CLIP top1 **0.557** / top5 0.755 / macro-F1 0.439; DINOv2 0.216 / 0.430 / 0.172.
Not a controlled comparison with RPC (different data/classes/catalog) but shows
catalog-domain match matters a lot for retrieval.

Headline: a ResNet50 trained only on studio exemplars collapses on checkout-scene
crops (3.2% top1 vs 99.7% on its own training exemplars): severe exemplar-to-checkout
domain shift. Zero-shot CLIP retrieval (25.8%) generalizes far better on the same
queries. Training the same ResNet on checkout-style crops (R2b) gives 99.6% top-1 on 20K
held-out test crops, so the failure was a training-data domain problem. Caveats: closed set,
ground-truth boxes, RPC's own capture setup; the catalog-only route is still unsolved.

## Integration (I-series)

**I1 error decomposition** (300 RPC val checkout images, CLIP recognizer):

| Path | Value |
|---|---|
| Detection recall @IoU50 on checkout scenes (yolo11n@640 only; best model 11s@1280 found 5/10 and 7/18 products on two sample scenes, I1 not rerun) | **0.092** — domain gap: shelf-trained detector misses ~91% of checkout items (0-1 preds/image at conf .25) |
| Recognition top1 on GT crops | 0.315 |
| Recognition top1 on matched predicted crops | 0.181 |
| Conclusion | both stages are weak on checkout scenes (e2e about 0.09 x 0.18 = 1.7%); detection is the larger loss but this is out-of-domain for a shelf detector; recognition is weak even on GT crops (31.5%) |

**I2 end-to-end shelf counting** (210 NGD images): median predicted count
108.5/image; mean unknown-reject rate 77.3% @thr 0.55 (expected — NGD products
aren't in the 200-SKU RPC catalog); count MAE 21.8, bias +17.2 (detector
overcounts facings vs products).

## Backend / BI / Agent (M, B, G)

- **M1**: SQLite schema, idempotent ledger, reconcile→alerts→replenishment
  proposals; selftest + bug fix (uncommitted alert writes).
- **B1 BI benchmark** (20 verified Q&A, read-only tool whitelist):
  qwen3:8b — tool-selection 50%, answer acc 55%; qwen3:32b — 40%/50%.
  Local Ollama tool-routing is unreliable at 200-SKU scale; fix = constrained
  decoding or hosted model (noted as limitation).
- **G1–G4**: approval-gated agent — normal executes through gate; stale →
  recount; unknown → recount; zero-backroom → qty-0 proposal. All audited.
- **G5 A/B**: naive auto-transfer executes **1 unsafe transfer** (stale obs);
  agent path **0 unsafe**, cost 1 LLM call per alert (7-17 s idle, 42-145 s under load). n = 4 scenarios, 1 run each: a demonstration, not a statistical result.

## Known limitations
- RPC is CC BY-NC-SA (non-commercial only).
- SKU-110K single class "product" — no SKU identity for D-series.
- NGD as shelf-domain proxy pending custom annotated shelf set.
- R7 CLIP fine-tune not run; the earlier reason (R2 dominates) was wrong, see R2.
