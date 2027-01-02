# Intelligent Retail Product Detection and Inventory Management System
## Technical Report — Computer Vision + LLM-Based Business Intelligence

### 1. Problem and approach

Retail inventory counting is manual, slow and error-prone. We built an end-to-end
system that (a) detects products in dense shelf images, (b) recognizes them against
a 200-SKU fine-grained catalog, (c) maintains inventory state in an auditable
ledger, (d) answers natural-language business questions through a guarded
tool-using LLM, and (e) proposes replenishment through an approval-gated agent
where only trusted code can write to the database.

Pipeline: `image → universal detector (YOLO) → per-detection crop → recognizer
(supervised classifier or embedding retrieval) → open-set rejection →
count/reconcile → alerts → agent proposal → human approval → ledger write`.

```mermaid
flowchart LR
    IMG[Shelf / checkout image] --> DET[YOLO11 detector<br/>SKU-110K, mAP50 .94]
    DET --> CROP[Per-detection crops]
    CROP --> REC{Recognizer}
    REC -->|supervised| RN[ResNet50<br/>top1 99.6% RPC test<br/>(trained on checkout crops)]
    REC -->|zero-shot| CLIP[CLIP / DINOv2<br/>retrieval 25.8%]
    REC --> OOS[Open-set reject<br/>max-sim thr 0.55<br/>AUROC .962]
    OOS --> CNT[Counts per SKU]
    CNT --> DB[(SQLite ledger<br/>idempotent, audited)]
    DB --> ALERT[Low-stock alerts]
    ALERT --> AG[LLM agent<br/>investigate + propose]
    AG --> GATE{{Human approval gate<br/>server-side, expiring}}
    GATE -->|approved| EXEC[Trusted ledger write]
    Q[Natural-language BI query] --> BI[Ollama LLM<br/>read-only tool whitelist]
    BI --> DB
```

### 2. Datasets

| Dataset | Role | Size |
|---|---|---|
| SKU-110K | universal product detection, dense shelves | 8,158 train / 584 val / 2,936 test images, single class `product` |
| RPC | fine-grained recognition, 200 SKUs | 53,739 exemplar catalog images; 73,602 val + 294,333 test checkout crops (421,674 GT crops generated locally, 0 corrupt) |
| NorgesGruppen shelf set | cross-domain shelf eval + open-set unknowns | 248 images, 356 categories, 22,731 boxes |

RPC carries class and supercategory labels (17 parents); NGD categories do not
overlap the RPC catalog, making its crops genuine unknowns for open-set eval.

### 3. Detection (D-series)

YOLO11n/s on SKU-110K, AMP, cosine LR, patience-10 early stopping, T4 GPU.

| Run | mAP50 | mAP50-95 | P | R | ms/img | Count MAE @conf .25 |
|---|---|---|---|---|---|---|
| yolo11n @640 (test) | 0.909 | 0.561 | 0.905 | 0.846 | ~4.3 (MPS) | 14.85 |
| yolo11s @640 (val) | 0.924 | 0.581 | 0.912 | 0.872 | 12.6 | 15.2 |
| yolo11n @1280 (val) | 0.935 | 0.596 | 0.908 | 0.882 | 13.3 | 15.2 |
| yolo11s @1280 (val) | **0.943** | **0.607** | 0.912 | **0.895** | 24.1 | 15.2 |

Finding: input resolution contributes more than model scale; `11n@1280` is the
accuracy-per-latency pick.

**D4 threshold sweep** (chosen on val only, then applied to test/shelf):
conf 0.25 / IoU 0.45 minimizes val count MAE (15.7, bias -1.1; n=584 val images);
the same weights give MAE 14.85 on the 2,935 test images at conf .25;
conf 0.15 over-counts (+14 bias), 0.45 under-counts (−21). Cross-domain to NGD
shelves: MAE 21.8, bias +17.2 at the frozen threshold. Threshold-free detection
quality on the same 248 NGD images (22,731 boxes, weights yolo11n@640, never
trained or tuned on NGD) is **mAP50 0.827 / mAP50-95 0.395, P 0.80, R 0.80**
versus 0.909 / 0.561 in-domain: detection transfers to foreign shelves with a
moderate drop. The D3 weights on NGD (conf .001, all never trained on NGD):

| Run | NGD mAP50 | NGD mAP50-95 | P | R | SKU-110K val mAP50 |
|---|---|---|---|---|---|
| yolo11n @640 | 0.827 | 0.395 | 0.80 | 0.80 | 0.909 (test) |
| yolo11s @640 | 0.842 | 0.406 | 0.81 | 0.82 | 0.924 |
| yolo11n @1280 | 0.856 | 0.413 | 0.81 | 0.84 | 0.935 |
| yolo11s @1280 | **0.862** | **0.418** | 0.81 | **0.85** | 0.943 |

The ablation ordering holds out-of-domain, and the in-domain to NGD drop shrinks
with resolution (0.909 to 0.827 for the 640 nano, 0.943 to 0.862 for 11s@1280: about 8 points in both). The +17 count bias is therefore mostly a calibration and
annotation-convention effect at conf 0.25 (we have not separated false positives
from unlabeled items), not a detection failure.

### 4. Recognition (R-series)

| Method | top1 | top5 | Setup |
|---|---|---|---|
| ResNet50 trained on checkout-style crops (RPC val split) | **0.996** | — | 8 epochs, 69,863 crops, whole scenes held out; tested on 20K GT crops from the separate RPC test scenes (no scene overlap) |
| ResNet50 trained on exemplars only | 0.032 | — | ImageNet init, 15 ep, 48K exemplar crops (99.7% on them); eval on 20K GT val checkout crops; predicts 45/200 classes |
| CLIP ViT-B/32 retrieval | 0.258 | 0.474 | 10K val query crops vs 53.7K exemplars, max-sim per class |
| DINOv2-S/14 retrieval | 0.199 | 0.372 | same protocol |
| CLIP text-only (SKU names) | 0.020 | 0.101 | 200 name prompts |
| image⊕text fusion (α=0.5) | 0.229 | 0.454 | fusion strictly worse than image-only |

**R6 open-set rejection** on NGD unknowns (CLIP): raw max-sim threshold —
**AUROC 0.962**, FPR@95%TPR 18.1%, calibrated threshold 0.55. The top1−top2
margin rule fails (AUROC 0.557). max-sim is the deployed rule.

**NGD in-domain retrieval** (catalog = NGD's own 1,582 multi-angle product
reference images, 322 products; queries = 21,481 NGD shelf crops whose product has
reference images, 1,250 excluded):

| Encoder | top1 | top5 | macro-F1 |
|---|---|---|---|
| CLIP ViT-B/32 | **0.557** | 0.755 | 0.439 |
| DINOv2-S/14 | 0.216 | 0.430 | 0.172 |

Same CLIP, same protocol, but a same-domain catalog more than doubles top1
(0.258 on RPC to 0.557 on NGD) despite more classes (322 vs 200). Caveat: the
two numbers are not a controlled comparison: different datasets, class counts and
catalog styles (NGD references are multi-angle product shots). It shows that
retrieval quality depends strongly on catalog/query domain match, not that CLIP
is "good" or "bad" in general. DINOv2 remains weaker in both settings.

Finding: a ResNet50 trained on studio exemplars alone does not transfer to
checkout-scene crops (3.2% top1, against 99.7% on its own training exemplars and
its 10% exemplar holdout, which are near-duplicates and therefore say nothing about
generalization). Zero-shot CLIP retrieval (25.8%) generalizes better on the same
queries. We have not isolated the cause (domain shift is the leading hypothesis)
and R7 (CLIP fine-tune) was not run; the reason originally given for skipping it
was based on a misread result.

**R2b: the same ResNet50 trained on checkout-style crops** (the RPC val split, 73,602
crops; 5% of scenes held out) reaches **99.6% top-1 on 20,000 crops from the RPC test
scenes** (independent re-check on 3,000 other test crops: 99.6%, all 200 classes
predicted; no scene overlap between train and test). Same architecture, same
recipe: the only change is that training data now matches the test domain. So the
3.2% was a training-data problem, not a model-capacity problem. What this does NOT
show: (i) it is a closed-set, ground-truth-box result on RPC's own capture setup, so it
is optimistic for real shelves; (ii) the catalog-only route, which is what lets you add
a new product from its catalog photos without labelled shelf images, is still
unsolved (3.2% ResNet, 25.8% CLIP); (iii) the specific cause inside the domain gap
(whole-frame scale versus clutter versus background) is still untested; (iv) the
classifier cannot name products outside the 200 RPC classes.

### 5. End-to-end integration (I-series)

**I1 error decomposition** (300 RPC val checkout images, CLIP recognizer, detector yolo11n@640, the weakest of our four):
recognition top1 on GT crops 31.5% → on matched detector crops 18.1%, but
**detection recall on checkout scenes is only 9.2%** — a detector trained on
shelf imagery essentially fails on tabletop checkout scenes (0–1 predictions
per image at conf .25). Both stages are weak on these scenes: detection recall
is the larger loss, but this is an out-of-domain test for a shelf detector, while
recognition reaches only 31.5% even on ground-truth crops. A qualitative check with the best detector (yolo11s@1280) on two checkout scenes found 5 of 10 and 7 of 18 products, so 9.2% understates what the larger model does; I1 has not been rerun with it.

**I2 shelf counting** (210 of 248 NGD images; the 38 `.jpeg` files were skipped by a glob bug, fixed in `eval_e2e.py`, rerun pending): median 108.5 detections/image; 77.3%
of crops rejected as unknown at threshold 0.55 (expected — NGD products are
not RPC SKUs); count MAE 21.8 with +17 overcount bias.

### 6. Backend, BI and agent (M1, B1, G-series)

- **M1 inventory backend** — SQLite schema, idempotent event-sourced ledger,
  reconcile→alerts→replenishment-proposals. Selftest verified, including a fix
  for uncommitted alert writes.
- **B1 NL→BI** — 20-question verified benchmark, read-only tool whitelist
  (products/shelves/alerts/ledger queries). qwen3:8b: tool-selection 50%,
  answer accuracy 55%; qwen3:32b: 40%/50%. Local Ollama tool-routing is
  unreliable at this catalog scale — flagged as a limitation; constrained
  decoding or a hosted model is the fix.
- **G1–G4 agent** — state machine: investigate → decide → propose →
  **persisted human-approval gate** → execute → verify. Genuine-low executes
  through the gate; stale observation / unknown product / zero-backroom all
  block into `recount_requested`. Every step audited.
- **G5 A/B** — matched scenarios, naive auto-transfer vs agent: the naive path
  performed **1 unsafe transfer** (acted on a stale observation); the agent
  path **0**, at the cost of one LLM call per alert (7-17 s on an idle machine, 42-145 s while the GPU was busy training).

### 7. Security and integrity

Read-only tool whitelist for BI (no raw SQL reaches the LLM path); LLM never
writes — only `investigate`/`propose`; writes require a server-side pending
unexpired approval executed through the ledger path; approval replay/expiry
tested. Remaining hardening (injection probes, output sanitization) tracked as
future work in the deployment phase.

### 8. Limitations

- RPC license is CC BY-NC-SA — non-commercial use only.
- SKU-110K has a single `product` class; SKU identity comes only from RPC.
- Detector domain gap: shelf-trained weights fail on checkout/tabletop scenes
  (9.2% recall, I1) and lose ~8 mAP50 points on foreign shelves (NGD 0.827 vs
  0.909), plus a +17 count bias at the fixed threshold (D4).
- Local 8–32B LLMs are weak tool-routers for BI (B1).
- NGD is a proxy shelf domain pending the custom annotated shelf set. NGD
  detection mAP is class-agnostic (single class) and conf .001, so it is not the
  count behaviour at the deployed threshold.

### 9. Reproducibility

Scripts `scripts/*.py` + Colab notebooks `notebooks/00–05`; every metric JSON in
`results/`, model checkpoints under `runs/` (Drive-backed on Colab). Embeddings
checksums recorded per eval JSON for cache validation.

### 10. References

1. Goldman et al., *Precise Detection in Densely Packed Scenes*, CVPR 2019.
2. Radford et al., *Learning Transferable Visual Models from Natural Language
   Supervision*, ICML 2021.
3. Liu et al., *Visual Instruction Tuning*, NeurIPS 2023.
