# Intelligent Retail Product Detection & Inventory Management

AIML PGCP Capstone, Project 3 (IIIT Hyderabad × TalentSprint).
Team: Jyothi, VM Srinivasa Karthik, ManiKandan G, Govardhan, Nikhil.

Pipeline: YOLO11 shelf detection (SKU-110K) → CLIP/DINOv2 recognition (RPC) → VLM auto-labeling
for unknown products → SQLite inventory, alerts and billing → LLM BI over read-only SQL → FastAPI + Streamlit.

## Layout

```
scripts/     reusable Python (data prep, training, eval)
notebooks/   Colab notebooks (thin: clone repo, call scripts)
data/        local datasets and generated labels (git-ignored)
```

Datasets, weights and `runs/` are never committed. Datasets are downloaded per session; weights and runs go to Google Drive.

## Local setup

```bash
git clone https://github.com/devilcoder73/retail-capstone.git
cd retail-capstone
uv sync            # or: python -m venv .venv && pip install pillow
```

## Deployment

FastAPI service (`scripts/api.py`) wrapping `pipeline.py` + `ollama_bi.py`:

```bash
uv run uvicorn api:app --app-dir scripts --port 8000   # local
curl -F "file=@shelf.jpg" -F "shelf_id=S1" -F "ingest=true" localhost:8000/detect
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
     -d '{"question": "what is low on shelf S1?"}'
```

Docker (api + streamlit + ollama):

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen3:8b   # first run only
# api :8000, dashboard :8501 — models/data bind-mounted from ./runs and ./data
```

Config env vars: `DETECTOR_WEIGHTS`, `CATALOG_NPZ`, `RESNET_CKPT`, `DB_PATH`,
`REJECT_THRESH`, `OLLAMA_URL`, `BI_MODEL`.

## Using Colab

1. **Datasets: nothing to upload.** The notebook downloads them fresh to Colab's local disk each session, so each
   member gets their own copy from the official source (the dataset licenses forbid redistribution).
   - SKU-110K comes from the authors' official link (~12 GB, no login).
   - RPC comes from Kaggle (~16 GB) and is only needed for recognition work. Set `USE_RPC = True` and add your Kaggle
     token to Colab 🔑 Secrets as `KAGGLE_USERNAME` / `KAGGLE_KEY`.
2. Open `notebooks/00_colab_setup.ipynb` in Colab: **File → Open notebook → GitHub tab**, then paste the repo URL.
   Or use `https://colab.research.google.com/github/devilcoder73/retail-capstone/blob/main/notebooks/00_colab_setup.ipynb`.
3. **Pushing from Colab (collaborators only):** cloning needs no token, since the repo is public. To push, create a GitHub
   fine-grained token (read/write *Contents* on this repo only). Add it in Colab's 🔑 **Secrets** panel as `GH_TOKEN`
   and allow notebook access. Never paste a token into a cell.
4. Run **Runtime → Change runtime type → GPU**, then run all cells. The notebook clones the repo, downloads the
   datasets to the local disk (`/content`), builds the YOLO labels, and mounts Drive for outputs.
5. **Saving work:** commit code from Colab with the push cell at the end of the notebook. Training outputs go to Drive.
   Colab's own **File → Save a copy in GitHub** also works for committing notebooks.

## Branching

Branch from `main` (`feat/<topic>`), then open a PR. One reviewer approves before merge.
