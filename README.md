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

Datasets, weights and `runs/` are never committed. Keep them on Google Drive.

## Local setup

```bash
git clone https://github.com/devilcoder73/retail-capstone.git
cd retail-capstone
uv sync            # or: python -m venv .venv && pip install pillow
```

## Using Colab

1. **One-time:** upload `SKU110K_fixed.tar.gz` (11 GB) to `My Drive/retail-capstone/`.
   Each member downloads their own copy (dataset licenses forbid redistribution).
   For recognition work also upload the RPC Kaggle zip as `My Drive/retail-capstone/rpc_archive.zip` and set `USE_RPC = True`.
2. Open `notebooks/00_colab_setup.ipynb` in Colab: **File → Open notebook → GitHub tab**, then paste the repo URL.
   Or use `https://colab.research.google.com/github/devilcoder73/retail-capstone/blob/main/notebooks/00_colab_setup.ipynb`.
3. **Pushing from Colab (collaborators only):** cloning needs no token, since the repo is public. To push, create a GitHub
   fine-grained token (read/write *Contents* on this repo only). Add it in Colab's 🔑 **Secrets** panel as `GH_TOKEN`
   and allow notebook access. Never paste a token into a cell.
4. Run **Runtime → Change runtime type → GPU**, then run all cells. The notebook clones the repo, copies the dataset
   from Drive to the local disk (`/content`), and builds the YOLO labels.
5. **Saving work:** commit code from Colab with the push cell at the end of the notebook. Training outputs go to Drive.
   Colab's own **File → Save a copy in GitHub** also works for committing notebooks.

## Branching

Branch from `main` (`feat/<topic>`), then open a PR. One reviewer approves before merge.
