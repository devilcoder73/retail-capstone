FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

# CPU-only torch first so ultralytics doesn't pull multi-GB CUDA wheels
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY scripts/ scripts/
COPY dashboard/ dashboard/

# Models + data are bind-mounted at runtime (see docker-compose.yml):
#   ./runs -> /app/runs   (detector weights)
#   ./data -> /app/data   (embedding catalogs, inventory.db)
EXPOSE 8000 8501

CMD ["uvicorn", "api:app", "--app-dir", "scripts", "--host", "0.0.0.0", "--port", "8000"]
