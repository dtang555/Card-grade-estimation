# --- Stage 1: build the React interface ---
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: Python API that serves the built interface ---
FROM python:3.12-slim
WORKDIR /app

# CPU-only PyTorch keeps the image around 1 GB instead of several
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY image_analysis ./image_analysis
COPY pyproject.toml ./
COPY --from=frontend /frontend/dist ./frontend/dist

# Download the trained weights at build time so startup is fast.
# On Hugging Face Spaces, set MODEL_REPO as a Space variable (Settings > Variables);
# Spaces passes variables to the build as build args. CI builds without it.
ARG MODEL_REPO=""
RUN if [ -n "$MODEL_REPO" ]; then \
      python -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL_REPO', 'resnet18_full_weighted.pt', local_dir='models')"; \
    else \
      echo "MODEL_REPO not set: building without weights (API will return 503)"; \
    fi

# PRELOAD_MODEL loads weights when the server starts; TORCH_THREADS matches the free CPU tier.
ENV PORT=7860 HOME=/tmp PRELOAD_MODEL=1 TORCH_THREADS=2
EXPOSE 7860
CMD gunicorn -b 0.0.0.0:${PORT} -w 1 --timeout 120 image_analysis.app:app
