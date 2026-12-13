FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/backend/data/.hf_cache

WORKDIR /app

# Install Tesseract OCR (with English traineddata) and runtime libs for PyTorch/ONNX/ChromaDB
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheels when EMBEDDING_DEVICE=cpu,
# then install all declared backend dependencies.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r /app/backend/requirements.txt

COPY backend/app /app/backend/app

RUN mkdir -p /app/backend/data/uploads /app/backend/data/chroma

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
