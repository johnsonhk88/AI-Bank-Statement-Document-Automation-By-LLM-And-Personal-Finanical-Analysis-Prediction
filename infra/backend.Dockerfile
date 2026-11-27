FROM python:3.11-slim
WORKDIR /app

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG INSTALL_OCR=0

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential libpq-dev \
      $([ "$INSTALL_OCR" = "1" ] && echo tesseract-ocr) \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
COPY backend/requirements-ocr.txt /app/backend/requirements-ocr.txt

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch --index-url ${TORCH_INDEX}

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r /app/backend/requirements.txt \
 && if [ "$INSTALL_OCR" = "1" ]; then pip install --no-cache-dir -r /app/backend/requirements-ocr.txt; fi

COPY backend/ /app/backend/
COPY skills/ /app/skills/
COPY data/ /app/data/
ENV PYTHONPATH=/app/backend:/app/skills
