FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STAGECOACH_DB_PATH=/app/data/stagecoach.db

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
      "numpy==1.26.4" \
      "protobuf==4.25.9" \
      .

COPY app ./app
COPY data ./data
COPY ml ./ml
COPY models ./models
COPY static ./static
RUN mkdir -p /app/voices

# RVC voice models (~865 MB) are NOT baked into the image: they are mounted at
# runtime via docker-compose (./backend/voices -> /app/voices). Without them the
# backend falls back to Edge-TTS voices.

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
