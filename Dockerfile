FROM python:3.11-slim

# Avoid Python writing .pyc files and ensure logs flush immediately.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install uv for reproducible dependency sync via uv.lock.
RUN pip install --no-cache-dir uv

# Copy dependency metadata first to leverage Docker layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copy runtime assets for inference service.
COPY api.py ./
COPY static ./static
COPY saved_model ./saved_model
COPY dataset ./dataset

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
