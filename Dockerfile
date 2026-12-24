# AxiomForge Multi-Agent Career Intelligence Platform
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source
COPY app ./app
COPY ui ./ui
COPY samples ./samples
COPY scripts ./scripts
COPY eval ./eval
COPY .env.example ./.env.example

# Pre-generate sample_resume.pdf and create runtime directories
RUN python scripts/generate_samples.py && mkdir -p /app/data/chroma_db

# Create non-root runtime user
RUN useradd -m -u 1000 axiom && chown -R axiom:axiom /app
USER axiom

EXPOSE 8000 8501

# Default container runs FastAPI backend (override command in docker-compose for Streamlit)
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
