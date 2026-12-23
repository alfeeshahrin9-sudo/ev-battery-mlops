# syntax=docker/dockerfile:1.7
# Multi-target image:
#   --target pipeline : Phase 1 data pipeline + tests (reproducible ingestion anywhere)
#   --target train    : Phase 2-3 feature extraction, ML/GRU training, ONNX export & benchmark
#   --target api      : slim FastAPI + ONNX Runtime serving image (default)

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN useradd --create-home --uid 1000 app

# ---------------------------------------------------------------- pipeline
FROM base AS pipeline
COPY requirements-core.txt .
RUN pip install -r requirements-core.txt
COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
COPY tests ./tests
RUN mkdir -p data && chown -R app:app /app
USER app
CMD ["python", "-m", "src.data.build"]

# ---------------------------------------------------------------- train
FROM base AS train
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-core.txt requirements-train.txt ./
RUN pip install -r requirements-train.txt
COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
COPY api ./api
COPY tests ./tests
RUN mkdir -p data artifacts mlruns && chown -R app:app /app
USER app
CMD ["python", "-m", "src.pipeline"]

# ---------------------------------------------------------------- dashboard
FROM pipeline AS dashboard
COPY dashboard ./dashboard
USER root
RUN mkdir -p data artifacts && chown -R app:app /app
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/health').status==200 else 1)"
CMD ["python", "dashboard/app.py"]

# ---------------------------------------------------------------- api
FROM base AS api
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt
COPY api ./api
RUN mkdir -p artifacts && chown -R app:app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
