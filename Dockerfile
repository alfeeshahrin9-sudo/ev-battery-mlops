# syntax=docker/dockerfile:1.7
# Multi-target image:
#   --target pipeline : Phase 1 data pipeline + tests (reproducible ingestion anywhere)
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
