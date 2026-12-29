FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SHIFT_DATA_DIR=/data \
    SHIFT_MODELS_DIR=/models

RUN groupadd --system shift && useradd --system --gid shift --create-home shift

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE-SHIFT ./
COPY src ./src
COPY configs ./configs
COPY examples ./examples
COPY migrations ./migrations

RUN pip install --no-cache-dir "uv==0.11.14" \
    && uv pip install --system --no-cache ".[api,connectors]" \
    && mkdir -p /data /models \
    && chown -R shift:shift /app /data /models

USER shift
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["shift", "serve", "--config", "/app/configs/local.toml", "--host", "0.0.0.0", "--port", "8000", "--snapshot-dir", "/models/SmolLM2-135M-Instruct", "--allow-root", "/app/examples"]
