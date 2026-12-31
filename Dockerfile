# Image unique pour l'API, l'interface, le bot Telegram et la préparation (ingestion).
FROM python:3.12-slim AS deps
RUN pip install --no-cache-dir uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
# Versions exactes de uv.lock ; torch est pris dans sa variante CPU (sans les bibliothèques CUDA, plusieurs Go).
RUN uv export --frozen --no-emit-project --no-hashes --extra ui --prune torch -o requirements.txt \
 && uv export --frozen --no-emit-project --no-hashes | grep -E '^torch==' > torch.txt \
 && uv venv /venv \
 && VIRTUAL_ENV=/venv uv pip install --no-cache -r torch.txt --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
 && VIRTUAL_ENV=/venv uv pip install --no-cache -r requirements.txt

FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 maintidoc
COPY --from=deps /venv /venv
WORKDIR /app
COPY src ./src
COPY prompts ./prompts
COPY ui ./ui
COPY scripts ./scripts
ENV PATH=/venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/modeles/hf
RUN mkdir -p /modeles /app/data && chown -R maintidoc /modeles /app/data
USER maintidoc
EXPOSE 8000 8501
CMD ["uvicorn", "maintidoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
