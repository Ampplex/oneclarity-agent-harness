FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml /app/pyproject.toml
COPY backend /app/backend
COPY docker/backend-entrypoint.sh /usr/local/bin/oneclarity-backend-entrypoint

RUN pip install --no-cache-dir -e .
RUN chmod +x /usr/local/bin/oneclarity-backend-entrypoint

ENV PYTHONPATH=/app/backend
EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/oneclarity-backend-entrypoint"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
