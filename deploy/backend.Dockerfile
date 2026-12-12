FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS build
COPY pyproject.toml README.md ./
COPY src/ src/
COPY deploy/requirements-serving.txt /tmp/requirements-serving.txt
RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir \
        -c /tmp/requirements-serving.txt '.[backend]'
COPY data/evaluation/ data/evaluation/
RUN --network=none /opt/venv/bin/python -m modelstress.staging --root /app \
    && find /app/data/generated/dev /app/data/transformed/dev -name annotations.json -delete

FROM base AS runtime
ENV PATH="/opt/venv/bin:$PATH" MODELSTRESS_PUBLIC=1
COPY --from=build /opt/venv /opt/venv
COPY --from=build /app/data/generated/dev /app/data/generated/dev
COPY --from=build /app/data/transformed/dev /app/data/transformed/dev
COPY --from=build /app/data/backend/index.sqlite /app/data/backend/index.sqlite
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=3 \
  CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/healthz', timeout=3).close()"]
CMD ["uvicorn", "modelstress.backend:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-server-header"]
