FROM node:24-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund
COPY frontend/ ./
RUN --network=none npm run build

FROM python:3.13-slim AS snapshot
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ src/
COPY deploy/requirements-serving.txt /tmp/constraints.txt
RUN python -m pip install --no-cache-dir -c /tmp/constraints.txt '.[backend,generation]'
COPY data/evaluation/ data/evaluation/
RUN --network=none python -m modelstress.staging --root /app \
    && find data/generated/dev data/transformed/dev -name annotations.json -delete

FROM python:3.13-slim AS packages
COPY deploy/requirements-render.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all --target /opt/serve -r /tmp/requirements.txt

FROM cgr.dev/chainguard/wolfi-base:latest AS runtime
RUN apk upgrade --no-cache \
    && apk add --no-cache python-3.13 nginx-mainline nginx-mainline-mime-types 'sqlite-libs>=3.54.0'
WORKDIR /app
ENV PYTHONPATH=/opt/serve PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODELSTRESS_PUBLIC=1 PORT=10000
COPY --from=packages /opt/serve /opt/serve
COPY src/modelstress/__init__.py src/modelstress/backend.py src/modelstress/measurements.py /opt/serve/modelstress/
COPY --from=snapshot /app/data/generated/dev /app/data/generated/dev
COPY --from=snapshot /app/data/transformed/dev /app/data/transformed/dev
COPY --from=snapshot /app/data/backend/index.sqlite /app/data/backend/index.sqlite
COPY --from=snapshot /app/data/backend/index.analytics.json /app/data/backend/index.analytics.json
COPY --from=frontend /app/frontend/dist /usr/share/nginx/html
COPY deploy/nginx.conf /etc/nginx/nginx.conf
COPY deploy/render.py /app/render.py
USER 10001:10001
RUN --network=none python3.13 -c "import importlib.util, sqlite3, modelstress.backend; \
    assert sqlite3.sqlite_version_info >= (3, 54, 0); \
    assert all(importlib.util.find_spec(name) is None for name in ('PIL', 'cv2', 'numpy', 'pandas', 'scipy', 'matplotlib', 'pip', 'setuptools', 'modelstress.providers', 'modelstress.dataset', 'modelstress.staging'))"
EXPOSE 10000
HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
  CMD ["python3.13", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/api/healthz', timeout=3).close()"]
ENTRYPOINT ["python3.13", "/app/render.py"]
