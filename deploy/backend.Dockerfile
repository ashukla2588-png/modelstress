FROM python:3.13-slim AS build
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY deploy/requirements-serving.txt /tmp/requirements-serving.txt
RUN python -m pip install --no-cache-dir --target /opt/packages \
        -c /tmp/requirements-serving.txt '.[backend]' \
    && python -m pip install --no-cache-dir -c /tmp/requirements-serving.txt Pillow
ENV PYTHONPATH=/opt/packages
COPY data/evaluation/ data/evaluation/
RUN --network=none python -m modelstress.staging --root /app \
    && find /app/data/generated/dev /app/data/transformed/dev -name annotations.json -delete

FROM cgr.dev/chainguard/wolfi-base:latest AS runtime
# Keep the build toolchain out of the serving image and use patched runtime libraries.
RUN apk upgrade --no-cache \
    && apk add --no-cache python-3.13 libgomp libstdc++ 'sqlite-libs>=3.54.0'
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONPATH=/opt/packages MODELSTRESS_PUBLIC=1
COPY --from=build /opt/packages /opt/packages
COPY --from=build /app/data/generated/dev /app/data/generated/dev
COPY --from=build /app/data/transformed/dev /app/data/transformed/dev
COPY --from=build /app/data/backend/index.sqlite /app/data/backend/index.sqlite
USER 10001:10001
RUN --network=none python3.13 -c "import importlib.util, sys, sqlite3, cv2, scipy.stats, uvicorn, modelstress.backend; \
    print(sys.version, sqlite3.sqlite_version); \
    assert sys.version_info[:2] == (3, 13) and sqlite3.sqlite_version_info >= (3, 54, 0); \
    assert all(importlib.util.find_spec(name) is None for name in ('PIL', 'pip', 'setuptools', 'wheel', 'build'))"
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=3 \
  CMD ["python3.13", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/healthz', timeout=3).close()"]
ENTRYPOINT ["python3.13", "-m", "uvicorn"]
CMD ["modelstress.backend:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-server-header"]
