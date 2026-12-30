# BuildingMind S6 optimization image (API and worker share it). Build context: repository root.
#   docker compose --profile ml build optimization

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BM_REPO_ROOT=/repo BM_ARTEFACT_ROOT=/repo/data/derived
WORKDIR /repo
# Installs stay within the versions the tests run on (the same file CI uses).
COPY ml-services/constraints.txt ml-services/constraints.txt
COPY ml-services/common ml-services/common
COPY ml-services/optimization/pyproject.toml ml-services/optimization/pyproject.toml
COPY ml-services/optimization/optimization ml-services/optimization/optimization
# Docker Desktop's VM network can stall well past pip's 15-s default read timeout, and a failed build
# discarded every download. A BuildKit cache mount keeps pip's downloads across attempts and rebuilds
# (outside the image); the longer timeout and retries ride out stalls. pip treats any non-empty
# PIP_NO_CACHE_DIR, even 0, as "no cache", so it is unset for this step only. Same pinned packages,
# same resolution: build-time only.
RUN --mount=type=cache,target=/root/.cache/pip \
    env -u PIP_NO_CACHE_DIR PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    pip install -c ml-services/constraints.txt ./ml-services/common ./ml-services/optimization
RUN useradd --system --uid 10001 app && mkdir -p /repo/data && chown app /repo/data
USER app
EXPOSE 8105
HEALTHCHECK --interval=10s --timeout=3s --retries=30 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8105/health').status==200 else 1)"
CMD ["uvicorn", "optimization.main:app", "--host", "0.0.0.0", "--port", "8105"]
