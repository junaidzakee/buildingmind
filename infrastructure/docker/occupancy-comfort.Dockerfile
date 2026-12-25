# BuildingMind S2 occupancy-comfort image (API and worker share it). Build context: repository root.
#   docker compose --profile ml build occupancy-comfort

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BM_REPO_ROOT=/repo BM_ARTEFACT_ROOT=/repo/data/derived \
    NUMBA_CACHE_DIR=/tmp/numba-cache
# XGBoost and PyTorch need the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
# CPU-only PyTorch first, from the PyTorch index (the PyPI Linux wheel pulls in CUDA libraries);
# the LSTM and GRU occupancy models are small and CPU-only.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
# Installs stay within the versions the tests run on (the same file CI uses).
COPY ml-services/constraints.txt ml-services/constraints.txt
COPY ml-services/common ml-services/common
COPY ml-services/occupancy-comfort/pyproject.toml ml-services/occupancy-comfort/pyproject.toml
COPY ml-services/occupancy-comfort/occupancy ml-services/occupancy-comfort/occupancy
RUN pip install -c ml-services/constraints.txt ./ml-services/common ./ml-services/occupancy-comfort
RUN useradd --system --uid 10001 app && mkdir -p /repo/data && chown app /repo/data
USER app
EXPOSE 8102
HEALTHCHECK --interval=10s --timeout=3s --retries=30 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8102/health').status==200 else 1)"
CMD ["uvicorn", "occupancy.main:app", "--host", "0.0.0.0", "--port", "8102"]
