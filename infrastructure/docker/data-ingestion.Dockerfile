# BuildingMind data-ingestion image (API and worker share it). Build context: repository root.
#   docker compose --profile ml build data-ingestion
# The repository's contracts/ are baked in; datasets are bind-mounted read-only at /repo/data.

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BM_REPO_ROOT=/repo BM_ARTEFACT_ROOT=/repo/data/derived
WORKDIR /repo
# Installs stay within the versions the tests run on (the same file CI uses).
COPY ml-services/constraints.txt ml-services/constraints.txt
COPY ml-services/common ml-services/common
COPY ml-services/data-ingestion/pyproject.toml ml-services/data-ingestion/pyproject.toml
COPY ml-services/data-ingestion/ingestion ml-services/data-ingestion/ingestion
RUN pip install -c ml-services/constraints.txt ./ml-services/common ./ml-services/data-ingestion
COPY contracts contracts
RUN useradd --system --uid 10001 app && mkdir -p /repo/data && chown app /repo/data
USER app
EXPOSE 8100
HEALTHCHECK --interval=10s --timeout=3s --retries=30 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8100/health').status==200 else 1)"
CMD ["uvicorn", "ingestion.main:app", "--host", "0.0.0.0", "--port", "8100"]
