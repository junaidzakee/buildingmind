#!/usr/bin/env bash
# Runs the data-ingestion worker locally against the docker-compose database, as the
# least-privilege bm_ingestion login. Arguments are passed on (--drain, --once).
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
export BM_DB_HOST=localhost BM_DB_PORT=5432 BM_DB_USER=bm_ingestion BM_DB_PASSWORD="$BM_INGESTION_DB_PASSWORD"
export BM_REPO_ROOT="$PWD" BM_ARTEFACT_ROOT="$PWD/data/derived"
exec ml-services/.venv/bin/python -m ingestion.worker "$@"
