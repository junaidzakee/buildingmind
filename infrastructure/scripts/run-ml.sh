#!/usr/bin/env bash
# Runs a Python module of an ML service locally against the docker-compose database, as
# that service's own least-privilege login.
#
#   ./infrastructure/scripts/run-ml.sh forecasting forecasting.worker --drain
#   ./infrastructure/scripts/run-ml.sh forecasting forecasting.experiments ablation --building b-solace
#   ./infrastructure/scripts/run-ml.sh ingestion ingestion.worker --drain
#   ./infrastructure/scripts/run-ml.sh occupancy occupancy.experiments occupancy --building b-robod
#   ./infrastructure/scripts/run-ml.sh anomaly anomaly.experiments lbnl
#   ./infrastructure/scripts/run-ml.sh twin twin.experiments train --building b-dfab
#   ./infrastructure/scripts/run-ml.sh optimization optimization.rl
set -euo pipefail
cd "$(dirname "$0")/../.."
service="$1"; module="$2"; shift 2
set -a; . ./.env; set +a
case "$service" in
  ingestion)   user=bm_ingestion;   pass="$BM_INGESTION_DB_PASSWORD" ;;
  forecasting) user=bm_forecasting; pass="$BM_FORECASTING_DB_PASSWORD" ;;
  occupancy)   user=bm_occupancy;   pass="$BM_OCCUPANCY_DB_PASSWORD" ;;
  anomaly)     user=bm_anomaly;     pass="$BM_ANOMALY_DB_PASSWORD" ;;
  twin)        user=bm_twin;        pass="$BM_TWIN_DB_PASSWORD" ;;
  optimization) user=bm_optimization; pass="$BM_OPTIMIZATION_DB_PASSWORD" ;;
  agent)       user=bm_agent;       pass="$BM_AGENT_DB_PASSWORD" ;;
  *) echo "unknown service '$service'" >&2; exit 2 ;;
esac
export BM_DB_HOST=localhost BM_DB_PORT=5432 BM_DB_USER="$user" BM_DB_PASSWORD="$pass"
export BM_REPO_ROOT="$PWD" BM_ARTEFACT_ROOT="$PWD/data/derived"
exec ml-services/.venv/bin/python -m "$module" "$@"
