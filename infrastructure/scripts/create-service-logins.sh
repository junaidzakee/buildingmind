#!/usr/bin/env bash
# Creates (or updates the password of) the database login of each Python service and
# grants it its group role. Safe to re-run. Passwords come from .env; missing ones are
# generated and appended to .env.
#
# Usage: ./infrastructure/scripts/create-service-logins.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# login role | group role | .env variable
SERVICES="bm_ingestion:bm_r_ingestion:BM_INGESTION_DB_PASSWORD bm_forecasting:bm_r_forecasting:BM_FORECASTING_DB_PASSWORD bm_occupancy:bm_r_occupancy:BM_OCCUPANCY_DB_PASSWORD bm_anomaly:bm_r_anomaly:BM_ANOMALY_DB_PASSWORD bm_twin:bm_r_twin:BM_TWIN_DB_PASSWORD bm_optimization:bm_r_optimization:BM_OPTIMIZATION_DB_PASSWORD bm_agent:bm_r_agent:BM_AGENT_DB_PASSWORD"

rand() { LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 24; }

for entry in $SERVICES; do
  IFS=: read -r login group var <<<"$entry"
  if ! grep -q "^${var}=" .env; then
    echo "${var}=$(rand)" >> .env
    echo "added ${var} to .env"
  fi
done
set -a; . ./.env; set +a

for entry in $SERVICES; do
  IFS=: read -r login group var <<<"$entry"
  password="${!var}"
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U postgres -d buildingmind -q <<EOSQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '${login}') THEN
    CREATE ROLE ${login} LOGIN PASSWORD '${password}';
  ELSE
    ALTER ROLE ${login} PASSWORD '${password}';
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '${group}') THEN
    EXECUTE 'GRANT ${group} TO ${login}';
  END IF;
END
\$\$;
GRANT CONNECT ON DATABASE buildingmind TO ${login};
EOSQL
  echo "login ${login} ready (member of ${group})"
done
