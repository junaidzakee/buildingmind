#!/usr/bin/env bash
# Saves S2's part of the model registry (rows of ml.model and ml.training_run, checksums of the model
# files), or puts status and metrics back to what they were.
#
#   ./infrastructure/scripts/backup-s2-models.sh [folder]             # default: data/derived/backups/s2-models-<time>/
#   ./infrastructure/scripts/backup-s2-models.sh --restore <folder>   # asks nothing; other modules are not touched
#
# A restore also brings back rows that were deleted since. It removes no row, and it does not make a test
# period unseen: a model that was scored on test has been scored, whatever the registry says afterwards.
set -euo pipefail
cd "$(dirname "$0")/../.."
PG="${BM_PG_CONTAINER:-$(docker compose ps -q postgres)}"
sql() { docker exec -i "$PG" psql -v ON_ERROR_STOP=1 -U postgres -d buildingmind -qAt "$@"; }
MINE="module = 'occupancy-comfort'"

if [ "${1:-}" = "--restore" ]; then
  from="${2:?folder of the backup}"
  (cd "$from" && shasum -a 256 -c --quiet SHA256SUMS)
  {
    echo "BEGIN;"
    echo "CREATE TEMP TABLE m (LIKE ml.model) ON COMMIT DROP; CREATE TEMP TABLE r (LIKE ml.training_run) ON COMMIT DROP;"
    echo "COPY m FROM STDIN;"; cat "$from/model.tsv"; echo "\\."
    echo "COPY r FROM STDIN;"; cat "$from/training_run.tsv"; echo "\\."
    # first nothing is active, so no moment has two active models
    echo "UPDATE ml.model SET status = 'READY' WHERE $MINE AND status = 'ACTIVE';"
    echo "UPDATE ml.model x SET status = m.status, metrics = m.metrics FROM m WHERE x.id = m.id AND x.$MINE;"
    echo "INSERT INTO ml.model SELECT * FROM m WHERE NOT EXISTS (SELECT 1 FROM ml.model x WHERE x.id = m.id);"
    echo "INSERT INTO ml.training_run SELECT * FROM r WHERE NOT EXISTS (SELECT 1 FROM ml.training_run x WHERE x.id = r.id);"
    echo "COMMIT;"
    echo "SELECT 'restored: ' || string_agg(status || ' ' || n, ', ' ORDER BY status) FROM (SELECT status, count(*) n FROM ml.model WHERE $MINE GROUP BY 1) s;"
  } | sql
  exit
fi

to="${1:-data/derived/backups/s2-models-$(date -u +%Y%m%d%H%M%S)}"
[ ! -e "$to/model.tsv" ] || { echo "$to already holds a backup" >&2; exit 1; }
mkdir -p "$to"
sql -c "COPY (SELECT * FROM ml.model WHERE $MINE ORDER BY id) TO STDOUT" > "$to/model.tsv"
sql -c "COPY (SELECT r.* FROM ml.training_run r JOIN ml.model m ON m.id = r.model_id WHERE m.$MINE ORDER BY r.id) TO STDOUT" > "$to/training_run.tsv"
(cd "$to" && shasum -a 256 model.tsv training_run.tsv > SHA256SUMS)
files=data/derived/models/occupancy-comfort
if [ -d "$files" ]; then find "$files" -name model.joblib -exec shasum -a 256 {} + > "$to/model-files.sha256"; fi
echo "saved $(wc -l < "$to/model.tsv" | tr -d ' ') models, $(wc -l < "$to/training_run.tsv" | tr -d ' ') training runs"
echo "restore with: ./infrastructure/scripts/backup-s2-models.sh --restore $to"
