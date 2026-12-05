#!/usr/bin/env bash
# End-to-end smoke test of the running local stack: real Keycloak tokens, real backend,
# real PostgreSQL. Requires: docker compose up (postgres, keycloak, backend) and
# infrastructure/scripts/create-dev-users.sh. Uses a throw-away dataset id per run.
# Tokens and passwords are never printed.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a

API=${API:-http://localhost:8080/api/v1}
KC=http://localhost:8081/realms/buildingmind/protocol/openid-connect/token
RUN_ID=smoke-$(date +%s)
pass=0; fail=0

token() {
  curl -sf -X POST "$KC" -d grant_type=password -d client_id=buildingmind-dev-cli \
    --data-urlencode "username=$1" --data-urlencode "password=$BM_DEV_USER_PASSWORD" |
    python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])'
}

check() { # name expected_status actual_status [extra condition result]
  if [ "$2" = "$3" ] && [ "${4:-ok}" = ok ]; then pass=$((pass+1)); printf '  ok    %s\n' "$1"
  else fail=$((fail+1)); printf '  FAIL  %s (expected %s, got %s %s)\n' "$1" "$2" "$3" "${4:-}"; fi
}

req() { # token method path [curl args...] -> sets STATUS and BODY
  local t=$1 m=$2 p=$3; shift 3
  local out; out=$(curl -s -o /tmp/bm_smoke_body.$$ -w '%{http_code}' -X "$m" -H "Authorization: Bearer $t" "$API$p" "$@")
  STATUS=$out; BODY=$(cat /tmp/bm_smoke_body.$$); rm -f /tmp/bm_smoke_body.$$
}

jq_() { python3 -c "import sys,json; d=json.loads(sys.argv[1]); print(eval(sys.argv[2]))" "$BODY" "$1"; }

echo "Tokens"
VIEWER=$(token viewer); RESEARCHER=$(token researcher); ADMIN=$(token admin)
[ -n "$VIEWER" ] && [ -n "$RESEARCHER" ] && [ -n "$ADMIN" ] && echo "  ok    3 tokens issued by Keycloak"

echo "Security"
STATUS=$(curl -s -o /dev/null -w '%{http_code}' "$API/buildings"); check "no token -> 401" 401 "$STATUS"
STATUS=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer x.y.z" "$API/buildings"); check "garbage token -> 401" 401 "$STATUS"
req "$VIEWER" GET /me; check "viewer /me" 200 "$STATUS" "$( [ "$(jq_ 'd["roles"]')" = "['VIEWER']" ] && echo ok || echo bad-roles)"
req "$ADMIN" GET /me; check "admin /me roles" 200 "$STATUS" "$( [ "$(jq_ 'd["roles"]')" = "['ADMIN']" ] && echo ok || echo bad-roles)"
req "$VIEWER" GET /audit; check "viewer /audit -> 403" 403 "$STATUS" "$( [ "$(jq_ 'd["code"]')" = FORBIDDEN ] && echo ok || echo no-code)"

echo "Datasets (id $RUN_ID)"
printf 'time,temp\n2019-07-01 00:00:00,24.8\n' > /tmp/bm_smoke.csv
req "$RESEARCHER" POST /datasets -F "metadata={\"id\":\"$RUN_ID\",\"name\":\"Smoke test\"};type=application/json" -F "files=@/tmp/bm_smoke.csv"
check "register with file" 201 "$STATUS"; rm -f /tmp/bm_smoke.csv
python3 - "$RUN_ID" > /tmp/bm_smoke_mapping.json <<'EOF'
import json, sys, re
src = open("contracts/dataset-mappings/nest-solace.yaml").read()
try:
    import yaml; m = yaml.safe_load(src)
except ImportError:
    sys.exit("PyYAML needed: python3 -m pip install pyyaml")
m["dataset"]["id"] = sys.argv[1]
# Never ingest real data from a smoke test: own building, and a file that does not exist.
m["building"] = {"id": "b-" + sys.argv[1], "name": "Smoke test", "timezone": "UTC"}
m["zones"] = [{"id": "z-" + sys.argv[1], "code": "smoke"}]
m["points"] = [dict(p, zone="z-" + sys.argv[1]) if p.get("zone") else p for p in m["points"]]
m["adapter"]["files"] = "data/raw/does-not-exist-" + sys.argv[1] + ".csv"
print(json.dumps(m))
EOF
req "$RESEARCHER" PUT "/datasets/$RUN_ID/mapping" -H 'Content-Type: application/json' --data-binary @/tmp/bm_smoke_mapping.json
check "store valid mapping" 200 "$STATUS" "$( [ "$(jq_ 'd["valid"]')" = True ] && echo ok || echo invalid)"
rm -f /tmp/bm_smoke_mapping.json
req "$VIEWER" GET "/datasets/$RUN_ID/capabilities"
check "capabilities" 200 "$STATUS" "$( [ "$(jq_ 'len(d["capabilities"])')" -gt 5 ] && echo ok || echo too-few)"
req "$RESEARCHER" POST "/datasets/$RUN_ID/ingest"; check "queue ingestion" 202 "$STATUS"
JOB=$(jq_ 'd["job_id"]')
req "$VIEWER" GET "/jobs/$JOB"; check "job is QUEUED" 200 "$STATUS" "$( [ "$(jq_ 'd["status"]')" = QUEUED ] && echo ok || echo bad-status)"
req "$RESEARCHER" POST "/datasets/$RUN_ID/ingest"; check "second ingest -> 409" 409 "$STATUS"
req "$ADMIN" GET "/audit?limit=5"; check "audit shows actions" 200 "$STATUS" "$(jq_ '"ok" if any(e["detail"].get("dataset_id")=="'"$RUN_ID"'" for e in d["entries"]) else "missing"')"

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
