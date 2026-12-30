#!/usr/bin/env bash
# Creates the service-to-service OAuth2 clients in the buildingmind realm
# (ARCHITECTURE section 10, contracts/openapi/common.v1.yaml serviceAuth):
#   - one optional client scope per contract scope (forecast:read, ml:train, ...), put into the
#     token's `scope` claim only when the caller asks for it;
#   - one confidential client per calling service, client-credentials grant only, allowed
#     only the scopes it needs.
# Client secrets come from .env; missing ones are generated and appended to .env (never
# printed). Safe to re-run: existing scopes and clients are kept, the secret is re-set from
# .env and the allowed scopes are added if missing. A scope taken off a client's list here is
# not removed from that client in Keycloak; remove it in the admin console.
#
# Usage: ./infrastructure/scripts/create-service-clients.sh   (Keycloak must be running)
set -euo pipefail
cd "$(dirname "$0")/../.."

[ -f .env ] || { echo "No .env: run infrastructure/scripts/init-env.sh first." >&2; exit 1; }

# Every scope of the serviceAuth scheme in contracts/openapi/common.v1.yaml.
SCOPES="forecast:read occupancy:read comfort:evaluate anomaly:read anomaly:write twin:read twin:simulate optimize:run ml:train ingest:run agent:run agent:recommend jobs:read"

# client id | .env variable with its secret | allowed scopes (comma-separated)
# Who may call what: docs/architecture/ARCHITECTURE.md section 1. The agent and the
# optimiser are not built yet and can only call S2 and S4 (the agent also S3); the step that builds one adds
# the scopes of its other calls. No client may ask for ml:train: activating a model stays a deliberate manual step.
CLIENTS="
bm-backend|BM_BACKEND_CLIENT_SECRET|forecast:read,occupancy:read,comfort:evaluate,anomaly:read,anomaly:write,twin:read,twin:simulate,agent:run
bm-anomaly-detection|BM_ANOMALY_CLIENT_SECRET|forecast:read
bm-agentic-ai|BM_AGENTIC_CLIENT_SECRET|occupancy:read,comfort:evaluate,anomaly:read,twin:read,twin:simulate
bm-optimization|BM_OPTIMIZATION_CLIENT_SECRET|comfort:evaluate,twin:simulate
bm-digital-twin|BM_TWIN_CLIENT_SECRET|comfort:evaluate
"

rand() { LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 32; }

for entry in $CLIENTS; do
  IFS='|' read -r _ var _ <<<"$entry"
  if ! grep -q "^${var}=" .env; then
    [ -z "$(tail -c1 .env)" ] || echo >> .env
    echo "${var}=$(rand)" >> .env
    echo "added ${var} to .env"
  fi
done
set -a; . ./.env; set +a

kc() { docker compose exec -T keycloak /opt/keycloak/bin/kcadm.sh "$@"; }

kc config credentials --server http://localhost:8081 --realm master \
  --user admin --password "$KEYCLOAK_ADMIN_PASSWORD" >/dev/null

scope_id() {
  kc get client-scopes -r buildingmind --fields id,name --format csv --noquotes \
    | awk -F, -v n="$1" '$2 == n { print $1 }'
}

for scope in $SCOPES; do
  if [ -n "$(scope_id "$scope")" ]; then
    echo "client scope $scope exists"
    continue
  fi
  kc create client-scopes -r buildingmind -f - >/dev/null <<EOF
{"name": "$scope", "protocol": "openid-connect",
 "description": "BuildingMind service scope (contracts/openapi/common.v1.yaml)",
 "attributes": {"include.in.token.scope": "true", "display.on.consent.screen": "false"}}
EOF
  echo "created client scope $scope"
done

for entry in $CLIENTS; do
  IFS='|' read -r client var allowed <<<"$entry"
  secret="${!var}"
  case "$secret" in
    ""|change-me) echo "${var} in .env is empty or the .env.example placeholder; set a random value." >&2; exit 1 ;;
  esac
  cid=$(kc get clients -r buildingmind -q "clientId=$client" --fields id --format csv --noquotes)
  if [ -z "$cid" ]; then
    kc create clients -r buildingmind -f - >/dev/null <<EOF
{"clientId": "$client", "enabled": true, "protocol": "openid-connect",
 "publicClient": false, "clientAuthenticatorType": "client-secret",
 "serviceAccountsEnabled": true, "standardFlowEnabled": false,
 "implicitFlowEnabled": false, "directAccessGrantsEnabled": false,
 "description": "BuildingMind service account (client credentials only)"}
EOF
    cid=$(kc get clients -r buildingmind -q "clientId=$client" --fields id --format csv --noquotes)
    echo "created client $client"
  else
    echo "client $client exists"
  fi
  # Secret from .env, sent on stdin so it never appears in a command line.
  printf '{"secret": "%s"}' "$secret" | kc update "clients/$cid" -r buildingmind --merge -f -
  for scope in ${allowed//,/ }; do
    kc update "clients/$cid/optional-client-scopes/$(scope_id "$scope")" -r buildingmind
  done
  echo "client $client: secret set from ${var}, may request: $allowed"
done
