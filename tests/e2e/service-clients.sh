#!/usr/bin/env bash
# Proves infrastructure/scripts/create-service-clients.sh on a throw-away Keycloak: every client gets a
# token for each scope it may use and is refused every other one, a second run changes nothing, and no
# client may train or activate models. Never touches the local stack: the script is copied into a
# temporary folder with its own .env (random test secrets) and its own compose project.
# Needs Docker. About a minute. Secrets and tokens are never printed.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD; TMP=$(mktemp -d); PROJECT=bm-clients-test-$$
cleanup() { (cd "$TMP" && docker compose -p "$PROJECT" down -v >/dev/null 2>&1) || true; rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/infrastructure/scripts"
cp infrastructure/scripts/create-service-clients.sh "$TMP/infrastructure/scripts/"
rand() { LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 24; }
# bm-backend's secret exists already, as in an older .env; the script must add the others.
printf 'KEYCLOAK_ADMIN_PASSWORD=%s\nBM_BACKEND_CLIENT_SECRET=%s\n' "$(rand)" "$(rand)" > "$TMP/.env"
cat > "$TMP/docker-compose.yml" <<EOF
name: $PROJECT
services:
  keycloak:
    image: quay.io/keycloak/keycloak:26.8.2
    command: ["start-dev", "--import-realm", "--http-port=8081"]
    environment: { KC_BOOTSTRAP_ADMIN_USERNAME: admin, KC_BOOTSTRAP_ADMIN_PASSWORD: "\${KEYCLOAK_ADMIN_PASSWORD}" }
    volumes: ["$REPO/infrastructure/docker/keycloak/realm-buildingmind.json:/opt/keycloak/data/import/realm-buildingmind.json:ro"]
    ports: ["127.0.0.1::8081"]
EOF
export COMPOSE_PROJECT_NAME=$PROJECT
(cd "$TMP" && docker compose up -d >/dev/null 2>&1)
REALM=http://$(cd "$TMP" && docker compose port keycloak 8081)/realms/buildingmind
for _ in $(seq 60); do curl -sf -o /dev/null "$REALM" && break; sleep 2; done
curl -sf -o /dev/null "$REALM" || { echo "Keycloak did not start" >&2; exit 1; }

"$TMP/infrastructure/scripts/create-service-clients.sh" > "$TMP/first.log"
cp "$TMP/.env" "$TMP/.env.first"
"$TMP/infrastructure/scripts/create-service-clients.sh" > "$TMP/second.log"

REALM="$REALM" TMP="$TMP" python3 - <<'PY'
import base64, json, os, pathlib, sys, urllib.error, urllib.parse, urllib.request
tmp = pathlib.Path(os.environ["TMP"])
env = dict(l.split("=", 1) for l in (tmp / ".env").read_text().splitlines() if "=" in l)
SCOPES = ("forecast:read occupancy:read comfort:evaluate anomaly:read anomaly:write twin:read twin:simulate optimize:run "
          "ml:train ingest:run agent:run agent:recommend jobs:read").split()
ALLOWED = {"bm-backend": ("BM_BACKEND_CLIENT_SECRET", {"forecast:read", "occupancy:read", "comfort:evaluate", "anomaly:read", "anomaly:write", "twin:read", "twin:simulate", "agent:run"}),
           "bm-anomaly-detection": ("BM_ANOMALY_CLIENT_SECRET", {"forecast:read"}),
           "bm-agentic-ai": ("BM_AGENTIC_CLIENT_SECRET", {"occupancy:read", "comfort:evaluate", "anomaly:read", "twin:read", "twin:simulate"}),
           "bm-optimization": ("BM_OPTIMIZATION_CLIENT_SECRET", {"comfort:evaluate", "twin:simulate"}),
           "bm-digital-twin": ("BM_TWIN_CLIENT_SECRET", {"comfort:evaluate"})}
bad = []


def token(client, secret, scope=None):
    form = {"grant_type": "client_credentials", "client_id": client, "client_secret": secret, **({"scope": scope} if scope else {})}
    try:
        with urllib.request.urlopen(os.environ["REALM"] + "/protocol/openid-connect/token", urllib.parse.urlencode(form).encode(), timeout=20) as r:
            body = json.load(r)["access_token"].split(".")[1]
            return 200, set(json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))).get("scope", "").split())
    except urllib.error.HTTPError as e:
        return e.code, json.load(e).get("error")


def check(name, ok):
    print("  ok   " if ok else "  FAIL ", name)
    if not ok:
        bad.append(name)


check("the second run changes nothing in .env", (tmp / ".env").read_text() == (tmp / ".env.first").read_text())
check("the second run creates nothing", "created" not in (tmp / "second.log").read_text())
check("no secret is printed", not any(v in (tmp / f).read_text() for f in ("first.log", "second.log") for v in env.values()))
for client, (var, allowed) in ALLOWED.items():
    if var not in env:
        check(f"{client}: has a secret in .env", False)
        continue
    got = {s: token(client, env[var], s) for s in SCOPES}
    check(f"{client}: may use exactly {sorted(allowed)}", {s for s, (status, _) in got.items() if status == 200} == allowed)
    check(f"{client}: every token carries the scope asked for and no other of ours",
          all(got[s][1] & set(SCOPES) == {s} for s in allowed if got[s][0] == 200))
    check(f"{client}: the rest is refused as invalid_scope", all(got[s] == (400, "invalid_scope") for s in set(SCOPES) - allowed))
    check(f"{client}: a token without a request for a scope opens nothing", not token(client, env[var])[1] & set(SCOPES))
    check(f"{client}: a wrong secret is refused", token(client, "wrong", sorted(allowed)[0])[0] == 401)
print(f"{len(bad)} failures")
sys.exit(bool(bad))
PY
