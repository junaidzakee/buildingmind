#!/usr/bin/env bash
# Creates one local Keycloak user per role (viewer, researcher, operator, admin)
# in the buildingmind realm, all with the password BM_DEV_USER_PASSWORD from .env.
# Safe to re-run: existing users are left as they are.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a

kc() { docker compose exec -T keycloak /opt/keycloak/bin/kcadm.sh "$@"; }

kc config credentials --server http://localhost:8081 --realm master \
  --user admin --password "$KEYCLOAK_ADMIN_PASSWORD" >/dev/null

for role in VIEWER RESEARCHER OPERATOR ADMIN; do
  user=$(echo "$role" | tr '[:upper:]' '[:lower:]')
  if kc get users -r buildingmind -q "username=$user" -q exact=true | grep -q '"id"'; then
    echo "user $user exists"
    continue
  fi
  kc create users -r buildingmind -s "username=$user" -s enabled=true \
    -s "email=$user@buildingmind.test" -s emailVerified=true \
    -s "firstName=Dev" -s "lastName=$role" >/dev/null
  kc set-password -r buildingmind --username "$user" --new-password "$BM_DEV_USER_PASSWORD"
  kc add-roles -r buildingmind --uusername "$user" --rolename "$role"
  echo "created user $user with role $role"
done
