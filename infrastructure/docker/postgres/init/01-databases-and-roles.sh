#!/bin/sh
# Runs once, when the postgres volume is first created.
# Creates the application database, its owner (used by Flyway), the backend
# runtime login, and the Keycloak database. Schemas, tables and grants are
# created by Flyway (infrastructure/database/migrations), not here.
set -eu

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<EOSQL
CREATE ROLE bm_owner LOGIN CREATEROLE PASSWORD '${BM_OWNER_PASSWORD}';
CREATE ROLE bm_backend LOGIN PASSWORD '${BM_BACKEND_PASSWORD}';
CREATE DATABASE buildingmind OWNER bm_owner;
REVOKE ALL ON DATABASE buildingmind FROM PUBLIC;
GRANT CONNECT ON DATABASE buildingmind TO bm_backend;

CREATE ROLE keycloak LOGIN PASSWORD '${KEYCLOAK_DB_PASSWORD}';
CREATE DATABASE keycloak OWNER keycloak;
EOSQL

# Only the owner may create objects in the public schema.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname buildingmind <<EOSQL
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
EOSQL
