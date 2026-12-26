# Deploying S2 and activating its models

For the local stack. Run every command from the repository root, in this order, and stop at the first check that fails. Nothing here uses the test period, and nothing is trained.

Before: 3 S1 models, 2 S2 models and 3 twin models are active, the database is at V12, and S1, S2 and the backend run older images. After: the same S1 and twin models, four S2 models, V13, new images.

Postgres, Keycloak, S3 and the ingestion service are not restarted. S1, S2 and the backend are away for about a minute in step 5.

If `docker` is not found, run this first in the same terminal:

```sh
export PATH=$PATH:/Applications/Docker.app/Contents/Resources/bin
```

## 1. Note what S1 and S3 answer now

```bash
mkdir -p data/derived/backups/before-s2 && python3 tests/e2e/check-s2-deployment.py snapshot data/derived/backups/before-s2/answers.json
```

Check: `0 failures`.

## 2. Back up

The whole database, then S2's part of the model registry, then the images that run now.

```bash
docker compose exec -T postgres pg_dump -U postgres -Fc buildingmind > data/derived/backups/before-s2/buildingmind.dump
```

```bash
docker compose exec -T postgres pg_restore --list < data/derived/backups/before-s2/buildingmind.dump | grep -c "TABLE DATA"
```

Check: a number above 20, no error.

```bash
./infrastructure/scripts/backup-s2-models.sh data/derived/backups/before-s2/s2-models
```

```bash
for s in forecasting occupancy-comfort backend; do docker tag buildingmind-${s}:latest buildingmind-${s}:before-s2; done
```

Check: `saved 92 models` (or more, if models were trained since 26 December 2026).

## 3. Service accounts

Adds the accounts of the agent, the optimiser and the twin, and their secrets to `.env`. Existing accounts keep their secrets.

```bash
./infrastructure/scripts/create-service-clients.sh
```

Check: it ends without an error. A second run creates nothing.

## 4. Build

The running containers are not touched.

```bash
docker compose --profile app --profile ml build backend forecasting occupancy-comfort
```

## 5. Migration V13 and restart

The new backend applies V13 when it starts, so migration and restart are one step. S1, S2, both workers and the backend change together.

```bash
docker compose --profile app --profile ml up -d --no-deps --no-build --wait backend forecasting forecasting-worker occupancy-comfort occupancy-comfort-worker
```

```bash
docker compose exec -T postgres psql -U postgres -d buildingmind -Atc "SELECT version, success FROM flyway_schema_history ORDER BY installed_rank DESC LIMIT 1"
```

Check: `13|t`.

```bash
docker compose exec -T occupancy-comfort python -c "import occupancy; print(occupancy.VERSION)"; docker compose exec -T forecasting python -c "import forecasting; print(forecasting.VERSION)"
```

Check: `0.5.0` and `0.5.1`.

## 6. Singapore holidays

Only now: S1 before 0.5.1 would use them for the Swiss buildings too.

```bash
docker compose exec -T data-ingestion python -m ingestion.context holidays data/raw/calendar/holidays_sg_2021.csv --region SG
```

```bash
docker compose exec -T postgres psql -U postgres -d buildingmind -Atc "SELECT region, count(*) FROM ctx.holiday GROUP BY 1 ORDER BY 1"
```

Check: `CH-ZH|45` and a line for `SG`.

## 7. Activate the four models

Through S2's own registry code, occupancy before comfort forecast, because the comfort forecast uses the presence forecast.

```bash
docker compose exec -T occupancy-comfort python -c "from occupancy.main import activate; [print(m['building_id'], m['status'], m['model_id']) for m in map(activate, ['050545f5-e809-4131-84c7-71967d8de879', '701dc31e-2373-47f9-b3af-dc88391c833b', '33af2550-5236-4b39-bf2d-cde61f86d499', 'bbaea95e-9fc2-4eb4-b461-b82170c75f40'])]"
```

```bash
docker compose exec -T postgres psql -U postgres -d buildingmind -Atc "SELECT building_id, metrics ->> 'kind', id FROM ml.model WHERE module = 'occupancy-comfort' AND status = 'ACTIVE' ORDER BY 1, 2"
```

Check: four lines, one `comfort_forecast` and one `occupancy` for each building, with the four ids above.

## 8. End-to-end check

A normal user (`viewer`) asks the backend for occupancy, comfort score and comfort forecast of `z-robod-room1` and `z-solace-living`. Every answer must equal a direct call to S2 and come from the chosen models. Then S1 and S3 must answer as in step 1.

```bash
python3 tests/e2e/check-s2-deployment.py check data/derived/backups/before-s2/answers.json
```

Check: `0 failures`.

## The way back

**Only the new models are a problem.** Puts S2's models back to their state of step 2. The new software keeps running.

```bash
./infrastructure/scripts/backup-s2-models.sh --restore data/derived/backups/before-s2/s2-models
```

**The new software is a problem.** First the command above. Then remove the Singapore holidays, because the old S1 would use them for every building, and start the old images:

```bash
docker compose exec -T postgres psql -U postgres -d buildingmind -c "DELETE FROM ctx.holiday WHERE region = 'SG'"
```

```bash
for s in forecasting occupancy-comfort backend; do docker tag buildingmind-${s}:before-s2 buildingmind-${s}:latest; done
```

```bash
docker compose --profile app --profile ml up -d --no-deps --no-build --wait backend forecasting forecasting-worker occupancy-comfort occupancy-comfort-worker
```

```bash
python3 tests/e2e/check-s2-deployment.py others data/derived/backups/before-s2/answers.json
```

Check: `0 failures`. V13 stays: the old software works with it. The new service accounts stay too; nothing uses them.

**The database itself is damaged.** What was written since step 2 is missing afterwards. Stop the services that use the database, set the damaged one aside under another name, restore the backup into a new one, and start again. With the old images: tag them as above before the last command.

```sh
docker compose --profile app --profile ml stop backend data-ingestion ingestion-worker forecasting forecasting-worker occupancy-comfort occupancy-comfort-worker anomaly-detection anomaly-detection-worker
```

```sh
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U postgres -d postgres -c "ALTER DATABASE buildingmind RENAME TO buildingmind_damaged"
```

```sh
docker compose exec -T postgres pg_restore -U postgres -d postgres --create --exit-on-error < data/derived/backups/before-s2/buildingmind.dump
```

```sh
docker compose --profile app --profile ml up -d --no-deps --no-build --wait
```

Then the check with `others` as above. The new backend applies V13 again by itself. Drop `buildingmind_damaged` only when nobody needs it any more.

## Rehearsal

On 26 December 2026 every command above was run, from this file, on a temporary stack: own containers, ports, secrets and Keycloak, a copy of the local database, the old images first. The local stack was not touched.

- Steps 1 to 8: every check passed. Building took 8 minutes (partly cached), the restart 14 seconds.
- The way back, both quick parts: S1 and S3 answered as in step 1, on the old images with V13 in place.
- The full restore: 46 seconds; the restored database had the same 602 models and 13,765,414 observations. The first version of this command failed on the partitioned tables, so it was replaced.
- The end-to-end check fails on the old software, as it should (13 failures).
