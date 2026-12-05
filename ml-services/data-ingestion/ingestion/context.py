"""Reference-data loader for the ctx schema: public holidays, grid carbon intensity, tariffs.

    python -m ingestion.context holidays data/raw/calendar/holidays_ch_zh_2019_2023.csv --region CH-ZH
    python -m ingestion.context carbon   data/raw/carbon/Horocarbon_2017_2024_Avg.csv --zone CH
    python -m ingestion.context tariffs  data/external/elcom_tariffs/duebendorf_bfs191_tariffs_2018_2024.csv \
        --buildings b-dfab b-solace b-umar

Each command replaces the rows it owns (same region / zone+source / building+source).
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
from datetime import datetime, timedelta, timezone

from bm_common import db
from bm_common.settings import get_settings

log = logging.getLogger("bm.ingestion.context")

# UNIGE typical year: hour 1 = 1 Jan 00:00-01:00. The source states no time zone; it is
# read as Swiss standard time (UTC+1) and stored in a reference year, flagged
# is_typical_year. Consumers match by hour of year, not by date.
TYPICAL_YEAR_START = datetime(2001, 1, 1, tzinfo=timezone(timedelta(hours=1)))


def load_holidays(path: str, region: str) -> int:
    rows = list(csv.DictReader(open(get_settings().resolve_data_path(path), encoding="utf-8")))
    with db.connect() as conn:
        conn.execute("DELETE FROM ctx.holiday WHERE region = %s", (region,))
        for r in rows:
            conn.execute("INSERT INTO ctx.holiday (region, day, name) VALUES (%s, %s, %s)",
                         (region, r["date"], r["name"]))
    return len(rows)


def load_carbon_unige(path: str, zone: str) -> int:
    text = open(get_settings().resolve_data_path(path), encoding="utf-8-sig").read()
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Hour,"))
    reader = csv.DictReader(io.StringIO("\n".join(lines[header:])))
    source = "unige-horocarbon-2017-2024-avg"
    rows = [(zone, TYPICAL_YEAR_START + timedelta(hours=int(r["Hour"]) - 1), float(r["CO2"]), True, source)
            for r in reader if r.get("Hour", "").strip()]
    if len(rows) != 8760:
        raise ValueError(f"expected 8760 hourly rows, found {len(rows)}")
    with db.connect() as conn:
        conn.execute("DELETE FROM ctx.carbon_intensity WHERE zone_code = %s AND source = %s", (zone, source))
        with conn.cursor() as cur, cur.copy(
                "COPY ctx.carbon_intensity (zone_code, ts, kg_per_kwh, is_typical_year, source) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
    return len(rows)


def load_tariffs_elcom(path: str, buildings: list[str]) -> int:
    rows = list(csv.DictReader(open(get_settings().resolve_data_path(path), encoding="utf-8")))
    source = "elcom"
    n = 0
    with db.connect() as conn:
        known = {r["id"] for r in conn.execute("SELECT id FROM core.building WHERE id = ANY(%s)", (buildings,))}
        missing = set(buildings) - known
        if missing:
            raise ValueError(f"buildings not found (ingest them first): {sorted(missing)}")
        for b in buildings:
            conn.execute("DELETE FROM ctx.tariff WHERE building_id = %s AND source = %s", (b, source))
            for r in rows:
                year = int(r["period"])
                conn.execute("""INSERT INTO ctx.tariff (building_id, valid_from, valid_to, category, price_per_kwh,
                                                        currency, source)
                                VALUES (%s, %s, %s, %s, %s, 'CHF', %s)""",
                             (b, f"{year}-01-01", f"{year}-12-31", f"{r['category']}-{r['product']}",
                              float(r["total_rp_kwh"]) / 100.0, source))
                n += 1
    return n


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("holidays"); h.add_argument("path"); h.add_argument("--region", required=True)
    c = sub.add_parser("carbon"); c.add_argument("path"); c.add_argument("--zone", required=True)
    t = sub.add_parser("tariffs"); t.add_argument("path"); t.add_argument("--buildings", nargs="+", required=True)
    a = parser.parse_args()
    if a.cmd == "holidays":
        n = load_holidays(a.path, a.region)
    elif a.cmd == "carbon":
        n = load_carbon_unige(a.path, a.zone)
    else:
        n = load_tariffs_elcom(a.path, a.buildings)
    log.info("%s: %d rows loaded", a.cmd, n)


if __name__ == "__main__":
    main()
