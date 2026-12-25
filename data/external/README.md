# External datasets — provenance log

Downloaded 2026-12-04 for the BuildingMind project. Files are kept exactly as
downloaded (ROBOD zip also unpacked in place). Do not edit files in this folder;
write derived data elsewhere.

| Folder | Dataset | Source used | Version / record | Licence | Files | Size | Purpose |
|---|---|---|---|---|---|---|---|
| `robod/` | ROBOD, Room-level Occupancy and Building Operation Dataset (NUS SDE4, Singapore; 5 rooms; 5-min; 2021-09 onward) | figshare file 36228765, DOI 10.6084/m9.figshare.19234530.v7 | figshare v7 | Not stated in figshare API (field empty) — confirm before publishing | `SupplementaryData.zip` → `combined_Room1..5.csv`, `README.md` | 4.5 MB zip, 52,123 data rows | Real occupant presence and count for the occupancy model (RQ2) |
| `ashrae_db2/` | ASHRAE Global Thermal Comfort Database II | GitHub `ruijis/ashrae-db-II`, path `v2.1.0/` (official code repo named on the Dryad record; Dryad's API download returned 404) | v2.1.0 (Dryad DOI 10.6078/D1F671) | CC0-1.0 (per Dryad API) | `db_measurements_v2.1.0.csv.gz`, `db_metadata.csv`, `README_repo.md` | 3.0 MB gz; 109,033 records | Comfort votes + measured inputs for the comfort model |
| `elcom_tariffs/` | ElCom electricity tariffs, municipality Dübendorf (BFS 191), operator 607 | LINDAS SPARQL endpoint `https://lindas.admin.ch/query`, cube `energy.ld.admin.ch/elcom/electricityprice` | Queried 2026-12-04 | opendata.swiss "open use" | `duebendorf_bfs191_tariffs_2018_2024.csv` | 105 rows (7 years × 15 categories H1–H8, C1–C7) | Cost of energy for the agent's objective |
| `nest_raw_metadata/` | NEST Energy Demand and User Practice Data — metadata only (Heer et al. 2024, DOI 10.1038/s41597-024-03292-2) | figshare articles 24551989 (DFAB), 24551971 (SolAce), 24551992 (UMAR) | figshare v2 | Not stated in figshare API — confirm | `dfab_metadata.csv`, `solace_metadata.csv`, `umar_metadata.csv` | < 10 KB | Map prepared columns back to original sensors |

ElCom columns: `total_rp_kwh`, `energy`, `gridusage`, `charge`, `aidfee` are Rp./kWh;
`fixcosts_chf_yr` is CHF per year. Tariffs are annual, not time-of-use.

## Large downloads (2026-12-04, after user confirmation)

| Folder | Dataset | Source | Licence | Contents | Check |
|---|---|---|---|---|---|
| `nest_raw/` | NEST Energy Demand and User Practice Data, 1-min, Jul 2019 – Jul 2023 (Heer et al. 2024) | figshare articles 24551989 (DFAB), 24551971 (SolAce), 24551992 (UMAR); file list with sizes and MD5 in `nest_raw/_manifest.txt` | Not stated in figshare API — confirm | 12 yearly CSVs (`<unit>_<start>_<end>_wide_descId.csv`), about 1.08 GB | All 12 match figshare size and MD5 |
| `lbnl_fdd_fcu/` | LBNL FDD Datasets — fan coil unit (simulated) | `https://fdddata.lbl.gov/data/Simulated_LBNL_FDD_Data_Sets_FCU/LBNL_FDD_Data_Sets_FCU.zip`, linked from OEDI submission 5763, DOI 10.25984/1881324 | CC BY 4.0 | 1 fault-free + 48 fault CSVs (valve stuck/leak, damper stuck/leak, sensor bias ±2/±4 °C, fouling, filter restriction, fan blockage, control faults), 1-min, year 2018 | Zip integrity OK, no unsafe paths. Kept zipped: unpacks to about 4.1 GB; read members with Python `zipfile` |

Notes:
- NEST raw columns match the prepared files' measured columns (e.g. SolAce has no humidity, CO2 or occupant count). The raw data confirms that the comfort placeholders and synthetic occupancy cannot be replaced from the source.
- LBNL data uses US units (°F, GPM, CFM); convert before combining with anything metric.

## Not downloaded

| Dataset | Why | Size |
|---|---|---|
| Electricity Maps carbon intensity, zone CH, hourly | Free CSV datasets were discontinued in March 2026; now only for approved academic users (apply via the Electricity Maps help centre). Replaced by the UNIGE file below. | — |
| Building Data Genome 2 | Optional; not requested yet | — |

## Files in `data/raw/` (also not committed)

| Folder | Dataset | Source | Licence | Contents | Check |
|---|---|---|---|---|---|
| `data/raw/` | Prepared NEST CSVs: DFAB (`SmartBuilding_Common_…`), SolAce, UMAR | Supplied by the user | Derived from Heer et al. 2024 — confirm | 3 CSVs, 15-min, Jul 2019 – Jun 2023 | 55 MB, 67 MB, 92 MB |
| `data/raw/carbon/` | Hourly CO2 of the Swiss electricity mix, typical year (hourly average 2017–2024), imports and exports included | University of Geneva, `https://www.unige.ch/sysener/services/CO2`, file `Horocarbon_2017_2024_Avg.csv`, downloaded 2026-12-05 | Not stated; cite Romano, Patel, Hollmuller, *Energy* 311 (2024) 133398, doi:10.1016/j.energy.2024.133398 | 8,760 hourly rows: Hour, Load (MW), Renewable (-), Nuclear (-), CO2 (kg/kWh), Primary (kWh prim/kWh elec); 13 header lines before the column row | 512,423 bytes; SHA-256 `9a2a3a00ad221f252416107a68b765b0487eb881e6117a866d091c38c9eb17ed`; CO2 0.019–0.311 kg/kWh, mean 0.084 |
| `data/raw/weather/` | Open-Meteo historical weather (ERA5 reanalysis), hourly, Dübendorf | `archive-api.open-meteo.com/v1/archive`, requested 47.4036 N 8.6097 E, served grid point 47.4165 N 8.5574 E (about 4 km west), `timezone=UTC` | Free for non-commercial use; cite Open-Meteo and ERA5 | 35,064 hourly rows, 1 Jul 2019 00:00 – 30 Jun 2023 23:00 UTC: temperature_2m, relative_humidity_2m, dew_point_2m, cloud_cover, wind_speed_10m, shortwave_radiation; 2 metadata lines + blank line before the header | 1451314 bytes; SHA-256 `10ca360b21b824f8dd5dce4d161e368000701d8cc21b946556d4d062538ec3ee`; no gaps, duplicates or missing values; RH 22–100 %, mean 77.6 %; r = 0.975 with NEST measured outdoor temperature |
| `data/raw/calendar/` | Public holidays, canton Zurich, 2019–2023 | Python `holidays` package, `Switzerland(subdiv='ZH')`, generated 2026-12-05 | — | 45 rows (date, name), 9 per year | 1121 bytes; SHA-256 `0e2a310662258961ef5fbea42553767fcd7c77921bebcea967f9e06c5394fbb7`; Easter-based dates checked. Berchtoldstag (2 Jan) and local half-days are not included |
| `data/raw/calendar/holidays_sg_2021.csv` | Public holidays, Singapore, 2021 (for ROBOD) | Python `holidays` package 0.111, `country_holidays("SG", years=2021)`, generated 2026-12-25 | — | 11 rows (date, name); same format as the Zurich file. Load with `python -m ingestion.context holidays data/raw/calendar/holidays_sg_2021.csv --region SG`, only when the running S1 service is 0.5.1 or newer (older versions read every region) | 293 bytes; SHA-256 `758798da2f706c20a97f249b08f424b42a4909c7fd52759661ac7cfffacc3c6b`; Deepavali on 2021-11-04 checked |

Note: the UNIGE file is a typical year, not a dated series. Map it onto any year by hour of year (hour 1 = 1 Jan 00:00–01:00; the source does not state the time zone — assume local Swiss time until confirmed). It suits scoring CO2 savings but not year-specific carbon analysis.

### Time zones (verified 2026-12-05)

- **NEST files (prepared and raw): Swiss local time with daylight saving**, not UTC. Evidence: the irradiance-weighted solar noon is 13:28 in Jun–Jul and 12:31 in Dec–Jan in the file clock, against about 11:25 UTC astronomically (Open-Meteo, in UTC, gives 11:26–11:28). The files contain no DST gap or repeated hour, so the hour around each clock change is mislabelled; ingestion must localise to Europe/Zurich and convert to UTC.
- **Open-Meteo:** UTC (requested and confirmed by the solar-noon check). Radiation is the mean of the preceding hour.
- **UNIGE carbon:** hour of year; time zone not stated by the source.
