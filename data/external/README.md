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
| Electricity Maps carbon intensity, zone CH, hourly 2021–2024 | Needs a free account; the user must sign up and download | unknown |
| Building Data Genome 2 | Optional; not requested yet | — |
