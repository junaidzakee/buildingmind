"""BuildingMind data ingestion service (contracts/openapi/data-ingestion.v1.yaml).

Loads any supported dataset format into the canonical model through an adapter chosen
by the dataset's mapping (API_CONTRACTS section 12). Module code; uses bm_common for
infrastructure only.
"""

SERVICE = "data-ingestion"
VERSION = "0.1.0"
CONTRACT_VERSION = "1.0.0"
INGESTION_JOB = "ingestion.run"
