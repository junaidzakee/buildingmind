"""Adapter registry. An adapter turns one data *shape* into frames the pipeline understands;
a new dataset in a known shape needs only a mapping file (API_CONTRACTS section 12)."""

from __future__ import annotations

from ingestion.adapters.base import Adapter
from ingestion.adapters.per_entity_csv import PerEntityCsv
from ingestion.adapters.scenario_runs import ScenarioRuns
from ingestion.adapters.survey_rows import SurveyRows
from ingestion.adapters.wide_csv import WideCsv

ADAPTERS: dict[str, Adapter] = {a.type: a for a in (WideCsv(), PerEntityCsv(), SurveyRows(), ScenarioRuns())}


def get_adapter(adapter_type: str) -> Adapter:
    try:
        return ADAPTERS[adapter_type]
    except KeyError as exc:
        raise ValueError(f"adapter '{adapter_type}' is not implemented; available: {sorted(ADAPTERS)}") from exc
