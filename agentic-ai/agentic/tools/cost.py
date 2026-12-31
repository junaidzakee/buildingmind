"""What a saving is worth. Heat becomes electricity with an assumed coefficient of performance and money with the stored
electricity price; `basis` says so wherever a cost is shown (docs/research/S5_AGENTIC_AI.md section 3b)."""

from __future__ import annotations

from typing import Any

from agentic.settings import get_settings


def basis(price: dict[str, Any] | None, lighting: bool = False) -> str:
    """Every assumption behind a cost, as text."""
    use = ("Lighting is electricity, as measured." if lighting else
           f"Heat to electricity with an assumed coefficient of performance of {get_settings().hvac_cop:g}; not measured.")
    if price is None:
        return f"{use} No electricity price is stored for this building and year, so there is no cost."
    return (f"{use} Price {price['price_per_kwh']:.4f} {price['currency']}/kWh ({price['source'] or 'source unknown'}, category {price['category']}, "
            f"{price['year']}); the building's real contract is not known.")


def savings(energy_kwh: float, price: dict[str, Any] | None, lighting: bool = False) -> dict[str, Any]:
    """The contract's Savings of an amount of energy: heat, or electricity for lighting."""
    electricity = energy_kwh if lighting else energy_kwh / get_settings().hvac_cop
    return {"energy_kwh": round(energy_kwh, 3), "electricity_kwh": round(electricity, 3),
            "cost": None if price is None else round(electricity * price["price_per_kwh"], 3), "currency": price and price["currency"],
            "price_per_kwh": price and round(price["price_per_kwh"], 5), "basis": basis(price, lighting)}
