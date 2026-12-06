"""BuildingMind S1: energy consumption forecasting (contracts/openapi/forecasting.v1.yaml).

Direct multi-horizon models (one per horizon) with the specification's context ablation:
energy only, + weather, + weather + occupancy.
"""

SERVICE = "forecasting"
VERSION = "0.1.0"
CONTRACT_VERSION = "1.0.0"
TRAIN_JOB = "forecasting.train"
EVALUATE_JOB = "forecasting.evaluate"
STEP_MIN = 15
HORIZONS = (15, 30, 60, 1440)
CONTEXT_SETS = ("ENERGY_ONLY", "ENERGY_WEATHER", "ENERGY_WEATHER_OCCUPANCY")
TARGETS = ("electric_power_total", "electric_power_gross", "hvac_power", "heating_power", "cooling_power")
