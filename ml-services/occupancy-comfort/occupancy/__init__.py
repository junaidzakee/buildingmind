"""BuildingMind S2: zone occupancy prediction and thermal comfort (occupancy-comfort:8102)."""

SERVICE = "occupancy-comfort"
VERSION = "0.1.0"
CONTRACT_VERSION = "1.0.0"
TRAIN_JOB = "occupancy.train"
EVALUATE_JOB = "occupancy.evaluate"
STEP_MIN = 15
HORIZONS = (15, 30, 60, 1440)
# CALENDAR_LAGS: the zone's own occupancy history and the calendar. WITH_SENSORS adds live
# indoor sensors that respond to people (CO2, Wi-Fi devices, plug and lighting power).
FEATURE_SETS = ("CALENDAR_LAGS", "WITH_SENSORS")
SENSOR_TYPES = ("co2", "wifi_connected_devices", "plug_power", "lighting_power")
