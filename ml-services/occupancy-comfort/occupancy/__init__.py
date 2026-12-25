"""BuildingMind S2: zone occupancy prediction and thermal comfort (occupancy-comfort:8102)."""

SERVICE = "occupancy-comfort"
VERSION = "0.2.0"
CONTRACT_VERSION = "1.1.0"
TRAIN_JOB = "occupancy.train"
EVALUATE_JOB = "occupancy.evaluate"
STEP_MIN = 15
HORIZONS = (15, 30, 60, 1440)
# CALENDAR_LAGS: the zone's own occupancy history and the calendar. WITH_SENSORS adds live
# indoor sensors that respond to people (CO2, Wi-Fi devices, plug and lighting power).
# CALENDAR_HOLIDAYS adds public holidays and, with a full year of training data, the season.
FEATURE_SETS = ("CALENDAR_LAGS", "WITH_SENSORS", "CALENDAR_HOLIDAYS")
HOLIDAY_SETS = ("CALENDAR_HOLIDAYS",)
SENSOR_TYPES = ("co2", "wifi_connected_devices", "plug_power", "lighting_power")
