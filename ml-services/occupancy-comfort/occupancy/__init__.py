"""BuildingMind S2: zone occupancy prediction and thermal comfort (occupancy-comfort:8102)."""

SERVICE = "occupancy-comfort"
VERSION = "0.4.0"
CONTRACT_VERSION = "1.3.0"
TRAIN_JOB = "occupancy.train"
EVALUATE_JOB = "occupancy.evaluate"
STEP_MIN = 15
SEQUENCE_STEPS = 32   # the deep models read the last 8 hours
HORIZONS = (15, 30, 60, 1440)
# CALENDAR_LAGS: the zone's own occupancy history and the calendar. WITH_SENSORS adds live
# indoor sensors that respond to people (CO2, Wi-Fi devices, plug and lighting power).
# CALENDAR_HOLIDAYS adds public holidays and, with a full year of training data, the season.
# WITH_TEMPERATURE adds indoor and outdoor temperature up to the issue time.
FEATURE_SETS = ("CALENDAR_LAGS", "WITH_SENSORS", "CALENDAR_HOLIDAYS", "WITH_TEMPERATURE", "CALENDAR_HOLIDAYS_TEMPERATURE")
HOLIDAY_SETS = ("CALENDAR_HOLIDAYS", "CALENDAR_HOLIDAYS_TEMPERATURE")
TEMPERATURE_SETS = ("WITH_TEMPERATURE", "CALENDAR_HOLIDAYS_TEMPERATURE")
TEMPERATURE_TYPES = ("zone_air_temperature", "outdoor_temperature")
SENSOR_TYPES = ("co2", "wifi_connected_devices", "plug_power", "lighting_power")
