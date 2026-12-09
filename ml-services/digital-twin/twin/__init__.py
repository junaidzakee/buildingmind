"""BuildingMind S4: digital twin and what-if simulation (data-driven grey-box backend)."""

SERVICE = "digital-twin"
VERSION = "0.1.0"
CONTRACT_VERSION = "1.1.0"
STEP_MIN = 15
TRAIN_JOB = "twin.train"
EVALUATE_JOB = "twin.evaluate"
ALGORITHMS = ("rc", "pi")          # rc: thermal model (milestone 1); pi: controllers and HVAC power (milestone 2)
