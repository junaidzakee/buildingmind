"""BuildingMind S4: digital twin and what-if simulation (data-driven grey-box backend)."""

SERVICE = "digital-twin"
VERSION = "0.2.0"
CONTRACT_VERSION = "1.4.0"
STEP_MIN = 15
TRAIN_JOB = "twin.train"
EVALUATE_JOB = "twin.evaluate"
BATCH_JOB = "twin.scenario_batch"
VALIDATE_JOB = "twin.validate"
ALGORITHMS = ("rc", "pi")          # rc: thermal model (milestone 1); pi: controllers and HVAC power (milestone 2)
