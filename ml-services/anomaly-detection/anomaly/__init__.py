"""BuildingMind S3: explainable, context-aware energy anomaly and waste detection."""

SERVICE = "anomaly-detection"
VERSION = "0.1.0"
CONTRACT_VERSION = "1.0.0"
STEP_MIN = 15
TRAIN_JOB = "anomaly.train"
EVALUATE_JOB = "anomaly.evaluate"
DETECT_JOB = "anomaly.detect"
DETECTORS = ("threshold", "isolation_forest", "one_class_svm", "autoencoder", "lstm_autoencoder")
