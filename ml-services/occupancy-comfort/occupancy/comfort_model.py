"""Learned comfort class from ASHRAE Global Thermal Comfort Database II (occ.comfort_survey).

Target: the occupant's thermal sensation vote, turned into the five comfort classes with the
same thresholds as PMV (comfort.comfort_class). Inputs are what /v1/comfort/evaluate receives,
filled with the same defaults the service uses, plus the PMV computed from them, so a request
is featurised exactly as in training.

Split by source building (a building's records never appear in two splits): 60% train, 20%
validation, 20% test by a fixed hash of the building id. The model is fitted on train only;
validation picks the algorithm; test is read only by evaluate.

Baseline on the same rows: the PMV class (ISO 7730). The recorded PMV in the database is also
compared with ours, to check the calculation.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from bm_common import db, registry
from bm_common.problems import ApiError
from occupancy import SERVICE, comfort

DATASET = "ashrae-db2"
KIND = "comfort_class"
ALGORITHMS = ("linear", "random_forest", "xgboost")
FIELDS = ("air_temperature_degc", "radiant_temperature_degc", "relative_humidity_pct", "air_velocity_mps", "met",
          "clo", "outdoor_temperature_degc")
COLUMNS = ("ta", "tr", "rh", "v", "met", "clo", "t_out", "pmv")


def split_of(building: Any) -> str:
    bucket = int(hashlib.sha1(str(building).encode()).hexdigest(), 16) % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


SPLITS = ("train", "validation", "test")


def load_survey(conn, splits: tuple[str, ...] = SPLITS) -> pd.DataFrame:
    """Survey records of the given splits. The split is a hash of the building id computed here, so
    the query reads every record; those of other splits are dropped before anything uses them."""
    rows = conn.execute("""SELECT record FROM occ.comfort_survey WHERE dataset_id = %s
                             AND record ->> 'air_temperature_degc' IS NOT NULL
                             AND record ->> 'thermal_sensation' IS NOT NULL""", (DATASET,)).fetchall()
    if not rows:
        raise ApiError("CAPABILITY_MISSING", "no comfort survey records with air temperature and sensation",
                       missing=["comfort_survey"])
    df = pd.DataFrame([r["record"] for r in rows])
    for c in (*FIELDS, "thermal_sensation", "pmv"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["split"] = df["source_building_id"].map(split_of)
    return df[df["split"].isin(splits)]


def items_from(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Survey rows as /v1/comfort/evaluate items."""
    m = {"air_temperature_degc": "air_temperature_degc", "radiant_temperature_degc": "mean_radiant_temperature_degc",
         "relative_humidity_pct": "relative_humidity_pct", "air_velocity_mps": "air_velocity_mps",
         "met": "metabolic_rate_met", "clo": "clothing_clo", "outdoor_temperature_degc": "outdoor_temperature_degc"}
    sub = df[list(m)].rename(columns=m)
    sub = sub.astype(object).where(sub.notna(), None)  # mask with the renamed columns
    records = sub.to_dict("records")
    for i, r in enumerate(records):
        r["ref"] = str(i)
    return records


def featurise(items: list[dict[str, Any]], standard: str = "ISO7730_PMV") -> tuple[pd.DataFrame, comfort.Inputs]:
    x = comfort.fill_defaults(items)
    pmv, _ = comfort.pmv_ppd(x, standard)
    X = pd.DataFrame({"ta": x.ta, "tr": x.tr, "rh": x.rh, "v": x.v, "met": x.met, "clo": x.clo, "t_out": x.t_out,
                      "pmv": np.clip(pmv, -5, 5)})
    return X, x


def _fit(algorithm: str, X: pd.DataFrame, y: np.ndarray, seed: int = 42):
    classes = {c: i for i, c in enumerate(comfort.CLASSES)}
    yi = np.array([classes[c] for c in y])
    if algorithm == "linear":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
    elif algorithm == "random_forest":
        model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=seed))
    else:  # fixed size, no early stopping: the validation buildings stay unseen
        counts = np.bincount(yi, minlength=len(classes))
        weights = (len(yi) / (len(classes) * np.maximum(counts, 1)))[yi]
        model = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", n_jobs=-1, random_state=seed, objective="multi:softprob",
                              num_class=len(classes))
        return model.fit(X, yi, sample_weight=weights, verbose=False)
    return model.fit(X, yi)


def predict_class(model, X: pd.DataFrame) -> np.ndarray:
    return np.array(comfort.CLASSES, dtype=object)[np.asarray(model.predict(X)).astype(int)]


def class_metrics(y: np.ndarray, pred: np.ndarray, prefix: str) -> dict[str, float]:
    order = {c: i for i, c in enumerate(comfort.CLASSES)}
    yi, pi = np.array([order[c] for c in y]), np.array([order[c] for c in pred])
    recalls, f1s = [], []
    for c in range(len(comfort.CLASSES)):
        tp, fp, fn = np.sum((pi == c) & (yi == c)), np.sum((pi == c) & (yi != c)), np.sum((pi != c) & (yi == c))
        if tp + fn:
            recalls.append(tp / (tp + fn))
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {f"{prefix}_accuracy": float(np.mean(yi == pi)), f"{prefix}_balanced_accuracy": float(np.mean(recalls)),
            f"{prefix}_macro_f1": float(np.mean(f1s)), f"{prefix}_within_one_class": float(np.mean(np.abs(yi - pi) <= 1)),
            f"{prefix}_acceptable_recall": float(np.mean(pi[yi == 2] == 2)) if np.any(yi == 2) else float("nan")}


def _score(model, df: pd.DataFrame, name: str) -> dict[str, float]:
    X, _ = featurise(items_from(df))
    y = comfort.comfort_class(df["thermal_sensation"].to_numpy())
    out = {f"{name}_n": float(len(df))}
    out.update(class_metrics(y, predict_class(model, X), f"{name}_model"))
    out.update(class_metrics(y, comfort.comfort_class(X["pmv"].to_numpy()), f"{name}_pmv"))
    tsv = df["thermal_sensation"].to_numpy()
    out[f"{name}_pmv_vs_tsv_mae"] = float(np.mean(np.abs(X["pmv"].to_numpy() - tsv)))
    out[f"{name}_pmv_vs_tsv_bias"] = float(np.mean(X["pmv"].to_numpy() - tsv))
    complete = df[["radiant_temperature_degc", "relative_humidity_pct", "air_velocity_mps", "met", "clo", "pmv"]].notna().all(axis=1).to_numpy()
    if complete.any():
        diff = X["pmv"].to_numpy()[complete] - df["pmv"].to_numpy()[complete]
        out[f"{name}_pmv_vs_database_mae"] = float(np.mean(np.abs(diff)))
        out[f"{name}_pmv_vs_database_n"] = float(complete.sum())
    return out


def train(algorithm: str, job_id: str | None = None) -> dict[str, Any]:
    if algorithm not in ALGORITHMS:
        raise ApiError("VALIDATION_FAILED", f"algorithm one of {list(ALGORITHMS)}",
                       errors=[{"field": "algorithm", "message": f"one of {list(ALGORITHMS)}"}])
    started = time.time()
    with db.connect() as conn:
        df = load_survey(conn, ("train", "validation"))
    tr = df[df["split"] == "train"]
    X, _ = featurise(items_from(tr))
    model = _fit(algorithm, X, comfort.comfort_class(tr["thermal_sensation"].to_numpy()))
    metrics: dict[str, Any] = {"kind": KIND, "train_n": float(len(tr)),
                               "train_buildings": float(tr["source_building_id"].nunique())}
    metrics.update(_score(model, df[df["split"] == "validation"], "val"))
    metrics["train_seconds"] = round(time.time() - started, 1)
    bundle = {"kind": KIND, "algorithm": algorithm, "model": model, "columns": list(COLUMNS),
              "standard": "ISO7730_PMV"}
    version = f"{algorithm}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, bundle, building_id=None, dataset_id=DATASET, algorithm=algorithm,
                            name="comfort-class-ashrae-db2", version=version,
                            feature_set="COMFORT_INPUTS_PMV", metrics=metrics, config={"algorithm": algorithm},
                            split="validation", job_id=job_id)
    return registry.summary(row)


def evaluate(model_id: str, split: str = "test") -> dict[str, Any]:
    with db.connect() as conn:
        row = registry.get(conn, SERVICE, model_id)
        bundle = registry.load(row)
        df = load_survey(conn, (split,))
    out = _score(bundle["model"], df, split)
    with db.connect() as conn:
        conn.execute("UPDATE ml.model SET metrics = metrics || %s WHERE id = %s",
                     (Jsonb({k: (None if v != v else v) for k, v in out.items()}), model_id))
    return out


def active(conn) -> tuple[dict[str, Any], Any] | None:
    row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id IS NULL
                           AND status = 'ACTIVE' AND metrics ->> 'kind' = %s LIMIT 1""", (SERVICE, KIND)).fetchone()
    return (row, registry.load(row)) if row else None
