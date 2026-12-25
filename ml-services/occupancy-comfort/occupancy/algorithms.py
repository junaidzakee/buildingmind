"""Algorithm plugins: a presence classifier and, where counts are measured, a count regressor,
fitted on training rows only. XGBoost chooses its number of trees by early stopping on the
last 15% of the training rows (time order, labels purged with a one-day embargo) and is then
refitted on all training rows; the validation split is never seen during fitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ALGORITHMS = ("linear", "random_forest", "xgboost")
# (integer, minimum, maximum) for TrainRequest.config hyperparameters.
HYPERPARAMETERS: dict[str, dict[str, tuple[bool, float, float | None]]] = {
    "linear": {"C": (False, 1e-6, None), "alpha": (False, 0.0, None)},
    "random_forest": {"n_estimators": (True, 1, 2000), "max_depth": (True, 1, 64), "min_samples_leaf": (True, 1, None)},
    "xgboost": {"n_estimators": (True, 1, 5000), "learning_rate": (False, 0.0001, 1.0), "max_depth": (True, 1, 32),
                "early_stopping_rounds": (True, 1, 1000)},
}
EMBARGO = pd.Timedelta(days=1)
INNER_FRACTION = 0.15


def inner_split(issue: pd.Series, horizon_min: int) -> tuple[np.ndarray, np.ndarray]:
    """Early-stopping rows: the last 15% of issue times. Fit rows end, labels included, more
    than a day before them."""
    cut = issue.sort_values().iloc[int(len(issue) * (1 - INNER_FRACTION))]
    fit = (issue + pd.Timedelta(minutes=horizon_min) < cut - EMBARGO).to_numpy()
    return fit, (issue >= cut).to_numpy()


def _xgb_trees(cls, X, y, issue, h, params, config) -> int:
    fit, stop = inner_split(issue, h)
    if fit.sum() < 100 or stop.sum() < 20 or (cls is XGBClassifier and len(np.unique(y[stop])) < 2):
        return int(config.get("n_estimators", 300))  # too little data to early-stop: documented fallback
    probe = cls(n_estimators=int(config.get("n_estimators", 800)),
                early_stopping_rounds=int(config.get("early_stopping_rounds", 50)), **params)
    probe.fit(X[fit], y[fit], eval_set=[(X[stop], y[stop])], verbose=False)
    return int(probe.best_iteration) + 1


def fit_presence(algorithm: str, X: pd.DataFrame, y: np.ndarray, issue: pd.Series, h: int, config: dict[str, Any],
                 seed: int = 42) -> tuple[Any, dict[str, Any]]:
    if len(np.unique(y)) < 2:
        return ConstantClassifier(float(np.mean(y))), {"constant": 1}
    if algorithm == "linear":
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=float(config.get("C", 1.0)), max_iter=2000))
        return m.fit(X, y), {}
    if algorithm == "random_forest":
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(
            n_estimators=int(config.get("n_estimators", 200)), max_depth=int(config.get("max_depth", 12)),
            min_samples_leaf=int(config.get("min_samples_leaf", 5)), n_jobs=-1, random_state=seed))
        return m.fit(X, y), {}
    params = dict(learning_rate=float(config.get("learning_rate", 0.05)), max_depth=int(config.get("max_depth", 5)),
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed,
                  eval_metric="logloss")
    trees = _xgb_trees(XGBClassifier, X, y, issue, h, params, config)
    return XGBClassifier(n_estimators=trees, **params).fit(X, y, verbose=False), {"presence_n_estimators": trees}


def fit_count(algorithm: str, X: pd.DataFrame, y: np.ndarray, issue: pd.Series, h: int, config: dict[str, Any],
              seed: int = 42) -> tuple[Any, dict[str, Any]]:
    if algorithm == "linear":
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          Ridge(alpha=float(config.get("alpha", 1.0))))
        return m.fit(X, y), {}
    if algorithm == "random_forest":
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestRegressor(
            n_estimators=int(config.get("n_estimators", 200)), max_depth=int(config.get("max_depth", 12)),
            min_samples_leaf=int(config.get("min_samples_leaf", 5)), n_jobs=-1, random_state=seed))
        return m.fit(X, y), {}
    params = dict(learning_rate=float(config.get("learning_rate", 0.05)), max_depth=int(config.get("max_depth", 5)),
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed)
    trees = _xgb_trees(XGBRegressor, X, y, issue, h, params, config)
    return XGBRegressor(n_estimators=trees, **params).fit(X, y, verbose=False), {"count_n_estimators": trees}


def missing_treatment(model) -> str | None:
    """What a fitted model does with a missing input; None when it uses no inputs."""
    if isinstance(model, ConstantClassifier):
        return None
    if isinstance(model, (XGBClassifier, XGBRegressor)):
        return "handled by the model as a missing value"
    return "filled with the training median"   # SimpleImputer, first step of the linear and forest pipelines


def presence_prob(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], 0, 1)


def count_pred(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(X), 0, None)  # counts are non-negative


class ConstantClassifier:
    """Used when the training rows contain one class only (e.g. a zone that was never empty)."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])
