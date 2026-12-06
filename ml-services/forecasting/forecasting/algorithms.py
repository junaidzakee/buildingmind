"""Algorithm plugins, registered by name (ARCHITECTURE section 5). The specification's
baseline ML set: linear regression, random forest, XGBoost. Deep models (LSTM, GRU,
CNN-LSTM, Transformer) are the advanced phase and plug in here under new names."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from bm_common.problems import ApiError

ALGORITHMS = ("linear", "random_forest", "xgboost")
# Hyperparameters each algorithm accepts in TrainRequest.config: (integer, minimum, maximum).
HYPERPARAMETERS: dict[str, dict[str, tuple[bool, float, float | None]]] = {
    "linear": {"alpha": (False, 0.0, None)},
    "random_forest": {"n_estimators": (True, 1, 2000), "max_depth": (True, 1, 64), "min_samples_leaf": (True, 1, None),
                      "max_samples": (False, 0.01, 1.0)},
    "xgboost": {"n_estimators": (True, 1, 5000), "learning_rate": (False, 0.0001, 1.0), "max_depth": (True, 1, 32),
                "min_child_weight": (False, 0.0, None), "early_stopping_rounds": (True, 1, 1000),
                "inner_validation_fraction": (False, 0.05, 0.5)},
}
EMBARGO = pd.Timedelta(days=1)


def inner_split(X: pd.DataFrame, horizon_min: int, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Early-stopping split carved from the end of the training rows (time order). Training rows
    whose label time (issue + horizon) is within one day of the inner-validation start are purged,
    so no label overlaps the inner-validation period."""
    cut = X.index[int(len(X) * (1 - fraction))]
    fit = np.asarray(X.index + pd.Timedelta(minutes=horizon_min) < cut - EMBARGO)
    stop = np.asarray(X.index >= cut)
    return fit, stop


def fit(algorithm: str, X: pd.DataFrame, y: pd.Series, config: dict[str, Any], horizon_min: int,
        seed: int = 42) -> tuple[Any, dict[str, Any]]:
    """Fits on the training rows only. The validation year is never seen here: it is used
    afterwards for model selection and interval calibration (review finding H2)."""
    if algorithm == "linear":
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                              Ridge(alpha=float(config.get("alpha", 1.0))))
        return model.fit(X, y), {}
    if algorithm == "random_forest":
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestRegressor(
            n_estimators=int(config.get("n_estimators", 100)), max_depth=int(config.get("max_depth", 16)),
            min_samples_leaf=int(config.get("min_samples_leaf", 5)), max_samples=float(config.get("max_samples", 0.5)),
            n_jobs=-1, random_state=seed))
        return model.fit(X, y), {}
    if algorithm == "xgboost":
        params = dict(learning_rate=float(config.get("learning_rate", 0.05)), max_depth=int(config.get("max_depth", 6)),
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=float(config.get("min_child_weight", 5)),
                      tree_method="hist", n_jobs=-1, random_state=seed)
        # 1. number of trees by early stopping on the inner split of the training period
        fit_rows, stop_rows = inner_split(X, horizon_min, float(config.get("inner_validation_fraction", 0.15)))
        probe = XGBRegressor(n_estimators=int(config.get("n_estimators", 800)),
                             early_stopping_rounds=int(config.get("early_stopping_rounds", 50)), **params)
        probe.fit(X[fit_rows], y[fit_rows], eval_set=[(X[stop_rows], y[stop_rows])], verbose=False)
        n_trees = int(probe.best_iteration) + 1
        # 2. refit on the whole training period with that many trees
        model = XGBRegressor(n_estimators=n_trees, **params).fit(X, y, verbose=False)
        return model, {"n_estimators": n_trees, "inner_fit_rows": int(fit_rows.sum()),
                       "inner_stop_rows": int(stop_rows.sum())}
    raise ApiError("VALIDATION_FAILED", f"unknown algorithm '{algorithm}'; available: {', '.join(ALGORITHMS)}",
                   errors=[{"field": "algorithm", "message": f"one of {list(ALGORITHMS)}"}])
