"""Algorithm plugins, registered by name (ARCHITECTURE section 5). The specification's
baseline ML set: linear regression, random forest, XGBoost. Deep models (LSTM, GRU,
CNN-LSTM, Transformer) are the advanced phase and plug in here under new names."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from bm_common.problems import ApiError

ALGORITHMS = ("linear", "random_forest", "xgboost")


def fit(algorithm: str, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
        config: dict[str, Any], seed: int = 42):
    if algorithm == "linear":
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                              Ridge(alpha=float(config.get("alpha", 1.0))))
        return model.fit(X, y)
    if algorithm == "random_forest":
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestRegressor(
            n_estimators=int(config.get("n_estimators", 100)), max_depth=int(config.get("max_depth", 16)),
            min_samples_leaf=int(config.get("min_samples_leaf", 5)), max_samples=float(config.get("max_samples", 0.5)),
            n_jobs=-1, random_state=seed))
        return model.fit(X, y)
    if algorithm == "xgboost":
        model = XGBRegressor(
            n_estimators=int(config.get("n_estimators", 800)), learning_rate=float(config.get("learning_rate", 0.05)),
            max_depth=int(config.get("max_depth", 6)), subsample=0.8, colsample_bytree=0.8,
            min_child_weight=float(config.get("min_child_weight", 5)), tree_method="hist",
            early_stopping_rounds=int(config.get("early_stopping_rounds", 50)), n_jobs=-1, random_state=seed)
        return model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    raise ApiError("VALIDATION_FAILED", f"unknown algorithm '{algorithm}'; available: {', '.join(ALGORITHMS)}",
                   errors=[{"field": "algorithm", "message": f"one of {list(ALGORITHMS)}"}])
