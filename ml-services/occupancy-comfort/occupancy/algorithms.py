"""Algorithm plugins: a presence classifier and, where counts are measured, a count regressor,
fitted on training rows only. XGBoost chooses its number of trees by early stopping on the
last 15% of the training rows (time order, labels purged with a one-day embargo) and is then
refitted on all training rows; the validation split is never seen during fitting. The LSTM and
GRU (deep.py) choose their number of epochs in the same way.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from bm_common.problems import ApiError
from occupancy import deep

CLASSICAL = ("linear", "random_forest", "xgboost")
ALGORITHMS = (*CLASSICAL, *deep.KINDS)
# mean: squared error (the only method before contract 1.2.0). median: absolute error, which is how
# counts are judged. median_change: current count + median change. poisson: expected count.
# two_stage: presence first, then the median count given that someone is present.
COUNT_METHODS = ("mean", "median", "median_change", "poisson", "two_stage")
# (integer, minimum, maximum) for TrainRequest.config hyperparameters.
HYPERPARAMETERS: dict[str, dict[str, tuple[bool, float, float | None]]] = {
    "linear": {"C": (False, 1e-6, None), "alpha": (False, 0.0, None)},
    "random_forest": {"n_estimators": (True, 1, 2000), "max_depth": (True, 1, 64), "min_samples_leaf": (True, 1, None)},
    "xgboost": {"n_estimators": (True, 1, 5000), "learning_rate": (False, 0.0001, 1.0), "max_depth": (True, 1, 32),
                "early_stopping_rounds": (True, 1, 1000)},
    **{kind: deep.HYPERPARAMETERS for kind in deep.KINDS},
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
    if algorithm in deep.KINDS:
        net = deep.DeepNet(algorithm, "presence", config, seed)
        return net, {f"presence_{k}": v for k, v in net.fit(X, y, *inner_split(issue, h)).items()}
    X = tabular(X)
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
              seed: int = 42, method: str = "mean", presence: Any = None) -> tuple[Any, dict[str, Any]]:
    """method is one of COUNT_METHODS. `presence` (two_stage only) is the fitted presence model."""
    if method == "median_change":
        now = X["count_lag_0"].to_numpy(dtype=float)
        known = ~np.isnan(now)
        model, info = _regressor(algorithm, "median", X[known], y[known] - now[known],
                                 issue[known].reset_index(drop=True), h, config, seed)
        return ChangeCount(model), info
    if method == "two_stage":
        some = y > 0
        if some.sum() < 100:
            raise ApiError("VALIDATION_FAILED", f"too few occupied training rows for count_method two_stage: {some.sum()}")
        model, info = _regressor(algorithm, "median", X[some], y[some], issue[some].reset_index(drop=True), h, config, seed)
        return TwoStageCount(presence, model), info
    return _regressor(algorithm, method, X, y, issue, h, config, seed)


def _regressor(algorithm: str, objective: str, X: pd.DataFrame, y: np.ndarray, issue: pd.Series, h: int,
               config: dict[str, Any], seed: int) -> tuple[Any, dict[str, Any]]:
    """objective: 'mean' minimises the squared error, 'median' the absolute error, 'poisson' the
    Poisson deviance (an expected count)."""
    if algorithm in deep.KINDS:   # only ever asked for the median change (default_count_method)
        net = deep.DeepNet(algorithm, "count", config, seed)
        return net, {f"count_{k}": v for k, v in net.fit(X, y, *inner_split(issue, h)).items()}
    X = tabular(X)
    if algorithm == "linear":
        alpha = float(config.get("alpha", 1.0))   # Ridge sums the loss over the rows, the other two average it
        model = {"mean": lambda: Ridge(alpha=alpha),
                 "median": lambda: QuantileRegressor(quantile=0.5, alpha=alpha / len(y), solver="highs"),
                 "poisson": lambda: PoissonRegressor(alpha=alpha / len(y), max_iter=2000)}[objective]()
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), model)
        return m.fit(X, y), {}
    if algorithm == "random_forest":
        criterion = {"mean": "squared_error", "median": "absolute_error", "poisson": "poisson"}[objective]
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestRegressor(
            n_estimators=int(config.get("n_estimators", 200)), max_depth=int(config.get("max_depth", 12)),
            min_samples_leaf=int(config.get("min_samples_leaf", 5)), criterion=criterion, n_jobs=-1, random_state=seed))
        return m.fit(X, y), {}
    params = dict(learning_rate=float(config.get("learning_rate", 0.05)), max_depth=int(config.get("max_depth", 5)),
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed)
    params |= {"mean": {}, "median": {"objective": "reg:absoluteerror", "eval_metric": "mae"},
               "poisson": {"objective": "count:poisson", "eval_metric": "poisson-nloglik"}}[objective]
    trees = _xgb_trees(XGBRegressor, X, y, issue, h, params, config)
    return XGBRegressor(n_estimators=trees, **params).fit(X, y, verbose=False), {"count_n_estimators": trees}


def fit_change(algorithm: str, X: pd.DataFrame, y: np.ndarray, issue: pd.Series, h: int, seed: int = 42) -> Any:
    """A regressor of a change (squared error) with the service's default settings."""
    return _regressor(algorithm, "mean", X, y, issue, h, {}, seed)[0]


def count_methods(algorithm: str) -> tuple[str, ...]:
    """The count methods an algorithm supports, its default first."""
    return ("median_change",) if algorithm in deep.KINDS else COUNT_METHODS


def tabular(X: pd.DataFrame) -> pd.DataFrame:
    """Without the sequence columns, which only the deep models read."""
    sequence = [c for c in X.columns if "_seq_" in c]
    return X.drop(columns=sequence) if sequence else X


def inputs_of(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """The columns of X a fitted model reads."""
    while isinstance(model, (ChangeCount, TwoStageCount)):
        model = model.model
    return X if isinstance(model, deep.DeepNet) else tabular(X)


def missing_treatment(model) -> str | None:
    """What a fitted model does with a missing input; None when it uses no inputs."""
    if isinstance(model, ConstantClassifier):
        return None
    if isinstance(model, (ChangeCount, TwoStageCount)):
        return missing_treatment(model.model)
    if isinstance(model, (XGBClassifier, XGBRegressor)):
        return "handled by the model as a missing value"
    if isinstance(model, deep.DeepNet):
        return "marked as missing in the 8-h sequence, filled with the training median elsewhere"
    if isinstance(model, Pipeline) and isinstance(model[0], SimpleImputer):
        return "filled with the training median"
    raise TypeError(f"no description of how {type(model).__name__} treats a missing input")


def presence_prob(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict_proba(inputs_of(model, X))[:, 1], 0, 1)


def count_pred(model, X: pd.DataFrame) -> np.ndarray:
    """Never negative. NaN where the method cannot predict (median_change without a current count)."""
    if not isinstance(model, (ChangeCount, TwoStageCount)):   # these pick the inputs of their own models
        X = inputs_of(model, X)
    return np.clip(model.predict(X), 0, None)


class ChangeCount:
    """The current count plus the predicted median change. Unknown when the current count is."""

    def __init__(self, model: Any):
        self.model = model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["count_lag_0"].to_numpy(dtype=float) + self.model.predict(inputs_of(self.model, X))


class TwoStageCount:
    """Nobody when presence is unlikely, otherwise the median count given that someone is there."""

    def __init__(self, presence: Any, model: Any):
        self.presence, self.model = presence, model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(presence_prob(self.presence, X) >= 0.5, self.model.predict(inputs_of(self.model, X)), 0.0)


class ConstantClassifier:
    """Used when the training rows contain one class only (e.g. a zone that was never empty)."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])
