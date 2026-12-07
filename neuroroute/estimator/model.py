"""Per-config probability models used by the Complexity Estimator and the confidence calibrators.

`ProbModel` wraps either an L2 logistic regression (with standardisation) or LightGBM, and falls
back to a constant when a config's training labels are all one class.
"""
from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuroroute.config import ARTIFACTS

ESTIMATOR_PATH = ARTIFACTS / "estimator.joblib"
CALIBRATOR_PATH = ARTIFACTS / "calibrators.joblib"
LR_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


class ProbModel:
    """P(y=1 | x) for one config."""

    def __init__(self, kind: str, model: Any = None, const: float | None = None, C: float | None = None):
        self.kind, self.model, self.const, self.C = kind, model, const, C

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.const is not None:
            return np.full(len(X), self.const)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.model.predict_proba(X)[:, 1]


def fit_lr(X: np.ndarray, y: np.ndarray, C: float) -> ProbModel:
    if len(set(y.tolist())) < 2:
        return ProbModel("const", const=float(np.clip(y.mean(), 0.02, 0.98)))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    m.fit(X, y)
    return ProbModel("lr", m, C=C)


def fit_lgbm(X: np.ndarray, y: np.ndarray) -> ProbModel:
    if len(set(y.tolist())) < 2:
        return ProbModel("const", const=float(np.clip(y.mean(), 0.02, 0.98)))
    from lightgbm import LGBMClassifier
    m = LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
                       verbose=-1, random_state=7)
    m.fit(X, y)
    return ProbModel("lgbm", m)


def tune_lr(Xtr, ytr, Xva, yva) -> tuple[ProbModel, float]:
    """Pick C by validation Brier; refit is unnecessary (same train data)."""
    best, best_b = None, 9.0
    for C in LR_GRID:
        m = fit_lr(Xtr, ytr, C)
        b = brier_score_loss(yva, m.predict(Xva)) if len(yva) else 0.0
        if b < best_b:
            best, best_b = m, b
        if m.kind == "const":
            break
    return best, best_b


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def save(obj: Any, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)


def load(path) -> Any:
    return joblib.load(path)
