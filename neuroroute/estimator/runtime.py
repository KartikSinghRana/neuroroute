"""Runtime wrapper around the trained artifacts: estimator, calibrators and routing costs."""
from __future__ import annotations

from typing import Any

import numpy as np

from neuroroute import confidence
from neuroroute.estimator import model as M
from neuroroute.estimator.features import featurize
from neuroroute.query import Query


class Router:
    def __init__(self) -> None:
        est = M.load(M.ESTIMATOR_PATH)
        cal = M.load(M.CALIBRATOR_PATH)
        self.configs: list[str] = est["configs"]
        self.est: dict[str, M.ProbModel] = est["models"]
        self.cal: dict[str, M.ProbModel] = cal["models"]
        self.route_cost: dict[str, float] = est.get("route_cost", {c: i for i, c in
                                                                    enumerate(self.configs)})
        self.mean_tokens: dict[str, dict[str, float]] = est.get("mean_tokens", {})

    def estimate(self, q: Query) -> dict[str, float]:
        x = featurize(q)[None, :]
        return {c: float(self.est[c].predict(x)[0]) for c in self.configs}

    def estimate_matrix(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {c: self.est[c].predict(X) for c in self.configs}

    def calibrate(self, config_id: str, feats: dict[str, Any]) -> float:
        return float(self.cal[config_id].predict(confidence.vector(feats)[None, :])[0])
