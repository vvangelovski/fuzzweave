"""Optional scikit-learn estimator for one-column regression."""

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .hybrid import train
from .search import Search


class FuzzyRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, *, max_rules: int = 8, random_state: int = 0) -> None:
        self.max_rules = max_rules
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> FuzzyRegressor:
        X, y = check_X_y(X, y, y_numeric=True)
        if X.shape[1] != 1 or len(X) < 4:
            raise ValueError("need one feature and at least four rows")
        pairs = list(
            zip(X[:, 0].astype(float).tolist(), y.astype(float).tolist(), strict=True)
        )
        cut = len(pairs) * 3 // 4
        self.model_ = train(
            pairs[:cut],
            pairs[cut:],
            config=Search(self.random_state, 12, 8),
            max_rules=self.max_rules,
        ).best
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> Any:
        check_is_fitted(self, "model_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("expected one feature")
        return np.array([self.model_(float(x)) for x in X[:, 0]])
