"""Baseline: summarise each variable over the first 24 hours (last, first, min, max, mean, how often measured),
then a gradient-boosted tree model, which copes with the missing values by itself."""
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def summary(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns give NaN, which the model handles
        seen = ~np.isnan(X)
        idx_last = np.where(seen, np.arange(X.shape[1])[None, :, None], -1).max(1)
        idx_first = np.where(seen, np.arange(X.shape[1])[None, :, None], 99).min(1)
        n, _, v = X.shape
        rows = np.arange(n)[:, None]
        cols = np.arange(v)[None, :]
        last = np.where(idx_last >= 0, X[rows, np.clip(idx_last, 0, X.shape[1] - 1), cols], np.nan)
        first = np.where(idx_first < 99, X[rows, np.clip(idx_first, 0, X.shape[1] - 1), cols], np.nan)
        return np.hstack([last, first, np.nanmin(X, 1), np.nanmax(X, 1), np.nanmean(X, 1), seen.sum(1)])


def predict(X_train, y_train, X_test, variables):
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, random_state=0)
    model.fit(summary(X_train), y_train)
    return model.predict_proba(summary(X_test))[:, 1]
