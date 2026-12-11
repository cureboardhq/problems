"""Baseline: atrial fibrillation makes the heartbeat irregularly irregular. For each window of 64
beat-to-beat intervals: the rate, how much successive intervals differ (RMSSD, share of large jumps),
the spread and the entropy of the intervals, each also relative to the interval's own mean. Then a
gradient-boosted tree model."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def features(X):
    rr = np.clip(X, 0.2, 3.0)
    d = np.diff(rr, axis=1)
    mean = rr.mean(1)
    rel = d / mean[:, None]
    hist = np.stack([np.histogram(r / r.mean(), bins=16, range=(0.4, 1.6))[0] for r in rr]) / rr.shape[1]
    entropy = -(hist * np.log(hist + 1e-9)).sum(1)
    q = np.percentile(rr, [10, 25, 50, 75, 90], axis=1).T
    return np.column_stack([mean, rr.std(1) / mean, np.sqrt((d ** 2).mean(1)), np.sqrt((rel ** 2).mean(1)),
                            (np.abs(d) > 0.05).mean(1), (np.abs(rel) > 0.1).mean(1), entropy,
                            np.abs(rel).mean(1), np.median(np.abs(rel), 1), q / mean[:, None], rr.min(1), rr.max(1)])


def predict(X_train, y_train, X_test, info):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(features(X_train), y_train)
    return model.predict_proba(features(X_test))[:, 1]
