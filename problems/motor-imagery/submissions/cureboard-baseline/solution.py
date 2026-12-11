"""Baseline: imagining a hand movement weakens the mu (8-13 Hz) and beta (13-30 Hz) rhythms over the
opposite side of the brain. For each trial, the log power in these bands on every channel, centred on
the person's own average (people differ a lot), then a regularised logistic regression."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = ((8, 13), (13, 20), (20, 30))


def features(X, groups):
    F = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="band", fs=160, output="sos")
        F.append(np.log(sosfiltfilt(sos, X[:, 80:], axis=1).var(axis=1) + 1e-6))  # skip the first 0.5 s
    F = np.hstack(F)
    for g in np.unique(groups):
        idx = groups == g
        F[idx] -= F[idx].mean(axis=0)
    return F


def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    model.fit(features(X_train, groups_train), y_train)
    return model.predict_proba(features(X_test, groups_test))[:, 1]
