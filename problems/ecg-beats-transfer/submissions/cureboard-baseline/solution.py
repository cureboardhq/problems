"""Baseline: the timing of each beat (RR interval before and after, compared with the local and the
person's average rhythm) and a coarse copy of its shape, then a gradient-boosted tree model with
balanced class weights. Timing features are relative to each person's own rhythm, so they carry over
to new people."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def rr_features(t, groups):
    pre = np.full(len(t), np.nan)
    post = np.full(len(t), np.nan)
    same = groups[1:] == groups[:-1]
    d = np.diff(t)
    pre[1:][same] = d[same]
    post[:-1][same] = d[same]
    local = np.full(len(t), np.nan)
    person = np.full(len(t), np.nan)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        p = pre[idx]
        person[idx] = np.nanmedian(p)
        filled = np.where(np.isnan(p), np.nanmedian(p), p)
        local[idx] = np.convolve(filled, np.ones(10) / 10, mode="same")
    return np.column_stack([pre, post, local, person, pre / local, post / local, pre / person, post / pre])


def shape_features(W, groups):
    W = W - np.median(W, axis=1, keepdims=True)  # remove the baseline of the 2-second window
    beat = W[:, 270:522:6]  # 0.25 s before to 0.45 s after the R peak, every 6th sample
    out = np.empty_like(beat)
    for g in np.unique(groups):  # compare each beat with the person's typical beat
        idx = groups == g
        out[idx] = beat[idx] - np.median(beat[idx], axis=0)
    return np.hstack([beat, out])


def features(X, groups):
    return np.hstack([rr_features(X[:, 0], groups), shape_features(X[:, 1:], groups)]).astype(np.float32)


def predict(X_train, y_train, X_test, features_, groups_train, groups_test):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)
    model.fit(features(X_train, groups_train), y_train)
    return model.predict_proba(features(X_test, groups_test))
