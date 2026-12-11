"""Baseline: log2 of the expression, each array centred and scaled on its own (so the two cohorts
compare), the 100 probe sets most associated with metastasis in the training cohort (Cox score test),
then a risk score that adds the ones linked to metastasis and subtracts the others. numpy only."""
import numpy as np

KEEP = 100


def standardise(X):
    """Log2, then one z-score per array: the two cohorts were scaled to different target intensities."""
    L = np.log2(np.clip(np.nan_to_num(X, nan=1.0), 1.0, None))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-6)


def cox_score(Z, time, event):
    """The Cox score statistic of every column, the usual one-gene-at-a-time screening: for each
    metastasis, how far that woman's expression sits from the average of everyone still at risk."""
    order = np.argsort(time, kind="stable")
    Z, event = Z[order], event[order].astype(bool)
    n = len(time)
    at_risk = np.arange(n, 0, -1)[:, None]
    total = np.cumsum(Z[::-1], axis=0)[::-1]
    total2 = np.cumsum((Z ** 2)[::-1], axis=0)[::-1]
    mean = total / at_risk
    var = np.maximum(total2 / at_risk - mean ** 2, 1e-12)
    u = (Z[event] - mean[event]).sum(0)
    v = var[event].sum(0)
    return u / np.sqrt(v)


def predict(X_train, y_train, X_test, probes):
    Ztr, Zte = standardise(X_train), standardise(X_test)
    z = cox_score(Ztr, y_train[:, 0], y_train[:, 1])
    picked = np.argsort(-np.abs(z))[:KEEP]
    weights = np.sign(z[picked])
    mu, sd = Ztr[:, picked].mean(0), Ztr[:, picked].std(0) + 1e-6
    return (((Zte[:, picked] - mu) / sd) * weights).mean(axis=1)
