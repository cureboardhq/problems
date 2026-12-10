"""Baseline: keep the 5,000 CpGs whose methylation differs most between smokers and never smokers in the
training set, then an L2-penalised logistic regression."""
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def predict(X_train, y_train, X_test, probes):
    keep = ~np.isnan(X_train).any(axis=0) & ~np.isnan(X_test).any(axis=0)
    Xtr, Xte = X_train[:, keep], X_test[:, keep]
    a, b = Xtr[y_train == 1], Xtr[y_train == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-12)
    top = np.argsort(-np.abs(t))[:5000]
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, max_iter=3000, scoring="roc_auc"))
    model.fit(Xtr[:, top], y_train)
    return model.predict_proba(Xte[:, top])[:, 1]
