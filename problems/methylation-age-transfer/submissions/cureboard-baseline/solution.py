"""Baseline: elastic net on the 20,000 CpGs most correlated with age in the training set."""
import numpy as np
from sklearn.linear_model import ElasticNetCV


def predict(X_train, y_train, X_test, probes):
    keep = ~np.isnan(X_train).any(axis=0) & ~np.isnan(X_test).any(axis=0)
    Xtr, Xte = X_train[:, keep], X_test[:, keep]
    xc = Xtr - Xtr.mean(axis=0)
    yc = y_train - y_train.mean()
    corr = np.abs(xc.T @ yc) / (np.sqrt((xc ** 2).sum(axis=0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    top = np.argsort(corr)[-20000:]
    model = ElasticNetCV(l1_ratio=0.5, cv=5, n_alphas=30, random_state=0, max_iter=5000, n_jobs=-1)
    model.fit(Xtr[:, top], y_train)
    return model.predict(Xte[:, top])
