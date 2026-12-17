"""Baseline: keep the 3,000 genes that vary most across the training tumours, then multinomial
logistic regression on their standardised values. No neural network, no gene knowledge: room to beat it."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def predict(X_train, y_train, X_test, genes):
    keep = np.argsort(np.nan_to_num(X_train.std(axis=0)))[-3000:]
    train, test = np.nan_to_num(X_train[:, keep]), np.nan_to_num(X_test[:, keep])
    mean, sd = train.mean(axis=0), train.std(axis=0) + 1e-6
    model = LogisticRegression(C=1.0, max_iter=2000, n_jobs=-1)
    model.fit((train - mean) / sd, y_train)
    scores = model.predict_proba((test - mean) / sd)
    full = np.zeros((len(test), int(y_train.max()) + 1), dtype=np.float64)
    full[:, model.classes_.astype(int)] = scores
    return full
