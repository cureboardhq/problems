"""Baseline: a 32 x 32 thumbnail, each image scaled to mean 0 and spread 1 (the two hospitals expose
X-rays differently), reduced to 100 components (PCA), then a logistic regression on "pneumonia,
consolidation or infiltration" in the NIH findings (columns 6, 8 and 3), what a pneumonia looks like on film. No neural network: room to beat it."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

LOOKS_LIKE_PNEUMONIA = [6, 8, 3]  # pneumonia, consolidation, infiltration


def thumbs(X, size=32):
    rows = []
    for start in range(0, len(X), 5000):
        x = X[start:start + 5000].astype(np.float32)
        n, h, w = x.shape
        t = x.reshape(n, size, h // size, size, w // size).mean((2, 4)).reshape(n, -1)
        rows.append((t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1e-6))
    return np.vstack(rows)


def predict(X_train, y_train, X_test, features_):
    model = make_pipeline(PCA(100, random_state=0), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    model.fit(thumbs(X_train), y_train[:, LOOKS_LIKE_PNEUMONIA].max(1))
    return model.predict_proba(thumbs(X_test))[:, 1]
