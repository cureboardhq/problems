"""Baseline: colour histograms and a 16 x 16 thumbnail, then a gradient-boosted tree regression on the
grade (it is ordered), turned back into one score per grade. No neural network: room to beat it."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def features(X):
    x = X.astype(np.float32) / 255
    n = len(x)
    hist = np.array([np.stack([np.histogram(img[..., c], bins=16, range=(0, 1))[0] for c in range(3)]).ravel() for img in x], dtype=np.float32)
    thumb = x.reshape(n, 16, x.shape[1] // 16, 16, x.shape[2] // 16, 3).mean((2, 4)).reshape(n, -1)
    return np.hstack([hist / (x.shape[1] * x.shape[2]), thumb])


def predict(X_train, y_train, X_test, features_):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    model.fit(features(X_train), y_train)
    grade = model.predict(features(X_test))
    return -np.abs(grade[:, None] - np.arange(5)[None, :])  # the closest grade scores highest
