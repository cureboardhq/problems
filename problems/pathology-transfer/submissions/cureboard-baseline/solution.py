"""Baseline: colour histograms (stain colours separate tissues well), a 16 x 16 thumbnail, simple
texture numbers, then a gradient-boosted tree model. No neural network: room to beat it."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def features(X):
    rows = []
    for start in range(0, len(X), 5000):
        x = X[start:start + 5000].astype(np.float32) / 255
        n = len(x)
        hist = [np.stack([np.histogram(img[..., c], bins=16, range=(0, 1))[0] for c in range(3)]).ravel() for img in x]
        thumb = x.reshape(n, 16, x.shape[1] // 16, 16, x.shape[2] // 16, 3).mean((2, 4)).reshape(n, -1)
        grey = x.mean(-1)
        texture = np.stack([grey.std((1, 2)), np.abs(np.diff(grey, axis=1)).mean((1, 2)), np.abs(np.diff(grey, axis=2)).mean((1, 2))], 1)
        rows.append(np.hstack([np.array(hist, dtype=np.float32) / grey[0].size, thumb, x.mean((1, 2)), x.std((1, 2)), texture]))
    return np.vstack(rows)


def predict(X_train, y_train, X_test, features_):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    model.fit(features(X_train), y_train)
    return model.predict_proba(features(X_test))
