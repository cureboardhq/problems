"""Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then a gradient-boosted tree
model with balanced class weights (the test set is balanced, the training set is not). No neural network: room to beat it."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier


def thumbs(X, size=32):
    rows = []
    for start in range(0, len(X), 5000):
        x = X[start:start + 5000].astype(np.float32) / 255
        n, h, w = x.shape
        rows.append(x.reshape(n, size, h // size, size, w // size).mean((2, 4)).reshape(n, -1))
    return np.vstack(rows)


def predict(X_train, y_train, X_test, features_):
    pca = PCA(100, random_state=0).fit(thumbs(X_train[::4]))
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0, class_weight="balanced")
    model.fit(pca.transform(thumbs(X_train)), y_train)
    return model.predict_proba(pca.transform(thumbs(X_test)))
