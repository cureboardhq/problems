"""Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then logistic regression.
No neural network: room to beat it."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def thumbs(X):
    x = X.astype(np.float32) / 255
    n, h, w = x.shape
    return x.reshape(n, 32, h // 32, 32, w // 32).mean((2, 4)).reshape(n, -1)


def predict(X_train, y_train, X_test, features_):
    model = make_pipeline(StandardScaler(), PCA(100, random_state=0), LogisticRegression(C=0.1, max_iter=2000))
    model.fit(thumbs(X_train), y_train)
    return model.predict_proba(thumbs(X_test))[:, 1]
