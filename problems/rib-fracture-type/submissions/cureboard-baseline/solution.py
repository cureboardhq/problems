"""Baseline: the CT cube shrunk to 16 x 16 x 16 voxels, reduced to 50 components (PCA), then
logistic regression over the three types. No neural network: room to beat it."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(X, size=16):
    x = X.astype(np.float32) / 255
    n, d = x.shape[:2]
    k = d // size
    return x.reshape(n, size, k, size, k, size, k).mean((2, 4, 6)).reshape(n, -1)


def predict(X_train, y_train, X_test, features_):
    model = make_pipeline(StandardScaler(), PCA(50, random_state=0), LogisticRegression(C=0.05, max_iter=3000))
    model.fit(features(X_train), y_train)
    return model.predict_proba(features(X_test))
