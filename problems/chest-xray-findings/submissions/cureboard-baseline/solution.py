"""Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then one logistic regression per
finding. No neural network: room to beat it."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def thumbs(X, size=32):
    rows = []
    for start in range(0, len(X), 5000):
        x = X[start:start + 5000].astype(np.float32) / 255
        n, h, w = x.shape
        rows.append(x.reshape(n, size, h // size, size, w // size).mean((2, 4)).reshape(n, -1))
    return np.vstack(rows)


def predict(X_train, y_train, X_test, features_):
    reduce = make_pipeline(StandardScaler(), PCA(100, random_state=0)).fit(thumbs(X_train))
    train, test = reduce.transform(thumbs(X_train)), reduce.transform(thumbs(X_test))
    scores = []
    for j in range(y_train.shape[1]):
        model = LogisticRegression(C=0.1, max_iter=2000).fit(train, y_train[:, j])
        scores.append(model.predict_proba(test)[:, 1])
    return np.stack(scores, 1)
