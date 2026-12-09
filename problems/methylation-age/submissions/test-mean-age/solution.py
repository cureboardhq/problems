import numpy as np


def predict(X_train, y_train, X_test, probes):
    return np.full(X_test.shape[0], float(np.mean(y_train)))
