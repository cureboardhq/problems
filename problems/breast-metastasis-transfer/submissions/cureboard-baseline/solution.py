"""Baseline: log2 of the expression, each array centred and scaled on its own (so the two cohorts
compare), then a ridge-penalised Cox model on 20 principal components. numpy and scipy only."""
import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA


def standardise(X):
    """Log2, then one z-score per array: the two cohorts were scaled to different target intensities."""
    L = np.log2(np.clip(np.nan_to_num(X, nan=1.0), 1.0, None))
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-6)


def cox_fit(Z, time, event, l2=1.0):
    order = np.argsort(-time, kind="stable")
    Z, event = Z[order], event[order]

    def loss(beta):
        eta = Z @ beta
        e = np.exp(eta - eta.max())
        risk = np.cumsum(e)
        weighted = np.cumsum(e[:, None] * Z, axis=0)
        ll = (event * (eta - eta.max() - np.log(risk))).sum()
        grad = (event[:, None] * (Z - weighted / risk[:, None])).sum(0)
        return -ll + l2 * beta @ beta, -grad + 2 * l2 * beta

    return minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x


def predict(X_train, y_train, X_test, probes):
    Ztr, Zte = standardise(X_train), standardise(X_test)
    pca = PCA(20, random_state=0).fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
    beta = cox_fit((Ptr - mu) / sd, y_train[:, 0], y_train[:, 1], l2=5.0)
    return ((Pte - mu) / sd) @ beta
