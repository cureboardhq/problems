"""Baseline: the genes ranked within each woman (so the two cohorts compare whatever intensity they
were scaled to), 10 principal components learnt on both cohorts together, then a ridge-penalised Cox
model fitted on the training cohort. numpy, scipy and scikit-learn only."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.decomposition import PCA


def ranks(X):
    """One rank per gene within each woman, turned into a normal score: free of the array's scale."""
    order = np.argsort(np.argsort(np.nan_to_num(X, nan=0.0), axis=1), axis=1)
    return norm.ppf((order + 0.5) / X.shape[1]).astype(np.float64)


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
    Rtr, Rte = ranks(X_train), ranks(X_test)
    pca = PCA(10, random_state=0).fit(np.vstack([Rtr, Rte]))
    Ptr, Pte = pca.transform(Rtr), pca.transform(Rte)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
    beta = cox_fit((Ptr - mu) / sd, y_train[:, 0], y_train[:, 1], l2=5.0)
    return ((Pte - mu) / sd) @ beta
