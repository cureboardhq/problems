"""Baseline: a Cox model (ridge-penalised) on the clinical columns plus 20 principal components of the
gene expression. Written with numpy and scipy only."""
import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA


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


def predict(X_train, y_train, X_test, features):
    clinical = np.array([f.startswith("clinical:") for f in features])
    med = np.nanmedian(X_train, axis=0)
    med = np.where(np.isnan(med), 0, med)
    fill = lambda X: np.where(np.isnan(X), med, X)
    Xtr, Xte = fill(X_train), fill(X_test)
    pca = PCA(20, random_state=0).fit(Xtr[:, ~clinical])
    Ztr = np.hstack([Xtr[:, clinical], pca.transform(Xtr[:, ~clinical])])
    Zte = np.hstack([Xte[:, clinical], pca.transform(Xte[:, ~clinical])])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    beta = cox_fit((Ztr - mu) / sd, y_train[:, 0], y_train[:, 1], l2=5.0)
    return ((Zte - mu) / sd) @ beta
