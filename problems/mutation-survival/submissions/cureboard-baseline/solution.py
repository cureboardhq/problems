"""Baseline: a gradient-boosted tree model fitted on the log of the follow-up time, deaths only,
then used as a risk score. Simple on purpose: a real survival model (Cox, random survival forest)
is the obvious next step."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def predict(X_train, y_train, X_test, features):
    months, died = y_train[:, 0], y_train[:, 1] > 0.5
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)
    model.fit(X_train[died], np.log1p(months[died]))
    return -model.predict(X_test)
