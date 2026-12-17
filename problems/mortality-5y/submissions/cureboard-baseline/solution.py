"""Baseline: a gradient-boosted tree model on every column as it is built, missing values included.
Age alone already ranks well: the question is what the rest of the panel adds on top."""
from sklearn.ensemble import HistGradientBoostingClassifier


def predict(X_train, y_train, X_test, features):
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
