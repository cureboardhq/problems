"""Baseline: a gradient-boosted tree model on the 13 columns, which copes with the missing values by
itself (the three test hospitals recorded far fewer of them than Cleveland)."""
from sklearn.ensemble import HistGradientBoostingClassifier


def predict(X_train, y_train, X_test, features):
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                                           min_samples_leaf=10, l2_regularization=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
