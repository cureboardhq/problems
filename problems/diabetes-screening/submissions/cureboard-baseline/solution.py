"""Baseline: a gradient-boosted tree model on the 17 columns, missing values left to the model."""
from sklearn.ensemble import HistGradientBoostingClassifier


def predict(X_train, y_train, X_test, features):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
