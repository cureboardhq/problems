"""Baseline: find each step from the total force under each foot (the foot touches the ground when the
force rises above a threshold), then measure the rhythm of walking: stride time, stance and swing
time, how much they vary from one stride to the next (larger in Parkinson's disease), how the two
feet alternate, and the shape of the force. A random forest, as the training set is small."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def foot(force):
    force = force[~np.isnan(force)]
    on = force > 0.1 * np.percentile(force, 95)
    edges = np.flatnonzero(np.diff(on.astype(int)))
    strikes = edges[~on[edges]] + 1  # off -> on
    offs = edges[on[edges]] + 1  # on -> off
    strikes = strikes[strikes > 100]  # skip the first second
    if len(strikes) < 6:
        return [np.nan] * 8, strikes
    stride = np.diff(strikes) / 100
    stride = stride[(stride > 0.5) & (stride < 3)]
    swing = []
    for a, b in zip(strikes[:-1], strikes[1:]):
        o = offs[(offs > a) & (offs < b)]
        if len(o):
            swing.append((b - o[0]) / 100)
    swing = np.array(swing) if swing else np.array([np.nan])
    return [stride.mean(), stride.std() / stride.mean(), np.median(np.abs(np.diff(stride))), np.nanmean(swing),
            np.nanstd(swing) / np.nanmean(swing), np.nanmean(swing) / stride.mean(), np.percentile(force, 95), force.std()], strikes


def one(x):
    left, ls = foot(x[:, 16])
    right, rs = foot(x[:, 17])
    phase = np.nan
    if len(ls) > 3 and len(rs) > 3:
        r = np.array([(rs[(rs > a)][:1] - a) / (b - a) for a, b in zip(ls[:-1], ls[1:]) if (rs > a).any()]).ravel()
        r = r[(r > 0) & (r < 1)]
        phase = np.std(r) if len(r) else np.nan
    both = np.array([left, right], dtype=float)
    return [*np.nanmean(both, axis=0), *np.abs(both[0] - both[1]), phase]


def predict(X_train, y_train, X_test, signals):
    F_train = np.nan_to_num(np.array([one(x) for x in X_train]), nan=-1)
    F_test = np.nan_to_num(np.array([one(x) for x in X_test]), nan=-1)
    model = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=0)
    model.fit(F_train, y_train)
    return model.predict_proba(F_test)[:, 1]
