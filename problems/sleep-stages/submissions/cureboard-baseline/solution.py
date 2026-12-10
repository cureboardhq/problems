"""Baseline: power in the classic sleep bands (delta, theta, alpha, spindles, beta) for each channel and
each epoch, plus the same for the two epochs before and after in the same night (sleep stages come in
runs), then a gradient-boosted tree model."""
import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier

BANDS = ((0.5, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 25), (25, 45))


def epoch_features(X):
    rows = []
    for start in range(0, len(X), 2000):
        chunk = X[start:start + 2000]
        freq, power = welch(chunk, fs=100, nperseg=300, axis=1)  # epochs x freqs x channels
        total = power[:, (freq >= 0.5) & (freq < 45)].sum(1)
        f = [np.log(power[:, (freq >= lo) & (freq < hi)].sum(1) + 1e-6) for lo, hi in BANDS]
        f += [power[:, (freq >= lo) & (freq < hi)].sum(1) / (total + 1e-9) for lo, hi in BANDS]
        f += [np.log(chunk.std(1) + 1e-6), np.log(np.abs(np.diff(chunk, axis=1)).mean(1) + 1e-6)]
        rows.append(np.concatenate(f, axis=1))
    return np.vstack(rows).astype(np.float32)


def with_context(F, groups):
    parts = [F]
    for shift in (-2, -1, 1, 2):
        moved = np.roll(F, shift, axis=0)
        same = np.roll(groups, shift) == groups
        moved[~same] = np.nan
        parts.append(moved)
    return np.hstack(parts)


def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    Ftr = with_context(epoch_features(X_train), groups_train)
    Fte = with_context(epoch_features(X_test), groups_test)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
    model.fit(Ftr, y_train)
    return model.predict_proba(Fte)
