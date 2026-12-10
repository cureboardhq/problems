"""Baseline: find the heartbeats, describe how regular they are (RR intervals) and how the signal looks,
then a gradient-boosted tree model. AF shows as an irregularly irregular rhythm."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.ensemble import HistGradientBoostingClassifier

B, A = butter(3, [5, 30], btype="band", fs=300)


def features(X):
    rows = []
    for x in X:
        x = x[~np.isnan(x)]
        f = filtfilt(B, A, x)
        e = np.abs(f)
        peaks, _ = find_peaks(e, distance=60, height=np.percentile(e, 98) * 0.4)
        rr = np.diff(peaks) / 300
        if len(rr) < 3:
            rr = np.array([1.0, 1.0, 1.0])
        drr = np.diff(rr)
        freq, power = welch(x - x.mean(), fs=300, nperseg=1024)
        bands = [np.log(power[(freq >= lo) & (freq < hi)].mean() + 1e-12) for lo, hi in ((0.5, 4), (4, 10), (10, 20), (20, 40), (40, 100))]
        rows.append([len(x) / 300, len(peaks) / (len(x) / 300), rr.mean(), rr.std(), rr.std() / rr.mean(),
                     np.sqrt((drr ** 2).mean()), (np.abs(drr) > 0.05).mean(), np.median(rr), rr.min(), rr.max(),
                     np.percentile(rr, 10), np.percentile(rr, 90), x.std(), np.percentile(x, 1), np.percentile(x, 99),
                     np.abs(np.diff(x)).mean(), *bands])
    return np.array(rows, dtype=np.float32)


def predict(X_train, y_train, X_test, features_):
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=0)
    model.fit(features(X_train), y_train)
    return model.predict_proba(features(X_test))
