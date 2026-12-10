"""Baseline: hand-made features per lead (amplitude, spread, slopes, power by frequency band, heart rate)
and one gradient-boosted tree model per diagnostic class. No deep learning: room to beat it."""
import numpy as np
from scipy.signal import find_peaks, welch
from sklearn.ensemble import HistGradientBoostingClassifier


def features(X):
    rows = []
    for ecg in X:  # 1000 samples x 12 leads, mV, 100 Hz
        f = [ecg.std(0), ecg.min(0), ecg.max(0), np.percentile(ecg, [5, 25, 50, 75, 95], axis=0).ravel(),
             np.abs(np.diff(ecg, axis=0)).mean(0), np.abs(np.diff(ecg, axis=0)).max(0)]
        freq, power = welch(ecg, fs=100, nperseg=256, axis=0)
        for lo, hi in ((0.5, 3), (3, 8), (8, 15), (15, 25), (25, 50)):
            f.append(np.log(power[(freq >= lo) & (freq < hi)].mean(0) + 1e-9))
        lead2 = ecg[:, 1] - np.median(ecg[:, 1])
        peaks, _ = find_peaks(np.abs(lead2), distance=30, height=np.abs(lead2).max() * 0.5)
        rr = np.diff(peaks) / 100 if len(peaks) > 2 else np.array([np.nan, np.nan])
        f.append([len(peaks), np.nanmean(rr), np.nanstd(rr)])
        rows.append(np.concatenate([np.ravel(a) for a in f]))
    return np.array(rows, dtype=np.float32)


def predict(X_train, y_train, X_test, leads):
    Ftr, Fte = features(X_train), features(X_test)
    out = np.zeros((len(X_test), y_train.shape[1]))
    for j in range(y_train.shape[1]):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
        model.fit(Ftr, y_train[:, j])
        out[:, j] = model.predict_proba(Fte)[:, 1]
    return out
