"""Baseline: find the heartbeats in each minute, describe the heart rate and how it swings (apnea
makes the heart slow down and speed up in cycles of 30 to 90 seconds) and how the height of the beats
changes with breathing, add the same numbers for the two minutes before and after, then a
gradient-boosted tree model."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

B, A = butter(3, [5, 25], btype="band", fs=100)


def minute_features(x):
    f = filtfilt(B, A, x)
    e = np.abs(f)
    peaks, _ = find_peaks(e, distance=30, height=np.percentile(e, 99) * 0.35)
    rr = np.diff(peaks) / 100
    ok = (rr > 0.3) & (rr < 2.0)
    if ok.sum() < 10:
        return [np.nan] * 12
    rr_ok = rr[ok]
    t = peaks[1:][ok] / 100
    amp = f[peaks]
    hr = 60 / rr_ok
    grid = np.arange(0, 60, 0.5)
    hr_even = np.interp(grid, t, hr)
    spec = np.abs(np.fft.rfft(hr_even - hr_even.mean())) ** 2
    freq = np.fft.rfftfreq(len(grid), 0.5)
    vlf = spec[(freq >= 0.01) & (freq < 0.04)].sum()
    lf = spec[(freq >= 0.04) & (freq < 0.15)].sum()
    hf = spec[(freq >= 0.15) & (freq < 0.4)].sum()
    total = spec[1:].sum() + 1e-9
    return [hr.mean(), hr.std(), np.percentile(hr, 90) - np.percentile(hr, 10), np.sqrt(np.mean(np.diff(rr_ok) ** 2)),
            np.log(vlf + 1e-6), lf / total, hf / total, vlf / total, amp.std() / (np.abs(amp).mean() + 1e-9),
            np.log(np.abs(amp).mean() + 1e-6), ok.mean(), len(peaks)]


def features(X, groups):
    F = np.array([minute_features(x) for x in X], dtype=np.float32)
    night = np.zeros_like(F)
    for g in np.unique(groups):  # each minute compared with the rest of the person's night
        idx = groups == g
        night[idx] = F[idx] - np.nanmedian(F[idx], axis=0)
    parts = [F, night]
    for shift in (-2, -1, 1, 2):
        moved = np.roll(night, shift, axis=0)
        moved[np.roll(groups, shift) != groups] = np.nan
        parts.append(moved)
    return np.hstack(parts)


def predict(X_train, y_train, X_test, info, groups_train, groups_test):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(features(X_train, groups_train), y_train)
    return model.predict_proba(features(X_test, groups_test))[:, 1]
