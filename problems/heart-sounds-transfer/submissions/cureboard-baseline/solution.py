"""Baseline: describe each recording by the spectrum of the sound (murmurs add energy between beats,
often at higher pitch), the envelope's rhythm (how regular the beats are) and loudness statistics,
all on the sound scaled to its own loudness (stethoscopes differ), then a gradient-boosted tree
model."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.ensemble import HistGradientBoostingClassifier

EDGES = (25, 50, 75, 100, 150, 200, 300, 400, 500)
SOS = butter(4, [25, 400], btype="band", fs=1000, output="sos")


def one(x):
    x = x[~np.isnan(x)]
    x = sosfiltfilt(SOS, x)
    x = x / (np.percentile(np.abs(x), 99) + 1e-9)
    freq, power = welch(x, fs=1000, nperseg=512)
    total = power.sum() + 1e-12
    bands = [power[(freq >= lo) & (freq < hi)].sum() / total for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    env = np.convolve(np.abs(x), np.ones(50) / 50, mode="same")[::10]  # 100 Hz envelope
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:][:300]
    ac = ac / (ac[0] + 1e-12)
    lag = 40 + np.argmax(ac[40:200])  # beat period between 0.4 and 2 s
    q = np.percentile(np.abs(x), [25, 50, 75, 90])
    return [*bands, ac[lag], lag / 100, ac[lag // 2], *q, np.abs(np.diff(x)).mean(), (np.abs(x) > 0.5).mean(), len(x) / 1000]


def features(X):
    return np.array([one(x) for x in X], dtype=np.float32)


def predict(X_train, y_train, X_test, info):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(features(X_train), y_train)
    return model.predict_proba(features(X_test))[:, 1]
