"""Run one submission in its own process: load the data, call predict(), save the predictions.

    python scripts/run.py <submission dir> <data dir> <output .npy>

The test labels are never loaded here.
"""
import importlib.util, pathlib, sys

import numpy as np

sub, data, out = (pathlib.Path(a) for a in sys.argv[1:4])
spec = importlib.util.spec_from_file_location("solution", sub / "solution.py")
solution = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solution)

X_train = np.load(data / "X_train.npy")
y_train = np.load(data / "y_train.npy")
X_test = np.load(data / "X_test.npy")
probes = (data / "probes.txt").read_text().split()
pred = np.asarray(solution.predict(X_train, y_train, X_test, probes), dtype=np.float64).ravel()
if pred.shape != (X_test.shape[0],) or not np.isfinite(pred).all():
    sys.exit(f"predict() must return {X_test.shape[0]} finite numbers, got shape {pred.shape}")
np.save(out, pred)
