"""Run one submission in its own process: load the data, call predict(), save the predictions.

    python scripts/run.py <submission dir> <data dir> <output .npy>

The test labels are never loaded here. predict() receives:
  X_train, y_train, X_test   the arrays built by the problem's prepare.py
  features                   the names in features.txt (column names, CpG ids, lead names...), or []
  groups_train, groups_test  only if the problem has groups (one id per row: the person or night a
                             row belongs to) and predict() declares these two arguments
"""
import importlib.util, inspect, pathlib, sys

import numpy as np

sub, data, out = (pathlib.Path(a) for a in sys.argv[1:4])
spec = importlib.util.spec_from_file_location("solution", sub / "solution.py")
solution = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(sub))
spec.loader.exec_module(solution)

X_train = np.load(data / "X_train.npy")
y_train = np.load(data / "y_train.npy")
X_test = np.load(data / "X_test.npy")
names = next((data / f for f in ("features.txt", "probes.txt") if (data / f).exists()), None)
features = names.read_text().split("\n")[:-1] if names else []
kwargs = {}
if (data / "groups_train.npy").exists() and "groups_test" in inspect.signature(solution.predict).parameters:
    kwargs = {"groups_train": np.load(data / "groups_train.npy"), "groups_test": np.load(data / "groups_test.npy")}
pred = np.asarray(solution.predict(X_train, y_train, X_test, features, **kwargs), dtype=np.float64)
if pred.shape[:1] != (X_test.shape[0],) or not np.isfinite(pred).all():
    sys.exit(f"predict() must return finite numbers, one row per test sample ({X_test.shape[0]}), got shape {pred.shape}")
np.save(out, pred)
