"""Download PTB-XL (PhysioNet, 100 Hz version) and build the fixed train/test arrays for age.

    python problems/ecg-age/prepare.py data/ecg-age

Writes X_train.npy / X_test.npy (float32, ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz),
y_train.npy / y_test.npy (age in years), features.txt (the 12 lead names) and ids_*.txt (ecg_id).
Split: folds 1 to 9 train, fold 10 test, as recommended by the PTB-XL authors (one person never
sits on both sides). ECGs without an age, or from people over 89 (their age is hidden), are left out.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ecg-diagnosis"))
from prepare import LEADS, load, signal  # noqa: E402


def main(out):
    out = pathlib.Path(out)
    db, raw = load(out)
    rows = [r for r in db if r["age"] and float(r["age"]) < 90]
    for name, fold in (("train", lambda f: f <= 9), ("test", lambda f: f == 10)):
        part = [r for r in rows if fold(int(r["strat_fold"]))]
        np.save(out / f"X_{name}.npy", np.stack([signal(raw, r) for r in part]))
        np.save(out / f"y_{name}.npy", np.array([float(r["age"]) for r in part], dtype=np.float32))
        (out / f"ids_{name}.txt").write_text("\n".join(r["ecg_id"] for r in part) + "\n")
        print(name, len(part), "ECGs", flush=True)
    (out / "features.txt").write_text("\n".join(LEADS) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ecg-age")
