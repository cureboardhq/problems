"""Download the PhysioNet/CinC Challenge 2017 training set (single-lead ECGs from a handheld device)
and build the fixed train/test arrays.

    python problems/ecg-af/prepare.py data/ecg-af

Writes X_train.npy / X_test.npy (float32, recordings x 18,000 samples: 60 s at 300 Hz, millivolts,
NaN after the end of a shorter recording; the few longer ones are cut at 60 s), y_train.npy /
y_test.npy (class index: 0 Normal, 1 AF, 2 Other rhythm, 3 Noisy), features.txt and ids_*.txt.
Labels are the challenge's revised reference (REFERENCE-v3). The split comes from split.csv:
20% of each class, drawn once, never changes.
"""
import csv, io, pathlib, shutil, sys, zipfile

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402

BASE = "https://physionet.org/files/challenge-2017/1.0.0"
CLASSES = {"N": 0, "A": 1, "O": 2, "~": 3}
LENGTH = 18000
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    archive = zipfile.ZipFile(download(f"{BASE}/training2017.zip", raw / "training2017.zip"))
    labels = dict(csv.reader(open(download(f"{BASE}/REFERENCE-v3.csv", raw / "REFERENCE-v3.csv"))))
    split = {r["record"]: r["set"] for r in csv.DictReader(open(HERE / "split.csv"))}
    for name in ("train", "test"):
        ids = [r for r in sorted(split) if split[r] == name]
        X = np.full((len(ids), LENGTH), np.nan, dtype=np.float32)
        for i, rec in enumerate(ids):
            val = loadmat(io.BytesIO(archive.read(f"training2017/{rec}.mat")))["val"].ravel()[:LENGTH]
            X[i, : len(val)] = val / 1000
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", np.array([CLASSES[labels[r]] for r in ids], dtype=np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "recordings", flush=True)
    (out / "features.txt").write_text("single lead ECG, 300 Hz\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ecg-af")
