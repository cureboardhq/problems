"""Download Gait in Parkinson's Disease (PhysioNet) and build the arrays, one row per person.

    python problems/parkinson-gait-transfer/prepare.py data/parkinson-gait-transfer

Each person walked at their usual pace for about 2 minutes on level ground, with 8 force sensors under
each foot. The data come from three studies of the same lab (Ga, Ju and Si). Train: studies Ga and Ju.
Test: study Si. One walk per person (the first, under usual conditions). X_*.npy: float32, people x
10,000 samples (100 s at 100 Hz) x 18 signals (8 sensors under the left foot, 8 under the right foot,
total force of the left foot, total of the right foot; Newtons; NaN after the end of a shorter walk).
y_*.npy: 1 Parkinson's disease, 0 healthy control of similar age. ids_*.txt, features.txt.
"""
import pathlib, re, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many, s3_keys  # noqa: E402

PREFIX = "gaitpdb/1.0.0/"
SETS = {"train": ("Ga", "Ju"), "test": ("Si",)}
LENGTH = 10000
NAMES = [f"left_{i}" for i in range(1, 9)] + [f"right_{i}" for i in range(1, 9)] + ["left_total", "right_total"]


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    keys = [k for k in s3_keys(PREFIX) if re.search(r"/(Ga|Ju|Si)(Co|Pt)\d+_01\.txt$", k)]
    download_many(((f"{PHYSIONET_S3}/{k}", raw / k.rsplit("/", 1)[1]) for k in keys), workers=16, label="walks")
    for name, studies in SETS.items():
        files = sorted(p for p in raw.glob("*_01.txt") if p.name[:2] in studies)
        X = np.full((len(files), LENGTH, 18), np.nan, dtype=np.float32)
        for i, f in enumerate(files):
            walk = np.loadtxt(f, dtype=np.float32)[:LENGTH, 1:19]
            X[i, :len(walk)] = walk
        y = np.array([int(f.name[2:4] == "Pt") for f in files], dtype=np.int64)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(f.name[:-7] for f in files) + "\n")
        print(name, len(files), "people,", int(y.sum()), "with Parkinson's disease", flush=True)
    (out / "features.txt").write_text("\n".join(NAMES) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/parkinson-gait-transfer")
