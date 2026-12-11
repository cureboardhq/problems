"""Download the PhysioNet/CinC Challenge 2016 heart sound recordings and build the arrays.

    python problems/heart-sounds-transfer/prepare.py data/heart-sounds-transfer

The challenge's training data come from six databases (sets a to f), collected by different teams
with different stethoscopes, in different places and patients. Train: sets b to f. Test: set a.
X_*.npy: float32, recordings x 60,000 samples (heart sound, 60 s resampled from 2,000 to 1,000 Hz,
scaled to [-1, 1], NaN after the end of a shorter recording; longer ones are cut at 60 s).
y_*.npy: 1 abnormal (the person has a confirmed heart condition, such as a valve defect), 0 normal,
as in the challenge's REFERENCE.csv. ids_*.txt: the recording names.
"""
import csv, pathlib, shutil, sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download, download_many  # noqa: E402

PREFIX = f"{PHYSIONET_S3}/challenge-2016/1.0.0"
SETS = {"train": "bcdef", "test": "a"}
LENGTH = 60000


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    labels = {}
    for s in "abcdef":
        ref = download(f"{PREFIX}/training-{s}/REFERENCE.csv", raw / f"REFERENCE-{s}.csv")
        labels.update({r[0]: int(r[1] == "1") for r in csv.reader(open(ref)) if r})
    download_many(((f"{PREFIX}/training-{r[0]}/{r}.wav", raw / f"{r}.wav") for r in labels), workers=16, label="recordings")
    for name, sets in SETS.items():
        ids = sorted(r for r in labels if r[0] in sets)
        X = np.full((len(ids), LENGTH), np.nan, dtype=np.float32)
        for i, rec in enumerate(ids):
            fs, x = wavfile.read(raw / f"{rec}.wav")
            x = x.astype(np.float32) / 32768
            if x.ndim > 1:
                x = x[:, 0]
            x = resample_poly(x, 1000, fs)[:LENGTH]
            X[i, :len(x)] = x
        y = np.array([labels[r] for r in ids], dtype=np.int64)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "recordings,", int(y.sum()), "abnormal", flush=True)
    (out / "features.txt").write_text("heart sound, 1000 Hz\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/heart-sounds-transfer")
