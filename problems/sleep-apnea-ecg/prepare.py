"""Download the Apnea-ECG Database (PhysioNet) and build the arrays, one row per minute of a night.

    python problems/sleep-apnea-ecg/prepare.py data/sleep-apnea-ecg

X_*.npy: float32, minutes x 6000 samples (one ECG lead, 100 Hz, millivolts). y_*.npy: 1 if an expert
marked apnea or hypopnea during that minute (from the full sleep study, with breathing sensors), 0 if
not. groups_*.npy: the night (one person), rows in time order within each night. features.txt.
Split as in the PhysioNet/CinC Challenge 2000 (split.csv): the 35 recordings released for learning
(a01-a20, b01-b05, c01-c10) train, the 35 withheld ones (x01-x35) test. Each recording is a different
person.
"""
import csv, pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many  # noqa: E402
from physio import annotations, signals  # noqa: E402

PREFIX = f"{PHYSIONET_S3}/apnea-ecg/1.0.0"
MINUTE = 6000
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    split = {r["record"]: r["set"] for r in csv.DictReader(open(HERE / "split.csv"))}
    download_many(((f"{PREFIX}/{r}.{ext}", raw / f"{r}.{ext}") for r in split for ext in ("hea", "dat", "apn")),
                  workers=8, label="files")
    parts = {"train": ([], [], []), "test": ([], [], [])}
    for k, record in enumerate(sorted(split)):
        x, _ = signals(raw / f"{record}.hea")
        ecg = x[:, 0]
        times, codes, _ = annotations(raw / f"{record}.apn")
        keep = (times + MINUTE <= len(ecg)) & np.isin(codes, (1, 8))  # 1 'N' normal, 8 'A' apnea
        times, codes = times[keep], codes[keep]
        X, Y, G = parts[split[record]]
        X.append(np.stack([ecg[t:t + MINUTE] for t in times]))
        Y.append((codes == 8).astype(np.int64))
        G.append(np.full(len(times), k))
        print(record, split[record], len(times), "minutes,", int(Y[-1].sum()), "with apnea", flush=True)
    for name, (X, Y, G) in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "minutes from", len(Y), "nights", flush=True)
    (out / "features.txt").write_text("ECG, 100 Hz, one minute\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sleep-apnea-ecg")
