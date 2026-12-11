"""Download two PhysioNet atrial fibrillation databases and build the arrays from heartbeat times only.

    python problems/af-rhythm-transfer/prepare.py data/af-rhythm-transfer

Train: the Long Term AF Database (84 people, 24-hour Holter recordings, 128 Hz). Test: the MIT-BIH
Atrial Fibrillation Database (25 people, 10-hour Holter recordings, 250 Hz, another hospital and era).
Only the beat times are used, as a smartwatch or a chest strap would see them: the beats annotated in
each recording (.atr for the Long Term AF Database, the automatic detector's .qrs for MIT-BIH AF).
X_*.npy: float32, windows x 64 consecutive beat-to-beat (RR) intervals in seconds, non-overlapping.
y_*.npy: 1 if the whole window is in atrial fibrillation according to the cardiologists' rhythm
annotations, 0 if none of it is; windows that straddle a change, or fall before the first rhythm
annotation, are left out. groups_*.npy: the recording (one person). Rows in time order.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download, download_many  # noqa: E402
from physio import annotations, header  # noqa: E402

SOURCES = {"train": ("ltafdb", "atr"), "test": ("afdb", "qrs")}
BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 34, 35, 38, 41}
WINDOW = 64


def windows(base, record, beat_ext):
    fs = header(base / f"{record}.hea")["fs"]
    times, codes, _ = annotations(base / f"{record}.{beat_ext}")
    beats = times[np.isin(codes, list(BEATS))]
    t, c, aux = annotations(base / f"{record}.atr")
    change = t[c == 28]
    rhythm = np.array([a.strip("\x00") for a, k in zip(aux, c) if k == 28])
    which = np.searchsorted(change, beats, side="right") - 1  # rhythm index of each beat, -1 before the first
    X, Y = [], []
    for start in range(0, len(beats) - WINDOW - 1, WINDOW):
        w = which[start:start + WINDOW + 1]
        if w.min() < 0:
            continue
        af = rhythm[w] == "(AFIB"
        if af.all() or not af.any():
            X.append(np.diff(beats[start:start + WINDOW + 1]) / fs)
            Y.append(int(af.all()))
    return np.array(X, dtype=np.float32).reshape(-1, WINDOW), np.array(Y, dtype=np.int64)


def main(out):
    out = pathlib.Path(out)
    for name, (db, beat_ext) in SOURCES.items():
        base = out / "raw" / db
        prefix = f"{PHYSIONET_S3}/{db}/1.0.0"
        records = download(f"{prefix}/RECORDS", base / "RECORDS").read_text().split()
        download_many(((f"{prefix}/{r}.{e}", base / f"{r}.{e}") for r in records for e in {"hea", "atr", beat_ext}),
                      workers=16, label="files")
        X, Y, G = [], [], []
        for k, r in enumerate(records):
            x, y = windows(base, r, beat_ext)
            X.append(x), Y.append(y), G.append(np.full(len(y), k))
            print(db, r, len(y), "windows,", int(y.sum()), "in AF", flush=True)
        np.save(out / f"X_{name}.npy", np.concatenate(X))
        np.save(out / f"y_{name}.npy", np.concatenate(Y))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(f"{db}/{r}" for r in records) + "\n")
        print(name, sum(len(y) for y in Y), "windows from", len(records), "people", flush=True)
    (out / "features.txt").write_text("\n".join(f"rr_{i}" for i in range(WINDOW)) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/af-rhythm-transfer")
