"""Download the MIT-BIH Arrhythmia Database (PhysioNet) and build the arrays, one row per heartbeat.

    python problems/ecg-beats/prepare.py data/ecg-beats

X_*.npy: float32, beats x 721. Column 0 is the time of the beat's R peak in seconds from the start of
its recording; columns 1 to 720 are lead MLII from 1 s before to 1 s after that peak (360 Hz,
millivolts). y_*.npy: the beat class of the AAMI standard: 0 N (normal and bundle branch block beats),
1 S (supraventricular ectopic), 2 V (ventricular ectopic), 3 F (fusion). groups_*.npy: the recording
(one person), rows in time order within each recording. features.txt: the column names.
Split (split.csv) as in de Chazal et al. 2004, by person: 22 recordings train (DS1), 22 others test
(DS2); the 4 recordings with a pacemaker are left out, as are unclassifiable beats (Q) and beats
closer than 1 s to either end of a recording.
"""
import csv, pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many  # noqa: E402
from physio import annotations, signals  # noqa: E402

PREFIX = f"{PHYSIONET_S3}/mitdb/1.0.0"
# WFDB beat codes to AAMI classes: N, L, R, e, j -> N; A, a, J, S -> S; V, E -> V; F -> F.
AAMI = {1: 0, 2: 0, 3: 0, 34: 0, 11: 0, 8: 1, 4: 1, 7: 1, 9: 1, 5: 2, 10: 2, 6: 3}
HALF = 360
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    split = {r["record"]: r["set"] for r in csv.DictReader(open(HERE / "split.csv"))}
    download_many(((f"{PREFIX}/{r}.{ext}", raw / f"{r}.{ext}") for r in split for ext in ("hea", "dat", "atr")),
                  workers=8, label="files")
    parts = {"train": ([], [], []), "test": ([], [], [])}
    for record in sorted(split):
        x, h = signals(raw / f"{record}.hea")
        lead = x[:, [s["name"] for s in h["signals"]].index("MLII")]
        times, codes, _ = annotations(raw / f"{record}.atr")
        keep = np.array([c in AAMI for c in codes]) & (times >= HALF) & (times + HALF <= len(lead))
        times, codes = times[keep], codes[keep]
        windows = np.stack([lead[t - HALF:t + HALF] for t in times])
        X, Y, G = parts[split[record]]
        X.append(np.hstack([(times / 360.0)[:, None], windows]))
        Y.append(np.array([AAMI[c] for c in codes]))
        G.append(np.full(len(times), int(record)))
        print(record, split[record], len(times), "beats", np.bincount(Y[-1], minlength=4).tolist(), flush=True)
    for name, (X, Y, G) in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y).astype(np.int64))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "beats from", len(Y), "recordings", flush=True)
    names = ["time_s"] + [f"mlii_{(i - HALF) / 360:+.4f}s" for i in range(2 * HALF)]
    (out / "features.txt").write_text("\n".join(names) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ecg-beats")
