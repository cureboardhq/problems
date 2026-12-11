"""Download two PhysioNet arrhythmia databases and build the arrays, one row per heartbeat: train on
MIT-BIH (Boston), test on INCART (St Petersburg).

    python problems/ecg-beats-transfer/prepare.py data/ecg-beats-transfer

Train: the MIT-BIH Arrhythmia Database, the 44 recordings without a pacemaker (lead MLII, 360 Hz).
Test: the St Petersburg INCART 12-lead Arrhythmia Database, 75 half-hour recordings from 32 patients
(lead II, recorded at 257 Hz and resampled to 360 Hz). X_*.npy: float32, beats x 721. Column 0 is the
time of the beat's R peak in seconds from the start of its recording; columns 1 to 720 are the lead
from 1 s before to 1 s after that peak (millivolts). y_*.npy: the beat class of the AAMI standard:
0 N (normal and bundle branch block beats), 1 S (supraventricular ectopic), 2 V (ventricular
ectopic), 3 F (fusion). Unclassifiable beats (Q) and beats closer than 1 s to either end of a
recording are left out. groups_*.npy: the recording, rows in time order within each recording.
ids_*.txt: the recordings, with the patient for INCART (several recordings can come from one patient).
"""
import pathlib, re, shutil, sys

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download, download_many  # noqa: E402
from physio import annotations, signals  # noqa: E402

AAMI = {1: 0, 2: 0, 3: 0, 34: 0, 11: 0, 8: 1, 4: 1, 7: 1, 9: 1, 5: 2, 10: 2, 6: 3}
PACED = {"102", "104", "107", "217"}
SOURCES = {"train": ("mitdb", "MLII"), "test": ("incartdb", "II")}
HALF = 360


def beats(base, record, lead_name):
    x, h = signals(base / f"{record}.hea")
    lead = x[:, [s["name"] for s in h["signals"]].index(lead_name)]
    times, codes, _ = annotations(base / f"{record}.atr")
    fs = h["fs"]
    if fs != 360:
        lead = resample_poly(lead, 360, int(fs)).astype(np.float32)
        times = np.round(times * 360 / fs).astype(np.int64)
    keep = np.array([c in AAMI for c in codes]) & (times >= HALF) & (times + HALF <= len(lead))
    times, codes = times[keep], codes[keep]
    windows = np.stack([lead[t - HALF:t + HALF] for t in times])
    patient = re.search(r"patient (\d+)", " ".join(h["comments"]))
    return np.hstack([(times / 360.0)[:, None], windows]), np.array([AAMI[c] for c in codes]), patient


def main(out):
    out = pathlib.Path(out)
    for name, (db, lead) in SOURCES.items():
        base = out / "raw" / db
        prefix = f"{PHYSIONET_S3}/{db}/1.0.0"
        records = [r for r in download(f"{prefix}/RECORDS", base / "RECORDS").read_text().split() if r not in PACED]
        download_many(((f"{prefix}/{r}.{e}", base / f"{r}.{e}") for r in records for e in ("hea", "dat", "atr")),
                      workers=16, label="files")
        X, Y, G, ids = [], [], [], []
        for k, r in enumerate(records):
            x, y, patient = beats(base, r, lead)
            X.append(x), Y.append(y), G.append(np.full(len(y), k))
            ids.append(f"{db}/{r}" + (f" patient {patient.group(1)}" if patient and db == "incartdb" else ""))
            print(db, r, len(y), "beats", np.bincount(y, minlength=4).tolist(), flush=True)
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y).astype(np.int64))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, sum(len(y) for y in Y), "beats from", len(records), "recordings", flush=True)
    names = ["time_s"] + [f"ecg_{(i - HALF) / 360:+.4f}s" for i in range(2 * HALF)]
    (out / "features.txt").write_text("\n".join(names) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ecg-beats-transfer")
