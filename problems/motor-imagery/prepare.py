"""Download the EEG Motor Movement/Imagery Dataset (PhysioNet) and build the arrays, one row per trial.

    python problems/motor-imagery/prepare.py data/motor-imagery

Uses runs 4, 8 and 12 of each person: a target appears on the left or the right of a screen and the
person imagines opening and closing that fist, without moving, for about 4 seconds. X_*.npy: float32,
trials x 640 samples x 64 channels (the first 4 s after the cue, 160 Hz, microvolts). y_*.npy: 1 right
fist, 0 left fist. groups_*.npy: the person. features.txt: the channel names (10-10 system).
The few people recorded at another sampling rate are left out. Split by person (split.csv, drawn
once): 20% of the people test, never mixed.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many, frozen_split  # noqa: E402
from physio import EDF  # noqa: E402

PREFIX = f"{PHYSIONET_S3}/eegmmidb/1.0.0"
RUNS = (4, 8, 12)
LENGTH = 640
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    people = list(range(1, 110))
    download_many(((f"{PREFIX}/S{p:03d}/S{p:03d}R{r:02d}.edf", raw / f"S{p:03d}R{r:02d}.edf") for p in people for r in RUNS),
                  workers=16, label="EDF files")
    split = frozen_split(HERE, out, [str(p) for p in people], [0] * len(people))
    parts = {"train": ([], [], []), "test": ([], [], [])}
    names = None
    for p in people:
        trials, labels = [], []
        for r in RUNS:
            edf = EDF(raw / f"S{p:03d}R{r:02d}.edf")
            eeg = [i for i, l in enumerate(edf.labels) if l != "EDF Annotations"]
            if any(edf.fs[i] != 160 for i in eeg):
                break
            names = [edf.labels[i].strip(".") for i in eeg]
            x = np.stack([edf.signal(i) for i in eeg], axis=1)
            for onset, _, text in edf.annotations():
                start = int(round(onset * 160))
                if text in ("T1", "T2") and start + LENGTH <= len(x):
                    trials.append(x[start:start + LENGTH])
                    labels.append(int(text == "T2"))
        else:
            X, Y, G = parts[split[str(p)]]
            X.append(np.stack(trials))
            Y.append(np.array(labels, dtype=np.int64))
            G.append(np.full(len(labels), p))
            print("person", p, split[str(p)], len(labels), "trials", flush=True)
            continue
        print("person", p, "left out: sampling rate is not 160 Hz", flush=True)
    for name, (X, Y, G) in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "trials from", len(Y), "people", flush=True)
    (out / "features.txt").write_text("\n".join(names) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/motor-imagery")
