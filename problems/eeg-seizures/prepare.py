"""Download the CHB-MIT Scalp EEG Database (PhysioNet) and build the arrays, one row per 10 seconds of EEG.

    python problems/eeg-seizures/prepare.py data/eeg-seizures

Only the files (mostly one hour long) that contain a seizure are used: 141 files from the 24 cases
chb01 to chb24, of which 3 (chb12_27 to chb12_29, another montage) are left out. chb21 is chb01
recorded again 1.5 years later, so both count as one person: 23 people. From each file:
every 10-second window fully inside a seizure (y = 1) and 60 windows drawn at random among those fully
outside (y = 0); windows that straddle a seizure edge are left out. X_*.npy: float32, windows x 1280
samples x 18 channels (the standard bipolar montage, resampled from 256 to 128 Hz, microvolts).
groups_*.npy: the person. features.txt: the channel names. Rows are in time order within each file.
Split by person (split.csv, drawn once): about a quarter of the people test, never mixed.
"""
import pathlib, random, re, shutil, sys, urllib.parse

import numpy as np
from scipy.signal import decimate

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download, download_many, frozen_split  # noqa: E402
from physio import EDF  # noqa: E402

PREFIX = f"{PHYSIONET_S3}/chbmit/1.0.0"
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
            "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]
WINDOW, NEGATIVES = 10, 60
HERE = pathlib.Path(__file__).parent


def seizure_files(raw):
    files = {}
    for case in range(1, 25):
        summary = download(f"{PREFIX}/chb{case:02d}/chb{case:02d}-summary.txt", raw / f"chb{case:02d}-summary.txt")
        for block in re.split(r"File Name:\s*", summary.read_text(errors="replace"))[1:]:
            name = block.split()[0]
            starts = [int(s) for s in re.findall(r"Seizure(?: \d+)? Start Time:\s*(\d+)", block)]
            ends = [int(s) for s in re.findall(r"Seizure(?: \d+)? End Time:\s*(\d+)", block)]
            if starts:
                files[name] = (case, list(zip(starts, ends)))
    return files


def pick(edf, label):
    for i, l in enumerate(edf.labels):
        if l.upper() == label or l.upper().startswith(label + "-"):  # "T8-P8-0" when the name repeats
            return i
    return None


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    files = seizure_files(raw)
    person = lambda case: 1 if case == 21 else case
    people = sorted({person(c) for c, _ in files.values()})
    split = frozen_split(HERE, out, [str(p) for p in people], [0] * len(people), test_share=0.25)
    download_many(((f"{PREFIX}/{n[:5]}/{urllib.parse.quote(n)}", raw / n) for n in files), workers=8, label="EDF files")
    parts = {"train": ([], [], []), "test": ([], [], [])}
    for name in sorted(files):
        case, seizures = files[name]
        edf = EDF(raw / name)
        idx = [pick(edf, c) for c in CHANNELS]
        if None in idx or any(edf.fs[i] != 256 for i in idx):
            print(name, "skipped: missing channels", flush=True)
            continue
        x = np.stack([decimate(edf.signal(i), 2, zero_phase=True) for i in idx], axis=1).astype(np.float32)
        n = len(x) // (128 * WINDOW)
        starts = np.arange(n) * WINDOW
        inside = np.array([any(s <= a and a + WINDOW <= e for s, e in seizures) for a in starts])
        touch = np.array([any(a < e and s < a + WINDOW for s, e in seizures) for a in starts])
        outside = np.flatnonzero(~touch)
        rng = random.Random(name)
        chosen = sorted(np.flatnonzero(inside).tolist() + rng.sample(outside.tolist(), min(NEGATIVES, len(outside))))
        X, Y, G = parts[split[str(person(case))]]
        X.append(np.stack([x[w * 128 * WINDOW:(w + 1) * 128 * WINDOW] for w in chosen]))
        Y.append(inside[chosen].astype(np.int64))
        G.append(np.full(len(chosen), person(case)))
        print(name, len(chosen), "windows,", int(inside.sum()), "in a seizure", flush=True)
        (raw / name).unlink()
    for name, (X, Y, G) in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate(X))
        np.save(out / f"y_{name}.npy", np.concatenate(Y))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "windows from", len(set(np.concatenate(G).tolist())), "people", flush=True)
    (out / "features.txt").write_text("\n".join(CHANNELS) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/eeg-seizures")
