"""Download Sleep-EDF (the 20 first subjects of the Sleep Cassette study, PhysioNet) and build the arrays.

    python problems/sleep-stages/prepare.py data/sleep-stages

One row per 30-second epoch of a night: X_*.npy (float32, epochs x 3000 samples x 3 channels at
100 Hz: EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG, microvolts), y_*.npy (stage: 0 Wake, 1 N1, 2 N2, 3 N3,
4 REM; stages 3 and 4 of the old scoring are merged into N3), groups_*.npy (the night: subject x 10 +
night), features.txt. Rows are in time order within each night. As in most papers, each night keeps
30 minutes of wake before the first and after the last sleep epoch; movement and unscored epochs are
left out. Split by person (split.csv): 16 subjects train, 4 test, never mixed.
"""
import csv, pathlib, re, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many, s3_keys  # noqa: E402

PREFIX = "sleep-edfx/1.0.0/sleep-cassette/"
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
STAGE = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
HERE = pathlib.Path(__file__).parent


def edf(path):
    """Header and raw records of an EDF file: (signal labels, samples per record, scaling, records bytes)."""
    raw = path.read_bytes()
    n_records, ns = int(raw[236:244]), int(raw[252:256])
    field = lambda start, width, i: raw[start + width * i:start + width * (i + 1)].decode("latin-1").strip()
    o = 256
    labels = [field(o, 16, i) for i in range(ns)]
    o += ns * (16 + 80 + 8)
    pmin = [float(field(o, 8, i)) for i in range(ns)]
    pmax = [float(field(o + 8 * ns, 8, i)) for i in range(ns)]
    dmin = [float(field(o + 16 * ns, 8, i)) for i in range(ns)]
    dmax = [float(field(o + 24 * ns, 8, i)) for i in range(ns)]
    o += ns * (32 + 80)
    samples = [int(field(o, 8, i)) for i in range(ns)]
    header = 256 * (ns + 1)
    return labels, samples, list(zip(pmin, pmax, dmin, dmax)), raw[header:], n_records


def signals(path):
    labels, samples, scale, body, n_records = edf(path)
    data = np.frombuffer(body, dtype="<i2", count=n_records * sum(samples)).reshape(n_records, sum(samples))
    out = []
    for name in CHANNELS:
        i = labels.index(name)
        start = sum(samples[:i])
        pmin, pmax, dmin, dmax = scale[i]
        dig = data[:, start:start + samples[i]].astype(np.float32)
        out.append((dig - dmin) * (pmax - pmin) / (dmax - dmin) + pmin)
    return np.stack(out, axis=-1)  # records x 3000 x 3 (a record is 30 s)


def stages(path, n_epochs):
    _, _, _, body, _ = edf(path)
    y = np.full(n_epochs, -1)
    for onset, duration, text in re.findall(rb"([+-]\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14([^\x14]*)\x14", body):
        name = text.decode().removeprefix("Sleep stage ")
        first = int(float(onset) // 30)
        y[first:first + int(float(duration) // 30)] = STAGE.get(name, -1)
    return y


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    split = {int(r["subject"]): r["set"] for r in csv.DictReader(open(HERE / "split.csv"))}
    keys = [k for k in s3_keys(PREFIX) if re.search(r"/SC4[01]\d\d", k) and k.endswith(".edf")]
    download_many(((f"{PHYSIONET_S3}/{k}", raw / k.rsplit("/", 1)[1]) for k in keys), workers=8, label="files")
    psg = sorted(p for p in raw.glob("SC4*-PSG.edf"))
    parts = {"train": ([], [], []), "test": ([], [], [])}
    for p in psg:
        subject, night = int(p.name[3:5]), int(p.name[5])
        hyp = next(raw.glob(p.name[:6] + "*-Hypnogram.edf"))
        x = signals(p)
        y = stages(hyp, len(x))
        asleep = np.flatnonzero(y > 0)
        keep = np.zeros(len(y), bool)
        keep[max(asleep[0] - 60, 0):asleep[-1] + 61] = True
        keep &= y >= 0
        X, Y, G = parts[split[subject]]
        X.append(x[keep]), Y.append(y[keep]), G.append(np.full(keep.sum(), subject * 10 + night))
        print(p.name, keep.sum(), "epochs", flush=True)
    for name, (X, Y, G) in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y).astype(np.int64))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "epochs from", len(Y), "nights", flush=True)
    (out / "features.txt").write_text("\n".join(CHANNELS) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sleep-stages")
