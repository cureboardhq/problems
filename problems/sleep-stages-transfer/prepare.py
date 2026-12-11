"""Download Sleep-EDF Expanded (PhysioNet) and build the arrays: train on the Sleep Cassette study,
test on the Sleep Telemetry study.

    python problems/sleep-stages-transfer/prepare.py data/sleep-stages-transfer

Train: the 20 first people of the Sleep Cassette study (healthy, 25 to 34 years old, recorded at home
in 1989-1994). Test: the 22 people of the Sleep Telemetry study (people with mild difficulty falling
asleep, recorded in hospital in 1994, two nights each: one after a placebo pill, one after temazepam,
a sleeping pill). Same channels, same scoring rules. One row per 30-second epoch: X_*.npy (float32,
epochs x 3000 samples x 3 channels at 100 Hz: EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG, microvolts),
y_*.npy (0 Wake, 1 N1, 2 N2, 3 N3, 4 REM; stages 3 and 4 of the old scoring are merged into N3),
groups_*.npy (the night: study x 10,000 + subject x 10 + night), features.txt. Rows are in time order
within each night. Each night keeps 30 minutes of wake before the first and after the last sleep
epoch; movement and unscored epochs are left out.
"""
import pathlib, re, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many, s3_keys  # noqa: E402
from physio import EDF  # noqa: E402

PREFIX = "sleep-edfx/1.0.0/"
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
STAGE = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
STUDIES = {"train": ("sleep-cassette/", r"/SC4[01]\d\d", "SC"), "test": ("sleep-telemetry/", r"/ST7\d\d\d", "ST")}


def night(psg_path, hyp_path):
    psg, hyp = EDF(psg_path), EDF(hyp_path)
    x = np.stack([psg.signal(c) for c in CHANNELS], axis=-1)
    n = len(x) // 3000
    x = x[:n * 3000].reshape(n, 3000, 3)
    offset = (hyp.start - psg.start).total_seconds() if hyp.start and psg.start else 0.0
    y = np.full(n, -1)
    for onset, duration, text in hyp.annotations():
        first = int((onset + offset) // 30)
        y[max(first, 0):first + int(duration // 30)] = STAGE.get(text.removeprefix("Sleep stage "), -1)
    asleep = np.flatnonzero(y > 0)
    keep = np.zeros(n, bool)
    keep[max(asleep[0] - 60, 0):asleep[-1] + 61] = True
    keep &= y >= 0
    return x[keep], y[keep]


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    for name, (folder, pattern, code) in STUDIES.items():
        keys = [k for k in s3_keys(PREFIX + folder) if re.search(pattern, k) and k.endswith(".edf")]
        download_many(((f"{PHYSIONET_S3}/{k}", raw / k.rsplit("/", 1)[1]) for k in keys), workers=8, label="files")
        X, Y, G = [], [], []
        for p in sorted(raw.glob(code + "*-PSG.edf")):
            hyp = next(raw.glob(p.name[:6] + "*-Hypnogram.edf"))
            x, y = night(p, hyp)
            study = 1 if p.name.startswith("SC") else 2
            X.append(x), Y.append(y), G.append(np.full(len(y), study * 10000 + int(p.name[3:5]) * 10 + int(p.name[5])))
            print(p.name, len(y), "epochs", flush=True)
            p.unlink(), hyp.unlink()
        np.save(out / f"X_{name}.npy", np.concatenate(X).astype(np.float32))
        np.save(out / f"y_{name}.npy", np.concatenate(Y).astype(np.int64))
        np.save(out / f"groups_{name}.npy", np.concatenate(G).astype(np.int64))
        print(name, sum(len(y) for y in Y), "epochs from", len(Y), "nights", flush=True)
        del X
    (out / "features.txt").write_text("\n".join(CHANNELS) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sleep-stages-transfer")
