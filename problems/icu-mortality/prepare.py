"""Download the PhysioNet/CinC Challenge 2012 ICU stays and build the fixed train/test arrays.

    python problems/icu-mortality/prepare.py data/icu-mortality

Each stay is the first 48 hours in intensive care of an adult, from MIMIC-II. Writes X_train.npy /
X_test.npy (float32, stays x 48 hours x 42 variables: the last value measured in each hour, NaN when
nothing was measured; urine is summed over the hour; the first 5 variables are fixed at admission and
repeated every hour), y_train.npy / y_test.npy (1 = died in hospital), features.txt (variable names)
and ids_*.txt (RecordID). Split as in the challenge: sets A and B train (8,000 stays), set C test
(4,000 stays).
"""
import io, pathlib, shutil, sys, tarfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402

BASE = "https://physionet.org/files/challenge-2012/1.0.0"
STATIC = ["Age", "Gender", "Height", "ICUType", "Weight at admission"]
SERIES = ["ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol", "Creatinine", "DiasABP", "FiO2", "GCS",
          "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "MAP", "MechVent", "Mg", "NIDiasABP", "NIMAP", "NISysABP", "Na",
          "PaCO2", "PaO2", "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC",
          "Weight", "pH"]
COLUMN = {name: i for i, name in enumerate(STATIC + SERIES)}


def stay(text):
    x = np.full((48, len(COLUMN)), np.nan, dtype=np.float32)
    record = None
    for line in text.splitlines()[1:]:
        clock, name, value = line.split(",")
        h, m = map(int, clock.split(":"))
        value = float(value)
        if h == 0 and m == 0 and name in ("RecordID", "Age", "Gender", "Height", "ICUType", "Weight"):
            if name == "RecordID":
                record = int(value)
            else:
                x[:, COLUMN["Weight at admission" if name == "Weight" else name]] = np.nan if value < 0 else value
            continue
        hour = min((h * 60 + m - 1) // 60, 47) if h * 60 + m > 0 else 0
        if name not in COLUMN or value < 0:
            continue
        col = COLUMN[name]
        if name == "Urine":
            x[hour, col] = (0 if np.isnan(x[hour, col]) else x[hour, col]) + value
        else:
            x[hour, col] = value
    return record, x


def read_set(raw, letter):
    archive = tarfile.open(download(f"{BASE}/set-{letter}.tar.gz", raw / f"set-{letter}.tar.gz"))
    stays = dict(stay(archive.extractfile(m).read().decode()) for m in archive.getmembers() if m.name.endswith(".txt"))
    outcome = {}
    for line in open(download(f"{BASE}/Outcomes-{letter}.txt", raw / f"Outcomes-{letter}.txt")).read().splitlines()[1:]:
        cells = line.split(",")
        outcome[int(cells[0])] = int(cells[5])
    ids = sorted(stays)
    return ids, np.stack([stays[i] for i in ids]), np.array([outcome[i] for i in ids], dtype=np.int64)


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    sets = {letter: read_set(raw, letter) for letter in "abc"}
    parts = {"train": [sets["a"], sets["b"]], "test": [sets["c"]]}
    for name, chunks in parts.items():
        np.save(out / f"X_{name}.npy", np.concatenate([c[1] for c in chunks]))
        np.save(out / f"y_{name}.npy", np.concatenate([c[2] for c in chunks]))
        (out / f"ids_{name}.txt").write_text("".join(f"{i}\n" for c in chunks for i in c[0]))
        print(name, sum(len(c[0]) for c in chunks), "stays", flush=True)
    (out / "features.txt").write_text("\n".join(STATIC + SERIES) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/icu-mortality")
