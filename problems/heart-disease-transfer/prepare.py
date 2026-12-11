"""Download the UCI Heart Disease data (four hospitals, 920 patients) and build the arrays.

    python problems/heart-disease-transfer/prepare.py data/heart-disease-transfer

Train: Cleveland Clinic. Test: the three other hospitals (Hungarian Institute of Cardiology in
Budapest, two university hospitals in Zurich and Basel, and the Long Beach V.A.). X_*.npy: float32,
patients x 13 columns (age, sex, chest pain, blood pressure, cholesterol, ECG, exercise test...),
NaN when not recorded. features.txt names them. y_*.npy: 1 if a coronary artery is narrowed by more
than half on angiography, 0 if not. Blood pressure and cholesterol written as 0 are read as missing:
the Swiss hospital recorded no cholesterol at all. ids_*.txt: hospital and row number.
"""
import pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease"
COLUMNS = ["age", "sex", "chest_pain", "resting_blood_pressure", "cholesterol", "fasting_blood_sugar",
           "resting_ecg", "max_heart_rate", "exercise_angina", "st_depression", "st_slope",
           "vessels_coloured", "thalassemia"]
ZERO_IS_MISSING = ["resting_blood_pressure", "cholesterol", "max_heart_rate"]
SITES = {"train": ["cleveland"], "test": ["hungarian", "switzerland", "va"]}


def read_site(raw, site):
    path = download(f"{BASE}/processed.{site}.data", raw / f"processed.{site}.data")
    rows, ids = [], []
    for i, line in enumerate(path.read_text().splitlines()):
        cells = line.strip().split(",")
        if len(cells) != 14:
            continue
        values = [np.nan if c in ("?", "") else float(c) for c in cells]
        row = dict(zip(COLUMNS, values[:13]))
        for column in ZERO_IS_MISSING:
            if row[column] == 0:
                row[column] = np.nan
        rows.append([row[c] for c in COLUMNS] + [float(values[13] > 0)])
        ids.append(f"{site}:{i}")
    print(site, len(rows), "patients", flush=True)
    return ids, np.array(rows, dtype=np.float32)


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, sites in SITES.items():
        parts = [read_site(out / "raw", site) for site in sites]
        ids = [i for part in parts for i in part[0]]
        table = np.vstack([part[1] for part in parts])
        np.save(out / f"X_{name}.npy", table[:, :13])
        np.save(out / f"y_{name}.npy", table[:, 13].astype(np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "patients,", int(table[:, 13].sum()), "with narrowed arteries", flush=True)
    (out / "features.txt").write_text("\n".join(COLUMNS) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/heart-disease-transfer")
