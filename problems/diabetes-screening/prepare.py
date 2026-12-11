"""Download NHANES (the CDC's national health survey) and build the arrays.

    python problems/diabetes-screening/prepare.py data/diabetes-screening

Train: the 2011-2012, 2013-2014 and 2015-2016 survey cycles. Test: the 2017-2018 cycle. One row per
adult (20 and over) whose blood was tested for HbA1c. X_*.npy: float32, people x 17 columns: age, sex,
family income ratio, body measures (weight, height, body mass index, waist), the average of the
measured blood pressures, total cholesterol and HDL cholesterol, and one 0/1 column per
race-and-ethnicity group. NaN when a measurement is missing. features.txt names the columns.
y_*.npy: 1 if HbA1c (average blood sugar over the past months) is 6.5% or more, the diagnostic
threshold for diabetes, 0 if below. No blood sugar measurement and no diabetes question is used as a
feature. People already treated for diabetes are kept, so some positives are treated cases.
ids_*.txt: cycle and the survey's own person number.
"""
import pathlib, shutil, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
CYCLES = {"train": [("2011", "G"), ("2013", "H"), ("2015", "I")], "test": [("2017", "J")]}
FILES = ["DEMO", "BMX", "BPX", "TCHOL", "HDL", "GHB"]
KEEP = {"RIDAGEYR": "age", "RIAGENDR": "sex (1 man, 2 woman)", "INDFMPIR": "family income to poverty ratio",
        "BMXWT": "weight (kg)", "BMXHT": "height (cm)", "BMXBMI": "body mass index",
        "BMXWAIST": "waist (cm)", "LBXTC": "total cholesterol (mg/dL)", "LBDHDD": "HDL cholesterol (mg/dL)"}
RACES = {1: "Mexican American", 2: "other Hispanic", 3: "white", 4: "black", 6: "Asian", 7: "other race"}
COLUMNS = list(KEEP.values()) + ["systolic blood pressure (mmHg)", "diastolic blood pressure (mmHg)"] \
    + [f"race: {name}" for name in RACES.values()]


def read_cycle(raw, year, letter):
    tables = []
    for name in FILES:
        path = download(f"{BASE}/{year}/DataFiles/{name}_{letter}.xpt", raw / f"{name}_{letter}.xpt")
        tables.append(pd.read_sas(path, format="xport").set_index("SEQN"))
    table = tables[0].join(tables[1:], how="outer")
    table = table[(table.RIDAGEYR >= 20) & table.LBXGH.notna()]
    systolic = table[[f"BPXSY{i}" for i in (1, 2, 3, 4) if f"BPXSY{i}" in table]].mean(axis=1)
    diastolic = table[[f"BPXDI{i}" for i in (1, 2, 3, 4) if f"BPXDI{i}" in table]].mean(axis=1)
    diastolic = diastolic.where(diastolic > 0)  # a diastolic of 0 means the beat was not heard
    races = pd.DataFrame({f"race: {name}": (table.RIDRETH3 == code).astype(float)
                          for code, name in RACES.items()}, index=table.index)
    X = pd.concat([table[list(KEEP)], systolic.rename("sys"), diastolic.rename("dia"), races], axis=1)
    y = (table.LBXGH >= 6.5).to_numpy().astype(np.int64)
    ids = [f"{year}:{int(s)}" for s in table.index]
    print(year, "-", int(year) + 1, len(ids), "adults,", int(y.sum()), "with HbA1c 6.5% or more", flush=True)
    return ids, X.to_numpy(np.float32), y


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cycles in CYCLES.items():
        parts = [read_cycle(out / "raw", year, letter) for year, letter in cycles]
        ids = [i for part in parts for i in part[0]]
        np.save(out / f"X_{name}.npy", np.vstack([part[1] for part in parts]))
        y = np.concatenate([part[2] for part in parts])
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "adults,", int(y.sum()), "with HbA1c 6.5% or more", flush=True)
    (out / "features.txt").write_text("\n".join(COLUMNS) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/diabetes-screening")
