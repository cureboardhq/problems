"""Download the UCI "Diabetes 130-US hospitals" records (ten years of inpatient stays of people with
diabetes) and build the arrays.

    python problems/hospital-readmission/prepare.py data/hospital-readmission

One row per patient: their first stay in the file, so nobody appears twice. Stays that ended in death
or in hospice care are left out (those patients cannot come back). X_*.npy: float32, patients x
columns: how long the stay was, how many lab tests, procedures and drugs, earlier visits, the number
of diagnoses, age (middle of the ten-year band), then one 0/1 column per value of every categorical
field (admission and discharge codes, speciality, the two sugar tests, the 23 diabetes drugs, whether
the treatment changed) and one per chapter of the ICD-9 code of the three recorded diagnoses.
features.txt names the columns. y_*.npy: 1 the patient was admitted again within 30 days, 0 not.
Split (split.csv, frozen): 20% of the readmitted and 20% of the others, drawn once.
"""
import io, pathlib, shutil, sys, zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download, frozen_split  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
DEAD_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
NUMBERS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DROP = ["encounter_id", "patient_nbr", "readmitted", "weight", "payer_code", "age",
        "diag_1", "diag_2", "diag_3"]
CHAPTERS = [("circulatory", 390, 459), ("respiratory", 460, 519), ("digestive", 520, 579),
            ("injury", 800, 999), ("musculoskeletal", 710, 739), ("genitourinary", 580, 629),
            ("neoplasm", 140, 239), ("infectious", 1, 139), ("mental", 290, 319),
            ("nervous", 320, 389), ("skin", 680, 709), ("pregnancy", 630, 679), ("blood", 280, 289)]
HERE = pathlib.Path(__file__).parent


def chapter(code):
    """The ICD-9 chapter of a diagnosis code: diabetes (250.x) on its own, then the usual chapters."""
    code = str(code)
    if code.startswith("250"):
        return "diabetes"
    if code[:1] in ("E", "V"):
        return "external or supplementary"
    try:
        number = float(code)
    except ValueError:
        return "missing"
    return next((name for name, low, high in CHAPTERS if low <= number <= high), "other")


def main(out):
    out = pathlib.Path(out)
    archive = zipfile.ZipFile(download(URL, out / "raw" / "diabetes.zip"))
    table = pd.read_csv(io.BytesIO(archive.read("diabetic_data.csv")), low_memory=False)
    print(len(table), "stays,", table.patient_nbr.nunique(), "patients", flush=True)
    table = table[~table.discharge_disposition_id.isin(DEAD_OR_HOSPICE)]
    table = table.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    print(len(table), "stays left: first stay of each patient, alive and not sent to hospice", flush=True)

    y = (table.readmitted == "<30").to_numpy().astype(np.int64)
    ids = [str(e) for e in table.encounter_id]
    pieces = [table[NUMBERS].astype(np.float32),
              table.age.str.extract(r"\[(\d+)-(\d+)\)").astype(float).mean(axis=1).rename("age").astype(np.float32)]
    for column in ("diag_1", "diag_2", "diag_3"):
        pieces.append(pd.get_dummies(table[column].map(chapter), prefix=column, dtype=np.float32))
    categories = [c for c in table.columns if c not in DROP + NUMBERS]
    pieces.append(pd.get_dummies(table[categories].astype(str).fillna("missing"), dtype=np.float32))
    X = pd.concat(pieces, axis=1)
    print(X.shape[1], "columns,", len(categories), "categorical fields", flush=True)

    split = frozen_split(HERE, out, ids, y)
    side = np.array([split[i] for i in ids])
    for name in ("train", "test"):
        rows = side == name
        np.save(out / f"X_{name}.npy", np.ascontiguousarray(X.to_numpy(np.float32)[rows]))
        np.save(out / f"y_{name}.npy", y[rows])
        (out / f"ids_{name}.txt").write_text("\n".join(np.array(ids)[rows]) + "\n")
        print(name, int(rows.sum()), "patients,", int(y[rows].sum()), "readmitted within 30 days", flush=True)
    (out / "features.txt").write_text("\n".join(X.columns) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/hospital-readmission")
