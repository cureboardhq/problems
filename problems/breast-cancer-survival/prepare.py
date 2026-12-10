"""Download METABRIC (breast cancer, about 1,900 women followed up to 30 years; cBioPortal copy) and
build the arrays.

    python problems/breast-cancer-survival/prepare.py data/breast-cancer-survival

X_*.npy: float32, patients x (clinical columns + gene expression). Clinical columns come first, named
"clinical:<column>" in features.txt (categories are one column per value, 0 or 1); then one column per
gene ("gene:<symbol>"), the tumour's mRNA expression (Illumina microarray, log intensity). NaN when
missing. y_*.npy: float32, patients x 2: months of follow-up, and 1 if the patient died (overall
survival) or 0 if still alive at the last follow-up (censored). Split (split.csv, frozen): 20% of the
deaths and 20% of the others drawn once.
"""
import csv, io, pathlib, shutil, sys, tarfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download, frozen_split  # noqa: E402

URL = "https://datahub.assets.cbioportal.org/brca_metabric.tar.gz"
OUTCOME = {"OS_MONTHS", "OS_STATUS", "RFS_MONTHS", "RFS_STATUS", "VITAL_STATUS", "PATIENT_ID", "SAMPLE_ID", "OTHER_PATIENT_ID", "SAMPLE_TYPE"}
HERE = pathlib.Path(__file__).parent


def table(archive, suffix):
    member = next(m for m in archive.getmembers() if m.name.endswith(suffix))
    lines = [l for l in archive.extractfile(member).read().decode().splitlines() if not l.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t"))


def number(value):
    try:
        return float(value)
    except ValueError:
        return None


def main(out):
    out = pathlib.Path(out)
    archive = tarfile.open(download(URL, out / "raw" / "brca_metabric.tar.gz"))
    patients = {r["PATIENT_ID"]: r for r in table(archive, "data_clinical_patient.txt")}
    for r in table(archive, "data_clinical_sample.txt"):
        if r["PATIENT_ID"] in patients:
            patients[r["PATIENT_ID"]].update(r)
    expression = table(archive, "data_mrna_illumina_microarray.txt")
    measured = [c for c in expression[0] if c in patients]
    genes = [r["Hugo_Symbol"] or r["Entrez_Gene_Id"] for r in expression]
    expr = np.array([[number(r[c]) if r[c] not in ("", "NA") else np.nan for c in measured] for r in expression], dtype=np.float32).T
    ids = [p for p in measured if number(patients[p].get("OS_MONTHS", "")) is not None and patients[p].get("OS_STATUS")]

    columns, values = [], []
    for col in [c for c in patients[ids[0]] if c not in OUTCOME]:
        cells = [patients[p].get(col, "") for p in ids]
        nums = [number(c) for c in cells if c not in ("", "NA")]
        if nums and all(v is not None for v in nums):
            columns.append(f"clinical:{col}")
            values.append([number(c) if c not in ("", "NA") else np.nan for c in cells])
        else:
            for level in sorted({c for c in cells if c not in ("", "NA")}):
                columns.append(f"clinical:{col}={level}")
                values.append([np.nan if c in ("", "NA") else float(c == level) for c in cells])
    clinical = np.array(values, dtype=np.float32).T
    index = {p: i for i, p in enumerate(measured)}
    X = np.hstack([clinical, expr[[index[p] for p in ids]]])
    y = np.array([[float(patients[p]["OS_MONTHS"]), float(patients[p]["OS_STATUS"].startswith("1"))] for p in ids], dtype=np.float32)
    split = frozen_split(HERE, out, ids, y[:, 1])
    for name in ("train", "test"):
        rows = [i for i, p in enumerate(ids) if split[p] == name]
        np.save(out / f"X_{name}.npy", X[rows])
        np.save(out / f"y_{name}.npy", y[rows])
        (out / f"ids_{name}.txt").write_text("\n".join(ids[i] for i in rows) + "\n")
        print(name, len(rows), "patients,", int(y[rows, 1].sum()), "deaths", flush=True)
    (out / "features.txt").write_text("\n".join(columns + [f"gene:{g}" for g in genes]) + "\n")
    print(len(columns), "clinical columns:", columns, flush=True)
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/breast-cancer-survival")
