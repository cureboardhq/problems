"""Download MSK-IMPACT 2017 (10,000 tumours sequenced on a 410-gene panel; cBioPortal copy) and build
the arrays.

    python problems/mutation-survival/prepare.py data/mutation-survival

One row per patient who has a follow-up time (the first sample in barcode order when a patient has
several). X_*.npy: float32, patients x columns, in the order of features.txt: "clinical:..." (sex,
smoking history, primary or metastatic sample, tumour mutational burden, one 0/1 column per cancer
type), then "mut:<gene>" (number of mutations found in that gene), "trunc:<gene>" (1 when at least one
of them stops the protein: nonsense, frameshift, splice site) and "cna:<gene>" (copy number call,
-2 deep deletion to 2 amplification). y_*.npy: float32, patients x 2: months of follow-up since the
sample was taken, and 1 if the patient died or 0 if alive at the last news (censored). Split
(split.csv, frozen): 20% of each cancer type and outcome drawn once. The age of the patients is not
published, so a model here cannot use it.
"""
import csv, io, pathlib, shutil, sys, tarfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download, frozen_split  # noqa: E402

URL = "https://datahub.assets.cbioportal.org/msk_impact_2017.tar.gz"
TRUNCATING = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Nonstop_Mutation", "Translation_Start_Site"}
HERE = pathlib.Path(__file__).parent


def table(archive, suffix):
    member = next(m for m in archive.getmembers() if m.name.endswith(suffix))
    lines = [l for l in archive.extractfile(member).read().decode().splitlines() if not l.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t"))


def number(value, default=np.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    archive = tarfile.open(download(URL, out / "raw" / "msk_impact_2017.tar.gz"))
    patients = {r["PATIENT_ID"]: r for r in table(archive, "data_clinical_patient.txt")}
    samples = {}
    for row in sorted(table(archive, "data_clinical_sample.txt"), key=lambda r: r["SAMPLE_ID"]):
        samples.setdefault(row["PATIENT_ID"], row)
    mutations = table(archive, "data_mutations.txt")
    cna_rows = table(archive, "data_cna.txt")

    def followed(p):
        row = patients.get(p, {})
        return not np.isnan(number(row.get("OS_MONTHS", ""))) and row.get("OS_STATUS", "")[:1] in ("0", "1")

    ids = sorted(p for p in samples if followed(p))
    sample_of = {p: samples[p]["SAMPLE_ID"] for p in ids}
    row_of = {p: i for i, p in enumerate(ids)}
    cancer_types = sorted({samples[p]["CANCER_TYPE"] for p in ids if samples[p]["CANCER_TYPE"]})
    genes = sorted({r["Hugo_Symbol"] for r in mutations} | {r["Hugo_Symbol"] for r in cna_rows})
    gene_of = {g: i for i, g in enumerate(genes)}

    clinical_columns = ["clinical:woman", "clinical:smoker", "clinical:smoking unknown",
                        "clinical:metastatic sample", "clinical:tumour mutational burden"] \
        + [f"clinical:cancer type={t}" for t in cancer_types]
    clinical = np.zeros((len(ids), len(clinical_columns)), dtype=np.float32)
    for p in ids:
        i, s = row_of[p], samples[p]
        clinical[i, 0] = float(patients[p].get("SEX") == "Female")
        clinical[i, 1] = float(patients[p].get("SMOKING_HISTORY") == "Prev/Curr Smoker")
        clinical[i, 2] = float(patients[p].get("SMOKING_HISTORY") in ("Unknown", "", None))
        clinical[i, 3] = float(s["SAMPLE_TYPE"] == "Metastasis")
        clinical[i, 4] = number(s.get("TMB_NONSYNONYMOUS"))
        if s["CANCER_TYPE"]:
            clinical[i, 5 + cancer_types.index(s["CANCER_TYPE"])] = 1.0

    mutated = np.zeros((len(ids), len(genes)), dtype=np.float32)
    truncating = np.zeros((len(ids), len(genes)), dtype=np.float32)
    by_sample = {sample_of[p]: row_of[p] for p in ids}
    for r in mutations:
        i = by_sample.get(r["Tumor_Sample_Barcode"])
        if i is not None and r["Hugo_Symbol"] in gene_of:
            mutated[i, gene_of[r["Hugo_Symbol"]]] += 1
            if r["Variant_Classification"] in TRUNCATING:
                truncating[i, gene_of[r["Hugo_Symbol"]]] = 1.0

    cna = np.full((len(ids), len(genes)), np.nan, dtype=np.float32)
    columns = [c for c in cna_rows[0] if c in by_sample]
    for r in cna_rows:
        j = gene_of[r["Hugo_Symbol"]]
        for sample in columns:
            cna[by_sample[sample], j] = number(r[sample])

    X = np.hstack([clinical, mutated, truncating, cna])
    y = np.array([[number(patients[p]["OS_MONTHS"]), float(patients[p]["OS_STATUS"].startswith("1"))] for p in ids], dtype=np.float32)
    features = clinical_columns + [f"mut:{g}" for g in genes] + [f"trunc:{g}" for g in genes] + [f"cna:{g}" for g in genes]
    strata = [f"{samples[p]['CANCER_TYPE']}|{int(y[row_of[p], 1])}" for p in ids]
    split = frozen_split(HERE, out, ids, strata)
    for name in ("train", "test"):
        rows = [i for i, p in enumerate(ids) if split[p] == name]
        np.save(out / f"X_{name}.npy", X[rows])
        np.save(out / f"y_{name}.npy", y[rows])
        (out / f"ids_{name}.txt").write_text("\n".join(sample_of[ids[i]] for i in rows) + "\n")
        print(name, len(rows), "patients,", int(y[rows, 1].sum()), "deaths", flush=True)
    (out / "features.txt").write_text("\n".join(features) + "\n")
    print(len(features), "columns,", len(genes), "genes,", len(cancer_types), "cancer types", flush=True)
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/mutation-survival")
