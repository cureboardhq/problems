"""Download the TCGA tumour gene expression of 33 cancer cohorts (UCSC Xena copy) and build the arrays.

    python problems/pan-cancer-type/prepare.py data/pan-cancer-type

One row per tumour, one column per gene: 20,530 genes, log2(normalised RNA-seq count + 1), the
"HiSeqV2" matrix Xena publishes for each TCGA cohort. Only tumour samples are kept (sample type 01
primary tumour, 03 primary blood cancer for leukaemia, 06 metastasis for melanoma); normal tissue is
dropped, and one sample per patient is kept (the first barcode in order), so a patient is never on
both sides of the split. X_*.npy: float32, tumours x genes, NaN when a gene is missing for a cohort.
y_*.npy: int64, the index of the cancer type in the "classes" list of problem.json. features.txt: the
gene symbols, in column order. ids_*.txt: cohort and TCGA sample barcode. Split (split.csv, frozen):
20% of each cancer type drawn once. Needs about 4 GB of memory and 2 GB of disk.
"""
import gzip, pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download, frozen_split  # noqa: E402

HERE = pathlib.Path(__file__).parent
URL = "https://tcga.xenahubs.net/download/TCGA.{}.sampleMap%2FHiSeqV2.gz"
KEEP_TYPES = ("01", "03", "06")
# The 33 TCGA cohorts, by their code; the names are the "classes" of problem.json, same order.
COHORTS = ["ACC", "BLCA", "BRCA", "CESC", "CHOL", "COAD", "DLBC", "ESCA", "GBM", "HNSC", "KICH",
           "KIRC", "KIRP", "LAML", "LGG", "LIHC", "LUAD", "LUSC", "MESO", "OV", "PAAD", "PCPG",
           "PRAD", "READ", "SARC", "SKCM", "STAD", "TGCT", "THCA", "THYM", "UCEC", "UCS", "UVM"]


def read_cohort(cohort, raw):
    """(samples, genes, values) of one cohort: tumours x genes, float32."""
    path = download(URL.format(cohort), raw / f"{cohort}.gz")
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")[1:]
        genes, rows = [], []
        for line in f:
            cells = line.rstrip("\n").split("\t")
            genes.append(cells[0])
            rows.append(np.array([np.nan if c in ("", "NA") else float(c) for c in cells[1:]], dtype=np.float32))
    values = np.vstack(rows).T  # samples x genes
    keep, seen = [], set()
    for i, sample in enumerate(header):
        patient = sample[:12]
        if sample[13:15] in KEEP_TYPES and patient not in seen:
            seen.add(patient)
            keep.append(i)
    print(f"  {cohort}: {len(header)} samples, {len(keep)} kept, {len(genes)} genes", flush=True)
    return [header[i] for i in keep], genes, values[keep]


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids, labels, parts, genes = [], [], [], None
    for label, cohort in enumerate(COHORTS):
        samples, cohort_genes, values = read_cohort(cohort, out / "raw")
        if genes is None:
            genes = cohort_genes
        elif cohort_genes != genes:
            raise SystemExit(f"{cohort}: the gene list differs from the first cohort")
        ids += [f"{cohort}:{s}" for s in samples]
        labels += [label] * len(samples)
        parts.append(values)
    X = np.vstack(parts)
    del parts
    y = np.array(labels, dtype=np.int64)
    split = frozen_split(HERE, out, ids, [COHORTS[label] for label in labels])
    for name in ("train", "test"):
        rows = [i for i, sample in enumerate(ids) if split[sample] == name]
        np.save(out / f"X_{name}.npy", X[rows])
        np.save(out / f"y_{name}.npy", y[rows])
        (out / f"ids_{name}.txt").write_text("\n".join(ids[i] for i in rows) + "\n")
        print(name, len(rows), "tumours,", len(set(y[rows].tolist())), "cancer types", flush=True)
    (out / "features.txt").write_text("\n".join(genes) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/pan-cancer-type")
