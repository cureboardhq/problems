"""Download two open breast cancer gene expression cohorts from NCBI GEO and build the arrays.

    python problems/breast-metastasis-transfer/prepare.py data/breast-metastasis-transfer

Train: the Mainz cohort (GSE11121, 200 women). Test: the TRANSBIG cohort (GSE7390, 198 women,
several European hospitals). Both are lymph-node-negative breast cancers treated by surgery alone, on
the same Affymetrix array (GPL96), summarised with MAS5 as published; the two cohorts were scaled to
different target intensities, which is part of the problem. X_*.npy: float32, women x probe sets, the
expression value of the series matrix, in the same probe order on both sides. features.txt: the probe
set ids. y_*.npy: float32, women x 2: months until a distant metastasis or until the last follow-up,
and 1 if a distant metastasis happened (0 means censored). TRANSBIG publishes those times in days;
they are divided by 30.44 here so both cohorts are in months. ids_*.txt: the GEO sample ids.
"""
import gzip, pathlib, shutil, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402

DAYS_PER_MONTH = 30.4375
COHORTS = {"train": ("GSE11121", 1.0), "test": ("GSE7390", 1 / DAYS_PER_MONTH)}


def number(value):
    try:
        return float(value)
    except ValueError:
        return float("nan")


def read_series(raw, accession):
    """The series matrix of a GEO series: (sample ids, {field: [values]}, expression table)."""
    stem = accession[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stem}/{accession}/matrix/{accession}_series_matrix.txt.gz"
    path = download(url, raw / f"{accession}_series_matrix.txt.gz")
    samples, fields, skip = [], {}, 0
    with gzip.open(path, "rt") as fh:
        for skip, line in enumerate(fh):
            parts = [p.strip('"') for p in line.rstrip("\n").split("\t")]
            if parts[0] == "!Sample_geo_accession":
                samples = parts[1:]
            elif parts[0] == "!Sample_characteristics_ch1" and ": " in parts[1]:
                fields[parts[1].split(": ", 1)[0]] = [p.split(": ", 1)[1] if ": " in p else "" for p in parts[1:]]
            elif parts[0] == "!series_matrix_table_begin":
                break
    table = pd.read_csv(path, sep="\t", skiprows=skip + 1, index_col=0, comment="!",
                        dtype={s: np.float32 for s in samples}, na_values=["null", ""])
    table.index = [str(i).strip('"') for i in table.index]
    table.columns = [c.strip('"') for c in table.columns]
    print(accession, len(samples), "samples,", len(table), "probe sets", flush=True)
    return samples, fields, table[samples]


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    read = {name: read_series(raw, accession) for name, (accession, _) in COHORTS.items()}
    probes = [p for p in read["train"][2].index if p in set(read["test"][2].index)]
    print(len(probes), "probe sets measured in both cohorts", flush=True)
    for name, (accession, scale) in COHORTS.items():
        samples, fields, table = read[name]
        months = np.array([number(t) * scale for t in fields["t.dmfs"]], dtype=np.float32)
        event = np.array([number(e) for e in fields["e.dmfs"]], dtype=np.float32)
        keep = np.isfinite(months) & np.isfinite(event) & (months > 0)
        np.save(out / f"X_{name}.npy", np.ascontiguousarray(table.loc[probes].to_numpy(np.float32).T[keep]))
        np.save(out / f"y_{name}.npy", np.stack([months[keep], event[keep]], axis=1))
        (out / f"ids_{name}.txt").write_text("\n".join(np.array(samples)[keep]) + "\n")
        print(name, accession, int(keep.sum()), "women,", int(event[keep].sum()), "distant metastases,",
              "median follow-up", round(float(np.median(months[keep])), 1), "months", flush=True)
    (out / "features.txt").write_text("\n".join(probes) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/breast-metastasis-transfer")
