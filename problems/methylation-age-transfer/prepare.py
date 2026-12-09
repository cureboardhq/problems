"""Download GSE40279 (training) and GSE50660 (test) from NCBI GEO and build the arrays.

    python problems/methylation-age-transfer/prepare.py data/methylation-age-transfer

Training: all 656 people of the Hannum cohort (GSE40279, San Diego and Utah).
Test: all 464 people of the Cardiogenics cohort (GSE50660, measured by another lab, many smokers).
Only the CpGs present in both are kept, in the same order. Missing beta values stay NaN.
Writes X_train.npy, y_train.npy, X_test.npy, y_test.npy (float32), probes.txt, samples_*.txt.
"""
import gzip, pathlib, sys, urllib.request

import numpy as np
import pandas as pd

SOURCES = {
    "train": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz",
    "test": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50660/matrix/GSE50660_series_matrix.txt.gz",
}


def read(url, out):
    raw = out / url.rsplit("/", 1)[1]
    if not raw.exists():
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, raw)
    samples, ages, skip = [], [], 0
    with gzip.open(raw, "rt") as fh:
        for skip, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "!Sample_geo_accession":
                samples = [p.strip('"') for p in parts[1:]]
            elif parts[0] == "!Sample_characteristics_ch1" and parts[1].startswith('"age'):
                ages = [float(p.strip('"').split(": ")[1]) for p in parts[1:]]
            elif parts[0] == "!series_matrix_table_begin":
                break
    assert samples and len(samples) == len(ages), "unexpected sample header"
    table = pd.read_csv(raw, sep="\t", skiprows=skip + 1, index_col=0, comment="!",
                        dtype={s: np.float32 for s in samples}, na_values=["null", ""])
    table.columns = [c.strip('"') for c in table.columns]
    table.index = [i.strip('"') for i in table.index]
    raw.unlink()
    return table[samples], np.array(ages, dtype=np.float32), samples


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train, y_train, s_train = read(SOURCES["train"], out)
    test, y_test, s_test = read(SOURCES["test"], out)
    probes = train.index.intersection(test.index)
    for name, table, y, ids in (("train", train, y_train, s_train), ("test", test, y_test, s_test)):
        np.save(out / f"X_{name}.npy", np.ascontiguousarray(table.loc[probes].to_numpy(np.float32).T))
        np.save(out / f"y_{name}.npy", y)
        (out / f"samples_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "people", flush=True)
    (out / "probes.txt").write_text("\n".join(probes) + "\n")
    print(len(probes), "CpGs in both", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/methylation-age-transfer")
