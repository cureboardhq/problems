"""Download GSE40279 from NCBI GEO and build the fixed train/test arrays.

    python problems/methylation-age/prepare.py data/methylation-age

Writes X_train.npy, y_train.npy, X_test.npy, y_test.npy (float32, samples x CpGs), probes.txt and
samples_train.txt / samples_test.txt. Missing beta values stay NaN. The split comes from split.csv
and never changes: scores on the leaderboard stay comparable.
"""
import csv, gzip, pathlib, sys, urllib.request

import numpy as np
import pandas as pd

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "GSE40279_series_matrix.txt.gz"
    if not raw.exists():
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, raw)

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
    assert len(samples) == len(ages) == 656, "unexpected sample header"

    print("reading beta values", flush=True)
    table = pd.read_csv(raw, sep="\t", skiprows=skip + 1, index_col=0, comment="!",
                        dtype={s: np.float32 for s in samples}, na_values=["null", ""])
    table.columns = [c.strip('"') for c in table.columns]
    table = table[samples]
    probes = [p.strip('"') for p in table.index]

    split = {r["sample"]: r["set"] for r in csv.DictReader(open(HERE / "split.csv"))}
    age = dict(zip(samples, ages))
    for name in ("train", "test"):
        ids = [s for s in samples if split[s] == name]
        np.save(out / f"X_{name}.npy", np.ascontiguousarray(table[ids].to_numpy(np.float32).T))
        np.save(out / f"y_{name}.npy", np.array([age[s] for s in ids], dtype=np.float32))
        (out / f"samples_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "samples", flush=True)
    (out / "probes.txt").write_text("\n".join(probes) + "\n")
    print(len(probes), "CpGs", flush=True)
    raw.unlink()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/methylation-age")
