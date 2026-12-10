"""Download GSE50660 (Cardiogenics, blood DNA methylation of 464 people) from NCBI GEO and build the arrays.

    python problems/methylation-smoking/prepare.py data/methylation-smoking

X_*.npy: float32, people x CpG sites (beta values in [0, 1], NaN when missing). y_*.npy: 1 if the
person smokes or used to smoke, 0 if they never smoked. probes.txt: the CpG ids. Split (split.csv,
frozen): 20% of the never smokers, 20% of the former and 20% of the current smokers, drawn once.
"""
import gzip, pathlib, shutil, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download, frozen_split  # noqa: E402

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50660/matrix/GSE50660_series_matrix.txt.gz"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = download(URL, out / "raw" / "GSE50660_series_matrix.txt.gz")
    samples, smoking, skip = [], [], 0
    with gzip.open(raw, "rt") as fh:
        for skip, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "!Sample_geo_accession":
                samples = [p.strip('"') for p in parts[1:]]
            elif parts[0] == "!Sample_characteristics_ch1" and parts[1].strip('"').lower().startswith("smoking"):
                smoking = [int(p.strip('"').rsplit(": ", 1)[1]) for p in parts[1:]]
            elif parts[0] == "!series_matrix_table_begin":
                break
    assert samples and len(samples) == len(smoking), "unexpected sample header"
    print("never/former/current:", [smoking.count(k) for k in (0, 1, 2)], flush=True)
    table = pd.read_csv(raw, sep="\t", skiprows=skip + 1, index_col=0, comment="!",
                        dtype={s: np.float32 for s in samples}, na_values=["null", ""])
    table.columns = [c.strip('"') for c in table.columns]
    table = table[samples]
    split = frozen_split(HERE, out, samples, smoking)
    status = dict(zip(samples, smoking))
    for name in ("train", "test"):
        ids = [s for s in samples if split[s] == name]
        np.save(out / f"X_{name}.npy", np.ascontiguousarray(table[ids].to_numpy(np.float32).T))
        np.save(out / f"y_{name}.npy", np.array([int(status[s] > 0) for s in ids], dtype=np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "people", flush=True)
    (out / "probes.txt").write_text("\n".join(i.strip('"') for i in table.index) + "\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/methylation-smoking")
