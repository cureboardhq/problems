"""Download ClinTox (drug candidates that failed clinical trials for toxicity, MoleculeNet copy) and
build the arrays.

    python problems/clintox/prepare.py data/clintox

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: 1 the compound failed a clinical trial because of toxicity, 0 it did not. Molecules RDKit
cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing a ring system stay
on the same side, so the test set holds chemistry the model has not seen.
"""
import csv, pathlib, sys, gzip, io

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402
from chem import scaffold_split  # noqa: E402

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = download(URL, out / "raw" / "clintox.csv.gz")
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw.read_bytes()).decode())))
    for i, r in enumerate(rows):
        r["id"] = str(i)  # row number in clintox.csv
    split = scaffold_split(HERE, out, [(r["id"], r["smiles"]) for r in rows])
    for name in ("train", "test"):
        part = [r for r in rows if split.get(r["id"]) == name]
        np.save(out / f"X_{name}.npy", np.array([r["smiles"] for r in part]))
        np.save(out / f"y_{name}.npy", np.array([int(float(r["CT_TOX"])) for r in part], dtype=np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(r["id"] for r in part) + "\n")
        print(name, len(part), "molecules,", int(sum(float(r["CT_TOX"]) for r in part)), "that failed for toxicity", flush=True)
    (out / "features.txt").write_text("smiles\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/clintox")
