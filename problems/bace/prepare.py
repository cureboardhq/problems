"""Download the BACE-1 set (1,513 inhibitors of a human enzyme targeted in Alzheimer's disease,
MoleculeNet copy) and build the arrays.

    python problems/bace/prepare.py data/bace

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: 1 the molecule inhibits BACE-1 (IC50 under 100 nanomolar, the label published with the set),
0 it does not. Only the structure is kept: the descriptor columns of the file are left out, so everyone
starts from the molecule. Molecules RDKit cannot read are left out. Split by scaffold (split.csv,
frozen): molecules sharing a ring system stay on the same side.
"""
import csv, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402
from chem import scaffold_split  # noqa: E402

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = download(URL, out / "raw" / "bace.csv")
    rows = list(csv.DictReader(open(raw)))
    for i, r in enumerate(rows):
        r["id"] = r["CID"]
    split = scaffold_split(HERE, out, [(r["id"], r["mol"]) for r in rows])
    for name in ("train", "test"):
        part = [r for r in rows if split.get(r["id"]) == name]
        np.save(out / f"X_{name}.npy", np.array([r["mol"] for r in part]))
        np.save(out / f"y_{name}.npy", np.array([int(float(r["Class"])) for r in part], dtype=np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(r["id"] for r in part) + "\n")
        print(name, len(part), "molecules,", int(sum(float(r["Class"]) for r in part)), "inhibitors", flush=True)
    (out / "features.txt").write_text("smiles\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/bace")
