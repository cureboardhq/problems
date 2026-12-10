"""Download BBBP (does a molecule cross the blood-brain barrier? MoleculeNet copy) and build the arrays.

    python problems/bbbp/prepare.py data/bbbp

X_*.npy: one SMILES string per molecule. y_*.npy: 1 crosses into the brain, 0 does not.
Molecules RDKit cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing
a ring system stay on the same side.
"""
import csv, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402
from chem import scaffold_split  # noqa: E402

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    rows = list(csv.DictReader(open(download(URL, out / "raw" / "BBBP.csv"))))
    for i, r in enumerate(rows):
        r["id"] = str(i)  # row number in BBBP.csv (names hold commas)
    split = scaffold_split(HERE, out, [(r["id"], r["smiles"]) for r in rows])
    for name in ("train", "test"):
        part = [r for r in rows if split.get(r["id"]) == name]
        np.save(out / f"X_{name}.npy", np.array([r["smiles"] for r in part]))
        np.save(out / f"y_{name}.npy", np.array([int(r["p_np"]) for r in part], dtype=np.int64))
        (out / f"ids_{name}.txt").write_text("\n".join(r["id"] for r in part) + "\n")
        print(name, len(part), "molecules", flush=True)
    (out / "features.txt").write_text("smiles\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/bbbp")
