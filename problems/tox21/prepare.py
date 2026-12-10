"""Download Tox21 (12 toxicity tests on about 7,800 chemicals, MoleculeNet copy) and build the arrays.

    python problems/tox21/prepare.py data/tox21

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, molecules x 12 tests, 1 active, 0 inactive, NaN not tested.
features.txt: the 12 test names. Split by scaffold (split.csv, frozen): molecules sharing a ring
system stay on the same side, so the test set holds chemistry the model has not seen.
"""
import csv, gzip, io, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402
from chem import scaffold_split  # noqa: E402

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = download(URL, out / "raw" / "tox21.csv.gz")
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw.read_bytes()).decode())))
    split = scaffold_split(HERE, out, [(r["mol_id"], r["smiles"]) for r in rows])
    for name in ("train", "test"):
        part = [r for r in rows if split.get(r["mol_id"]) == name]
        np.save(out / f"X_{name}.npy", np.array([r["smiles"] for r in part]))
        np.save(out / f"y_{name}.npy", np.array([[float(r[t]) if r[t] != "" else np.nan for t in TASKS] for r in part], dtype=np.float32))
        (out / f"ids_{name}.txt").write_text("\n".join(r["mol_id"] for r in part) + "\n")
        print(name, len(part), "molecules", flush=True)
    (out / "features.txt").write_text("\n".join(TASKS) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/tox21")
