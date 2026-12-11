"""Download SIDER (side effects listed on the labels of 1,427 marketed drugs, MoleculeNet copy) and
build the arrays.

    python problems/sider/prepare.py data/sider

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, drugs x 26 organ systems, 1 the drug's label mentions a side effect of that system,
0 it does not. The 27th column of the file, "Product issues", is left out: only 22 drugs carry it, too
few to score. features.txt: the 26 system names. Split by scaffold (split.csv, frozen): drugs sharing
a ring system stay on the same side.
"""
import csv, gzip, io, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import download  # noqa: E402
from chem import scaffold_split  # noqa: E402

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz"
DROPPED = "Product issues"
HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    raw = download(URL, out / "raw" / "sider.csv.gz")
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw.read_bytes()).decode())))
    tasks = [c for c in rows[0] if c not in ("smiles", DROPPED)]
    assert len(tasks) == 26, f"expected 26 side effect systems, found {len(tasks)}"
    for i, r in enumerate(rows):
        r["id"] = str(i)  # row number in sider.csv
    split = scaffold_split(HERE, out, [(r["id"], r["smiles"]) for r in rows])
    for name in ("train", "test"):
        part = [r for r in rows if split.get(r["id"]) == name]
        y = np.array([[float(r[t]) for t in tasks] for r in part], dtype=np.float32)
        np.save(out / f"X_{name}.npy", np.array([r["smiles"] for r in part]))
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(r["id"] for r in part) + "\n")
        print(name, len(part), "drugs, side effects per drug", round(float(y.sum(1).mean()), 1),
              "rarest system", int(y.sum(0).min()), flush=True)
    (out / "features.txt").write_text("\n".join(t.replace("\n", " ") for t in tasks) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sider")
