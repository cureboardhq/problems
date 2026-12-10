"""Download the PhysioNet/CinC Challenge 2019 ICU data (two hospital systems) and build the arrays.

    python problems/sepsis-transfer/prepare.py data/sepsis-transfer

Train: hospital system A. Test: hospital system B. For every stay of at least 24 hours with no sepsis
label during those 24 hours, X holds the first 24 hours (float32, stays x 24 hours x 39 variables,
hourly values as published, NaN when not measured) and y says whether the sepsis label appears later
in the stay (1) or never (0). The challenge's label turns on 6 hours before clinical sepsis onset.
Writes X_*.npy, y_*.npy, features.txt and ids_*.txt (patient file names). Downloads about 40,000
small files from PhysioNet's open copy on AWS.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download_many, s3_keys  # noqa: E402

PREFIX = "challenge-2019/1.0.0/training/"
HOURS = 24


def read_site(raw, site):
    keys = [k for k in s3_keys(f"{PREFIX}training_set{site}/") if k.endswith(".psv")]
    print("hospital", site, len(keys), "stays", flush=True)
    download_many(((f"{PHYSIONET_S3}/{k}", raw / k.rsplit("/", 1)[1]) for k in keys), label="stays")
    names, X, y, header = [], [], [], None
    for k in sorted(keys):
        name = k.rsplit("/", 1)[1]
        lines = (raw / name).read_text().splitlines()
        header = lines[0].split("|")
        table = np.array([[float(v) if v != "NaN" else np.nan for v in line.split("|")] for line in lines[1:]], dtype=np.float32)
        label = table[:, header.index("SepsisLabel")]
        if len(table) < HOURS or label[:HOURS].any():
            continue
        keep = [i for i, h in enumerate(header) if h not in ("SepsisLabel", "ICULOS")]
        names.append(name.removesuffix(".psv"))
        X.append(table[:HOURS, keep])
        y.append(int(label.any()))
    return names, np.stack(X), np.array(y, dtype=np.int64), [header[i] for i in keep]


def main(out):
    out = pathlib.Path(out)
    raw = out / "raw"
    for name, site in (("train", "A"), ("test", "B")):
        ids, X, y, columns = read_site(raw / site, site)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids), "stays,", int(y.sum()), "with sepsis later", flush=True)
    (out / "features.txt").write_text("\n".join(columns) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sepsis-transfer")
