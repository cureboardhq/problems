"""Download RetinaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Retina photographs from the DeepDRiD challenge graded for diabetic retinopathy, 0 (none) to 4
(proliferative). Train: the official train and validation sets (1,200 photos). Test: the official
test set (400 photos). X_*.npy: uint8, photos x 128 x 128 x 3 (RGB). y_*.npy: grade 0 to 4.

    python problems/retina-grade/prepare.py data/retina-grade
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import medmnist  # noqa: E402


def main(out):
    out = pathlib.Path(out)
    parts = medmnist("retinamnist_128", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        X = np.concatenate([parts[c][0] for c in chunks])
        labels = np.concatenate([parts[c][1] for c in chunks]).ravel().astype(np.int64)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", labels)
        print(name, X.shape, flush=True)
    (out / "features.txt").write_text("RGB 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/retina-grade")
