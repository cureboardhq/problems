"""Download PneumoniaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Paediatric chest X-rays (Kermany et al., Guangzhou), pneumonia or normal. Train: the official train
and validation sets (5,232 images). Test: the official test set (624 images). X_*.npy: uint8,
images x 128 x 128 (grey levels). y_*.npy: 1 pneumonia, 0 normal.

    python problems/pneumonia-xray/prepare.py data/pneumonia-xray
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import medmnist  # noqa: E402


def main(out):
    out = pathlib.Path(out)
    parts = medmnist("pneumoniamnist_128", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        X = np.concatenate([parts[c][0] for c in chunks])
        labels = np.concatenate([parts[c][1] for c in chunks]).ravel().astype(np.int64)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", labels)
        print(name, X.shape, flush=True)
    (out / "features.txt").write_text("grey 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/pneumonia-xray")
