"""Download PathMNIST (MedMNIST+, 64 x 64 pixels) and build the arrays.

Tiles of colorectal cancer slides stained with H&E, 9 tissue classes (Kather et al., 2019). Train:
NCT-CRC-HE-100K (about 100,000 tiles from 86 slides, the official train and validation sets together).
Test: CRC-VAL-HE-7K (7,180 tiles from 50 other patients, gathered apart). X_*.npy: uint8, tiles x 64 x 64 x 3 (RGB).
y_*.npy: class 0 adipose, 1 background, 2 debris, 3 lymphocytes, 4 mucus, 5 smooth muscle,
6 normal colon mucosa, 7 cancer-associated stroma, 8 colorectal adenocarcinoma epithelium.

    python problems/pathology-transfer/prepare.py data/pathology-transfer
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import medmnist  # noqa: E402


def main(out):
    out = pathlib.Path(out)
    parts = medmnist("pathmnist_64", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        X = np.concatenate([parts[c][0] for c in chunks])
        labels = np.concatenate([parts[c][1] for c in chunks]).ravel().astype(np.int64)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", labels)
        print(name, X.shape, flush=True)
    (out / "features.txt").write_text("RGB 64x64\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/pathology-transfer")
