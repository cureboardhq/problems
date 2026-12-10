"""Download OrganAMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Axial slices of abdominal CT scans (LiTS, Bilic et al.), cropped around one of 11 organs. Train: the
official train and validation sets (41,052 slices from 131 CT scans). Test: the official test set
(17,778 slices from 70 other CT scans): no scan is in both sets. X_*.npy: uint8, slices x 128 x 128
(grey levels, abdominal window). y_*.npy: 0 bladder, 1 left femur, 2 right femur, 3 heart, 4 left
kidney, 5 right kidney, 6 liver, 7 left lung, 8 right lung, 9 pancreas, 10 spleen.

    python problems/ct-organs/prepare.py data/ct-organs
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import medmnist  # noqa: E402


def stack(out, name, arrays, dtype):
    """Concatenate arrays straight into out/<name>.npy (on disk), to keep memory low."""
    n = sum(len(a) for a in arrays)
    dest = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=(n,) + arrays[0].shape[1:])
    i = 0
    for a in arrays:
        dest[i:i + len(a)] = a
        i += len(a)
    dest.flush()
    del dest
    return n


def main(out):
    out = pathlib.Path(out)
    parts = medmnist("organamnist_128", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        n = stack(out, f"X_{name}", [parts[c][0] for c in chunks], np.uint8)
        labels = np.concatenate([parts[c][1] for c in chunks])
        labels = labels.ravel().astype(np.int64)
        np.save(out / f"y_{name}.npy", labels)
        print(name, n, labels.shape, flush=True)
    (out / "features.txt").write_text("grey 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ct-organs")
