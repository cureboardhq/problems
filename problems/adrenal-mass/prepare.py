"""Download AdrenalMNIST3D (MedMNIST+, 64 x 64 x 64 voxels) and build the arrays.

3D shapes of 1,584 adrenal glands (left and right of 792 patients, Zhongshan Hospital, Fudan
University), outlined on abdominal CT by an endocrinologist. Only the shape is shared, not the scan.
The split is the official one, by patient. Train: the official train and validation sets (1,286
glands). Test: the official test set (298 glands). X_*.npy: uint8, glands x 64 x 64 x 64 (the shape
mask). y_*.npy: 1 adrenal mass, 0 normal gland.

    python problems/adrenal-mass/prepare.py data/adrenal-mass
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
    parts = medmnist("adrenalmnist3d_64", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        n = stack(out, f"X_{name}", [parts[c][0] for c in chunks], np.uint8)
        labels = np.concatenate([parts[c][1] for c in chunks])
        labels = labels.ravel().astype(np.int64)
        np.save(out / f"y_{name}.npy", labels)
        print(name, n, labels.shape, flush=True)
    (out / "features.txt").write_text("mask 64x64x64\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/adrenal-mass")
