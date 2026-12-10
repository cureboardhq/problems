"""Download FractureMNIST3D (MedMNIST+, 64 x 64 x 64 voxels) and build the arrays.

Chest CT cubes (64 mm a side) centred on rib fractures, from the RibFrac challenge (Jin et al., 2020).
The split is the official RibFrac one, by CT scan. Train: the official train and validation sets
(1,130 fractures). Test: the official test set (240 fractures). X_*.npy: uint8,
fractures x 64 x 64 x 64 (grey levels). y_*.npy: 0 buckle, 1 non-displaced, 2 displaced.

    python problems/rib-fracture-type/prepare.py data/rib-fracture-type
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
    parts = medmnist("fracturemnist3d_64", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        n = stack(out, f"X_{name}", [parts[c][0] for c in chunks], np.uint8)
        labels = np.concatenate([parts[c][1] for c in chunks])
        labels = labels.ravel().astype(np.int64)
        np.save(out / f"y_{name}.npy", labels)
        print(name, n, labels.shape, flush=True)
    (out / "features.txt").write_text("grey 64x64x64\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/rib-fracture-type")
