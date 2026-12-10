"""Download OCTMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Retinal optical coherence tomography (OCT) scans from the Kermany et al. set (version 3), four
classes. Train: the official train and validation sets (108,309 scans). Test: the official test set
(1,000 scans, 250 per class, from patients kept apart by the source). X_*.npy: uint8,
scans x 128 x 128 (grey levels). y_*.npy: 0 choroidal neovascularisation (CNV), 1 diabetic macular
oedema (DME), 2 drusen, 3 normal.

    python problems/oct-retina/prepare.py data/oct-retina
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
    parts = medmnist("octmnist_128", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        n = stack(out, f"X_{name}", [parts[c][0] for c in chunks], np.uint8)
        labels = np.concatenate([parts[c][1] for c in chunks])
        labels = labels.ravel().astype(np.int64)
        np.save(out / f"y_{name}.npy", labels)
        print(name, n, labels.shape, flush=True)
    (out / "features.txt").write_text("grey 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/oct-retina")
