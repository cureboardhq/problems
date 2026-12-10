"""Download ChestMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Frontal chest X-rays of the NIH Clinical Center (ChestX-ray14, Wang et al., 2017), 14 findings mined from
the radiology reports. The split is the official NIH one, by patient: no person is in both sets.
Train: the official train and validation sets (89,687 X-rays). Test: the official test set (22,433
X-rays). X_*.npy: uint8, X-rays x 128 x 128 (grey levels). y_*.npy: X-rays x 14, 1 if the finding is
reported: atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax,
consolidation, edema, emphysema, fibrosis, pleural thickening, hernia.

    python problems/chest-xray-findings/prepare.py data/chest-xray-findings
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
    parts = medmnist("chestmnist_128", out)
    for name, chunks in (("train", ("train", "val")), ("test", ("test",))):
        n = stack(out, f"X_{name}", [parts[c][0] for c in chunks], np.uint8)
        labels = np.concatenate([parts[c][1] for c in chunks])
        labels = labels.astype(np.int8)
        np.save(out / f"y_{name}.npy", labels)
        print(name, n, labels.shape, flush=True)
    (out / "features.txt").write_text("grey 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/chest-xray-findings")
