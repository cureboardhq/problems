"""Download ChestMNIST and PneumoniaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Train: every frontal chest X-ray of NIH ChestX-ray14 (112,120 X-rays of 30,805 adults and children
in one US hospital, Wang et al., 2017), with the 14 findings mined from the reports. Test: every chest
X-ray of the Kermany set (5,856 children aged one to five, Guangzhou Women and Children's Medical
Center, China), never seen in training. X_*.npy: uint8, X-rays x 128 x 128 (grey levels).
y_train.npy: X-rays x 14 (0 or 1), the NIH findings in this order: atelectasis, cardiomegaly,
effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, edema, emphysema,
fibrosis, pleural thickening, hernia. y_test.npy: 1 pneumonia, 0 normal.

    python problems/pneumonia-transfer/prepare.py data/pneumonia-transfer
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
    chest = medmnist("chestmnist_128", out)
    n = stack(out, "X_train", [chest[c][0] for c in ("train", "val", "test")], np.uint8)
    np.save(out / "y_train.npy", np.concatenate([chest[c][1] for c in ("train", "val", "test")]).astype(np.int8))
    print("train", n, flush=True)
    del chest
    kids = medmnist("pneumoniamnist_128", out)
    n = stack(out, "X_test", [kids[c][0] for c in ("train", "val", "test")], np.uint8)
    np.save(out / "y_test.npy", np.concatenate([kids[c][1] for c in ("train", "val", "test")]).ravel().astype(np.int64))
    print("test", n, flush=True)
    (out / "features.txt").write_text("grey 128x128\n")
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/pneumonia-transfer")
