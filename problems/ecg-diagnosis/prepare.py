"""Download PTB-XL (PhysioNet, 100 Hz version) and build the fixed train/test arrays.

    python problems/ecg-diagnosis/prepare.py data/ecg-diagnosis

Writes X_train.npy / X_test.npy (float32, ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz),
y_train.npy / y_test.npy (float32, ECGs x 5: NORM, MI, STTC, CD, HYP, 1 when the cardiologists'
report holds a statement of that class), features.txt (the 12 lead names) and ids_*.txt (ecg_id).
The split is the one recommended by the PTB-XL authors: folds 1 to 9 train, fold 10 test. ECGs
without any diagnostic statement are left out, as in the published benchmark.
"""
import ast, csv, pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import PHYSIONET_S3, download, download_many  # noqa: E402

BASE = "https://physionet.org/files/ptb-xl/1.0.3"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load(out):
    raw = out / "raw"
    db = list(csv.DictReader(open(download(f"{BASE}/ptbxl_database.csv", raw / "ptbxl_database.csv"))))
    statements = csv.DictReader(open(download(f"{BASE}/scp_statements.csv", raw / "scp_statements.csv")))
    superclass = {r[""]: r["diagnostic_class"] for r in statements if r["diagnostic"] == "1.0"}
    print("downloading", len(db), "ECGs", flush=True)
    download_many(((f"{PHYSIONET_S3}/ptb-xl/1.0.3/{r['filename_lr']}.dat", raw / (r["filename_lr"] + ".dat")) for r in db), label="ECGs")
    for r in db:
        r["classes"] = {superclass[c] for c in ast.literal_eval(r["scp_codes"]) if c in superclass}
    return db, raw


def signal(raw, row):
    # Format 16: little-endian int16, samples interleaved across the 12 leads, 1000 units per mV.
    return np.fromfile(raw / (row["filename_lr"] + ".dat"), dtype="<i2").reshape(1000, 12).astype(np.float32) / 1000


def main(out):
    out = pathlib.Path(out)
    db, raw = load(out)
    rows = [r for r in db if r["classes"]]
    for name, fold in (("train", lambda f: f <= 9), ("test", lambda f: f == 10)):
        part = [r for r in rows if fold(int(r["strat_fold"]))]
        np.save(out / f"X_{name}.npy", np.stack([signal(raw, r) for r in part]))
        np.save(out / f"y_{name}.npy", np.array([[c in r["classes"] for c in CLASSES] for r in part], dtype=np.float32))
        (out / f"ids_{name}.txt").write_text("\n".join(r["ecg_id"] for r in part) + "\n")
        print(name, len(part), "ECGs", flush=True)
    (out / "features.txt").write_text("\n".join(LEADS) + "\n")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ecg-diagnosis")
