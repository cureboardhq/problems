"""Download NHANES 2005-2014 (the CDC's national health survey) with the NCHS linked mortality files,
and build the arrays, one era against the next.

    python problems/mortality-5y-transfer/prepare.py data/mortality-5y-transfer

Train: the adults examined in 2005-2006, 2007-2008 and 2009-2010. Test: the adults examined in
2011-2012 and 2013-2014, a fresh sample of the country, measured later, with laboratory methods and
machines that changed in between. Columns are built exactly as in the mortality-5y problem, so a
model written for one runs on the other. X_*.npy: float32, adults x columns (age, sex, income,
education, body measures, blood pressure, smoking, race and ethnicity, then the standard laboratory
panel, biochemistry and blood count). NaN when a measurement is missing. features.txt names the
columns. y_*.npy: 1 if the person had died within five years of the examination, 0 if still alive
then. People lost from the follow-up before five years are left out; people who died later
than five years count as alive at five years. ids_*.txt: first year of the
cycle and the survey's own person number. The split is the era, so there is no split.csv.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from nhanes import CYCLES, build  # noqa: E402

PARTS = {"train": CYCLES[:3], "test": CYCLES[3:]}


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cycles in PARTS.items():
        ids, X, y, columns = build(out / "raw", cycles)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", y)
        (out / f"ids_{name}.txt").write_text("\n".join(ids) + "\n")
        (out / "features.txt").write_text("\n".join(columns) + "\n")
        print(name, len(ids), "adults,", int(y.sum()), "died within five years", flush=True)
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/mortality-5y-transfer")
