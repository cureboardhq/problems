"""Download NHANES 2005-2014 (the CDC's national health survey) with the NCHS linked mortality files,
and build the arrays.

    python problems/mortality-5y/prepare.py data/mortality-5y

One row per adult (20 and over) examined in one of the five cycles from 2005-2006 to 2013-2014, whose
five-year outcome is known. X_*.npy: float32, adults x columns: age, sex, income, education, body
measures, blood pressure, smoking, race and ethnicity, then the whole standard laboratory panel of
the survey, biochemistry and blood count, as measured in every cycle. NaN when a measurement is
missing. features.txt names the columns. y_*.npy: 1 if the person had died within five years of the
examination, 0 if still alive then. People lost from the follow-up before five years are left out; people who died later
than five years count as alive at five years.
Nothing about the cause of death is given. ids_*.txt: first year of the cycle and the survey's own
person number. Split (split.csv, frozen): 20% of the deaths and 20% of the others drawn once.
"""
import pathlib, shutil, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from common import frozen_split  # noqa: E402
from nhanes import CYCLES, build  # noqa: E402

HERE = pathlib.Path(__file__).parent


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids, X, y, columns = build(out / "raw", CYCLES)
    split = frozen_split(HERE, out, ids, y)
    for name in ("train", "test"):
        rows = [i for i, person in enumerate(ids) if split[person] == name]
        np.save(out / f"X_{name}.npy", X[rows])
        np.save(out / f"y_{name}.npy", y[rows])
        (out / f"ids_{name}.txt").write_text("\n".join(ids[i] for i in rows) + "\n")
        print(name, len(rows), "adults,", int(y[rows].sum()), "died within five years", flush=True)
    (out / "features.txt").write_text("\n".join(columns) + "\n")
    print(len(columns), "columns", flush=True)
    shutil.rmtree(out / "raw")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/mortality-5y")
